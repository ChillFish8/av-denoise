use super::probes::{
    PooledThresholds,
    TRANSFORM_MODE_DCT8_FWD,
    TRANSFORM_MODE_DCT8_ROUND_TRIP,
    TRANSFORM_MODE_HAAR_ROUND_TRIP,
    TRANSFORM_MODE_SAFE_RECIPROCAL,
    run_cell_map_probe,
    run_grain_distance_probe,
    run_grid_probe,
    run_group_helpers,
    run_pooled_probe,
    run_transform_probe,
};
use crate::collab::constants::{dct8_basis, grid_fwd_host, grid_inv_host, pack_pos_t_host};
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::collab::{PATCH_AREA, PATCH_SIZE};
use crate::noise::{GRAIN_AUTOCOV_WORDS, SPECTRUM_FACTORS};

const SIDE: usize = PATCH_SIZE as usize;
const AREA: usize = PATCH_AREA as usize;
const FLOOR: f32 = 1.0e-20;
const BANDS: usize = SPECTRUM_FACTORS as usize;
const UNIT: [f32; SIDE] = [1.0; SIDE];
const UNIT_BANDS: [f32; BANDS] = [1.0; BANDS];
const RAGGED_SIDE: u32 = 61;
const GRAIN_DISTANCE: f32 = 1.0;
const GRAIN_SCALE: f32 = 3.0;

/// One 8-lane group's coefficients, indexed `[sub][j][i]`.
type Group = [[[f32; SIDE]; SIDE]; SIDE];

/// Positions spanning both halves of the packed word, including the largest value each 13-bit field
/// holds.
const POSITIONS: &[(u32, u32)] = &[
    (0, 0),
    (1, 0),
    (0, 1),
    (7, 12),
    (255, 256),
    (1919, 1079),
    (8191, 8191),
];

fn dct8_test_lines() -> Vec<[f32; 8]> {
    let mut lines = Vec::new();
    for position in 0..8 {
        let mut impulse = [0.0_f32; 8];
        impulse[position] = 1.0;
        lines.push(impulse);
    }

    let ramp = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0].map(|step: f32| step / 7.0);
    lines.push(ramp);
    lines.push([0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]);
    lines.push([0.31, 0.29, 0.35, 0.62, 0.66, 0.30, 0.28, 0.33]);
    lines
}

fn host_dct8(line: &[f32; 8]) -> [f32; 8] {
    let mut coefficients = [0.0_f32; 8];
    for (row, coefficient) in coefficients.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (col, &value) in line.iter().enumerate() {
            let entry = dct8_basis(row as u32, col as u32);
            sum += entry * value as f64;
        }

        *coefficient = sum as f32;
    }

    coefficients
}

fn distinct_stack() -> Vec<f32> {
    (0..PATCH_AREA)
        .map(|index| ((index * 37 + 11) % 64) as f32 / 64.0 - 0.3)
        .collect()
}

fn column(stack: &[f32], pos: u32) -> [f32; 8] {
    let mut values = [0.0_f32; 8];
    for (member, value) in values.iter_mut().enumerate() {
        *value = stack[member * SIDE + pos as usize];
    }

    values
}

fn run_pooled(
    group: &Group,
    variances: &[f32; SIDE],
    profile: &[f32; SIDE],
    k_use: u32,
    threshold: f32,
    dc_lambda: f32,
) -> (Group, f32) {
    let thresholds = PooledThresholds {
        k_use,
        threshold,
        dc_lambda,
    };

    run_banded_pooled(group, variances, profile, &UNIT_BANDS, thresholds)
}

fn run_banded_pooled(
    group: &Group,
    variances: &[f32; SIDE],
    profile: &[f32; SIDE],
    bands: &[f32; BANDS],
    thresholds: PooledThresholds,
) -> (Group, f32) {
    let flat: Vec<f32> = group.iter().flatten().flatten().copied().collect();
    let (output, retained) = run_pooled_probe(&flat, variances, profile, bands, thresholds);

    let mut result = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    for sub in 0..SIDE {
        for member in 0..SIDE {
            for col in 0..SIDE {
                result[sub][member][col] = output[sub * AREA + member * SIDE + col];
            }
        }
    }

    (result, retained)
}

fn pooled_reference(
    group: &Group,
    variances: &[f32; SIDE],
    profile: &[f32; SIDE],
    k_use: usize,
    threshold: f32,
    dc_lambda: f32,
) -> (Group, f32) {
    let thresholds = PooledThresholds {
        k_use: k_use as u32,
        threshold,
        dc_lambda,
    };

    banded_pooled_reference(group, variances, profile, &UNIT_BANDS, thresholds)
}

fn banded_pooled_reference(
    group: &Group,
    variances: &[f32; SIDE],
    profile: &[f32; SIDE],
    bands: &[f32; BANDS],
    thresholds: PooledThresholds,
) -> (Group, f32) {
    let PooledThresholds {
        k_use,
        threshold,
        dc_lambda,
    } = thresholds;
    let k_use = k_use as usize;

    let variance = |sub: usize, member: usize, col: usize| variances[member] * profile[col] * profile[sub];
    let energy = |sub: usize, member: usize, col: usize| {
        let coeff = group[sub][member][col];
        let factor = bands[sub + col];
        let row_inverse = 1.0 / (variances[member] * profile[sub]).max(FLOOR);
        let column_inverse = 1.0 / (profile[col] * factor * factor).max(FLOOR);
        coeff * coeff * row_inverse * column_inverse
    };

    let mut result = *group;
    let mut retained = 0.0_f32;
    for (sub, sub_plane) in result.iter_mut().enumerate() {
        for (member, row) in sub_plane.iter_mut().enumerate().take(k_use) {
            for (col, coeff) in row.iter_mut().enumerate() {
                let keep = should_keep_coeff(
                    group, sub, member, col, dc_lambda, bands[0], threshold, &variance, &energy,
                );

                if keep {
                    retained += variance(sub, member, col);
                } else {
                    *coeff = 0.0;
                }
            }
        }
    }

    (result, retained)
}

#[expect(
    clippy::too_many_arguments,
    reason = "reference test helper evaluating collaborative shrinkage keep predicate"
)]
fn should_keep_coeff<V, E>(
    group: &Group,
    sub: usize,
    member: usize,
    col: usize,
    dc_lambda: f32,
    dc_band: f32,
    threshold: f32,
    variance: &V,
    energy: &E,
) -> bool
where
    V: Fn(usize, usize, usize) -> f32,
    E: Fn(usize, usize, usize) -> f32,
{
    if sub == 0 && col == 0 {
        let dc_bar = dc_lambda * dc_band * variance(sub, member, col).sqrt();
        let own = group[sub][member][col].abs() >= dc_bar;
        return own || member == 0;
    }

    let mut sum = energy(sub, member, col);
    let mut count = 1.0_f32;
    let neighbours = [
        (sub as i32, col as i32 - 1),
        (sub as i32, col as i32 + 1),
        (sub as i32 - 1, col as i32),
        (sub as i32 + 1, col as i32),
    ];
    for (row, neighbour_col) in neighbours {
        let in_range = (0..SIDE as i32).contains(&row) && (0..SIDE as i32).contains(&neighbour_col);
        let is_neighbour_dc = row == 0 && neighbour_col == 0;
        if in_range && !is_neighbour_dc {
            sum += energy(row as usize, member, neighbour_col as usize);
            count += 1.0;
        }
    }

    sum >= threshold * threshold * count
}

#[expect(
    clippy::needless_range_loop,
    reason = "the RNG state advances once per element in a fixed sub, member, col order"
)]
fn seeded_group(seed: u32) -> Group {
    let mut group = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    for sub in 0..SIDE {
        for member in 0..SIDE {
            for col in 0..SIDE {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let unit = (state % 10_000) as f32 / 10_000.0;
                group[sub][member][col] = (unit - 0.5) * 6.0;
            }
        }
    }

    group
}

fn assert_groups_equal(got: &Group, want: &Group) {
    for sub in 0..SIDE {
        for member in 0..SIDE {
            for col in 0..SIDE {
                assert_eq!(
                    got[sub][member][col], want[sub][member][col],
                    "sub {sub} j {member} i {col}"
                );
            }
        }
    }
}

fn host_map_read(cells: &[f32], side: u32, ref_x: u32, ref_y: u32) -> f32 {
    let cells_per_side = side.div_ceil(CELL_SIZE);
    let cell_x = ref_x / CELL_SIZE;
    let cell_y = ref_y / CELL_SIZE;
    let next_x = (cell_x + 1).min(cells_per_side - 1);
    let next_y = (cell_y + 1).min(cells_per_side - 1);
    let fraction_x = (ref_x % CELL_SIZE) as f32 / CELL_SIZE as f32;
    let fraction_y = (ref_y % CELL_SIZE) as f32 / CELL_SIZE as f32;
    let taps = [
        (cell_x, cell_y, (1.0 - fraction_x) * (1.0 - fraction_y)),
        (next_x, cell_y, fraction_x * (1.0 - fraction_y)),
        (cell_x, next_y, (1.0 - fraction_x) * fraction_y),
        (next_x, next_y, fraction_x * fraction_y),
    ];

    let mut total = 0.0_f32;
    let mut weight = 0.0_f32;
    for (x, y, tap_weight) in taps {
        let value = cells[(y * cells_per_side + x) as usize];
        if value > 0.0 {
            total += value * tap_weight;
            weight += tap_weight;
        }
    }

    if weight > 0.0 { total / weight } else { 0.0 }
}

fn patterned_cells(side: u32) -> Vec<f32> {
    let len = cell_map_len(side, side);

    (0..len)
        .map(|cell| match cell % 7 {
            3 => f32::NAN,
            5 => 0.0,
            _ => 1.0 + cell as f32 * 0.37,
        })
        .collect()
}

fn pinned_grain_table() -> Vec<f32> {
    let mut table = vec![0.0_f32; GRAIN_AUTOCOV_WORDS as usize];
    table[0] = 1.0e-3;
    table[1] = 4.0e-4;

    table
}

fn assert_close(actual: f32, expected: f32, label: &str) {
    let error = (actual - expected).abs();
    assert!(error <= 1.0e-6, "{label} is {actual}, expected {expected}");
}

#[test]
fn group_helpers_match_their_host_mirrors_on_rust_gpu() {
    let xs: Vec<u32> = POSITIONS.iter().map(|&(x, _)| x).collect();
    let ys: Vec<u32> = POSITIONS.iter().map(|&(_, y)| y).collect();
    let ts: Vec<u32> = vec![0, 1, 4, 0, 2, 0, 63];
    let coords: Vec<i32> = vec![-9, -1, 0, 1, 24, 25, 4096];
    let max_pos: Vec<u32> = vec![24; coords.len()];

    let got = run_group_helpers(&xs, &ys, &ts, &coords, &max_pos);

    for (index, &(x, y)) in POSITIONS.iter().enumerate() {
        let expected_t = pack_pos_t_host(x, y, ts[index]);
        assert_eq!(
            got.packed_t[index], expected_t,
            "pack_pos_t disagreed at ({x}, {y}, {})",
            ts[index]
        );
        assert_eq!(got.unpacked_t[index], ts[index], "unpack_t disagreed at {index}");
    }

    assert_eq!(got.clamped, vec![0, 0, 0, 1, 24, 24, 24]);
}

#[test]
fn safe_reciprocal_is_zero_for_non_finite_and_ordinary_otherwise_on_rust_gpu() {
    let denom = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0_f32,
        5.0_f32,
        -3.0_f32,
    ];
    let floor = vec![1e-12_f32; denom.len()];
    let count = denom.len();

    let reciprocals = run_transform_probe(
        TRANSFORM_MODE_SAFE_RECIPROCAL,
        &denom,
        &floor,
        count as u32,
        count,
    );

    assert_eq!(reciprocals[0], 0.0);
    assert_eq!(reciprocals[1], 0.0);
    assert_eq!(reciprocals[2], 0.0);
    assert_eq!(reciprocals[3], 1e12);
    assert!((reciprocals[4] - 0.2).abs() < 1e-6);
    assert_eq!(reciprocals[5], 1e12);
}

#[test]
fn gpu_dct8_forward_matches_the_host_basis_product_on_rust_gpu() {
    let lines = dct8_test_lines();
    let flat: Vec<f32> = lines.iter().flatten().copied().collect();
    let output = run_transform_probe(
        TRANSFORM_MODE_DCT8_FWD,
        &flat,
        &[],
        lines.len() as u32,
        flat.len(),
    );
    let (gpu_lines, _remainder) = output.as_chunks::<8>();

    for (line_index, (line, gpu)) in lines.iter().zip(gpu_lines.iter()).enumerate() {
        let expected = host_dct8(line);
        for row in 0..8 {
            assert!(
                (gpu[row] - expected[row]).abs() < 1e-6,
                "line {line_index} coefficient {row}: gpu {} host {}",
                gpu[row],
                expected[row]
            );
        }
    }
}

#[test]
fn gpu_dct8_inverse_undoes_the_forward_on_rust_gpu() {
    let lines = dct8_test_lines();
    let flat: Vec<f32> = lines.iter().flatten().copied().collect();
    let output = run_transform_probe(
        TRANSFORM_MODE_DCT8_ROUND_TRIP,
        &flat,
        &[],
        lines.len() as u32,
        flat.len(),
    );
    let (gpu_lines, _remainder) = output.as_chunks::<8>();

    for (line_index, (line, gpu)) in lines.iter().zip(gpu_lines.iter()).enumerate() {
        for position in 0..8 {
            assert!(
                (gpu[position] - line[position]).abs() < 1e-6,
                "line {line_index} position {position}: got {} want {}",
                gpu[position],
                line[position]
            );
        }
    }
}

#[test]
fn haar_reg_inverse_undoes_the_forward_on_rust_gpu() {
    let stack = distinct_stack();
    let round_trip = run_transform_probe(TRANSFORM_MODE_HAAR_ROUND_TRIP, &stack, &[], 1, stack.len());

    for (index, (&want, &got)) in stack.iter().zip(round_trip.iter()).enumerate() {
        assert!(
            (want - got).abs() < 1e-5,
            "haar index {index}: want {want} got {got}"
        );
    }
}

#[test]
fn gpu_grid_forward_matches_the_host_mirror_on_rust_gpu() {
    let stack = distinct_stack();

    for grid_frames in [2_u32, 4] {
        let gpu = run_grid_probe(&stack, grid_frames, false);

        for pos in 0..PATCH_SIZE {
            let input_column = column(&stack, pos);
            let host = grid_fwd_host(&input_column, grid_frames);
            let device = column(&gpu, pos);

            for member in 0..8 {
                assert!(
                    (host[member] - device[member]).abs() < 1e-5,
                    "T={grid_frames} pos={pos} m={member}: host {} gpu {}",
                    host[member],
                    device[member]
                );
            }
        }
    }
}

#[test]
fn grid_round_trips_at_two_and_four_frames_on_rust_gpu() {
    let stack = distinct_stack();

    for grid_frames in [2_u32, 4] {
        let forward = run_grid_probe(&stack, grid_frames, false);
        let round_trip = run_grid_probe(&forward, grid_frames, true);

        for (index, (&want, &have)) in stack.iter().zip(round_trip.iter()).enumerate() {
            assert!(
                (want - have).abs() < 1e-5,
                "T={grid_frames} index {index}: want {want} got {have}"
            );
        }

        for pos in 0..PATCH_SIZE {
            let forward_column = column(&forward, pos);
            let host_inv = grid_inv_host(&forward_column, grid_frames);
            let device_inv = column(&round_trip, pos);

            for member in 0..8 {
                assert!(
                    (host_inv[member] - device_inv[member]).abs() < 1e-5,
                    "T={grid_frames} inv pos={pos} m={member}: host {} gpu {}",
                    host_inv[member],
                    device_inv[member]
                );
            }
        }
    }
}

#[test]
fn pooled_matches_the_host_reference_on_rust_gpu() {
    let profile = [1.3, 1.1, 1.0, 0.95, 0.9, 0.9, 0.9, 0.95];
    let variances = [1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.2, 1.2];

    for (seed, k_use) in [(1_u32, 8_u32), (2, 8), (3, 4), (4, 2)] {
        let group = seeded_group(seed);
        let (got, got_retained) = run_pooled(&group, &variances, &profile, k_use, 1.6, 2.7);
        let (want, want_retained) = pooled_reference(&group, &variances, &profile, k_use as usize, 1.6, 2.7);

        assert_groups_equal(&got, &want);
        assert!(
            (got_retained - want_retained).abs() <= want_retained * 1.0e-5,
            "{got_retained} vs {want_retained}"
        );
    }
}

#[test]
fn pooled_matches_the_host_reference_with_band_factors_on_rust_gpu() {
    let profile = [1.3, 1.1, 1.0, 0.95, 0.9, 0.9, 0.9, 0.95];
    let variances = [1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.2, 1.2];
    let bands = [
        1.0, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2,
    ];

    for (seed, k_use) in [(1_u32, 8_u32), (2, 8), (3, 4), (4, 2)] {
        let group = seeded_group(seed);
        let thresholds = PooledThresholds {
            k_use,
            threshold: 1.6,
            dc_lambda: 2.7,
        };
        let (got, got_retained) = run_banded_pooled(&group, &variances, &profile, &bands, thresholds);
        let (want, want_retained) = banded_pooled_reference(&group, &variances, &profile, &bands, thresholds);

        assert_groups_equal(&got, &want);
        assert!(
            (got_retained - want_retained).abs() <= want_retained * 1.0e-5,
            "{got_retained} vs {want_retained}"
        );
    }
}

#[test]
fn pooled_raised_band_zeroes_a_coefficient_unit_factor_keeps_on_rust_gpu() {
    let mut group = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    group[3][1][3] = 2.0;
    group[3][1][2] = 2.0;
    group[3][1][4] = 2.0;
    group[2][1][3] = 2.0;
    group[4][1][3] = 2.0;

    let thresholds = PooledThresholds {
        k_use: 8,
        threshold: 1.0,
        dc_lambda: 1.0,
    };
    let (unit, _) = run_banded_pooled(&group, &UNIT, &UNIT, &UNIT_BANDS, thresholds);
    let mut raised_bands = UNIT_BANDS;
    raised_bands[5..].fill(3.0);
    let (raised, _) = run_banded_pooled(&group, &UNIT, &UNIT, &raised_bands, thresholds);

    assert_eq!(unit[3][1][3], 2.0);
    assert_eq!(raised[3][1][3], 0.0);
}

#[test]
fn pooled_weak_coefficient_with_strong_neighbours_is_kept_on_rust_gpu() {
    let mut group = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    group[3][1][3] = 0.5;
    group[3][1][2] = 2.0;
    group[3][1][4] = 2.0;
    group[2][1][3] = 2.0;
    group[4][1][3] = 2.0;

    let (got, _) = run_pooled(&group, &UNIT, &UNIT, 8, 1.0, 1.0);

    assert_eq!(got[3][1][3], 0.5);
}

#[test]
fn pooled_lone_strong_coefficient_is_zeroed_on_rust_gpu() {
    let mut group = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    group[3][1][3] = 1.5;

    let (got, _) = run_pooled(&group, &UNIT, &UNIT, 8, 1.0, 1.0);

    assert_eq!(got[3][1][3], 0.0);
}

#[test]
fn pooled_corner_averages_over_its_two_in_range_neighbours_on_rust_gpu() {
    let mut group = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    group[7][1][7] = 1.0;
    group[7][1][6] = 1.0;
    group[6][1][7] = 1.0;

    let (got, _) = run_pooled(&group, &UNIT, &UNIT, 8, 1.0, 1.0);

    assert_eq!(got[7][1][7], 1.0);
}

#[test]
fn pooled_spatial_dc_keeps_its_own_test_and_is_never_a_neighbour_on_rust_gpu() {
    let mut group = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    group[0][1][0] = 0.5;
    group[0][1][1] = 0.9;
    group[0][2][1] = 0.9;
    group[0][2][0] = 100.0;
    group[1][2][0] = 0.9;

    let (got, _) = run_pooled(&group, &UNIT, &UNIT, 8, 1.0, 1.0);

    assert_eq!(got[0][1][0], 0.0);
    assert_eq!(got[0][2][0], 100.0);
    assert_eq!(got[0][2][1], 0.0);
    assert_eq!(got[1][2][0], 0.0);
}

#[test]
fn pooled_group_dc_is_always_kept_on_rust_gpu() {
    let mut group = [[[0.0_f32; SIDE]; SIDE]; SIDE];
    group[0][0][0] = 1.0e-6;

    let (got, _) = run_pooled(&group, &UNIT, &UNIT, 8, 1.0, 1.0);

    assert_eq!(got[0][0][0], 1.0e-6);
}

#[test]
fn pooled_planes_past_k_use_are_left_untouched_on_rust_gpu() {
    let group = seeded_group(7);
    let (got, _) = run_pooled(&group, &UNIT, &UNIT, 2, 5.0, 5.0);

    for sub in 0..SIDE {
        for member in 2..SIDE {
            assert_eq!(got[sub][member], group[sub][member], "sub {sub} j {member}");
        }
    }
}

#[test]
fn pooled_zero_noise_variance_stays_finite_on_rust_gpu() {
    let group = seeded_group(9);
    let zeros = [0.0_f32; SIDE];
    let (got, retained) = run_pooled(&group, &zeros, &UNIT, 8, 1.0, 1.0);

    assert!(got.iter().flatten().flatten().all(|value| value.is_finite()));
    assert!(retained.is_finite());
}

#[test]
fn cell_map_blends_between_cell_centres_on_rust_gpu() {
    let cells = patterned_cells(RAGGED_SIDE);
    let derived_sigma = 1.0 / 64.0;
    let sigma_scale = 1.0;
    let result = run_cell_map_probe(&cells, RAGGED_SIDE, RAGGED_SIDE, derived_sigma, sigma_scale);
    let sigma_codes = derived_sigma * 255.0;

    for (pixel, (&value, &scale)) in result.reads.iter().zip(result.scales.iter()).enumerate() {
        let ref_x = pixel as u32 % RAGGED_SIDE;
        let ref_y = pixel as u32 / RAGGED_SIDE;
        let want = host_map_read(&cells, RAGGED_SIDE, ref_x, ref_y);
        let tolerance = 1e-5 * want.abs().max(1.0);
        assert!(
            (value - want).abs() <= tolerance,
            "pixel ({ref_x}, {ref_y}) reads {value}, want {want}"
        );

        let expected_scale = if want > 0.0 { want / sigma_codes } else { 1.0 };
        let scale_tolerance = 1e-5 * expected_scale.abs().max(1.0);
        assert!(
            (scale - expected_scale).abs() <= scale_tolerance,
            "pixel ({ref_x}, {ref_y}) scale {scale}, want {expected_scale}"
        );
    }
}

#[test]
fn grain_correction_subtracts_scaled_grain_share_on_rust_gpu() {
    let table = pinned_grain_table();
    let corrected = run_grain_distance_probe(&table, &[(1, 0)], GRAIN_DISTANCE, GRAIN_SCALE);

    assert_close(corrected[0], 0.7696, "(1, 0)");
}

#[test]
fn grain_negative_lags_read_their_absolute_value_on_rust_gpu() {
    let table = pinned_grain_table();
    let corrected = run_grain_distance_probe(&table, &[(1, 0), (-1, 0)], GRAIN_DISTANCE, GRAIN_SCALE);

    assert_eq!(corrected[1], corrected[0]);
}

#[test]
fn grain_lags_past_seven_read_zero_covariance_on_rust_gpu() {
    let table = pinned_grain_table();
    let corrected = run_grain_distance_probe(&table, &[(8, 0), (0, -9)], GRAIN_DISTANCE, GRAIN_SCALE);

    assert_close(corrected[0], 0.616, "(8, 0)");
    assert_close(corrected[1], 0.616, "(0, -9)");
}

#[test]
fn grain_zero_table_leaves_distance_on_rust_gpu() {
    let table = vec![0.0_f32; GRAIN_AUTOCOV_WORDS as usize];
    let corrected = run_grain_distance_probe(&table, &[(1, 0)], GRAIN_DISTANCE, GRAIN_SCALE);

    assert_eq!(corrected[0], GRAIN_DISTANCE);
}

/// Adds independent pseudo-Gaussian noise to a flat `base` field.
///
/// Each sample sums four hash-derived uniforms between -0.5 and 0.5 (Irwin-Hall) and rescales to
/// the requested standard deviation, so the same arguments always reproduce the same frame.
pub(super) fn noisy_flat_field(width: u32, height: u32, base: f32, sigma: f32) -> Vec<f32> {
    let unit_std = (1.0f32 / 3.0f32).sqrt();
    let mut frame = vec![0.0f32; (width * height) as usize];
    for idx in 0..(width * height) {
        let mut sum = 0.0f32;
        for k in 0..4u32 {
            let mut hash = (idx * 4 + k).wrapping_mul(2654435761).wrapping_add(0x9E3779B9);
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(0x85EBCA6B);
            hash ^= hash >> 13;
            sum += (hash as f32 / u32::MAX as f32) - 0.5;
        }

        frame[idx as usize] = base + (sum / unit_std) * sigma;
    }

    frame
}

/// A horizontal ramp plus a per-pixel hash offset, so no 8x8 window repeats anywhere in the frame.
///
/// Any two distinct windows differ in most of their 64 pixels, so a tiny admission threshold rejects
/// every candidate but the reference patch itself. The ramp alone repeats down every row, so the hash
/// term is what makes vertically shifted patches differ.
pub(super) fn make_unique_frame(width: u32, height: u32) -> Vec<f32> {
    let mut frame = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let mut hash = idx.wrapping_mul(2654435761).wrapping_add(0x9E3779B9);
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(0x85EBCA6B);
            hash ^= hash >> 13;
            let offset = hash as f32 / u32::MAX as f32;
            frame[idx as usize] = x as f32 * 10.0 + offset * 10.0;
        }
    }

    frame
}
