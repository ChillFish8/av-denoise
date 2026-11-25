use super::reference::host_readings;
use super::{
    CODE_RANGE,
    Fixture,
    FixtureColour,
    Readings,
    gpu_readings,
    noisy_frame,
    static_noise,
    texture,
    textured,
    window,
};
use crate::nl4d::cell_map::fields::{
    CELL_CALM,
    CELL_CC,
    CELL_E,
    CELL_FIELDS,
    CELL_LUMA,
    CELL_N,
    CELL_OK,
    CELL_V,
    CELL_W,
    LAG_COUNT,
    LAG_NEXT,
    LAG_PREVIOUS,
    STATE_FIELDS,
};
use crate::nl4d::cell_map::{CellMap, lag_neighbours};
use crate::noise::NOISE_CURVE_BINS;
use crate::noise::select::{UNTAGGED, key_value_host};
use crate::tune::tests::runtime::test_client;

const SIDE: u32 = 128;
const SIGMA_CODES: f32 = 2.0;
const NOISE_VARIANCE: f32 = SIGMA_CODES * SIGMA_CODES;

/// The neighbour index of slot 3, the +1 frame, in a centred window.
const NEXT_NEIGHBOUR: usize = 2;

/// The neighbour index of slot 1, the -1 frame, in a centred window.
const PREVIOUS_NEIGHBOUR: usize = 1;

/// The shift of a moved frame, in pixels.
const SHIFT: i32 = 3;

/// A packed lag table with no frame at any lag.
const NO_LAGS: u32 = u32::MAX;

fn field(readings: &Readings, cell: usize, field: u32) -> f32 {
    let index = cell * CELL_FIELDS as usize + field as usize;

    readings.cells[index]
}

fn history_count(readings: &Readings, cell: usize) -> f32 {
    readings.state[cell * STATE_FIELDS as usize + 1]
}

fn history_mean(readings: &Readings, cell: usize) -> f32 {
    readings.state[cell * STATE_FIELDS as usize]
}

/// The cells away from the right edge, where a moved read stays inside the frame.
fn interior_cells(fixture: &Fixture) -> Vec<usize> {
    let cells_x = fixture.cells_x() as usize;

    (0..fixture.cell_count())
        .filter(|cell| cell % cells_x < cells_x - 1)
        .collect()
}

fn mean_field(readings: &Readings, cells: &[usize], field_index: u32) -> f32 {
    let total: f32 = cells.iter().map(|&cell| field(readings, cell, field_index)).sum();

    total / cells.len() as f32
}

fn all_cells(fixture: &Fixture) -> Vec<usize> {
    (0..fixture.cell_count()).collect()
}

fn fresh_readings(fixture: &Fixture) -> Readings {
    let client = test_client();
    let mut cell_map = CellMap::new(&client, fixture.width, fixture.height);

    gpu_readings(&client, &mut cell_map, fixture)
}

fn assert_near(label: &str, got: f32, expected: f32, tolerance: f32) {
    let gap = (got / expected - 1.0).abs();

    assert!(gap <= tolerance, "{label}: read {got}, expected {expected}");
}

#[test]
fn static_white_noise_reads_its_sigma_at_every_lag() {
    let frames = static_noise(SIDE, SIDE, SIGMA_CODES, 3);
    let fixture = window(SIDE, SIDE, frames, SIGMA_CODES);
    let readings = fresh_readings(&fixture);
    let cells = all_cells(&fixture);

    for lag in 0..LAG_COUNT {
        let variance = mean_field(&readings, &cells, CELL_E + lag);
        let passed = mean_field(&readings, &cells, CELL_OK + lag);
        assert_near("lag variance", variance, NOISE_VARIANCE, 0.1);
        assert!(passed > 0.9, "lag {lag} passes its gate in {passed} of cells");
    }
}

#[test]
fn a_shifted_frame_is_read_along_its_vector() {
    let frames = textured(SIDE, SIDE, SIGMA_CODES, 5, 3, SHIFT);
    let mut fixture = window(SIDE, SIDE, frames, SIGMA_CODES);
    fixture.set_vector(NEXT_NEIGHBOUR, [SHIFT, 0]);

    let readings = fresh_readings(&fixture);
    let cells = interior_cells(&fixture);
    let next = mean_field(&readings, &cells, CELL_E + LAG_NEXT);
    let previous = mean_field(&readings, &cells, CELL_E + LAG_PREVIOUS);

    assert_near("the moved lag", next, NOISE_VARIANCE, 0.1);
    assert_near("the moved lag against a still one", next, previous, 0.1);
}

#[test]
fn a_shifted_frame_without_its_vector_reads_high() {
    let frames = textured(SIDE, SIDE, SIGMA_CODES, 5, 3, SHIFT);
    let fixture = window(SIDE, SIDE, frames, SIGMA_CODES);
    let readings = fresh_readings(&fixture);
    let cells = interior_cells(&fixture);
    let next = mean_field(&readings, &cells, CELL_E + LAG_NEXT);

    assert!(next > 10.0 * NOISE_VARIANCE, "the unaligned lag reads {next}");
}

#[test]
fn the_lag_table_skips_missing_and_duplicated_frames() {
    let stream_start = lag_neighbours(0, &[1, 2, 3, 4]);
    let padded_end = lag_neighbours(2, &[0, 1, 2, 2]);
    let centred = lag_neighbours(7, &[5, 6, 8, 9]);

    assert_eq!(stream_start, 0x0100_FFFF);
    assert_eq!(padded_end, 0xFFFF_0100);
    assert_eq!(centred, 0x0302_0100);
}

#[test]
fn a_missing_neighbour_leaves_its_lag_invalid_and_w_falls_back() {
    let table_codes = 3.0;
    let frames = static_noise(SIDE, SIDE, SIGMA_CODES, 9);
    let mut fixture = window(SIDE, SIDE, frames, table_codes);
    fixture.centre_slot = 0;
    fixture.neighbour_slots = vec![1, 2, 3, 4];
    fixture.lag_neighbours = lag_neighbours(0, &[1, 2, 3, 4]);

    let readings = fresh_readings(&fixture);
    let mut blended_cells = 0;
    for cell in all_cells(&fixture) {
        let next = field(&readings, cell, CELL_E + LAG_NEXT);
        let next_ok = field(&readings, cell, CELL_OK + LAG_NEXT);
        let before_two = field(&readings, cell, CELL_E);
        let before_one = field(&readings, cell, CELL_E + LAG_PREVIOUS);
        let before_two_ok = field(&readings, cell, CELL_OK);
        let before_one_ok = field(&readings, cell, CELL_OK + LAG_PREVIOUS);
        assert!(
            before_two.is_nan() && before_one.is_nan(),
            "cell {cell} reads a missing lag"
        );
        assert_eq!(
            before_two_ok + before_one_ok,
            0.0,
            "cell {cell} passes a missing lag"
        );

        if next_ok == 0.0 {
            continue;
        }

        let reading = field(&readings, cell, CELL_V);
        let count = field(&readings, cell, CELL_N);
        let level = field(&readings, cell, CELL_W);
        let blended = ((next + table_codes * table_codes) / 2.0).sqrt();
        assert_eq!(reading, next);
        assert_eq!(count, 1.0);
        assert_near("w", level, blended, 1.0e-5);
        blended_cells += 1;
    }

    assert!(blended_cells > 0, "no cell passed its +1 gate");

    fixture.lag_neighbours = NO_LAGS;
    let readings = fresh_readings(&fixture);
    for cell in all_cells(&fixture) {
        let reading = field(&readings, cell, CELL_V);
        let count = field(&readings, cell, CELL_N);
        let level = field(&readings, cell, CELL_W);
        assert!(reading.is_nan());
        assert_eq!(count, 0.0);
        assert_near("w", level, table_codes, 1.0e-6);
    }
}

#[test]
fn the_running_mean_resets_on_motion_and_on_stream_start() {
    let client = test_client();
    let mut cell_map = CellMap::new(&client, SIDE, SIDE);
    let still = |seed| {
        let frames = textured(SIDE, SIDE, SIGMA_CODES, seed, 0, 0);
        window(SIDE, SIDE, frames, SIGMA_CODES)
    };

    let first_fixture = still(20);
    let second_fixture = still(21);
    let cells = interior_cells(&first_fixture);
    let first = gpu_readings(&client, &mut cell_map, &first_fixture);
    let second = gpu_readings(&client, &mut cell_map, &second_fixture);
    for &cell in &cells {
        let first_reading = field(&first, cell, CELL_V);
        let second_reading = field(&second, cell, CELL_V);
        let expected = first_reading + (second_reading - first_reading) / 2.0;
        let running_mean = history_mean(&second, cell);
        assert_eq!(history_count(&first, cell), 1.0);
        assert_eq!(history_count(&second, cell), 2.0);
        assert_near("the running mean", running_mean, expected, 1.0e-5);
    }

    let moved_frames = textured(SIDE, SIDE, SIGMA_CODES, 22, 1, SHIFT);
    let mut moved_fixture = window(SIDE, SIDE, moved_frames, SIGMA_CODES);
    moved_fixture.set_vector(PREVIOUS_NEIGHBOUR, [SHIFT, 0]);
    let after_fixture = still(23);
    let moved = gpu_readings(&client, &mut cell_map, &moved_fixture);
    let after_motion = gpu_readings(&client, &mut cell_map, &after_fixture);
    for &cell in &cells {
        let previous_ok = field(&moved, cell, CELL_OK + LAG_PREVIOUS);
        let next_ok = field(&moved, cell, CELL_OK + LAG_NEXT);
        let current_count = previous_ok + next_ok;
        let reading = field(&moved, cell, CELL_V);
        let count = field(&moved, cell, CELL_N);
        let level = field(&moved, cell, CELL_W);
        let table_square = SIGMA_CODES * SIGMA_CODES;
        let fresh_square = (current_count * reading + table_square) / (current_count + 1.0);
        let fresh_level = if current_count == 0.0 {
            SIGMA_CODES
        } else {
            fresh_square.sqrt()
        };

        assert_eq!(count, current_count, "cell {cell} counts its old history");
        assert_near("w without the old history", level, fresh_level, 1.0e-5);
        assert_eq!(history_count(&moved, cell), 0.0, "cell {cell} after motion");
        assert_eq!(history_count(&after_motion, cell), 1.0, "cell {cell} past motion");
    }

    let before_fixture = still(24);
    let restart_fixture = still(25);
    let before_reset = gpu_readings(&client, &mut cell_map, &before_fixture);
    cell_map.reset();
    let restarted = gpu_readings(&client, &mut cell_map, &restart_fixture);
    for &cell in &cells {
        let reading = field(&restarted, cell, CELL_V);
        let running_mean = history_mean(&restarted, cell);
        assert_eq!(history_count(&before_reset, cell), 2.0);
        assert_eq!(history_count(&restarted, cell), 1.0);
        assert_eq!(running_mean, reading);
    }
}

#[test]
fn ten_bit_rings_read_the_same_codes() {
    let quantised = |levels: f32| {
        let frames = static_noise(SIDE, SIDE, SIGMA_CODES, 31);
        let quantised_frames = frames
            .into_iter()
            .map(|frame| {
                frame
                    .into_iter()
                    .map(|value| (value * levels).round() / levels)
                    .collect()
            })
            .collect();
        let fixture = window(SIDE, SIDE, quantised_frames, SIGMA_CODES);
        fresh_readings(&fixture)
    };

    let eight_bit = quantised(255.0);
    let ten_bit = quantised(1023.0);
    let cell_count = (SIDE / 8) * (SIDE / 8);
    let cells: Vec<usize> = (0..cell_count as usize).collect();

    for lag in 0..LAG_COUNT {
        let eight_bit_variance = mean_field(&eight_bit, &cells, CELL_E + lag);
        let ten_bit_variance = mean_field(&ten_bit, &cells, CELL_E + lag);
        assert_near("the 10-bit lag", ten_bit_variance, NOISE_VARIANCE, 0.1);
        assert_near("10-bit against 8-bit", ten_bit_variance, eight_bit_variance, 0.03);
    }

    let eight_bit_luma = mean_field(&eight_bit, &cells, CELL_LUMA);
    let ten_bit_luma = mean_field(&ten_bit, &cells, CELL_LUMA);
    assert!((eight_bit_luma - ten_bit_luma).abs() < 0.1);
    assert!((ten_bit_luma - 128.0).abs() < 0.5);
}

/// A window with texture on the left and flat grain on the right, moved frames, half the vectors
/// set, a curve and colour gains that vary along luma and saturation.
fn reference_fixture(seed: u32, width: u32, height: u32, blk_step: u32) -> Fixture {
    let shifts = [-2, -1, 0, 2, 1];
    let frames: Vec<Vec<f32>> = (0..5)
        .map(|frame| {
            let shift = shifts[frame];
            let frame_seed = seed * 16 + frame as u32;
            noisy_frame(width, height, SIGMA_CODES, frame_seed, |x, y| {
                let left = x < width / 2;
                if left {
                    texture(x, y, shift)
                } else {
                    96.0 + 0.25 * y as f32
                }
            })
        })
        .collect();
    let mut fixture = window(width, height, frames, 3.0);
    fixture.sigma_scale = 1.25;
    fixture.set_blk_step(blk_step);

    let neighbour_shifts = [-2, -1, 2, 1];
    for (neighbour, &shift) in neighbour_shifts.iter().enumerate() {
        let vectors = &mut fixture.vectors[neighbour];
        for (block, vector) in vectors.iter_mut().enumerate() {
            let set = block % 2 == 0;
            *vector = if set { [shift, 0] } else { [0, 0] };
        }
    }

    let mut curve = [0.0f32; NOISE_CURVE_BINS];
    for (bin, ratio) in curve.iter_mut().enumerate() {
        *ratio = 0.6 + 0.05 * bin as f32;
    }
    fixture.curve = Some(curve);

    let blocks_x = width.div_ceil(16);
    let blocks_y = height.div_ceil(16);
    let mut means = Vec::new();
    for block in 0..blocks_x * blocks_y {
        let cb = block as f32 * 3.0 - 10.0;
        let cr = 7.0 - block as f32 * 2.0;
        means.extend_from_slice(&[128.0, cb, cr]);
    }
    fixture.colour = Some(FixtureColour {
        offset: -0.3,
        brightness_slope: 0.06,
        saturation_slope: 0.1,
        means,
        scale: CODE_RANGE,
    });

    fixture
}

fn assert_close(label: &str, index: usize, got: f32, expected: f32) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{label} {index}: read {got}, expected NaN");
        return;
    }

    let gap = (got - expected).abs();
    let limit = 1.0e-4 * expected.abs().max(1.0);
    assert!(gap <= limit, "{label} {index}: read {got}, expected {expected}");
}

fn assert_matches(gpu: &Readings, host: &Readings) {
    for (index, (&got, &expected)) in gpu.cells.iter().zip(&host.cells).enumerate() {
        let cell = index / CELL_FIELDS as usize;
        let word = index % CELL_FIELDS as usize;
        let label = format!("cell {cell} word");
        assert_close(&label, word, got, expected);
    }

    assert_eq!(gpu.tags, host.tags, "the key tags");
    for (index, (&got, &expected)) in gpu.keys.iter().zip(&host.keys).enumerate() {
        let got_value = key_value_host(got);
        let expected_value = key_value_host(expected);
        assert_close("key", index, got_value, expected_value);
    }

    for (index, (&got, &expected)) in gpu.state.iter().zip(&host.state).enumerate() {
        assert_close("state", index, got, expected);
    }
}

/// Runs a stream start and then a launch with history on the GPU and the host, checks they match,
/// and returns the host's second readings.
fn compare_two_launches(width: u32, height: u32, blk_step: u32) -> Readings {
    let client = test_client();
    let first_fixture = reference_fixture(41, width, height, blk_step);
    let second_fixture = reference_fixture(42, width, height, blk_step);
    let mut cell_map = CellMap::new(&client, width, height);
    let zeroed = vec![0.0f32; first_fixture.cell_count() * STATE_FIELDS as usize];

    let first_gpu = gpu_readings(&client, &mut cell_map, &first_fixture);
    let first_host = host_readings(&first_fixture, &zeroed, true);
    assert_matches(&first_gpu, &first_host);

    let second_gpu = gpu_readings(&client, &mut cell_map, &second_fixture);
    let second_host = host_readings(&second_fixture, &first_host.state, false);
    assert_matches(&second_gpu, &second_host);

    second_host
}

#[test]
fn gpu_readings_match_the_host_reference() {
    let host = compare_two_launches(64, 48, 8);
    let cell_count = host.cells.len() / CELL_FIELDS as usize;

    let calm: f32 = (0..cell_count).map(|cell| field(&host, cell, CELL_CALM)).sum();
    let consistent: f32 = (0..cell_count).map(|cell| field(&host, cell, CELL_CC)).sum();
    let keyed = host.tags.iter().filter(|&&tag| tag != UNTAGGED).count();
    assert!(
        calm > 0.0 && consistent > 0.0,
        "{calm} calm and {consistent} consistent cells"
    );
    assert!(keyed > 0, "no cell keyed");
}

#[test]
fn gpu_readings_match_the_host_reference_on_partial_edge_cells() {
    compare_two_launches(60, 44, 8);
}

#[test]
fn gpu_readings_match_the_host_reference_on_wide_motion_blocks() {
    compare_two_launches(60, 44, 16);
}
