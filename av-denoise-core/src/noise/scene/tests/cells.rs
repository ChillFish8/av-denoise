use super::reference::{HostMember, HostStack, host_cell_readings};
use super::runner::Readings;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::tests::fixtures::{GRAIN_SIGMA, Plane, add, fbm_frames, fbm_frames_at, grain};
use crate::noise::scene::cells::cell_fields::{FIELDS, LEVEL, LOOKS};
use crate::tune::tests::fixtures::hashed_unit;

/// The side of the level tests' frames, 32 cells.
const SIDE: u32 = 256;

/// The grain variance of [GRAIN_SIGMA] in 8-bit codes squared.
const GRAIN_LEVEL: f32 = 16.0;

/// The pan per frame of the fractional pan test, in pixels.
const PAN: (f64, f64) = (2.4, -1.3);

/// Cells left out at each edge of a panned frame, whose members leave the frame.
const EDGE_CELLS: u32 = 3;

/// The lags of a centred stack.
const CENTRED_LAGS: [i32; 4] = [-2, -1, 1, 2];

/// The size of the reference test's frames, a part cell on each axis.
const REFERENCE_WIDTH: u32 = 76;
const REFERENCE_HEIGHT: u32 = 52;

/// The level of the bright plate, 220 code values in 8 bits.
const BRIGHT_LEVEL: f32 = 220.0 / 255.0;

/// The grain of the bright plate test, half a code value in 8 bits.
const FAINT_GRAIN_SIGMA: f32 = 0.5 / 255.0;

/// The side of the bright plate test's frames, 8 cells.
const BRIGHT_SIDE: u32 = 64;

/// The prime that spreads grain seeds apart.
const SEED_STEP: u32 = 7919;

/// How far a GPU reading may sit from the host one, relative to the larger of 1 and the reading.
const REFERENCE_TOLERANCE: f32 = 1.0e-3;

/// A grained copy of `plate` with grain of its own.
///
/// Neighbouring grain fixture seeds give correlated grain, so `seed` is spread by [SEED_STEP].
fn grained(plate: &Plane, seed: u32) -> Vec<f32> {
    let spread_seed = seed.wrapping_mul(SEED_STEP);
    let frame_grain = grain(plate.width, plate.height, GRAIN_SIGMA, 0.0, spread_seed);
    let frame = add(plate, &frame_grain);

    frame.samples
}

/// A member with the same vector and offset on every fine block.
fn uniform_member(
    stack_width: u32,
    stack_height: u32,
    lag: i32,
    plane: Vec<f32>,
    motion: (f64, f64),
) -> HostMember {
    let grid = PassGrid::for_level(stack_width, stack_height, &FINE);
    let blocks = grid.blocks() as usize;
    let whole_x = motion.0.round();
    let whole_y = motion.1.round();
    let vector = [whole_x as i32, whole_y as i32];
    let offset = [(motion.0 - whole_x) as f32, (motion.1 - whole_y) as f32];

    HostMember {
        lag,
        plane,
        vectors: vec![vector; blocks],
        offsets: vec![offset; blocks],
        cut: false,
    }
}

/// The median of one field over the cells `keep` accepts.
fn field_median(readings: &[[f32; FIELDS as usize]], field: u32, keep: impl Fn(usize) -> bool) -> f32 {
    let mut values: Vec<f32> = readings
        .iter()
        .enumerate()
        .filter(|(index, _)| keep(*index))
        .map(|(_, reading)| reading[field as usize])
        .collect();
    values.sort_by(f32::total_cmp);

    values[values.len() / 2]
}

fn relative_error(value: f32, target: f32) -> f32 {
    (value - target).abs() / target
}

/// A still plate under fresh grain per frame, lags -2 to 2.
fn still_stack(seed: u32) -> HostStack {
    let plates = fbm_frames(SIDE, SIDE, &[(0, 0)]);
    let plate = &plates[0];
    let members = CENTRED_LAGS
        .iter()
        .map(|lag| {
            let frame_seed = seed + (lag + 2) as u32;
            let plane = grained(plate, frame_seed);
            uniform_member(SIDE, SIDE, *lag, plane, (0.0, 0.0))
        })
        .collect();

    HostStack {
        width: SIDE,
        height: SIDE,
        centre: grained(plate, seed + 2),
        members,
    }
}

pub(super) fn check_level_reads_injected_white_grain(run: impl Fn(&HostStack) -> Readings) {
    let stack = still_stack(11);
    let readings = run(&stack);

    let level = field_median(&readings, LEVEL, |_| true);
    let looks = field_median(&readings, LOOKS, |_| true);
    assert!(
        relative_error(level, GRAIN_LEVEL) < 0.03,
        "median level {level} is not within 3% of {GRAIN_LEVEL}"
    );
    assert_eq!(looks, 5.0);
}

pub(super) fn check_fractional_pan_keeps_the_level(run: impl Fn(&HostStack) -> Readings) {
    let shifts: Vec<(f64, f64)> = (-2..=2)
        .map(|lag| (f64::from(lag) * PAN.0, f64::from(lag) * PAN.1))
        .collect();
    let plates = fbm_frames_at(SIDE, SIDE, &shifts);
    let members = CENTRED_LAGS
        .iter()
        .map(|lag| {
            let index = (lag + 2) as usize;
            let plane = grained(&plates[index], 40 + index as u32);
            uniform_member(SIDE, SIDE, *lag, plane, shifts[index])
        })
        .collect();
    let stack = HostStack {
        width: SIDE,
        height: SIDE,
        centre: grained(&plates[2], 42),
        members,
    };
    let readings = run(&stack);

    let cells = SIDE / 8;
    let interior = |index: usize| {
        let cell_x = index as u32 % cells;
        let cell_y = index as u32 / cells;
        let inside_x = (EDGE_CELLS..cells - EDGE_CELLS).contains(&cell_x);
        let inside_y = (EDGE_CELLS..cells - EDGE_CELLS).contains(&cell_y);
        inside_x && inside_y
    };
    let level = field_median(&readings, LEVEL, interior);
    assert!(
        relative_error(level, GRAIN_LEVEL) < 0.05,
        "median level {level} under the pan is not within 5% of {GRAIN_LEVEL}"
    );
}

/// A still plate shown on twos, each drawing held for two frames with its own grain.
///
/// The stack's centre is frame `centre` of the run, which starts on a new drawing.
fn twos_stack(centre: usize) -> HostStack {
    let plates = fbm_frames(SIDE, SIDE, &[(0, 0)]);
    let plate = &plates[0];
    let frame = |index: usize| grained(plate, 70 + (index / 2) as u32);
    let members = CENTRED_LAGS
        .iter()
        .map(|lag| {
            let index = (centre as i32 + lag) as usize;
            let plane = frame(index);
            uniform_member(SIDE, SIDE, *lag, plane, (0.0, 0.0))
        })
        .collect();

    HostStack {
        width: SIDE,
        height: SIDE,
        centre: frame(centre),
        members,
    }
}

pub(super) fn check_held_frames_on_twos_read_the_true_level(run: impl Fn(&HostStack) -> Readings) {
    for centre in [2, 3] {
        let stack = twos_stack(centre);
        let readings = run(&stack);

        let level = field_median(&readings, LEVEL, |_| true);
        let looks = field_median(&readings, LOOKS, |_| true);
        assert!(
            relative_error(level, GRAIN_LEVEL) < 0.05,
            "centre {centre}: median level {level} on twos is not within 5% of {GRAIN_LEVEL}"
        );
        assert_eq!(looks, 3.0, "centre {centre}");
    }
}

pub(super) fn check_a_fully_held_stack_reads_nan(run: impl Fn(&HostStack) -> Readings) {
    let mut stack = still_stack(90);
    for member in &mut stack.members {
        member.plane = stack.centre.clone();
    }

    let readings = run(&stack);

    for reading in &readings {
        assert!(reading[LEVEL as usize].is_nan());
        assert_eq!(reading[LOOKS as usize], 1.0);
    }
}

/// A hashed whole-pixel vector and offset per fine block.
fn hashed_field(blocks: usize, seed: u32) -> (Vec<[i32; 2]>, Vec<[f32; 2]>) {
    let unit = |index: usize, salt: u32| {
        let value = hashed_unit(index as u32, seed + salt);
        (value - 0.2) / 0.6
    };

    let vectors = (0..blocks)
        .map(|block| {
            let x = (unit(block, 0) * 7.0).floor() as i32 - 3;
            let y = (unit(block, 1) * 7.0).floor() as i32 - 3;
            [x, y]
        })
        .collect();
    let offsets = (0..blocks)
        .map(|block| {
            let x = unit(block, 2) * 3.0 - 1.5;
            let y = unit(block, 3) * 3.0 - 1.5;
            [x, y]
        })
        .collect();

    (vectors, offsets)
}

/// A textured plate under fresh grain, with hashed fields per member.
fn hashed_stack(lags: &[i32], seed: u32) -> HostStack {
    hashed_stack_sized(REFERENCE_WIDTH, REFERENCE_HEIGHT, lags, seed)
}

/// A `width` by `height` textured plate under fresh grain, with hashed fields per member.
pub(super) fn hashed_stack_sized(width: u32, height: u32, lags: &[i32], seed: u32) -> HostStack {
    let plates = fbm_frames(width, height, &[(0, 0), (3, -2)]);
    let grid = PassGrid::for_level(width, height, &FINE);
    let blocks = grid.blocks() as usize;

    let members = lags
        .iter()
        .enumerate()
        .map(|(index, lag)| {
            let member_seed = seed + 10 * index as u32;
            let plate = &plates[index % 2];
            let plane = grained(plate, member_seed);
            let (vectors, offsets) = hashed_field(blocks, member_seed);

            HostMember {
                lag: *lag,
                plane,
                vectors,
                offsets,
                cut: false,
            }
        })
        .collect();

    HostStack {
        width,
        height,
        centre: grained(&plates[0], seed + 99),
        members,
    }
}

fn assert_readings_match(gpu: &[[f32; FIELDS as usize]], host: &[[f32; FIELDS as usize]], case: &str) {
    assert_eq!(gpu.len(), host.len());

    for (cell, (gpu_reading, host_reading)) in gpu.iter().zip(host).enumerate() {
        for field in 0..FIELDS as usize {
            let gpu_value = gpu_reading[field];
            let host_value = host_reading[field];
            if host_value.is_nan() {
                assert!(
                    gpu_value.is_nan(),
                    "{case}: cell {cell} field {field} reads {gpu_value}, not NaN"
                );
                continue;
            }

            let scale = host_value.abs().max(1.0);
            let error = (gpu_value - host_value).abs() / scale;
            assert!(
                error < REFERENCE_TOLERANCE,
                "{case}: cell {cell} field {field} reads {gpu_value}, the host {host_value}"
            );
        }
    }
}

pub(super) fn check_cells_match_host_reference(run: impl Fn(&HostStack) -> Readings) {
    let mut centred = hashed_stack(&CENTRED_LAGS, 120);
    centred.members[1].plane = centred.centre.clone();
    centred.members[1].vectors.fill([0, 0]);
    centred.members[1].offsets.fill([0.0, 0.0]);
    centred.members[3].cut = true;

    let stream_start = hashed_stack(&[1, 2, 3, 4], 300);
    let lone = hashed_stack(&[-1], 500);

    let cases = [
        ("centred", centred),
        ("stream start", stream_start),
        ("lone member", lone),
    ];
    for (case, stack) in cases {
        let gpu = run(&stack);
        let host = host_cell_readings(&stack);
        assert_readings_match(&gpu, &host, case);
    }
}

pub(super) fn check_faint_grain_on_a_bright_plate_matches_host_reference(
    run: impl Fn(&HostStack) -> Readings,
) {
    let samples = vec![BRIGHT_LEVEL; (BRIGHT_SIDE * BRIGHT_SIDE) as usize];
    let plate = Plane::new(BRIGHT_SIDE, BRIGHT_SIDE, samples);
    let faint = |seed: u32| {
        let spread_seed = seed.wrapping_mul(SEED_STEP);
        let frame_grain = grain(BRIGHT_SIDE, BRIGHT_SIDE, FAINT_GRAIN_SIGMA, 0.0, spread_seed);
        add(&plate, &frame_grain).samples
    };
    let members = CENTRED_LAGS
        .iter()
        .map(|lag| {
            let plane = faint(200 + (lag + 2) as u32);
            uniform_member(BRIGHT_SIDE, BRIGHT_SIDE, *lag, plane, (0.0, 0.0))
        })
        .collect();
    let stack = HostStack {
        width: BRIGHT_SIDE,
        height: BRIGHT_SIDE,
        centre: faint(202),
        members,
    };

    let gpu = run(&stack);
    let host = host_cell_readings(&stack);
    assert_readings_match(&gpu, &host, "bright plate");
}

/// Shifts every sample of `plate` by a uniform brightness `offset` in normalized units.
fn shifted_brightness(plate: &Plane, offset: f32) -> Vec<f32> {
    plate.samples.iter().map(|sample| sample + offset).collect()
}

pub(super) fn check_uniform_brightness_fade_reads_near_zero_and_keeps_grain(
    run: impl Fn(&HostStack) -> Readings,
) {
    let step = 30.0 / 255.0;
    let plates = fbm_frames(SIDE, SIDE, &[(0, 0)]);
    let plate = &plates[0];

    // Pure brightness fade (+30 codes per frame) with no grain.
    let fade_members = CENTRED_LAGS
        .iter()
        .map(|lag| {
            let plane = shifted_brightness(plate, *lag as f32 * step);
            uniform_member(SIDE, SIDE, *lag, plane, (0.0, 0.0))
        })
        .collect();
    let fade_stack = HostStack {
        width: SIDE,
        height: SIDE,
        centre: plate.samples.clone(),
        members: fade_members,
    };
    let fade_readings = run(&fade_stack);
    for (cell, reading) in fade_readings.iter().enumerate() {
        let level = reading[LEVEL as usize];
        assert!(
            level.is_nan() || level < 1.0e-3,
            "cell {cell}: pure fade read level {level}"
        );
    }

    // Same brightness fade plus i.i.d. white grain recovers the unbiased grain variance.
    let grained_members = CENTRED_LAGS
        .iter()
        .map(|lag| {
            let frame_seed = 600 + (lag + 2) as u32;
            let shifted_samples = shifted_brightness(plate, *lag as f32 * step);
            let shifted = Plane::new(SIDE, SIDE, shifted_samples);
            let plane = grained(&shifted, frame_seed);
            uniform_member(SIDE, SIDE, *lag, plane, (0.0, 0.0))
        })
        .collect();
    let grained_stack = HostStack {
        width: SIDE,
        height: SIDE,
        centre: grained(plate, 602),
        members: grained_members,
    };
    let grained_readings = run(&grained_stack);
    let level = field_median(&grained_readings, LEVEL, |_| true);
    let looks = field_median(&grained_readings, LOOKS, |_| true);
    assert!(
        relative_error(level, GRAIN_LEVEL) < 0.05,
        "faded grain median level {level} is not within 5% of {GRAIN_LEVEL}"
    );
    assert_eq!(looks, 5.0);
}

pub(super) fn check_spatial_mad_rejects_moving_edge_outliers_in_cell(run: impl Fn(&HostStack) -> Readings) {
    let mut stack = still_stack(701);
    let side = SIDE as usize;
    let cells_per_side = side / 8;

    // Corrupt 8 of 64 pixels (12.5% edge corner) in member[0] with +/-80/255 jumps (raw MSE > 10x).
    for cell_y in 0..cells_per_side {
        for cell_x in 0..cells_per_side {
            for local_y in 0..2 {
                for local_x in 0..4 {
                    let y = cell_y * 8 + local_y;
                    let x = cell_x * 8 + local_x;
                    let sign = if (local_y + local_x) % 2 == 0 { 1.0 } else { -1.0 };
                    stack.members[0].plane[y * side + x] += sign * (80.0 / 255.0);
                }
            }
        }
    }

    let readings = run(&stack);
    let level = field_median(&readings, LEVEL, |_| true);
    assert!(
        relative_error(level, GRAIN_LEVEL) < 0.20,
        "spatial MAD level {level} should stay within 20% of {GRAIN_LEVEL} despite 12.5% +/-80 outliers"
    );

    // Corrupt 20 of 64 pixels (31% edge corner) with +/-80/255 jumps (raw MSE > 25x): MAD stays bounded.
    for cell_y in 0..cells_per_side {
        for cell_x in 0..cells_per_side {
            for local_y in 2..5 {
                for local_x in 0..4 {
                    let y = cell_y * 8 + local_y;
                    let x = cell_x * 8 + local_x;
                    let sign = if (local_y + local_x) % 2 == 0 { 1.0 } else { -1.0 };
                    stack.members[0].plane[y * side + x] += sign * (80.0 / 255.0);
                }
            }
        }
    }

    let heavy_readings = run(&stack);
    let heavy_level = field_median(&heavy_readings, LEVEL, |_| true);
    assert!(
        heavy_level < GRAIN_LEVEL * 1.75,
        "spatial MAD level {heavy_level} should stay bounded (< 1.75x) despite 31% +/-80 outliers"
    );
}

pub(super) fn check_spatial_dct_bands_separate_white_and_coarse_grain(run: impl Fn(&HostStack) -> Readings) {
    use crate::noise::scene::cells::cell_fields::{SPATIAL_FINE, SPATIAL_MID};

    let flat_plate = Plane::new(SIDE, SIDE, vec![0.5; (SIDE * SIDE) as usize]);
    let white_centre = grained(&flat_plate, 801);
    let white_stack = HostStack {
        width: SIDE,
        height: SIDE,
        centre: white_centre.clone(),
        members: vec![uniform_member(SIDE, SIDE, -1, white_centre, (0.0, 0.0))],
    };

    let white_readings = run(&white_stack);
    let white_mid = field_median(&white_readings, SPATIAL_MID, |_| true);
    let white_fine = field_median(&white_readings, SPATIAL_FINE, |_| true);
    assert!(
        white_readings[0][LEVEL as usize].is_nan(),
        "held stack must still produce NaN temporal level"
    );
    assert!(
        relative_error(white_mid, GRAIN_LEVEL) < 0.08,
        "white mid {white_mid} not within 8% of {GRAIN_LEVEL}"
    );
    assert!(
        relative_error(white_fine, GRAIN_LEVEL) < 0.08,
        "white fine {white_fine} not within 8% of {GRAIN_LEVEL}"
    );
    let white_ratio = white_mid / white_fine;
    assert!(
        (0.85..=1.15).contains(&white_ratio),
        "white mid/fine ratio {white_ratio} outside 0.85..=1.15"
    );

    // 2x2 box-smoothed coarse grain concentrates energy in mid-band relative to fine-band.
    let raw = grained(&flat_plate, 802);
    let side = SIDE as usize;
    let mut coarse = vec![0.5_f32; side * side];
    for y in 0..side {
        let y1 = (y + 1).min(side - 1);
        for x in 0..side {
            let x1 = (x + 1).min(side - 1);
            coarse[y * side + x] =
                0.25 * (raw[y * side + x] + raw[y * side + x1] + raw[y1 * side + x] + raw[y1 * side + x1]);
        }
    }
    let coarse_stack = HostStack {
        width: SIDE,
        height: SIDE,
        centre: coarse.clone(),
        members: vec![uniform_member(SIDE, SIDE, -1, coarse, (0.0, 0.0))],
    };
    let coarse_readings = run(&coarse_stack);
    let coarse_mid = field_median(&coarse_readings, SPATIAL_MID, |_| true);
    let coarse_fine = field_median(&coarse_readings, SPATIAL_FINE, |_| true);
    assert!(
        coarse_mid > 2.5 * coarse_fine,
        "coarse mid {coarse_mid} should exceed 2.5 * fine {coarse_fine}"
    );
}

pub(super) fn check_clean_panning_stack_reports_multiple_looks_and_zero_level(
    run: impl Fn(&HostStack) -> Readings,
) {
    let base = &fbm_frames(SIDE, SIDE, &[(0, 0)])[0];
    let shifted_plane = |dx: i32, dy: i32| -> Vec<f32> {
        let side = SIDE as i32;
        let mut out = vec![0.0_f32; (SIDE * SIDE) as usize];
        for y in 0..side {
            let src_y = (y - dy).clamp(0, side - 1) as usize;
            for x in 0..side {
                let src_x = (x - dx).clamp(0, side - 1) as usize;
                out[(y * side + x) as usize] = base.samples[src_y * SIDE as usize + src_x];
            }
        }

        out
    };
    let members = CENTRED_LAGS
        .iter()
        .map(|lag| {
            let dx = lag * 3;
            let dy = -lag;
            let plane = shifted_plane(dx, dy);
            uniform_member(SIDE, SIDE, *lag, plane, (f64::from(dx), f64::from(dy)))
        })
        .collect();
    let panning = HostStack {
        width: SIDE,
        height: SIDE,
        centre: base.samples.clone(),
        members,
    };

    let gpu_pan = run(&panning);
    let host_pan = host_cell_readings(&panning);
    assert_readings_match(&gpu_pan, &host_pan, "clean panning");

    let cells = SIDE / 8;
    for (index, reading) in gpu_pan.iter().enumerate() {
        let cell_x = index as u32 % cells;
        let cell_y = index as u32 / cells;
        if !(EDGE_CELLS..cells - EDGE_CELLS).contains(&cell_x)
            || !(EDGE_CELLS..cells - EDGE_CELLS).contains(&cell_y)
        {
            continue;
        }
        assert!(
            reading[LOOKS as usize] >= 2.0,
            "interior cell {index} should have looks >= 2.0, got {}",
            reading[LOOKS as usize]
        );
        assert!(
            reading[LEVEL as usize].is_finite() && reading[LEVEL as usize] <= 1.0e-12,
            "interior cell {index} should have near-zero level, got {}",
            reading[LEVEL as usize]
        );
    }

    let static_members = CENTRED_LAGS
        .iter()
        .map(|lag| uniform_member(SIDE, SIDE, *lag, base.samples.clone(), (0.0, 0.0)))
        .collect();
    let static_stack = HostStack {
        width: SIDE,
        height: SIDE,
        centre: base.samples.clone(),
        members: static_members,
    };
    let gpu_static = run(&static_stack);
    let host_static = host_cell_readings(&static_stack);
    assert_readings_match(&gpu_static, &host_static, "clean static");

    for (index, reading) in gpu_static.iter().enumerate() {
        assert_eq!(
            reading[LOOKS as usize], 1.0,
            "static cell {index} should stay looks == 1.0"
        );
        assert!(
            reading[LEVEL as usize].is_nan(),
            "static cell {index} should stay level == NaN"
        );
    }
}
