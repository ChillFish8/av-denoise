use cubecl::prelude::*;

use super::reference::{HostMember, HostStack, host_cell_readings};
use super::runner::{CENTRE_SLOT, Readings, gpu_cell_readings};
use crate::engine::ChromaLayout;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::PassRing;
use crate::motion::pass::tests::fixtures::{GRAIN_SIGMA, add, fbm_frames, fbm_frames_at, grain};
use crate::motion::pass::tests::reference::Plane;
use crate::noise::scene::cells::cell_fields::{FIELDS, LEVEL, LOOKS};
use crate::noise::scene::cells::{CellStack, MemberTables, StackMember, cell_readings_len, run_scene_cells};
use crate::testing::test_client;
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
        chroma: None,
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

#[test]
fn level_reads_injected_white_grain() {
    let client = test_client();
    check_level_reads_injected_white_grain(|stack| gpu_cell_readings(&client, stack));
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
        chroma: None,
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

#[test]
fn fractional_pan_keeps_the_level() {
    let client = test_client();
    check_fractional_pan_keeps_the_level(|stack| gpu_cell_readings(&client, stack));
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
        chroma: None,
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

#[test]
fn held_frames_on_twos_read_the_true_level() {
    let client = test_client();
    check_held_frames_on_twos_read_the_true_level(|stack| gpu_cell_readings(&client, stack));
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

#[test]
fn a_fully_held_stack_reads_nan() {
    let client = test_client();
    check_a_fully_held_stack_reads_nan(|stack| gpu_cell_readings(&client, stack));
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
        chroma: None,
    }
}

/// Interleaved Cb and Cr of hashed values for a `layout` frame.
pub(super) fn hashed_chroma(width: u32, height: u32, layout: ChromaLayout, seed: u32) -> Vec<f32> {
    let (chroma_width, chroma_height) = layout.chroma_dims(width, height).expect("a chroma layout");
    let len = chroma_width * chroma_height * 2;

    (0..len).map(|index| hashed_unit(index, seed)).collect()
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
    let chroma = hashed_chroma(REFERENCE_WIDTH, REFERENCE_HEIGHT, ChromaLayout::Yuv420, 7);
    centred.chroma = Some((chroma, ChromaLayout::Yuv420));

    let mut stream_start = hashed_stack(&[1, 2, 3, 4], 300);
    let chroma = hashed_chroma(REFERENCE_WIDTH, REFERENCE_HEIGHT, ChromaLayout::Yuv422, 9);
    stream_start.chroma = Some((chroma, ChromaLayout::Yuv422));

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

#[test]
fn cells_match_host_reference() {
    let client = test_client();
    check_cells_match_host_reference(|stack| gpu_cell_readings(&client, stack));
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
        chroma: None,
    };

    let gpu = run(&stack);
    let host = host_cell_readings(&stack);
    assert_readings_match(&gpu, &host, "bright plate");
}

#[test]
fn faint_grain_on_a_bright_plate_matches_host_reference() {
    let client = test_client();
    check_faint_grain_on_a_bright_plate_matches_host_reference(|stack| gpu_cell_readings(&client, stack));
}

#[test]
fn launcher_rejects_lags_the_ring_cannot_hold() {
    let client = test_client();
    let grid = PassGrid::for_level(BRIGHT_SIDE, BRIGHT_SIDE, &FINE);
    let ring = PassRing::new(&client, grid, 2, 1);
    let samples = vec![BRIGHT_LEVEL; (BRIGHT_SIDE * BRIGHT_SIDE) as usize];
    let sample_bytes = f32::as_bytes(&samples);
    let plane = client.create_from_slice(sample_bytes);
    let out_len = cell_readings_len(BRIGHT_SIDE, BRIGHT_SIDE);
    let out = client.empty(out_len * size_of::<f32>());

    // Lag 5 is past the span of 4, and lags -2 and 3 share a slice of the 5 slice period.
    let cases: [&[i32]; 2] = [&[5], &[-2, 3]];
    for lags in cases {
        let members: Vec<StackMember> = lags
            .iter()
            .map(|lag| StackMember {
                lag: *lag,
                plane: &plane,
            })
            .collect();
        let stack = CellStack {
            width: BRIGHT_SIDE,
            height: BRIGHT_SIDE,
            centre: &plane,
            members: &members,
            chroma: None,
        };

        let mut tables = MemberTables::new(1);
        let result = run_scene_cells(&client, &ring, CENTRE_SLOT, &stack, &mut tables, &out);
        assert!(result.is_err(), "lags {lags:?} were accepted");
    }
}
