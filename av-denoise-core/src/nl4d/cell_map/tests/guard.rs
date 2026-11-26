use super::finish::compare_with_host;
use super::guard_reference::host_cap;
use super::map_reference::host_finish;
use super::readings::{assert_close, assert_matches, reference_fixture};
use super::reference::host_readings;
use super::{
    CODE_RANGE,
    Fixture,
    MapRun,
    Readings,
    gpu_map,
    gpu_readings,
    luma_lambda,
    noisy_frame,
    static_noise,
    texture,
    window,
};
use crate::collab::kernels::transforms::dct8_basis;
use crate::nl4d::cell_map::fields::{CELL_CAP, CELL_FIELDS, CELL_W, LAG_BITS, LAG_NEXT, NO_NEIGHBOUR};
use crate::nl4d::cell_map::{CellMap, present_lags};
use crate::tune::tests::runtime::test_client;

const SIDE: u32 = 128;
const GRAIN_SIGMA: f32 = 1.5;

/// The weave's DCT coefficient in every cell, in codes.
const WEAVE_COEFFICIENT: f64 = 4.0;

/// The weave's horizontal and vertical frequency.
const WEAVE_FREQUENCY: u32 = 3;

/// The lag index of offset +2.
const LAG_AFTER_NEXT: u32 = LAG_NEXT + 1;

/// The slot of the +2 frame in a centred window.
const AFTER_NEXT_SLOT: usize = 4;

/// The weave coefficient of the spread-gate fixture, in codes.
const STRONG_COEFFICIENT: f64 = 6.5;

/// The amplitude of the checkerboard that fails the spread gate, in codes.
const CHECKER_AMPLITUDE: f32 = 7.0;

/// A still DCT pattern of `coefficient` codes in every aligned cell, zero-mean.
fn weave_pattern(x: u32, y: u32, coefficient: f64) -> f32 {
    let horizontal = dct8_basis(WEAVE_FREQUENCY, x % 8);
    let vertical = dct8_basis(WEAVE_FREQUENCY, y % 8);
    let pattern = coefficient * horizontal * vertical;

    pattern as f32
}

/// The default weave over flat grey, in codes.
fn weave(x: u32, y: u32) -> f32 {
    let pattern = weave_pattern(x, y, WEAVE_COEFFICIENT);

    128.0 + pattern
}

/// Five frames of [weave] under fresh white noise each.
fn weave_frames(seed: u32) -> Vec<Vec<f32>> {
    (0..5)
        .map(|frame| noisy_frame(SIDE, SIDE, GRAIN_SIGMA, seed * 16 + frame, weave))
        .collect()
}

/// The cell at `cell` of `frame`, in codes.
fn cell_block(frame: &[f32], cell: usize) -> [f64; 64] {
    let cells_x = (SIDE / 8) as usize;
    let origin_x = (cell % cells_x) * 8;
    let origin_y = (cell / cells_x) * 8;

    std::array::from_fn(|index| {
        let x = origin_x + index % 8;
        let y = origin_y + index / 8;
        let sample = frame[y * SIDE as usize + x];
        f64::from(sample) * f64::from(CODE_RANGE)
    })
}

fn guarded(frames: Vec<Vec<f32>>) -> Fixture {
    let mut fixture = window(SIDE, SIDE, frames, GRAIN_SIGMA);
    fixture.guard_lambda = Some(luma_lambda());

    fixture
}

/// The cap a counted coefficient of `magnitude` codes sets.
fn cap_for(magnitude: f64) -> f32 {
    let lambda = luma_lambda();
    let threshold_scale = f64::from(lambda);
    let cap = magnitude * 1.7f64.sqrt() / threshold_scale * 0.999;

    cap as f32
}

fn caps(readings: &Readings) -> Vec<f32> {
    readings
        .cells
        .chunks(CELL_FIELDS as usize)
        .map(|cell| cell[CELL_CAP as usize])
        .collect()
}

fn finite_share(values: &[f32]) -> f32 {
    let finite = values.iter().filter(|value| value.is_finite()).count();

    finite as f32 / values.len() as f32
}

fn finite_median(values: &[f32]) -> f32 {
    let mut finite: Vec<f32> = values.iter().copied().filter(|value| value.is_finite()).collect();
    finite.sort_by(f32::total_cmp);

    finite[finite.len() / 2]
}

fn fresh_map(fixture: &Fixture) -> MapRun {
    let client = test_client();
    let cell_map = CellMap::new(&client, fixture.width, fixture.height);

    gpu_map(&client, &cell_map, fixture)
}

/// The map the finish step writes from `run`'s pooled cells with the guard off.
fn unguarded_map(run: &MapRun, fixture: &Fixture) -> Vec<f32> {
    let lag_frames = present_lags(fixture.lag_neighbours);

    host_finish(
        &run.pooled,
        &run.pool_keys,
        &run.pool_tags,
        lag_frames,
        false,
        fixture.cell_count(),
    )
}

#[test]
fn a_faint_persistent_weave_caps_its_cell() {
    let frames = weave_frames(1000);
    let fixture = guarded(frames);
    let run = fresh_map(&fixture);
    let cell_caps = caps(&run.readings);
    let measured = unguarded_map(&run, &fixture);

    let share = finite_share(&cell_caps);
    assert!(share >= 0.95, "{share} of weave cells hold a cap");

    let median = finite_median(&cell_caps);
    let expected = cap_for(WEAVE_COEFFICIENT);
    let gap = (median / expected - 1.0).abs();
    assert!(gap <= 0.1, "the median cap is {median}, expected {expected}");

    let mut at_cap = 0;
    for (cell, &cap) in cell_caps.iter().enumerate() {
        let value = run.map[cell];
        let expected_value = measured[cell].min(cap);
        assert_close("guarded map", cell, value, expected_value);

        if value == cap {
            at_cap += 1;
        }
    }

    let capped_share = at_cap as f32 / cell_caps.len() as f32;
    assert!(
        capped_share >= 0.75,
        "{capped_share} of weave cells read their cap"
    );
}

#[test]
fn grain_alone_caps_few_cells() {
    let frames = static_noise(SIDE, SIDE, GRAIN_SIGMA, 2000);
    let fixture = guarded(frames);
    let run = fresh_map(&fixture);
    let cell_caps = caps(&run.readings);

    let share = finite_share(&cell_caps);
    assert!(share <= 0.05, "{share} of grain cells hold a cap");
}

/// A frame of busy texture lifted 40 codes, which no cell's residual gate lets through.
fn moved_frame(seed: u32) -> Vec<f32> {
    noisy_frame(SIDE, SIDE, GRAIN_SIGMA, seed, |x, y| texture(x, y, 3) + 40.0)
}

#[test]
fn a_moving_frame_that_fails_the_gates_is_left_out_of_the_mean() {
    let frames = weave_frames(3000);
    let mut moved_frames = frames.clone();
    moved_frames[AFTER_NEXT_SLOT] = moved_frame(4000);

    let moved = guarded(moved_frames);
    let mut without = moved.clone();
    let shift = LAG_AFTER_NEXT * LAG_BITS;
    without.lag_neighbours |= NO_NEIGHBOUR << shift;
    let all_five = guarded(frames);

    let moved_run = fresh_map(&moved);
    let without_run = fresh_map(&without);
    let all_five_run = fresh_map(&all_five);
    let moved_caps = caps(&moved_run.readings);
    let without_caps = caps(&without_run.readings);
    let all_five_caps = caps(&all_five_run.readings);

    let share = finite_share(&moved_caps);
    assert!(share >= 0.9, "{share} of cells hold a cap past the moved frame");

    let mut differs = 0;
    for (cell, &cap) in moved_caps.iter().enumerate() {
        assert_close("cap without the frame", cell, cap, without_caps[cell]);

        if cap != all_five_caps[cell] {
            differs += 1;
        }
    }

    let differs_share = differs as f32 / moved_caps.len() as f32;
    assert!(
        differs_share > 0.5,
        "{differs_share} of caps move once the frame joins"
    );
}

/// Five frames of a strong weave, the +2 frame holding the weave flipped under a checkerboard.
///
/// The checkerboard averages to 0 in every cell, so only the +2 residual's spread grows.
fn spread_frames(seed: u32) -> Vec<Vec<f32>> {
    (0..5u32)
        .map(|frame| {
            let flipped = frame as usize == AFTER_NEXT_SLOT;
            noisy_frame(SIDE, SIDE, GRAIN_SIGMA, seed * 16 + frame, |x, y| {
                let pattern = weave_pattern(x, y, STRONG_COEFFICIENT);
                if !flipped {
                    return 128.0 + pattern;
                }

                let sign = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
                128.0 - pattern + sign * CHECKER_AMPLITUDE
            })
        })
        .collect()
}

#[test]
fn a_frame_that_fails_only_the_spread_gate_is_left_out_of_the_mean() {
    let frames = spread_frames(9000);
    let fixture = guarded(frames);
    let run = fresh_map(&fixture);
    let cell_caps = caps(&run.readings);
    let lambda = luma_lambda();
    let threshold_scale = f64::from(lambda);
    let slots = [0usize, 1, 3];

    let mut spread_only = 0;
    for (cell, &cap) in cell_caps.iter().enumerate() {
        let centre = cell_block(&fixture.frames[2], cell);
        let others: Vec<[f64; 64]> = slots
            .iter()
            .map(|&slot| cell_block(&fixture.frames[slot], cell))
            .collect();
        let level_word = run.readings.cells[cell * CELL_FIELDS as usize + CELL_W as usize];
        let level = f64::from(level_word);
        let table = f64::from(GRAIN_SIGMA);
        let guard_level = level.min(table);
        let expected = host_cap(&centre, &others, guard_level, threshold_scale);
        assert_close("cap of the three steady frames", cell, cap, expected);

        let flipped = cell_block(&fixture.frames[AFTER_NEXT_SLOT], cell);
        let residual: Vec<f64> = centre
            .iter()
            .zip(&flipped)
            .map(|(centre_sample, flipped_sample)| centre_sample - flipped_sample)
            .collect();
        let mean = residual.iter().sum::<f64>() / 64.0;
        let spread = residual.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / 64.0;
        let spread_fails = spread / 2.0 >= 3.0 * guard_level * guard_level + 0.05;
        if mean.abs() < 1.0 && spread_fails {
            spread_only += 1;
        }
    }

    let spread_share = spread_only as f32 / cell_caps.len() as f32;
    assert!(
        spread_share >= 0.95,
        "{spread_share} of cells fail only the spread gate"
    );

    let share = finite_share(&cell_caps);
    assert!(share >= 0.9, "{share} of cells hold a cap past the flipped frame");

    let median = finite_median(&cell_caps);
    let expected = cap_for(STRONG_COEFFICIENT);
    let gap = (median / expected - 1.0).abs();
    assert!(gap <= 0.1, "the median cap is {median}, expected {expected}");
}

#[test]
fn doubling_the_sigma_scale_halves_the_cap() {
    let frames = weave_frames(8000);
    let base = guarded(frames);
    let mut doubled = base.clone();
    doubled.sigma *= 2.0;
    doubled.sigma_scale = 2.0;

    let base_run = fresh_map(&base);
    let doubled_run = fresh_map(&doubled);
    let base_caps = caps(&base_run.readings);
    let doubled_caps = caps(&doubled_run.readings);

    let share = finite_share(&base_caps);
    assert!(share >= 0.95, "{share} of weave cells hold a cap");

    for (cell, &cap) in doubled_caps.iter().enumerate() {
        let halved = base_caps[cell] / 2.0;
        assert_close("doubled-scale cap", cell, cap, halved);
    }
}

/// The table level of the drifting-texture fixture, in codes, well under its lag-inflated `W`.
const LOW_TABLE: f32 = 1.0;

/// The amplitude of the drifting texture, in codes.
const DRIFT_AMPLITUDE: f32 = 3.0;

/// Five frames of [weave] under a faint texture that drifts one pixel a frame, and fresh grain.
fn drifting_frames(seed: u32) -> Vec<Vec<f32>> {
    (0..5u32)
        .map(|frame| {
            let shift = frame as f32 - 2.0;
            noisy_frame(SIDE, SIDE, GRAIN_SIGMA, seed * 16 + frame, |x, y| {
                let along = x as f32 - shift;
                let wave_x = (along * 0.9).sin();
                let wave_y = (y as f32 * 0.7).cos();
                weave(x, y) + DRIFT_AMPLITUDE * wave_x * wave_y
            })
        })
        .collect()
}

#[test]
fn the_guard_reads_the_table_where_texture_inflates_w() {
    let frames = drifting_frames(10000);
    let mut fixture = window(SIDE, SIDE, frames, LOW_TABLE);
    fixture.guard_lambda = Some(luma_lambda());
    let run = fresh_map(&fixture);
    let cell_caps = caps(&run.readings);
    let lambda = luma_lambda();
    let threshold_scale = f64::from(lambda);
    let table = f64::from(LOW_TABLE);
    let slots = [0usize, 1, 3, 4];

    let mut inflated = 0;
    let mut moved = 0;
    for (cell, &cap) in cell_caps.iter().enumerate() {
        let centre = cell_block(&fixture.frames[2], cell);
        let others: Vec<[f64; 64]> = slots
            .iter()
            .map(|&slot| cell_block(&fixture.frames[slot], cell))
            .collect();
        let level_word = run.readings.cells[cell * CELL_FIELDS as usize + CELL_W as usize];
        let level = f64::from(level_word);
        let guard_level = level.min(table);
        let expected = host_cap(&centre, &others, guard_level, threshold_scale);
        assert_close("cap at the lower level", cell, cap, expected);

        if level > 1.3 * table {
            inflated += 1;
        }

        let w_cap = host_cap(&centre, &others, level, threshold_scale);
        let same = w_cap == expected || (w_cap.is_nan() && expected.is_nan());
        if !same {
            moved += 1;
        }
    }

    let cell_count = cell_caps.len() as f32;
    let inflated_share = inflated as f32 / cell_count;
    let moved_share = moved as f32 / cell_count;
    assert!(
        inflated_share >= 0.9,
        "W passes the table by 30% in {inflated_share} of cells"
    );
    assert!(moved_share >= 0.3, "the lower level moves {moved_share} of caps");
}

/// The table level of the strong-weave fixture, in codes, well over its grain's `W`.
const HIGH_TABLE: f32 = 5.0;

/// Five frames of a strong weave over flat grey under fresh white noise each.
fn strong_weave_frames(seed: u32) -> Vec<Vec<f32>> {
    (0..5)
        .map(|frame| {
            noisy_frame(SIDE, SIDE, GRAIN_SIGMA, seed * 16 + frame, |x, y| {
                let pattern = weave_pattern(x, y, STRONG_COEFFICIENT);
                128.0 + pattern
            })
        })
        .collect()
}

#[test]
fn the_guard_reads_w_where_the_table_sits_above_it() {
    let frames = strong_weave_frames(11000);
    let mut fixture = window(SIDE, SIDE, frames, HIGH_TABLE);
    fixture.guard_lambda = Some(luma_lambda());
    let run = fresh_map(&fixture);
    let cell_caps = caps(&run.readings);
    let lambda = luma_lambda();
    let threshold_scale = f64::from(lambda);
    let table = f64::from(HIGH_TABLE);
    let slots = [0usize, 1, 3, 4];

    let mut below = 0;
    let mut moved = 0;
    for (cell, &cap) in cell_caps.iter().enumerate() {
        let centre = cell_block(&fixture.frames[2], cell);
        let others: Vec<[f64; 64]> = slots
            .iter()
            .map(|&slot| cell_block(&fixture.frames[slot], cell))
            .collect();
        let level_word = run.readings.cells[cell * CELL_FIELDS as usize + CELL_W as usize];
        let level = f64::from(level_word);
        let guard_level = level.min(table);
        let expected = host_cap(&centre, &others, guard_level, threshold_scale);
        assert_close("cap at the lower level", cell, cap, expected);

        if level < 0.8 * table {
            below += 1;
        }

        let table_cap = host_cap(&centre, &others, table, threshold_scale);
        let same = table_cap == expected || (table_cap.is_nan() && expected.is_nan());
        if !same {
            moved += 1;
        }
    }

    let cell_count = cell_caps.len() as f32;
    let below_share = below as f32 / cell_count;
    let moved_share = moved as f32 / cell_count;
    assert!(
        below_share >= 0.9,
        "W sits 20% under the table in {below_share} of cells"
    );
    assert!(moved_share >= 0.3, "the lower level moves {moved_share} of caps");
}

#[test]
fn guard_off_leaves_the_map_at_m4() {
    let frames = weave_frames(5000);
    let fixture = window(SIDE, SIDE, frames, GRAIN_SIGMA);
    let off = compare_with_host(&fixture);
    let cell_caps = caps(&off.readings);

    assert!(
        cell_caps.iter().all(|cap| cap.is_nan()),
        "a guard-off reading holds a cap"
    );

    let frames = fixture.frames.clone();
    let guarded_fixture = guarded(frames);
    let on = fresh_map(&guarded_fixture);
    let lowered = on
        .map
        .iter()
        .zip(&off.map)
        .filter(|&(guarded_value, plain_value)| guarded_value < plain_value)
        .count();
    let lowered_share = lowered as f32 / on.map.len() as f32;
    assert!(lowered_share >= 0.75, "the guard lowers {lowered_share} of cells");
}

/// [reference_fixture] with [weave] added over its flat right half.
fn woven_reference(seed: u32, width: u32, height: u32, blk_step: u32) -> Fixture {
    let mut fixture = reference_fixture(seed, width, height, blk_step);
    fixture.guard_lambda = Some(luma_lambda());

    for frame in &mut fixture.frames {
        for (index, sample) in frame.iter_mut().enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            if x < width / 2 {
                continue;
            }

            let pattern = weave(x, y) - 128.0;
            *sample += pattern / CODE_RANGE;
        }
    }

    fixture
}

#[test]
fn gpu_cap_matches_the_host_reference() {
    let shapes = [(256, 160, 8), (60, 44, 16)];

    for (seed, (width, height, blk_step)) in (6000..).step_by(1000).zip(shapes) {
        let fixture = woven_reference(seed, width, height, blk_step);
        let client = test_client();
        let cell_map = CellMap::new(&client, width, height);
        let gpu = gpu_readings(&client, &cell_map, &fixture);
        let host = host_readings(&fixture);
        assert_matches(&gpu, &host);

        let cell_caps = caps(&host);
        let share = finite_share(&cell_caps);
        assert!(
            (0.2..=0.8).contains(&share),
            "{share} of {width}x{height} cells hold a cap"
        );

        compare_with_host(&fixture);
    }
}
