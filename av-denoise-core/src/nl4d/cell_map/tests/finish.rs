use super::map_reference::{host_finish, host_median, host_pool};
use super::readings::{assert_close, reference_fixture};
use super::{CODE_RANGE, Fixture, MapRun, gaussian, gpu_map, luma_lambda, noisy_frame, static_noise, window};
use crate::nl4d::cell_map::fields::{
    CALIBRATION_TAG,
    CELL_APOOL,
    CELL_FIELDS,
    CELL_P,
    CELL_V,
    CELL_W,
    LAG_BITS,
    LAG_COUNT,
    LAG_NEXT,
    MINIMUM_TAG,
    NO_NEIGHBOUR,
    POOL_MIN_COUNT,
    READINGS_MIN_COUNT,
    SPATIAL_TAG,
};
use crate::nl4d::cell_map::{CellMap, present_lags};
use crate::noise::select::key_value_host;
use crate::tune::tests::runtime::test_client;

const SIGMA_CODES: f32 = 2.0;

/// The neighbour index of slot 3, the +1 frame, in a centred window.
const NEXT_NEIGHBOUR: u32 = 2;

fn field(cells: &[f32], cell: usize, field: u32) -> f32 {
    cells[cell * CELL_FIELDS as usize + field as usize]
}

fn fresh_map(fixture: &Fixture) -> MapRun {
    let client = test_client();
    let cell_map = CellMap::new(&client, fixture.width, fixture.height);

    gpu_map(&client, &cell_map, fixture)
}

/// The smallest pooled lag of a cell, and how many of its lags pooled.
fn smallest_pooled(cells: &[f32], cell: usize) -> (f32, usize) {
    let pooled: Vec<f32> = (0..LAG_COUNT)
        .map(|lag| field(cells, cell, CELL_P + lag))
        .filter(|value| value.is_finite())
        .collect();
    let smallest = pooled.iter().copied().fold(f32::INFINITY, f32::min);

    (smallest, pooled.len())
}

/// Five frames of a still texture under fresh white noise, the +1 frame moved by `shift_x`.
fn still_texture(width: u32, height: u32, seed: u32, shift_x: f32) -> Vec<Vec<f32>> {
    (0..5u32)
        .map(|frame| {
            let shift = if frame == 3 { shift_x } else { 0.0 };
            noisy_frame(width, height, SIGMA_CODES, seed * 16 + frame, |x, y| {
                let along = x as f32 - shift;
                let wave_x = (along * 0.9).sin();
                let wave_y = (y as f32 * 0.7).cos();
                128.0 + 40.0 * wave_x * wave_y
            })
        })
        .collect()
}

/// Checks each textured cell reads `min(W, sqrt(p_min / minimum))` with the plane fit out of reach.
///
/// Returns how many cells the lag level held below W.
fn assert_default_minimum(run: &MapRun, cell_count: usize, minimum: f32) -> usize {
    let mut held = 0;

    for cell in 0..cell_count {
        let value = run.map[cell];
        assert!(value.is_finite() && value > 0.0, "cell {cell} maps to {value}");

        let (smallest, _) = smallest_pooled(&run.pooled, cell);
        let pool = field(&run.pooled, cell, CELL_APOOL);
        let level = field(&run.pooled, cell, CELL_W);
        let lag_level = smallest / minimum;
        assert!(pool > lag_level, "cell {cell} plane fit {pool} under {lag_level}");

        let lag_cap = lag_level.sqrt();
        let expected = level.min(lag_cap);
        assert_close("map", cell, value, expected);

        if expected < level {
            held += 1;
        }
    }

    held
}

#[test]
fn fewer_than_two_hundred_calm_cells_use_the_default_calibrations() {
    let frames = still_texture(32, 32, 3, 0.0);
    let fixture = window(32, 32, frames, 2.0 * SIGMA_CODES);
    let cell_count = fixture.cell_count();
    let run = fresh_map(&fixture);

    for cell in 0..cell_count {
        let read_pool = field(&run.readings.cells, cell, CELL_APOOL);
        let pooled_pool = field(&run.pooled, cell, CELL_APOOL);
        assert_eq!(read_pool, pooled_pool, "cell {cell} scales its plane fit");
    }

    let held = assert_default_minimum(&run, cell_count, 0.85);
    assert!(held > 0, "no cell held below W");

    let mut single_lag = fixture.clone();
    let next_shift = LAG_NEXT * LAG_BITS;
    let cleared = !(NO_NEIGHBOUR << next_shift);
    single_lag.lag_neighbours = cleared | (NEXT_NEIGHBOUR << next_shift);

    let run = fresh_map(&single_lag);
    for cell in 0..cell_count {
        let (_, lags) = smallest_pooled(&run.pooled, cell);
        assert_eq!(lags, 1, "cell {cell} pools {lags} lags");
    }

    let held = assert_default_minimum(&run, cell_count, 1.0);
    assert!(held > 0, "no single-lag cell held below W");
}

#[test]
fn a_structured_cell_reads_its_smallest_pooled_lag() {
    let side = 128;
    let frames = still_texture(side, side, 7, 0.5);
    let fixture = window(side, side, frames, SIGMA_CODES);
    let cell_count = fixture.cell_count();
    let run = fresh_map(&fixture);

    let map_total: f32 = run.map.iter().sum();
    let level_total: f32 = (0..cell_count).map(|cell| field(&run.pooled, cell, CELL_W)).sum();
    let map_mean = map_total / cell_count as f32;
    let level_mean = level_total / cell_count as f32;
    let gap = (map_mean / SIGMA_CODES - 1.0).abs();

    assert!(
        gap <= 0.15,
        "the map reads {map_mean}, the noise is {SIGMA_CODES}"
    );
    assert!(
        level_mean > 1.5 * SIGMA_CODES,
        "W reads {level_mean}, which the leak should raise"
    );
}

#[test]
fn flat_cells_read_w() {
    let side = 128;
    let frames = static_noise(side, side, SIGMA_CODES, 11);
    let fixture = window(side, side, frames, SIGMA_CODES);
    let cell_count = fixture.cell_count();
    let run = fresh_map(&fixture);

    let mut equal = 0;
    for cell in 0..cell_count {
        let value = run.map[cell];
        let level = field(&run.pooled, cell, CELL_W);
        assert!(value <= level, "cell {cell} maps to {value} above W {level}");

        if value == level {
            equal += 1;
        }
    }

    let share = equal as f32 / cell_count as f32;
    assert!(share >= 0.95, "{share} of flat cells read W");
}

/// The width of each region of [three_region_frames], in pixels.
const REGION_WIDTH: u32 = 64;

/// The cells of each region of [three_region_frames], left to right.
const REGION_CELLS: u32 = REGION_WIDTH / 8;

/// Five frames of a still texture over three regions.
///
/// The left region holds grain of 0.01 codes and the middle 0.1 codes. The right holds grain of 2
/// codes, with every frame but the centre lifted by 20 codes so its lags fail their gates.
fn three_region_frames(height: u32) -> Vec<Vec<f32>> {
    let width = 3 * REGION_WIDTH;

    (0..5u32)
        .map(|frame| {
            let mut samples = Vec::with_capacity((width * height) as usize);

            for y in 0..height {
                for x in 0..width {
                    let region = x / REGION_WIDTH;
                    let sigma = [0.01, 0.1, 2.0][region as usize];
                    let lifted = region == 2 && frame != 2;
                    let lift = if lifted { 20.0 } else { 0.0 };
                    let wave_x = (x as f32 * 0.9).sin();
                    let wave_y = (y as f32 * 0.7).cos();
                    let texture = 128.0 + 40.0 * wave_x * wave_y;
                    let index = y * width + x;
                    let grain = sigma * gaussian(index, 70 + frame);
                    let codes = texture + lift + grain;
                    samples.push(codes / CODE_RANGE);
                }
            }

            samples
        })
        .collect()
}

#[test]
fn a_tiny_lag_cap_and_a_missing_lag_level_fall_back_to_w() {
    let height = 64;
    let frames = three_region_frames(height);
    let fixture = window(3 * REGION_WIDTH, height, frames, SIGMA_CODES);
    let run = compare_with_host(&fixture);
    let cells_x = fixture.cells_x();

    let mut checked = [0; 3];
    for cell in 0..fixture.cell_count() {
        let cell_x = cell as u32 % cells_x;
        let region = cell_x / REGION_CELLS;
        let column = cell_x % REGION_CELLS;
        let interior = (1..REGION_CELLS - 1).contains(&column);
        if !interior {
            continue;
        }

        let value = run.map[cell];
        let level = field(&run.pooled, cell, CELL_W);
        let (smallest, lags) = smallest_pooled(&run.pooled, cell);
        let lag_cap = (smallest / 0.85).sqrt();

        match region {
            0 => {
                assert!(
                    lag_cap > 0.002 && lag_cap <= 0.02,
                    "cell {cell} lag cap {lag_cap}"
                );
                assert_eq!(value, level, "cell {cell} under the floor keeps W");
            },
            1 => {
                assert!(lag_cap > 0.02 && lag_cap <= 0.2, "cell {cell} lag cap {lag_cap}");
                assert_close("capped map", cell, value, lag_cap);
                assert!(value < level, "cell {cell} reads {value}, W is {level}");
            },
            _ => {
                let reading = field(&run.pooled, cell, CELL_V);
                assert_eq!(lags, 0, "cell {cell} pools a failed lag");
                assert!(reading.is_nan(), "cell {cell} reads {reading}");
                assert_eq!(value, level, "cell {cell} with no lag level keeps W");
            },
        }

        checked[region as usize] += 1;
    }

    assert!(
        checked.iter().all(|&count| count > 0),
        "regions checked {checked:?}"
    );
}

/// Runs the map of `fixture` on the GPU and checks each step against the host on the same inputs.
pub(super) fn compare_with_host(fixture: &Fixture) -> MapRun {
    let client = test_client();
    let cell_map = CellMap::new(&client, fixture.width, fixture.height);
    let run = gpu_map(&client, &cell_map, fixture);
    let readings = &run.readings;

    let host = host_pool(
        &readings.cells,
        &readings.keys,
        &readings.tags,
        fixture.width,
        fixture.height,
    );
    for (index, (&got, &expected)) in run.pooled.iter().zip(&host.cells).enumerate() {
        assert_close("pooled word", index, got, expected);
    }

    assert_eq!(run.pool_tags, host.tags, "the pool tags");
    for (index, (&got, &expected)) in run.pool_keys.iter().zip(&host.keys).enumerate() {
        let got_value = key_value_host(got);
        let expected_value = key_value_host(expected);
        assert_close("pool key", index, got_value, expected_value);
    }

    let cell_count = fixture.cell_count();
    let lag_frames = present_lags(fixture.lag_neighbours);
    let guard_on = fixture.guard_lambda.is_some();
    let host_map = host_finish(
        &run.pooled,
        &run.pool_keys,
        &run.pool_tags,
        lag_frames,
        guard_on,
        cell_count,
    );
    for (cell, (&got, &expected)) in run.map.iter().zip(&host_map).enumerate() {
        assert_close("map", cell, got, expected);
    }

    run
}

#[test]
fn gpu_map_matches_the_host_reference() {
    let fixture = reference_fixture(51, 256, 160, 8);
    let run = compare_with_host(&fixture);
    let readings = &run.readings;

    let spatial = host_median(&readings.keys, &readings.tags, SPATIAL_TAG, READINGS_MIN_COUNT);
    let minimum = host_median(&run.pool_keys, &run.pool_tags, MINIMUM_TAG, POOL_MIN_COUNT);
    let calibration = host_median(&run.pool_keys, &run.pool_tags, CALIBRATION_TAG, POOL_MIN_COUNT);
    assert!(spatial.is_some(), "the spatial calibration did not resolve");
    assert!(minimum.is_some(), "the minimum calibration did not resolve");
    assert!(calibration.is_some(), "the lag calibration did not resolve");

    let mapped = run.map.iter().filter(|value| value.is_finite()).count();
    assert_eq!(mapped, fixture.cell_count(), "every cell maps to a level");
}

#[test]
fn earlier_passes_leave_the_next_map_unchanged() {
    let client = test_client();
    let earlier = reference_fixture(61, 256, 160, 8);
    let next = reference_fixture(62, 256, 160, 8);

    let streamed_map = CellMap::new(&client, next.width, next.height);
    gpu_map(&client, &streamed_map, &earlier);
    let streamed = gpu_map(&client, &streamed_map, &next);

    let fresh_map = CellMap::new(&client, next.width, next.height);
    let fresh = gpu_map(&client, &fresh_map, &next);

    let streamed_bits: Vec<u32> = streamed.map.iter().map(|value| value.to_bits()).collect();
    let fresh_bits: Vec<u32> = fresh.map.iter().map(|value| value.to_bits()).collect();
    assert_eq!(streamed_bits, fresh_bits, "an earlier pass moved the map");
}

#[test]
fn gpu_map_matches_the_host_reference_with_default_calibrations() {
    let mut fixture = reference_fixture(52, 60, 44, 8);
    fixture.guard_lambda = Some(luma_lambda());
    compare_with_host(&fixture);
}
