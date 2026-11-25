use cubecl::prelude::*;

use super::fields::{
    CELL_A,
    CELL_APOOL,
    CELL_CALM,
    CELL_CAP,
    CELL_CB,
    CELL_CC,
    CELL_CR,
    CELL_E,
    CELL_EFIRST,
    CELL_FIELDS,
    CELL_LUMA,
    CELL_N,
    CELL_OK,
    CELL_P,
    CELL_TEX,
    CELL_V,
    CELL_W,
    KEYS_PER_CELL,
    LAG_BITS,
    LAG_COUNT,
    LAG_NEXT,
    LAG_PREVIOUS,
    NO_NEIGHBOUR,
    READING_CAP,
    READINGS_QUERIES,
    READINGS_TAGS,
    SPATIAL_TAG,
    STATE_FIELDS,
};
use crate::collab::geometry::CELL_SIZE;
use crate::collab::kernels::fused::{PatchColour, luma_curve_ratio, patch_colour, raw_sigma};
use crate::nl4d::kernels::{block_for, clamp_shift};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::kernels::{clear_batch, colour_gain, order_key};
use crate::noise::select::UNTAGGED;
use crate::noise::{DERIVED_CURVE_VALID, DERIVED_SIGMA, DERIVED_SIGMA_SCALE};

/// The 8-bit scale of a normalised sample.
const CODE_RANGE: f32 = 255.0;

/// The pixels of one cell.
const CELL_PIXELS: f32 = (CELL_SIZE * CELL_SIZE) as f32;

/// The offset that centres a cell's ramp coordinate, which runs from -3.5 to 3.5.
const RAMP_CENTRE: f32 = (CELL_SIZE as f32 - 1.0) / 2.0;

/// The sum of the squared ramp coordinate over a cell's pixels.
const RAMP_NORM: f32 = 336.0;

/// The degrees of freedom a plane fit leaves of a cell's pixels.
const FIT_DIVISOR: f32 = 61.0;

/// Turns a residual's spread into one frame's noise variance, with the sample bias taken out.
const PAIR_VARIANCE_SCALE: f32 = CELL_PIXELS / (CELL_PIXELS - 1.0) / 2.0;

/// The lowest mean a mean gate allows, in codes.
const GATE_FLOOR: f32 = 0.5;

/// The mean gate's width in standard errors of a 16-sample mean.
const GATE_SPREAD: f32 = 2.5;
const GATE_SAMPLES: f32 = 16.0;

/// How far a vector must cut the raw residual for a cell to follow it.
const FOLLOW_SHARE: f32 = 0.5;

/// The largest share of a cell's first reading its texture may reach for the cell to be calm.
const TEXTURE_SHARE: f32 = 0.3;
const TEXTURE_FLOOR: f32 = 1.0e-4;

/// The flatness a calm cell may reach, as a share of the frame's noise variance and a floor.
const FLAT_SHARE: f32 = 0.5;
const FLAT_FLOOR: f32 = 1.0;

/// The range the curve and colour gain may scale the table level by.
const TABLE_SCALE_MIN: f32 = 0.33;
const TABLE_SCALE_MAX: f32 = 6.0;

/// The fewest valid lags a calm cell needs to key them.
const CONSISTENT_LAGS: u32 = 3;

/// The 2x2 means along one side of a cell.
const GRID_SIDE: u32 = CELL_SIZE / 2;

/// The neighbour pairs across a cell's grid of 2x2 means.
const GRID_PAIRS: f32 = (2 * GRID_SIDE * (GRID_SIDE - 1)) as f32;

/// A quiet NaN, which marks a field with no value.
const NAN_BITS: u32 = 0x7FC0_0000;

#[cube]
fn no_value() -> f32 {
    f32::reinterpret(NAN_BITS)
}

/// The sample at `(x, y)` of ring slot `slot`, in codes.
#[cube]
fn sample_codes(
    ring: &[f32],
    slot: u32,
    x: u32,
    y: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) -> f32 {
    let index = (slot * height + y) * width + x;

    ring[index as usize] * CODE_RANGE
}

/// The pixel `offset` past `origin`, clamped into a plane `limit` wide.
#[cube]
fn cell_axis(origin: u32, offset: u32, #[comptime] limit: u32) -> u32 {
    u32::min(origin + offset, limit - 1u32)
}

/// The plane-fit variance of a cell from its sums.
///
/// The cell's mean and its best-fit x and y ramps are taken out, and what is left is divided by
/// the 61 degrees of freedom the fit leaves.
#[cube]
fn fit_variance(sum: f32, sum_x: f32, sum_y: f32, sum_square: f32) -> f32 {
    let mean_part = sum * sum / CELL_PIXELS;
    let ramp_part = (sum_x * sum_x + sum_y * sum_y) / RAMP_NORM;
    let residual = sum_square - mean_part - ramp_part;

    f32::max(residual, 0.0f32) / FIT_DIVISOR
}

/// A residual's mean and the noise variance of one frame it reads, from its sums.
#[cube]
fn pair_moments(sum: f32, sum_square: f32) -> (f32, f32) {
    let mean = sum / CELL_PIXELS;
    let square = sum_square / CELL_PIXELS;
    let spread = f32::max(square - mean * mean, 0.0f32);

    (mean, spread * PAIR_VARIANCE_SCALE)
}

/// Whether a residual's mean is small enough for its variance to read noise.
#[cube]
fn passes_gate(mean: f32, variance: f32) -> bool {
    let spread = f32::sqrt(2.0f32 * variance / GATE_SAMPLES);
    let limit = f32::max(GATE_FLOOR, GATE_SPREAD * spread);

    f32::abs(mean) < limit
}

/// The centre cell's mean and plane-fit variance, both in codes.
#[cube]
fn centre_reading(
    ring: &[f32],
    centre_slot: u32,
    origin_x: u32,
    origin_y: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) -> (f32, f32) {
    let mut total = 0.0f32;
    for py in 0..CELL_SIZE {
        let y = cell_axis(origin_y, py, height);
        for px in 0..CELL_SIZE {
            let x = cell_axis(origin_x, px, width);
            total += sample_codes(ring, centre_slot, x, y, width, height);
        }
    }

    let mean = total / CELL_PIXELS;

    let mut sum = 0.0f32;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut sum_square = 0.0f32;
    for py in 0..CELL_SIZE {
        let y = cell_axis(origin_y, py, height);
        let ramp_y = py as f32 - RAMP_CENTRE;
        for px in 0..CELL_SIZE {
            let x = cell_axis(origin_x, px, width);
            let ramp_x = px as f32 - RAMP_CENTRE;
            let centred = sample_codes(ring, centre_slot, x, y, width, height) - mean;
            sum += centred;
            sum_x += centred * ramp_x;
            sum_y += centred * ramp_y;
            sum_square += centred * centred;
        }
    }

    let variance = fit_variance(sum, sum_x, sum_y, sum_square);

    (mean, variance)
}

/// Whether the cell follows the vector `(dx, dy)` to frame `slot`, and the mean and noise variance
/// of the residual on the path it takes.
///
/// The cell follows the vector when that more than halves the zero-vector raw residual.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a comptime shape"
)]
fn lag_path(
    ring: &[f32],
    centre_slot: u32,
    slot: u32,
    origin_x: u32,
    origin_y: u32,
    dx: i32,
    dy: i32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) -> (bool, f32, f32) {
    let mut still_sum = 0.0f32;
    let mut still_square = 0.0f32;
    let mut moved_sum = 0.0f32;
    let mut moved_square = 0.0f32;

    for py in 0..CELL_SIZE {
        let y = cell_axis(origin_y, py, height);
        let moved_y = clamp_shift(y, dy, height);
        for px in 0..CELL_SIZE {
            let x = cell_axis(origin_x, px, width);
            let moved_x = clamp_shift(x, dx, width);
            let centre = sample_codes(ring, centre_slot, x, y, width, height);
            let still = sample_codes(ring, slot, x, y, width, height);
            let moved = sample_codes(ring, slot, moved_x, moved_y, width, height);
            let still_residual = centre - still;
            let moved_residual = centre - moved;
            still_sum += still_residual;
            still_square += still_residual * still_residual;
            moved_sum += moved_residual;
            moved_square += moved_residual * moved_residual;
        }
    }

    let (still_mean, still_variance) = pair_moments(still_sum, still_square);
    let (moved_mean, moved_variance) = pair_moments(moved_sum, moved_square);
    let still_raw = 2.0f32 * still_variance + still_mean * still_mean;
    let moved_raw = 2.0f32 * moved_variance + moved_mean * moved_mean;
    let follow = moved_raw < FOLLOW_SHARE * still_raw;
    let mean = select(follow, moved_mean, still_mean);
    let variance = select(follow, moved_variance, still_variance);

    (follow, mean, variance)
}

/// The flatness of a 4x4 grid of 2x2 means, its squared neighbour differences over their count.
#[cube]
fn grid_flatness(grid: &Array<f32>) -> f32 {
    let mut total = 0.0f32;

    for row in 0..GRID_SIDE {
        for column in 0..GRID_SIDE - 1u32 {
            let left = grid[(row * GRID_SIDE + column) as usize];
            let right = grid[(row * GRID_SIDE + column + 1u32) as usize];
            let top = grid[(column * GRID_SIDE + row) as usize];
            let bottom = grid[((column + 1u32) * GRID_SIDE + row) as usize];
            let across = right - left;
            let down = bottom - top;
            total += across * across + down * down;
        }
    }

    total / GRID_PAIRS
}

/// The spatial terms of one lag along its path `(dx, dy)` to frame `slot`.
///
/// Returns the plane-fit variance of the aligned frame and of the pair mean, and the flatness of
/// the pair mean.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position or a comptime shape"
)]
fn lag_spatial(
    ring: &[f32],
    centre_slot: u32,
    slot: u32,
    origin_x: u32,
    origin_y: u32,
    dx: i32,
    dy: i32,
    centre_mean: f32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) -> (f32, f32, f32) {
    let grid_len = comptime!(GRID_SIDE * GRID_SIDE);
    let mut grid = Array::<f32>::new(grid_len as usize);
    for index in 0..grid_len {
        grid[index as usize] = 0.0f32;
    }

    let mut aligned_sum = 0.0f32;
    let mut aligned_x = 0.0f32;
    let mut aligned_y = 0.0f32;
    let mut aligned_square = 0.0f32;
    let mut pair_sum = 0.0f32;
    let mut pair_x = 0.0f32;
    let mut pair_y = 0.0f32;
    let mut pair_square = 0.0f32;

    for py in 0..CELL_SIZE {
        let y = cell_axis(origin_y, py, height);
        let moved_y = clamp_shift(y, dy, height);
        let ramp_y = py as f32 - RAMP_CENTRE;
        for px in 0..CELL_SIZE {
            let x = cell_axis(origin_x, px, width);
            let moved_x = clamp_shift(x, dx, width);
            let ramp_x = px as f32 - RAMP_CENTRE;
            let centre = sample_codes(ring, centre_slot, x, y, width, height) - centre_mean;
            let aligned = sample_codes(ring, slot, moved_x, moved_y, width, height) - centre_mean;
            let pair = (centre + aligned) * 0.5f32;

            aligned_sum += aligned;
            aligned_x += aligned * ramp_x;
            aligned_y += aligned * ramp_y;
            aligned_square += aligned * aligned;
            pair_sum += pair;
            pair_x += pair * ramp_x;
            pair_y += pair * ramp_y;
            pair_square += pair * pair;

            let grid_index = (py / 2u32) * GRID_SIDE + px / 2u32;
            grid[grid_index as usize] += pair * 0.25f32;
        }
    }

    let aligned_fit = fit_variance(aligned_sum, aligned_x, aligned_y, aligned_square);
    let pair_fit = fit_variance(pair_sum, pair_x, pair_y, pair_square);
    let flatness = grid_flatness(&grid);

    (aligned_fit, pair_fit, flatness)
}

/// The Cb and Cr of the colour block that holds the cell, centred on 0, or 0 with the gains off.
#[cube]
fn cell_chroma(colour_means: &[f32], colour: &PatchColour) -> (f32, f32) {
    let mut cb = 0.0f32;
    let mut cr = 0.0f32;

    if colour.on != 0u32 {
        let mean_base = colour.block * COLOUR_MEAN_FIELDS;
        cb = colour_means[(mean_base + 1u32) as usize];
        cr = colour_means[(mean_base + 2u32) as usize];
    }

    (cb, cr)
}

/// The noise level the frame's table gives a cell of normalised luma `luma`, in codes.
///
/// It is the raw sigma scaled by the noise curve and the luma colour gain. The curve reads 1 while
/// its flag is off, and the gain reads 1 while the colour gains are off.
#[cube]
fn table_level(
    noise: &[f32],
    noise_curve: &[f32],
    colour_gains: &[f32],
    colour: &PatchColour,
    luma: f32,
    cb: f32,
    cr: f32,
) -> f32 {
    let curve_valid = noise[DERIVED_CURVE_VALID as usize] != 0.0f32;
    let curve_ratio = luma_curve_ratio(noise_curve, luma);
    let ratio = select(curve_valid, curve_ratio, 1.0f32);

    let mut gain = 1.0f32;
    if colour.on != 0u32 {
        let scaled_luma = luma * colour.scale;
        gain = colour_gain(colour_gains, 0u32, scaled_luma, cb, cr);
    }

    let derived_sigma = noise[DERIVED_SIGMA as usize];
    let sigma_scale = noise[DERIVED_SIGMA_SCALE as usize];
    let frame_sigma = raw_sigma(derived_sigma, sigma_scale);
    let scale = f32::clamp(ratio * gain, TABLE_SCALE_MIN, TABLE_SCALE_MAX);

    frame_sigma * CODE_RANGE * scale
}

/// Reads every aligned 8x8 luma cell of the centre frame against its lag frames.
///
/// One thread takes one cell and writes its [CELL_FIELDS] words to `cells`.
/// - Each lag of offset -2, -1, +1 and +2 with a frame reads the cell's noise variance and mean
///   gate. It follows its block's vector when that halves the raw residual, else it reads along
///   zero.
/// - `V` is the mean of the valid -1 and +1 lags. The history in `state` adds its count to `n` and
///   its running mean to `W`, which blends them with the table level.
/// - The spatial terms, calm flags and colour guides come from the same frames.
///
/// A consistent calm cell keys its valid lags under tags 0 to 3 of the readings batch, and a calm
/// cell keys `V / A_pool` under tag 4. Every other key slot is `UNTAGGED`. A cell that followed a
/// moving vector to the -1 frame reads without its history and leaves its count at 0. Every other
/// cell's history then takes the new reading.
///
/// `lag_neighbours` packs the neighbour index of each lag into one byte, with
/// [NO_NEIGHBOUR](super::fields::NO_NEIGHBOUR) for a lag with no frame. `stream_start` zeroes the
/// history before it is read. Every thread also clears its grid-stride share of the batch's
/// histogram and state. A partial edge cell reads its last row and column again.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding or a comptime shape"
)]
pub fn cell_map_readings(
    ring_scalar: &[f32],
    mv_field: &[i32],
    neighbour_slots: &[u32],
    noise: &[f32],
    noise_curve: &[f32],
    colour_gains: &[f32],
    colour_means: &[f32],
    state: &mut [f32],
    cells: &mut [f32],
    keys: &mut [u32],
    tags: &mut [u32],
    histogram: &mut [i32],
    select_state: &mut [u32],
    centre_slot: u32,
    lag_neighbours: u32,
    colour_scale: f32,
    colour_on: u32,
    stream_start: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] mv_stride: u32,
    #[comptime] blk_step: u32,
    #[comptime] blocks_x: u32,
    #[comptime] blocks_y: u32,
) {
    let stride = CUBE_COUNT_X * CUBE_DIM_X;
    let cell = ABSOLUTE_POS_X;
    clear_batch(
        histogram,
        select_state,
        cell,
        stride,
        READINGS_TAGS,
        READINGS_QUERIES,
    );

    let cells_x = comptime!(width.div_ceil(CELL_SIZE));
    let cells_y = comptime!(height.div_ceil(CELL_SIZE));
    let cell_count = comptime!(cells_x * cells_y);

    if cell < cell_count {
        let cell_x = cell % cells_x;
        let cell_y = cell / cells_x;
        let origin_x = cell_x * CELL_SIZE;
        let origin_y = cell_y * CELL_SIZE;
        let base = cell * CELL_FIELDS;
        let block = block_for(cell_x, cell_y, blocks_x, blocks_y, blk_step);

        let (centre_mean, centre_fit) =
            centre_reading(ring_scalar, centre_slot, origin_x, origin_y, width, height);

        let mut variances = Array::<f32>::new(LAG_COUNT as usize);
        let mut passed = Array::<bool>::new(LAG_COUNT as usize);
        let mut pool_sum = centre_fit;
        let mut pool_count = 1.0f32;
        let mut valid = 0u32;
        let mut smallest = f32::MAX.runtime();
        let mut current_sum = 0.0f32;
        let mut current_count = 0.0f32;
        let mut texture_sum = 0.0f32;
        let mut flatness_sum = 0.0f32;
        let mut pair_count = 0.0f32;
        let mut previous_present = false;
        let mut previous_variance = 0.0f32;
        let mut next_variance = 0.0f32;
        let mut moved = false;

        for lag in 0..LAG_COUNT {
            let neighbour = (lag_neighbours >> (lag * LAG_BITS)) & NO_NEIGHBOUR;
            let mut variance = no_value();
            let mut ok = false;

            if neighbour != NO_NEIGHBOUR {
                let slot = neighbour_slots[neighbour as usize];
                let mv_index = neighbour * mv_stride + block * 2u32;
                let dx = mv_field[mv_index as usize];
                let dy = mv_field[(mv_index + 1u32) as usize];
                let (follow, mean, lag_variance) = lag_path(
                    ring_scalar,
                    centre_slot,
                    slot,
                    origin_x,
                    origin_y,
                    dx,
                    dy,
                    width,
                    height,
                );
                let path_dx = select(follow, dx, 0i32);
                let path_dy = select(follow, dy, 0i32);
                let (aligned_fit, pair_fit, flatness) = lag_spatial(
                    ring_scalar,
                    centre_slot,
                    slot,
                    origin_x,
                    origin_y,
                    path_dx,
                    path_dy,
                    centre_mean,
                    width,
                    height,
                );

                variance = lag_variance;
                ok = passes_gate(mean, lag_variance);
                pool_sum += aligned_fit;
                pool_count += 1.0f32;

                if ok {
                    valid += 1u32;
                    smallest = f32::min(smallest, lag_variance);
                }

                let estimate = lag == LAG_PREVIOUS || lag == LAG_NEXT;
                if estimate {
                    let texture = f32::max(pair_fit - lag_variance * 0.5f32, 0.0f32);
                    texture_sum += texture;
                    flatness_sum += flatness;
                    pair_count += 1.0f32;

                    if ok {
                        current_sum += lag_variance;
                        current_count += 1.0f32;
                    }
                }

                if lag == LAG_PREVIOUS {
                    previous_present = true;
                    previous_variance = lag_variance;
                    moved = follow && (dx != 0i32 || dy != 0i32);
                }

                if lag == LAG_NEXT {
                    next_variance = lag_variance;
                }
            }

            variances[lag as usize] = variance;
            passed[lag as usize] = ok;
            cells[(base + CELL_E + lag) as usize] = variance;
            cells[(base + CELL_OK + lag) as usize] = select(ok, 1.0f32, 0.0f32);
        }

        let first_variance = select(previous_present, previous_variance, next_variance);
        let has_pairs = pair_count > 0.0f32;
        let pair_divisor = f32::max(pair_count, 1.0f32);
        let texture = texture_sum / pair_divisor;
        let flatness = flatness_sum / pair_divisor;
        let pool = pool_sum / pool_count;

        let state_base = cell * STATE_FIELDS;
        let restart = stream_start != 0u32;
        let stored_mean = state[state_base as usize];
        let stored_count = state[(state_base + 1u32) as usize];
        let history_mean = select(restart, 0.0f32, stored_mean);
        let forgets = restart || moved;
        let history_count = select(forgets, 0.0f32, stored_count);

        let reading_cap = comptime!(READING_CAP as f32);
        let current = current_sum / f32::max(current_count, 1.0f32);
        let count = f32::min(current_count + history_count, reading_cap);
        let blend_weight = current_count + history_count;
        let blend_total = current_count * current + history_count * history_mean;
        let blended = blend_total / f32::max(blend_weight, 1.0f32);

        let colour = patch_colour(origin_x, origin_y, colour_scale, colour_on, width);
        let (cb, cr) = cell_chroma(colour_means, &colour);
        let luma = centre_mean / CODE_RANGE;
        let table = table_level(noise, noise_curve, colour_gains, &colour, luma, cb, cr);
        let level_square = (count * blended + table * table) / (count + 1.0f32);
        let blended_level = f32::sqrt(level_square);
        let level = select(count == 0.0f32, table, blended_level);

        let derived_sigma = noise[DERIVED_SIGMA as usize];
        let sigma_scale = noise[DERIVED_SIGMA_SCALE as usize];
        let frame_sigma = raw_sigma(derived_sigma, sigma_scale);
        let sigma_codes = frame_sigma * CODE_RANGE;
        let flat_limit = f32::max(FLAT_SHARE * sigma_codes * sigma_codes, FLAT_FLOOR);
        let texture_ratio = texture / f32::max(first_variance, TEXTURE_FLOOR);
        let steady = count >= 2.0f32 && has_pairs && flatness <= flat_limit;
        let calm = steady && texture_ratio <= TEXTURE_SHARE;
        let consistent = calm && valid >= CONSISTENT_LAGS && smallest > 0.0f32;

        let missing = no_value();
        cells[(base + CELL_V) as usize] = select(current_count > 0.0f32, current, missing);
        cells[(base + CELL_N) as usize] = count;
        cells[(base + CELL_W) as usize] = level;
        cells[(base + CELL_A) as usize] = centre_fit;
        cells[(base + CELL_APOOL) as usize] = pool;
        cells[(base + CELL_TEX) as usize] = select(has_pairs, texture, missing);
        cells[(base + CELL_EFIRST) as usize] = select(has_pairs, first_variance, missing);
        cells[(base + CELL_CALM) as usize] = select(calm, 1.0f32, 0.0f32);
        cells[(base + CELL_CC) as usize] = select(consistent, 1.0f32, 0.0f32);
        cells[(base + CELL_LUMA) as usize] = centre_mean;
        cells[(base + CELL_CB) as usize] = cb;
        cells[(base + CELL_CR) as usize] = cr;
        cells[(base + CELL_CAP) as usize] = missing;

        for lag in 0..LAG_COUNT {
            cells[(base + CELL_P + lag) as usize] = missing;
        }

        let key_base = cell * KEYS_PER_CELL;
        for lag in 0..LAG_COUNT {
            let keyed = consistent && passed[lag as usize];
            let key = order_key(variances[lag as usize]);
            keys[(key_base + lag) as usize] = select(keyed, key, 0u32);
            tags[(key_base + lag) as usize] = select(keyed, lag, UNTAGGED);
        }

        let spatial = calm && current_count > 0.0f32 && pool > 0.0f32 && current > 0.0f32;
        let pool_divisor = select(pool > 0.0f32, pool, 1.0f32);
        let spatial_ratio = current / pool_divisor;
        let spatial_key = order_key(spatial_ratio);
        keys[(key_base + SPATIAL_TAG) as usize] = select(spatial, spatial_key, 0u32);
        tags[(key_base + SPATIAL_TAG) as usize] = select(spatial, SPATIAL_TAG, UNTAGGED);

        let raised = f32::min(history_count + 1.0f32, reading_cap);
        let folded_mean = history_mean + (current - history_mean) / raised;
        let folds = !moved && current_count > 0.0f32;
        state[state_base as usize] = select(folds, folded_mean, history_mean);
        state[(state_base + 1u32) as usize] = select(folds, raised, history_count);
    }
}
