mod guard;

use cubecl::prelude::*;

use self::guard::{LagPaths, texture_cap};
use crate::collab::geometry::CELL_SIZE;
use crate::collab::kernels::fused::{PatchColour, luma_curve_ratio, patch_colour, raw_sigma};
use crate::nl4d::cell_map::fields::{
    CALIBRATION_TAG,
    CELL_APOOL,
    CELL_CAP,
    CELL_CB,
    CELL_CC,
    CELL_CR,
    CELL_E,
    CELL_EFIRST,
    CELL_FIELDS,
    CELL_LUMA,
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
    MINIMUM_TAG,
    NO_NEIGHBOUR,
    POOL_KEYS_PER_CELL,
    POOL_MIN_COUNT,
    POOL_QUERIES,
    POOL_TAGS,
    READINGS_MIN_COUNT,
    READINGS_QUERIES,
    READINGS_TAGS,
    SPATIAL_TAG,
};
use crate::nl4d::kernels::{block_for, clamp_shift};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::kernels::{clear_batch, colour_gain, order_key, resolve_queries, select_result};
use crate::noise::select::{SELECT_CUBE_THREADS, SELECT_SLOT_WORDS, UNTAGGED};
use crate::noise::{DERIVED_CURVE_VALID, DERIVED_SIGMA, DERIVED_SIGMA_SCALE};

/// Threads in one cube of the pool and finish launches, one cell each.
pub(crate) const MAP_THREADS: u32 = SELECT_CUBE_THREADS;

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

/// How far apart two cells' luma guides may sit before their pooling weight falls, in codes.
const POOL_LUMA_SPREAD: f32 = 6.0;

/// How far apart two cells' Cb or Cr guides may sit before their pooling weight falls, in codes.
const POOL_CHROMA_SPREAD: f32 = 3.0;

/// The summed weight a pooled lag must pass to hold a value.
const POOL_WEIGHT_MIN: f32 = 0.5;

/// The lag factor a frame with too few consistent cells uses.
const MINIMUM_DEFAULT: f32 = 0.85;

/// The share by which `A_pool` must pass the lag level for a cell to be structured.
const SPATIAL_SHARE: f32 = 0.5;

/// The lag cap at or below which a structured cell keeps `W`.
const LAG_CAP_FLOOR: f32 = 0.02;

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
/// - `V` is the mean of the valid -1 and +1 lags.
/// - `W` blends the mean variance of every valid lag with the table level, weighted by their count.
/// - The spatial terms, consistent flag and colour guides come from the same frames.
/// - With `guard_on`, the texture cap reads every lag frame along the path its reading took. It
///   reads the noise at the lower of `W` and the table level, and divides by the luma lambda
///   `lambda_ht` and the frame's sigma scale. Without it, the cap is NaN.
///
/// A consistent calm cell keys its valid lags under tags 0 to 3 of the readings batch, and a calm
/// cell keys `V / A_pool` under tag 4. Every other key slot is `UNTAGGED`.
///
/// `lag_neighbours` packs the neighbour index of each lag into one byte, with
/// [NO_NEIGHBOUR](super::fields::NO_NEIGHBOUR) for a lag with no frame. Every thread also clears
/// its grid-stride share of the batch's histogram and state. A partial edge cell reads its last
/// row and column again.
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
    cells: &mut [f32],
    keys: &mut [u32],
    tags: &mut [u32],
    histogram: &mut [i32],
    select_state: &mut [u32],
    centre_slot: u32,
    lag_neighbours: u32,
    colour_scale: f32,
    colour_on: u32,
    guard_on: u32,
    lambda_ht: f32,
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

        let mut paths = LagPaths {
            slots: Array::<u32>::new(LAG_COUNT as usize),
            shift_x: Array::<i32>::new(LAG_COUNT as usize),
            shift_y: Array::<i32>::new(LAG_COUNT as usize),
            means: Array::<f32>::new(LAG_COUNT as usize),
            variances: Array::<f32>::new(LAG_COUNT as usize),
        };
        let mut passed = Array::<bool>::new(LAG_COUNT as usize);
        let mut pool_sum = centre_fit;
        let mut pool_count = 1.0f32;
        let mut valid = 0u32;
        let mut lag_sum = 0.0f32;
        let mut smallest = f32::MAX.runtime();
        let mut current_sum = 0.0f32;
        let mut current_count = 0.0f32;
        let mut texture_sum = 0.0f32;
        let mut flatness_sum = 0.0f32;
        let mut pair_count = 0.0f32;
        let mut previous_present = false;
        let mut previous_variance = 0.0f32;
        let mut next_variance = 0.0f32;

        for lag in 0..LAG_COUNT {
            let neighbour = (lag_neighbours >> (lag * LAG_BITS)) & NO_NEIGHBOUR;
            let mut variance = no_value();
            let mut ok = false;
            paths.slots[lag as usize] = 0u32;
            paths.shift_x[lag as usize] = 0i32;
            paths.shift_y[lag as usize] = 0i32;
            paths.means[lag as usize] = 0.0f32;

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
                paths.slots[lag as usize] = slot;
                paths.shift_x[lag as usize] = path_dx;
                paths.shift_y[lag as usize] = path_dy;
                paths.means[lag as usize] = mean;
                pool_sum += aligned_fit;
                pool_count += 1.0f32;

                if ok {
                    valid += 1u32;
                    lag_sum += lag_variance;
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
                }

                if lag == LAG_NEXT {
                    next_variance = lag_variance;
                }
            }

            paths.variances[lag as usize] = variance;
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

        let current = current_sum / f32::max(current_count, 1.0f32);
        let count = valid as f32;
        let lag_mean = lag_sum / f32::max(count, 1.0f32);

        let colour = patch_colour(origin_x, origin_y, colour_scale, colour_on, width);
        let (cb, cr) = cell_chroma(colour_means, &colour);
        let luma = centre_mean / CODE_RANGE;
        let table = table_level(noise, noise_curve, colour_gains, &colour, luma, cb, cr);
        let level_square = (count * lag_mean + table * table) / (count + 1.0f32);
        let blended_level = f32::sqrt(level_square);
        let level = select(valid == 0u32, table, blended_level);

        let derived_sigma = noise[DERIVED_SIGMA as usize];
        let sigma_scale = noise[DERIVED_SIGMA_SCALE as usize];
        let frame_sigma = raw_sigma(derived_sigma, sigma_scale);
        let sigma_codes = frame_sigma * CODE_RANGE;
        let flat_limit = f32::max(FLAT_SHARE * sigma_codes * sigma_codes, FLAT_FLOOR);
        let texture_ratio = texture / f32::max(first_variance, TEXTURE_FLOOR);
        let steady = current_count >= 2.0f32 && flatness <= flat_limit;
        let calm = steady && texture_ratio <= TEXTURE_SHARE;
        let consistent = calm && valid >= CONSISTENT_LAGS && smallest > 0.0f32;

        let missing = no_value();
        cells[(base + CELL_V) as usize] = select(current_count > 0.0f32, current, missing);
        cells[(base + CELL_W) as usize] = level;
        cells[(base + CELL_APOOL) as usize] = pool;
        cells[(base + CELL_TEX) as usize] = select(has_pairs, texture, missing);
        cells[(base + CELL_EFIRST) as usize] = select(has_pairs, first_variance, missing);
        cells[(base + CELL_CC) as usize] = select(consistent, 1.0f32, 0.0f32);
        cells[(base + CELL_LUMA) as usize] = centre_mean;
        cells[(base + CELL_CB) as usize] = cb;
        cells[(base + CELL_CR) as usize] = cr;

        let mut cap = missing;
        if guard_on != 0u32 {
            // The filter multiplies a map level by the sigma scale, so the cap divides it out.
            let scale_usable = sigma_scale > 0.0f32 && !sigma_scale.is_nan() && !sigma_scale.is_inf();
            let usable_scale = select(scale_usable, sigma_scale, 1.0f32);
            let threshold_scale = lambda_ht * usable_scale;

            // Texture inflates the lag readings in `W`, so the guard reads the table where it is lower.
            let table_usable = table > 0.0f32 && !table.is_nan() && !table.is_inf();
            let lower_level = f32::min(level, table);
            let guard_level = select(table_usable, lower_level, level);
            cap = texture_cap(
                ring_scalar,
                centre_slot,
                origin_x,
                origin_y,
                &paths,
                guard_level,
                threshold_scale,
                width,
                height,
            );
        }

        cells[(base + CELL_CAP) as usize] = cap;

        for lag in 0..LAG_COUNT {
            cells[(base + CELL_P + lag) as usize] = missing;
        }

        let key_base = cell * KEYS_PER_CELL;
        for lag in 0..LAG_COUNT {
            let keyed = consistent && passed[lag as usize];
            let key = order_key(paths.variances[lag as usize]);
            keys[(key_base + lag) as usize] = select(keyed, key, 0u32);
            tags[(key_base + lag) as usize] = select(keyed, lag, UNTAGGED);
        }

        let spatial = calm && current_count > 0.0f32 && pool > 0.0f32 && current > 0.0f32;
        let pool_divisor = select(pool > 0.0f32, pool, 1.0f32);
        let spatial_ratio = current / pool_divisor;
        let spatial_key = order_key(spatial_ratio);
        keys[(key_base + SPATIAL_TAG) as usize] = select(spatial, spatial_key, 0u32);
        tags[(key_base + SPATIAL_TAG) as usize] = select(spatial, SPATIAL_TAG, UNTAGGED);
    }
}

/// Resolves every query of a queued batch into `out`, in the order of its query table.
///
/// Every thread of the cube must call it.
#[cube]
fn resolve_batch(
    histogram: &[i32],
    state: &[u32],
    queries: &[u32],
    tag_ranges: &[u32],
    out: &mut Shared<[u32]>,
    #[comptime] tag_count: u32,
    #[comptime] query_count: u32,
) {
    let mut wanted = Shared::<[u32]>::new_slice(query_count as usize);

    if UNIT_POS_X < query_count {
        wanted[UNIT_POS_X as usize] = UNIT_POS_X;
    }

    sync_cube();

    resolve_queries(
        histogram,
        0u32,
        state,
        queries,
        tag_ranges,
        &wanted,
        query_count,
        2u32,
        out,
        tag_count,
        query_count,
        MAP_THREADS,
    );
}

/// Writes each lag's level to `levels`, its median over the mean of every lag's median.
///
/// A lag whose median has too few cells, and every lag when none has a median, gets 1.
#[cube]
fn lag_levels(out: &Shared<[u32]>, levels: &mut Array<f32>) {
    let mut total = 0.0f32;
    let mut resolved = 0.0f32;

    for lag in 0..LAG_COUNT {
        let (median, count) = select_result(out, lag);
        let found = count >= READINGS_MIN_COUNT && median > 0.0f32;
        let kept = select(found, median, 0.0f32);
        levels[lag as usize] = kept;
        total += kept;
        resolved += select(found, 1.0f32, 0.0f32);
    }

    let has_mean = resolved > 0.0f32;
    let mean = total / f32::max(resolved, 1.0f32);
    let divisor = select(has_mean, mean, 1.0f32);

    for lag in 0..LAG_COUNT {
        let median = levels[lag as usize];
        let found = median > 0.0f32;
        levels[lag as usize] = select(found, median / divisor, 1.0f32);
    }
}

/// Adds the weighted lags of the cell at `neighbour_base` to each lag's pooled sum and weight.
///
/// The weight falls off with the distance between the cells and with the gaps between their
/// luma, Cb and Cr guides. A lag that fails its mean gate adds nothing.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a guide or an accumulator"
)]
fn pool_neighbour(
    cells: &[f32],
    neighbour_base: u32,
    distance_square: f32,
    luma: f32,
    cb: f32,
    cr: f32,
    levels: &Array<f32>,
    sums: &mut Array<f32>,
    weights: &mut Array<f32>,
) {
    let neighbour_luma = cells[(neighbour_base + CELL_LUMA) as usize];
    let neighbour_cb = cells[(neighbour_base + CELL_CB) as usize];
    let neighbour_cr = cells[(neighbour_base + CELL_CR) as usize];
    let luma_gap = (neighbour_luma - luma) / POOL_LUMA_SPREAD;
    let cb_gap = (neighbour_cb - cb) / POOL_CHROMA_SPREAD;
    let cr_gap = (neighbour_cr - cr) / POOL_CHROMA_SPREAD;
    let guide_square = luma_gap * luma_gap + cb_gap * cb_gap + cr_gap * cr_gap;
    let spatial_weight = f32::exp(-0.5f32 * distance_square);
    let guide_weight = f32::exp(-0.5f32 * guide_square);
    let weight = spatial_weight * guide_weight;

    for lag in 0..LAG_COUNT {
        let ok = cells[(neighbour_base + CELL_OK + lag) as usize] != 0.0f32;
        let variance = cells[(neighbour_base + CELL_E + lag) as usize];
        let levelled = variance / levels[lag as usize];
        let lag_weight = select(ok, weight, 0.0f32);
        let value = select(ok, levelled, 0.0f32);
        sums[lag as usize] += lag_weight * value;
        weights[lag as usize] += lag_weight;
    }
}

/// Pools each lag of every cell over its 3x3 neighbourhood and keys the pool batch.
///
/// Each cube first resolves the readings batch. A lag's level is its frame median over the mean of
/// the four, and the spatial calibration is the median of `V / A_pool`. A median with fewer than
/// 200 cells falls back to 1. One thread then takes one cell.
/// - `A_pool` is scaled by the spatial calibration.
/// - Each lag's pooled variance is the weighted mean of its levelled readings, kept when the
///   weights sum above 0.5.
/// - A consistent cell keys its smallest pooled lag over their mean under tag 0, and `V` over
///   their mean under tag 1.
///
/// Every thread also clears its grid-stride share of the pool batch's histogram and state.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding or a comptime shape"
)]
pub fn cell_map_pool(
    cells: &mut [f32],
    histogram: &[i32],
    state: &[u32],
    queries: &[u32],
    tag_ranges: &[u32],
    keys: &mut [u32],
    tags: &mut [u32],
    pool_histogram: &mut [i32],
    pool_state: &mut [u32],
    #[comptime] width: u32,
    #[comptime] height: u32,
) {
    let stride = CUBE_COUNT_X * CUBE_DIM_X;
    let cell = ABSOLUTE_POS_X;
    clear_batch(pool_histogram, pool_state, cell, stride, POOL_TAGS, POOL_QUERIES);

    let out_words = comptime!(READINGS_QUERIES * SELECT_SLOT_WORDS);
    let mut out = Shared::<[u32]>::new_slice(out_words as usize);
    resolve_batch(
        histogram,
        state,
        queries,
        tag_ranges,
        &mut out,
        READINGS_TAGS,
        READINGS_QUERIES,
    );

    let mut levels = Array::<f32>::new(LAG_COUNT as usize);
    lag_levels(&out, &mut levels);

    let (spatial_median, spatial_count) = select_result(&out, SPATIAL_TAG);
    let spatial_found = spatial_count >= READINGS_MIN_COUNT;
    let spatial_cal = select(spatial_found, spatial_median, 1.0f32);

    let cells_x = comptime!(width.div_ceil(CELL_SIZE));
    let cells_y = comptime!(height.div_ceil(CELL_SIZE));
    let cell_count = comptime!(cells_x * cells_y);

    if cell < cell_count {
        let cell_x = cell % cells_x;
        let cell_y = cell / cells_x;
        let base = cell * CELL_FIELDS;
        let luma = cells[(base + CELL_LUMA) as usize];
        let cb = cells[(base + CELL_CB) as usize];
        let cr = cells[(base + CELL_CR) as usize];

        let mut sums = Array::<f32>::new(LAG_COUNT as usize);
        let mut weights = Array::<f32>::new(LAG_COUNT as usize);
        for lag in 0..LAG_COUNT {
            sums[lag as usize] = 0.0f32;
            weights[lag as usize] = 0.0f32;
        }

        // Row and column 1 are the cell itself, so the neighbour sits at `row - 1` and `column - 1`.
        for row in 0..3u32 {
            let shifted_y = cell_y + row;
            let inside_y = shifted_y >= 1u32 && shifted_y <= cells_y;
            let step_y = row as f32 - 1.0f32;

            for column in 0..3u32 {
                let shifted_x = cell_x + column;
                let inside_x = shifted_x >= 1u32 && shifted_x <= cells_x;
                let step_x = column as f32 - 1.0f32;

                if inside_x && inside_y {
                    let neighbour = (shifted_y - 1u32) * cells_x + shifted_x - 1u32;
                    let neighbour_base = neighbour * CELL_FIELDS;
                    let distance_square = step_x * step_x + step_y * step_y;
                    pool_neighbour(
                        &*cells,
                        neighbour_base,
                        distance_square,
                        luma,
                        cb,
                        cr,
                        &levels,
                        &mut sums,
                        &mut weights,
                    );
                }
            }
        }

        let missing = no_value();
        let mut smallest = f32::MAX.runtime();
        let mut total = 0.0f32;
        let mut valid = 0u32;
        for lag in 0..LAG_COUNT {
            let weight = weights[lag as usize];
            let pooled_ok = weight > POOL_WEIGHT_MIN;
            let divisor = f32::max(weight, POOL_WEIGHT_MIN);
            let pooled = sums[lag as usize] / divisor;
            cells[(base + CELL_P + lag) as usize] = select(pooled_ok, pooled, missing);

            if pooled_ok {
                smallest = f32::min(smallest, pooled);
                total += pooled;
                valid += 1u32;
            }
        }

        let pool = cells[(base + CELL_APOOL) as usize] * spatial_cal;
        cells[(base + CELL_APOOL) as usize] = pool;

        let has_pooled = valid > 0u32;
        let mean = total / f32::max(valid as f32, 1.0f32);
        let divisor = select(has_pooled, mean, 1.0f32);
        let consistent_cell = cells[(base + CELL_CC) as usize] != 0.0f32;
        let consistent = consistent_cell && has_pooled && smallest > 0.0f32;
        let reading = cells[(base + CELL_V) as usize];
        let calibrated = consistent && !reading.is_nan();

        let key_base = cell * POOL_KEYS_PER_CELL;
        let minimum_key = order_key(smallest / divisor);
        let calibration_key = order_key(reading / divisor);
        keys[(key_base + MINIMUM_TAG) as usize] = select(consistent, minimum_key, 0u32);
        tags[(key_base + MINIMUM_TAG) as usize] = select(consistent, MINIMUM_TAG, UNTAGGED);
        keys[(key_base + CALIBRATION_TAG) as usize] = select(calibrated, calibration_key, 0u32);
        tags[(key_base + CALIBRATION_TAG) as usize] = select(calibrated, CALIBRATION_TAG, UNTAGGED);
    }
}

/// Writes every cell's noise level in codes to `map`.
///
/// Each cube first resolves the pool batch into the frame's lag factor, the median of
/// `p_min / p_mean`, and its lag calibration, the median of `V / p_mean`. Each median needs 200
/// cells. Without them the lag factor is 0.85, or 1 when `lag_frames` is 1, and the lag
/// calibration is 1. One thread then takes one cell.
/// - The lag level is the smallest pooled lag over the lag factor times the calibration, or `V`
///   with no pooled lag.
/// - A cell is structured when its texture passes 0.3 of its first reading, or its `A_pool`
///   passes the lag level by more than half.
/// - A structured cell reads the smaller of `W` and the root of the smaller of its lag level and
///   `A_pool`. That root falls back to `W` at or below 0.02. Every other cell reads `W`.
///
/// `lag_frames` counts the lags that have a frame. With `guard_on`, a cell's texture cap lowers
/// its level further. A level that is not finite or not above 0 is written as NaN.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding or a comptime shape"
)]
pub fn cell_map_finish(
    cells: &[f32],
    histogram: &[i32],
    state: &[u32],
    queries: &[u32],
    tag_ranges: &[u32],
    map: &mut [f32],
    lag_frames: u32,
    guard_on: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) {
    let cell = ABSOLUTE_POS_X;
    let out_words = comptime!(POOL_QUERIES * SELECT_SLOT_WORDS);
    let mut out = Shared::<[u32]>::new_slice(out_words as usize);
    resolve_batch(
        histogram,
        state,
        queries,
        tag_ranges,
        &mut out,
        POOL_TAGS,
        POOL_QUERIES,
    );

    let (minimum_median, minimum_count) = select_result(&out, MINIMUM_TAG);
    let (calibration_median, calibration_count) = select_result(&out, CALIBRATION_TAG);
    let has_minimum = minimum_count >= POOL_MIN_COUNT;
    let has_calibration = calibration_count >= POOL_MIN_COUNT;
    let calibration = select(has_calibration, calibration_median, 1.0f32);
    let single_lag = lag_frames == 1u32;
    let fallback = select(single_lag, 1.0f32, MINIMUM_DEFAULT);

    let cells_x = comptime!(width.div_ceil(CELL_SIZE));
    let cells_y = comptime!(height.div_ceil(CELL_SIZE));
    let cell_count = comptime!(cells_x * cells_y);

    if cell < cell_count {
        let base = cell * CELL_FIELDS;

        let mut smallest = f32::MAX.runtime();
        let mut valid = 0u32;
        for lag in 0..LAG_COUNT {
            let pooled = cells[(base + CELL_P + lag) as usize];

            if !pooled.is_nan() {
                smallest = f32::min(smallest, pooled);
                valid += 1u32;
            }
        }

        let minimum = select(has_minimum, minimum_median, fallback);
        let reading = cells[(base + CELL_V) as usize];
        let pooled_level = smallest / minimum * calibration;
        let lag_level = select(valid > 0u32, pooled_level, reading);

        let level = cells[(base + CELL_W) as usize];
        let pool = cells[(base + CELL_APOOL) as usize];
        let texture = cells[(base + CELL_TEX) as usize];
        let first = cells[(base + CELL_EFIRST) as usize];
        let textured = texture / f32::max(first, TEXTURE_FLOOR) > TEXTURE_SHARE;
        let spatial = pool - lag_level > SPATIAL_SHARE * lag_level;
        let structured = textured || spatial;

        let has_lag_level = !lag_level.is_nan();
        let nearest = f32::min(lag_level, pool);
        let cap_base = select(has_lag_level, nearest, 0.0f32);
        let lag_cap = f32::sqrt(cap_base);
        let cap_level = select(lag_cap > LAG_CAP_FLOOR, lag_cap, level);
        let structured_level = f32::min(level, cap_level);
        let measured = select(structured, structured_level, level);

        let cap = cells[(base + CELL_CAP) as usize];
        let capped = guard_on != 0u32 && !cap.is_nan();
        let guarded = f32::min(measured, cap);
        let value = select(capped, guarded, measured);
        let usable = value > 0.0f32 && !value.is_nan() && !value.is_inf();
        let missing = no_value();
        map[cell as usize] = select(usable, value, missing);
    }
}
