use cubecl::prelude::*;

use super::{CELL_PIXELS, cell_axis, no_value, sample_codes};
use crate::collab::geometry::CELL_SIZE;
use crate::collab::kernels::transforms::dct8_reg_fwd;
use crate::nl4d::cell_map::fields::LAG_COUNT;
use crate::nl4d::kernels::clamp_shift;

/// The largest residual mean a frame may hold to join the persistent mean, in codes.
const MEAN_LIMIT: f32 = 1.0;

/// The largest half residual variance a frame may hold to join the mean, as a multiple of the
/// noise variance and a floor.
const SPREAD_SHARE: f32 = 3.0;
const SPREAD_FLOOR: f32 = 0.05;

/// Turns a lag's bias-corrected noise variance back into half its residual's plain variance.
const PLAIN_SCALE: f32 = (CELL_PIXELS - 1.0) / CELL_PIXELS;

/// The range of coefficient magnitudes that count, in codes.
const COEFFICIENT_FLOOR: f32 = 1.0;
const COEFFICIENT_CEILING: f32 = 8.0;

/// How many noise standard errors a coefficient must clear to count.
const SIGNIFICANCE: f32 = 3.5;

/// The share of the counted energy the cap lets go.
const LOST_SHARE: f32 = 0.05;

/// The group stack's gain on a coefficient's square.
const STACK_GAIN_SQUARE: f32 = 1.7;

/// Keeps the cap just under the level that keeps its coefficient.
const CAP_MARGIN: f32 = 0.999;

/// The magnitude a coefficient that does not count holds.
const UNCOUNTED: f32 = -1.0;

/// The per-lag path and residual readings of one cell, which the texture cap reads.
#[derive(CubeType)]
pub(super) struct LagPaths {
    /// The ring slot of each lag's frame.
    pub(super) slots: Array<u32>,
    /// The horizontal shift each lag's reading followed.
    pub(super) shift_x: Array<i32>,
    /// The vertical shift each lag's reading followed.
    pub(super) shift_y: Array<i32>,
    /// Each lag's residual mean in codes.
    pub(super) means: Array<f32>,
    /// Each lag's noise variance in codes squared, NaN when the lag has no frame.
    pub(super) variances: Array<f32>,
}

/// The index of the `inner` sample along line `outer` of an 8x8 block, down a column with
/// `columns`, else along a row.
#[cube]
fn block_index(outer: u32, inner: u32, #[comptime] columns: bool) -> u32 {
    let side = comptime!(CELL_SIZE);
    let mut index = outer * side + inner;

    if columns {
        index = inner * side + outer;
    }

    index
}

/// Runs the forward DCT along every row of an 8x8 block, or along every column with `columns`.
#[cube]
fn block_dct(block: &mut Array<f32>, #[comptime] columns: bool) {
    let side = comptime!(CELL_SIZE);

    for outer in 0..side {
        let mut line = Array::<f32>::new(side as usize);

        #[unroll]
        for inner in 0..side {
            let index = block_index(outer, inner, columns);
            line[inner as usize] = block[index as usize];
        }

        dct8_reg_fwd(line.as_mut_slice());

        #[unroll]
        for inner in 0..side {
            let index = block_index(outer, inner, columns);
            block[index as usize] = line[inner as usize];
        }
    }
}

/// The smallest counted magnitude whose energy, with every counted magnitude at or below it,
/// passes the lost share of the counted total, or `UNCOUNTED` with nothing counted.
#[cube]
fn cap_magnitude(magnitudes: &Array<f32>, total: f32) -> f32 {
    let pixels = comptime!(CELL_SIZE * CELL_SIZE);
    let target = LOST_SHARE * total;
    let mut best = UNCOUNTED.runtime();

    for candidate_index in 1..pixels {
        let candidate = magnitudes[candidate_index as usize];

        if candidate >= 0.0f32 {
            let mut below = 0.0f32;

            for other_index in 1..pixels {
                let other = magnitudes[other_index as usize];
                let counts = other >= 0.0f32 && other <= candidate;
                below += select(counts, other * other, 0.0f32);
            }

            let passes = below > target;
            let smaller = best < 0.0f32 || candidate < best;
            best = select(passes && smaller, candidate, best);
        }
    }

    best
}

/// The texture cap of the cell at `(origin_x, origin_y)`, in codes, or NaN when nothing counts.
///
/// - A lag frame joins the persistent mean when its residual's mean stays under 1 code and half
///   its variance under `3 * level^2 + 0.05`. The mean averages the centre with every joined frame.
/// - A coefficient of the mean's DCT counts when its magnitude is between 1 and 8 codes and clears
///   3.5 noise standard errors of the mean. The DC never counts.
/// - The cap keeps all but 5% of the counted energy above the threshold, after the group stack's
///   gain.
///
/// `level` is the lower of the cell's `W` and its table level. `threshold_scale` is what the
/// filter multiplies a map level by to make the luma threshold, the luma lambda times the sigma
/// scale.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a position, a level or a comptime shape"
)]
pub(super) fn texture_cap(
    ring: &[f32],
    centre_slot: u32,
    origin_x: u32,
    origin_y: u32,
    paths: &LagPaths,
    level: f32,
    threshold_scale: f32,
    #[comptime] width: u32,
    #[comptime] height: u32,
) -> f32 {
    let spread_limit = SPREAD_SHARE * level * level + SPREAD_FLOOR;
    let mut joined = Array::<bool>::new(LAG_COUNT as usize);
    let mut count = 1.0f32;

    for lag in 0..LAG_COUNT {
        let variance = paths.variances[lag as usize];
        let mean = paths.means[lag as usize];
        let spread = variance * PLAIN_SCALE;
        let steady = f32::abs(mean) < MEAN_LIMIT && spread < spread_limit;
        let joins = !variance.is_nan() && steady;
        joined[lag as usize] = joins;
        count += select(joins, 1.0f32, 0.0f32);
    }

    let pixels = comptime!(CELL_SIZE * CELL_SIZE);
    let mut block = Array::<f32>::new(pixels as usize);

    for py in 0..CELL_SIZE {
        let y = cell_axis(origin_y, py, height);
        for px in 0..CELL_SIZE {
            let x = cell_axis(origin_x, px, width);
            let mut total = sample_codes(ring, centre_slot, x, y, width, height);

            for lag in 0..LAG_COUNT {
                if joined[lag as usize] {
                    let slot = paths.slots[lag as usize];
                    let moved_x = clamp_shift(x, paths.shift_x[lag as usize], width);
                    let moved_y = clamp_shift(y, paths.shift_y[lag as usize], height);
                    total += sample_codes(ring, slot, moved_x, moved_y, width, height);
                }
            }

            block[(py * CELL_SIZE + px) as usize] = total / count;
        }
    }

    block_dct(&mut block, false);
    block_dct(&mut block, true);

    let noise_floor = SIGNIFICANCE * level / f32::sqrt(count);
    let mut total = 0.0f32;
    block[0usize] = UNCOUNTED;

    for index in 1..pixels {
        let magnitude = f32::abs(block[index as usize]);
        let above_floor = magnitude >= COEFFICIENT_FLOOR;
        let under_ceiling = magnitude <= COEFFICIENT_CEILING;
        let counts = above_floor && under_ceiling && magnitude > noise_floor;
        block[index as usize] = select(counts, magnitude, UNCOUNTED);
        total += select(counts, magnitude * magnitude, 0.0f32);
    }

    let magnitude = cap_magnitude(&block, total);
    let gain = f32::sqrt(STACK_GAIN_SQUARE);
    let cap = magnitude * gain / threshold_scale * CAP_MARGIN;
    let missing = no_value();

    select(magnitude >= 0.0f32, cap, missing)
}
