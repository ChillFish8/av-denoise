use cubecl::prelude::*;

use super::search::clamp_position;
use super::stats::STATS_V;

/// Units in one cube of [pass_subpixel], a power of two.
pub const LK_UNITS: u32 = 256;

/// Halving rounds that reduce [LK_UNITS] partial sums to one.
const LK_REDUCE_ROUNDS: u32 = LK_UNITS.trailing_zeros();

const _: () = assert!(LK_UNITS.is_power_of_two());

/// The Lucas-Kanade window of a block inside a moving region, in pixels.
pub const LK_WIDE: u32 = 32;

/// The Lucas-Kanade window of a block on a motion edge, in pixels.
pub const LK_NARROW: u32 = 16;

/// Samples in the widest window.
const LK_WIDE_PIXELS: u32 = LK_WIDE * LK_WIDE;

/// Finds each fine block's sub-pixel offset from its whole-pixel vector.
///
/// One cube of [LK_UNITS] units runs per fine block. Each block runs `rounds` Lucas-Kanade rounds
/// over a window centred on it, [LK_NARROW] wide when any of its eight neighbours' vectors differs
/// from its own by at least `edge_px` (L1) and [LK_WIDE] wide otherwise. The neighbour window is
/// sampled bilinearly at the vector plus the offset.
///
/// Gradients are the central differences of the neighbour and centre windows, averaged, over the
/// window's interior. The normal equations carry a ridge of `(window - 2)^2 * v`. Each round's
/// offset is clipped to `clip` either side of zero, and a round whose system is singular keeps the
/// offset. Samples past the guide's edges repeat the edge.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the refinement binds both guides, the fine field, the grain stats and its knobs"
)]
pub fn pass_subpixel(
    centre: &[f32],
    neighbour: &[f32],
    vectors: &[i32],
    guide_stats: &[f32],
    out_offsets: &mut [f32],
    width: u32,
    height: u32,
    rounds: u32,
    edge_px: u32,
    clip: f32,
    #[comptime] block: u32,
    #[comptime] step: u32,
) {
    let block_x = CUBE_POS_X;
    let block_y = CUBE_POS_Y;
    let blocks_x = CUBE_COUNT_X;
    let blocks_y = CUBE_COUNT_Y;
    let unit = UNIT_POS_X;
    let slot = unit as usize;

    let block_index = block_y * blocks_x + block_x;
    let own_index = (block_index * 2) as usize;
    let own_x = vectors[own_index];
    let own_y = vectors[own_index + 1];

    let mut largest = 0u32;
    #[unroll]
    for neighbour_index in 0..9u32 {
        let column = block_x as i32 + (neighbour_index % 3) as i32 - 1;
        let row = block_y as i32 + (neighbour_index / 3) as i32 - 1;
        let clamped_column = clamp_position(column, blocks_x);
        let clamped_row = clamp_position(row, blocks_y);
        let index = ((clamped_row * blocks_x + clamped_column) * 2) as usize;
        let gap_x = i32::abs(vectors[index] - own_x) as u32;
        let gap_y = i32::abs(vectors[index + 1] - own_y) as u32;
        largest = u32::max(largest, gap_x + gap_y);
    }

    let window = select(largest >= edge_px, LK_NARROW, LK_WIDE);
    let window_pixels = window * window;
    let margin = comptime!(((block - step) / 2) as i32);
    let pad = (window - block) as i32 / 2;
    let window_x = (block_x * step) as i32 - margin - pad;
    let window_y = (block_y * step) as i32 - margin - pad;

    let mut target = Shared::<[f32]>::new_slice(LK_WIDE_PIXELS as usize);
    let mut moving = Shared::<[f32]>::new_slice(LK_WIDE_PIXELS as usize);
    let mut sum_xx = Shared::<[f32]>::new_slice(LK_UNITS as usize);
    let mut sum_yy = Shared::<[f32]>::new_slice(LK_UNITS as usize);
    let mut sum_xy = Shared::<[f32]>::new_slice(LK_UNITS as usize);
    let mut sum_rhs_x = Shared::<[f32]>::new_slice(LK_UNITS as usize);
    let mut sum_rhs_y = Shared::<[f32]>::new_slice(LK_UNITS as usize);

    let mut pixel = unit;
    while pixel < window_pixels {
        let sample_x = clamp_position(window_x + (pixel % window) as i32, width);
        let sample_y = clamp_position(window_y + (pixel / window) as i32, height);
        target[pixel as usize] = centre[(sample_y * width + sample_x) as usize];
        pixel += LK_UNITS;
    }

    let v = guide_stats[STATS_V as usize];
    let inner = window - 2;
    let inner_pixels = inner * inner;
    let ridge = (inner_pixels as f32) * v;
    let moved_x = window_x + own_x;
    let moved_y = window_y + own_y;

    let mut offset_x = 0.0f32;
    let mut offset_y = 0.0f32;
    for _ in 0..rounds {
        let floor_x = f32::floor(offset_x);
        let floor_y = f32::floor(offset_y);
        let fraction_x = offset_x - floor_x;
        let fraction_y = offset_y - floor_y;
        let base_x = moved_x + floor_x as i32;
        let base_y = moved_y + floor_y as i32;

        let mut pixel = unit;
        while pixel < window_pixels {
            let whole_x = base_x + (pixel % window) as i32;
            let whole_y = base_y + (pixel / window) as i32;
            let sample = bilinear(neighbour, whole_x, whole_y, fraction_x, fraction_y, width, height);
            moving[pixel as usize] = sample;
            pixel += LK_UNITS;
        }

        sync_cube();

        let mut partial_xx = 0.0f32;
        let mut partial_yy = 0.0f32;
        let mut partial_xy = 0.0f32;
        let mut partial_rhs_x = 0.0f32;
        let mut partial_rhs_y = 0.0f32;
        let row = window as usize;
        let mut interior = unit;
        while interior < inner_pixels {
            let pixel_x = interior % inner + 1;
            let pixel_y = interior / inner + 1;
            let index = (pixel_y * window + pixel_x) as usize;
            let moving_x = (moving[index + 1] - moving[index - 1]) * 0.5f32;
            let target_x = (target[index + 1] - target[index - 1]) * 0.5f32;
            let moving_y = (moving[index + row] - moving[index - row]) * 0.5f32;
            let target_y = (target[index + row] - target[index - row]) * 0.5f32;
            let gradient_x = (moving_x + target_x) * 0.5f32;
            let gradient_y = (moving_y + target_y) * 0.5f32;
            let error = moving[index] - target[index];

            partial_xx += gradient_x * gradient_x;
            partial_yy += gradient_y * gradient_y;
            partial_xy += gradient_x * gradient_y;
            partial_rhs_x -= gradient_x * error;
            partial_rhs_y -= gradient_y * error;
            interior += LK_UNITS;
        }

        sum_xx[slot] = partial_xx;
        sum_yy[slot] = partial_yy;
        sum_xy[slot] = partial_xy;
        sum_rhs_x[slot] = partial_rhs_x;
        sum_rhs_y[slot] = partial_rhs_y;

        sync_cube();

        #[unroll]
        for round in 0..LK_REDUCE_ROUNDS {
            let stride = comptime!(LK_UNITS >> (round + 1));
            if unit < stride {
                let partner = slot + stride as usize;
                sum_xx[slot] += sum_xx[partner];
                sum_yy[slot] += sum_yy[partner];
                sum_xy[slot] += sum_xy[partner];
                sum_rhs_x[slot] += sum_rhs_x[partner];
                sum_rhs_y[slot] += sum_rhs_y[partner];
            }

            sync_cube();
        }

        let gram_xx = sum_xx[0] + ridge;
        let gram_yy = sum_yy[0] + ridge;
        let gram_xy = sum_xy[0];
        let rhs_x = sum_rhs_x[0];
        let rhs_y = sum_rhs_y[0];
        let determinant = gram_xx * gram_yy - gram_xy * gram_xy;

        if determinant > 0.0f32 {
            let step_x = (gram_yy * rhs_x - gram_xy * rhs_y) / determinant;
            let step_y = (gram_xx * rhs_y - gram_xy * rhs_x) / determinant;
            offset_x = f32::clamp(offset_x + step_x, -clip, clip);
            offset_y = f32::clamp(offset_y + step_y, -clip, clip);
        }

        // Every unit reads the totals before the next round overwrites them.
        sync_cube();
    }

    if unit == 0 {
        out_offsets[own_index] = offset_x;
        out_offsets[own_index + 1] = offset_y;
    }
}

/// The sample of `plane` at a whole pixel plus a fraction, interpolated bilinearly and clamped to
/// the plane.
#[cube]
fn bilinear(
    plane: &[f32],
    whole_x: i32,
    whole_y: i32,
    fraction_x: f32,
    fraction_y: f32,
    width: u32,
    height: u32,
) -> f32 {
    let left = clamp_position(whole_x, width);
    let right = clamp_position(whole_x + 1, width);
    let top = clamp_position(whole_y, height) * width;
    let bottom = clamp_position(whole_y + 1, height) * width;
    let top_left = plane[(top + left) as usize];
    let top_right = plane[(top + right) as usize];
    let bottom_left = plane[(bottom + left) as usize];
    let bottom_right = plane[(bottom + right) as usize];
    let upper = top_left + (top_right - top_left) * fraction_x;
    let lower = bottom_left + (bottom_right - bottom_left) * fraction_x;

    upper + (lower - upper) * fraction_y
}
