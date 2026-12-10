use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::STATS_V;
use super::common::clamp_position;
use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    read_unchecked,
    sync_cube,
    to_i32_fast,
    unroll,
    write_unchecked,
};

/// Units in one workgroup of [pass_subpixel], a power of two.
const LK_UNITS: u32 = 256;

/// The Lucas-Kanade window of a block inside a moving region, in pixels.
const LK_WIDE: u32 = 32;

/// The Lucas-Kanade window of a block on a motion edge, in pixels.
const LK_NARROW: u32 = 16;

/// The side of a fine block in pixels.
const BLOCK: u32 = 8;

/// The pixels between neighbouring fine blocks.
const STEP: u32 = 4;

const _: () = assert!(
    LK_UNITS.trailing_zeros() == 8,
    "the partial sums halve over 8 unrolled rounds"
);
const _: () = assert!(
    LK_NARROW * LK_NARROW >= LK_UNITS,
    "every unit stages at least one sample of either window"
);

/// Push constants for [pass_subpixel].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SubpixelParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The Lucas-Kanade rounds each block runs.
    pub rounds: u32,
    /// The L1 gap to a neighbour's vector that puts a block on a motion edge.
    pub edge_px: u32,
    /// The furthest each round's offset reaches either side of zero.
    pub clip: f32,
}

/// The shared arrays one round reduces its units' partial sums through, one slot per unit.
struct LkSums<'a> {
    /// The squared x gradients.
    xx: &'a mut [f32; 256],
    /// The squared y gradients.
    yy: &'a mut [f32; 256],
    /// The products of the x and y gradients.
    xy: &'a mut [f32; 256],
    /// The x gradients times the negated errors.
    rhs_x: &'a mut [f32; 256],
    /// The y gradients times the negated errors.
    rhs_y: &'a mut [f32; 256],
}

/// One unit's share of a round's normal equations.
#[derive(Copy, Clone)]
struct LkPartials {
    /// The squared x gradients.
    xx: f32,
    /// The squared y gradients.
    yy: f32,
    /// The products of the x and y gradients.
    xy: f32,
    /// The x gradients times the negated errors.
    rhs_x: f32,
    /// The y gradients times the negated errors.
    rhs_y: f32,
}

/// Finds each fine block's sub-pixel offset from its whole-pixel vector.
///
/// One workgroup runs per fine block. Each block runs `rounds` Lucas-Kanade rounds over a window
/// centred on it, [LK_NARROW] wide when any of its eight neighbours' vectors differs from its own
/// by at least `edge_px` (L1) and [LK_WIDE] wide otherwise. The neighbour window is sampled
/// bilinearly at the vector plus the offset.
///
/// Gradients are the central differences of the neighbour and centre windows, averaged, over the
/// window's interior. The normal equations carry a ridge of `(window - 2)^2 * v`. Each round's
/// offset is clipped to `clip` either side of zero, and a round whose system is singular keeps the
/// offset. Samples past the guide's edges repeat the edge.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_subpixel(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(num_workgroups)] grid: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(push_constant)] params: &SubpixelParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_offsets: &mut [f32],
    #[spirv(workgroup)] target: &mut [f32; 1024],
    #[spirv(workgroup)] moving: &mut [f32; 1024],
    #[spirv(workgroup)] sum_xx: &mut [f32; 256],
    #[spirv(workgroup)] sum_yy: &mut [f32; 256],
    #[spirv(workgroup)] sum_xy: &mut [f32; 256],
    #[spirv(workgroup)] sum_rhs_x: &mut [f32; 256],
    #[spirv(workgroup)] sum_rhs_y: &mut [f32; 256],
) {
    let block_x = block_id.x;
    let block_y = block_id.y;
    let blocks_x = grid.x;
    let blocks_y = grid.y;
    let width = params.width;
    let height = params.height;
    let clip = params.clip;

    let block_index = block_y * blocks_x + block_x;
    let own_index = block_index * 2;
    let own_x = read_unchecked(vectors, own_index);
    let own_y = read_unchecked(vectors, own_index + 1);

    let mut largest = 0_u32;
    unroll!(NEIGHBOUR in 0..9 => {
        let column = block_x as i32 + (NEIGHBOUR % 3) as i32 - 1;
        let row = block_y as i32 + (NEIGHBOUR / 3) as i32 - 1;
        let clamped_column = clamp_position(column, blocks_x);
        let clamped_row = clamp_position(row, blocks_y);
        let index = (clamped_row * blocks_x + clamped_column) * 2;
        let other_x = read_unchecked(vectors, index);
        let other_y = read_unchecked(vectors, index + 1);
        let gap_x = (other_x - own_x).unsigned_abs();
        let gap_y = (other_y - own_y).unsigned_abs();
        largest = largest.max(gap_x + gap_y);
    });

    let window = if largest >= params.edge_px {
        LK_NARROW
    } else {
        LK_WIDE
    };
    let window_pixels = window * window;
    let margin = ((BLOCK - STEP) / 2) as i32;
    let pad = (window - BLOCK) as i32 / 2;
    let window_x = (block_x * STEP) as i32 - margin - pad;
    let window_y = (block_y * STEP) as i32 - margin - pad;

    // Every window holds at least [LK_UNITS] samples, so each unit stages at least one.
    let mut pixel = unit;
    loop {
        let sample_x = clamp_position(window_x + (pixel % window) as i32, width);
        let sample_y = clamp_position(window_y + (pixel / window) as i32, height);
        let sample = read_unchecked(centre, sample_y * width + sample_x);
        write_unchecked(target, pixel, sample);
        pixel += LK_UNITS;

        if pixel >= window_pixels {
            break;
        }
    }

    let v = read_unchecked(guide_stats, STATS_V);
    let inner = window - 2;
    let inner_pixels = inner * inner;
    let ridge = inner_pixels as f32 * v;
    let moved_x = window_x + own_x;
    let moved_y = window_y + own_y;
    let mut sums = LkSums {
        xx: sum_xx,
        yy: sum_yy,
        xy: sum_xy,
        rhs_x: sum_rhs_x,
        rhs_y: sum_rhs_y,
    };

    let mut offset_x = 0.0_f32;
    let mut offset_y = 0.0_f32;
    let rounds = params.rounds;
    if rounds > 0 {
        let mut round = 0;
        loop {
            let floor_x = ffloor(offset_x);
            let floor_y = ffloor(offset_y);
            let fraction_x = offset_x - floor_x;
            let fraction_y = offset_y - floor_y;
            let base_x = moved_x + to_i32_fast(floor_x);
            let base_y = moved_y + to_i32_fast(floor_y);

            let mut pixel = unit;
            loop {
                let whole_x = base_x + (pixel % window) as i32;
                let whole_y = base_y + (pixel / window) as i32;
                let sample = bilinear(neighbour, whole_x, whole_y, fraction_x, fraction_y, width, height);
                write_unchecked(moving, pixel, sample);
                pixel += LK_UNITS;

                if pixel >= window_pixels {
                    break;
                }
            }

            sync_cube();

            let partials = round_partials(unit, target, moving, window);
            write_unchecked(sums.xx, unit, partials.xx);
            write_unchecked(sums.yy, unit, partials.yy);
            write_unchecked(sums.xy, unit, partials.xy);
            write_unchecked(sums.rhs_x, unit, partials.rhs_x);
            write_unchecked(sums.rhs_y, unit, partials.rhs_y);

            sync_cube();

            reduce_sums(&mut sums, unit);

            let total_xx = read_unchecked(sums.xx, 0);
            let total_yy = read_unchecked(sums.yy, 0);
            let gram_xx = total_xx + ridge;
            let gram_yy = total_yy + ridge;
            let gram_xy = read_unchecked(sums.xy, 0);
            let rhs_x = read_unchecked(sums.rhs_x, 0);
            let rhs_y = read_unchecked(sums.rhs_y, 0);
            let cross = gram_xy * gram_xy;
            let negative_cross = -cross;
            let determinant = ffma(gram_xx, gram_yy, negative_cross);

            if determinant > 0.0 {
                let cross_y = gram_xy * rhs_y;
                let negative_cross_y = -cross_y;
                let numerator_x = ffma(gram_yy, rhs_x, negative_cross_y);
                let cross_x = gram_xy * rhs_x;
                let negative_cross_x = -cross_x;
                let numerator_y = ffma(gram_xx, rhs_y, negative_cross_x);
                let step_x = numerator_x / determinant;
                let step_y = numerator_y / determinant;
                let stepped_x = offset_x + step_x;
                let stepped_y = offset_y + step_y;
                offset_x = clamp_fast(stepped_x, -clip, clip);
                offset_y = clamp_fast(stepped_y, -clip, clip);
            }

            // Every unit reads the totals before the next round overwrites them.
            sync_cube();

            round += 1;

            if round >= rounds {
                break;
            }
        }
    }

    if unit == 0 {
        write_unchecked(out_offsets, own_index, offset_x);
        write_unchecked(out_offsets, own_index + 1, offset_y);
    }
}

/// One unit's share of a round's normal equations, over the window interior's pixels from `unit`
/// on.
#[inline(always)]
fn round_partials(unit: u32, target: &[f32; 1024], moving: &[f32; 1024], window: u32) -> LkPartials {
    let inner = window - 2;
    let inner_pixels = inner * inner;
    let row = window;

    let mut partials = LkPartials {
        xx: 0.0,
        yy: 0.0,
        xy: 0.0,
        rhs_x: 0.0,
        rhs_y: 0.0,
    };
    let mut interior = unit;
    if interior < inner_pixels {
        loop {
            let pixel_x = interior % inner + 1;
            let pixel_y = interior / inner + 1;
            let index = pixel_y * window + pixel_x;
            let moving_right = read_unchecked(moving, index + 1);
            let moving_left = read_unchecked(moving, index - 1);
            let target_right = read_unchecked(target, index + 1);
            let target_left = read_unchecked(target, index - 1);
            let moving_below = read_unchecked(moving, index + row);
            let moving_above = read_unchecked(moving, index - row);
            let target_below = read_unchecked(target, index + row);
            let target_above = read_unchecked(target, index - row);
            let moving_here = read_unchecked(moving, index);
            let target_here = read_unchecked(target, index);

            let moving_dx = moving_right - moving_left;
            let target_dx = target_right - target_left;
            let target_x = target_dx * 0.5;
            let moving_dy = moving_below - moving_above;
            let target_dy = target_below - target_above;
            let target_y = target_dy * 0.5;

            // Each gradient takes the moving window's half difference in one fused step.
            let summed_x = ffma(moving_dx, 0.5, target_x);
            let summed_y = ffma(moving_dy, 0.5, target_y);
            let gradient_x = summed_x * 0.5;
            let gradient_y = summed_y * 0.5;
            let error = moving_here - target_here;
            let negative_x = -gradient_x;
            let negative_y = -gradient_y;

            partials.xx = ffma(gradient_x, gradient_x, partials.xx);
            partials.yy = ffma(gradient_y, gradient_y, partials.yy);
            partials.xy = ffma(gradient_x, gradient_y, partials.xy);
            partials.rhs_x = ffma(negative_x, error, partials.rhs_x);
            partials.rhs_y = ffma(negative_y, error, partials.rhs_y);
            interior += LK_UNITS;

            if interior >= inner_pixels {
                break;
            }
        }
    }

    partials
}

/// Adds the partner's slot into `unit`'s slot of `values`.
#[inline(always)]
fn add_partner(values: &mut [f32; 256], unit: u32, partner: u32) {
    let own = read_unchecked(values, unit);
    let other = read_unchecked(values, partner);
    let total = own + other;
    write_unchecked(values, unit, total);
}

/// Sums every unit's partials into slot 0 of each array.
#[inline(always)]
fn reduce_sums(sums: &mut LkSums, unit: u32) {
    unroll!(ROUND in 0..8 => {
        const STRIDE: u32 = LK_UNITS >> (ROUND + 1);

        if unit < STRIDE {
            let partner = unit + STRIDE;
            add_partner(sums.xx, unit, partner);
            add_partner(sums.yy, unit, partner);
            add_partner(sums.xy, unit, partner);
            add_partner(sums.rhs_x, unit, partner);
            add_partner(sums.rhs_y, unit, partner);
        }

        sync_cube();
    });
}

/// The sample of `plane` at a whole pixel plus a fraction, interpolated bilinearly and clamped to
/// the plane.
#[inline(always)]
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
    let top_row = clamp_position(whole_y, height);
    let bottom_row = clamp_position(whole_y + 1, height);
    let top = top_row * width;
    let bottom = bottom_row * width;
    let top_left = read_unchecked(plane, top + left);
    let top_right = read_unchecked(plane, top + right);
    let bottom_left = read_unchecked(plane, bottom + left);
    let bottom_right = read_unchecked(plane, bottom + right);
    let upper_span = top_right - top_left;
    let upper = ffma(upper_span, fraction_x, top_left);
    let lower_span = bottom_right - bottom_left;
    let lower = ffma(lower_span, fraction_x, bottom_left);
    let vertical_span = lower - upper;

    ffma(vertical_span, fraction_y, upper)
}
