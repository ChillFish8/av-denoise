use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::helpers::{clamp_coord, read_line};
use crate::helpers::{fadd_unfused, ffma, fmax, read_unchecked, unroll, write_unchecked};
use crate::sized::sized_entries;

/// Push constants for the `nlm_accumulate` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct AccumulateParams {
    /// The ring slot both neighbours are read from.
    pub frame: u32,
    /// The search offset's column.
    pub q_x: i32,
    /// The search offset's row.
    pub q_y: i32,
}

/// Adds each pixel's forward and backward neighbours, weighted from one weight map.
///
/// The forward weight is the pixel's own. The backward weight is read at the backward neighbour,
/// clamped to the frame, so border pixels still read a valid weight.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
fn nlm_accumulate<const CH: u32>(
    global_id: UVec3,
    params: &AccumulateParams,
    width: u32,
    height: u32,
    input: &[f32],
    accum: &mut [f32],
    weight_sum: &mut [f32],
    weights: &[f32],
    max_weight: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    if (x >= width) | (y >= height) {
        return;
    }

    let pixel = y * width + x;
    let weight_fwd = read_unchecked(weights, pixel);

    let bwd_x = clamp_coord(x as i32 - params.q_x, width);
    let bwd_y = clamp_coord(y as i32 - params.q_y, height);
    let bwd_pixel_index = bwd_y * width + bwd_x;
    let weight_bwd = read_unchecked(weights, bwd_pixel_index);

    let fwd_x = clamp_coord(x as i32 + params.q_x, width);
    let fwd_y = clamp_coord(y as i32 + params.q_y, height);
    let fwd_pixel = read_line::<CH>(input, fwd_x, fwd_y, params.frame, width, height);
    let bwd_pixel = read_line::<CH>(input, bwd_x, bwd_y, params.frame, width, height);

    let current_max = read_unchecked(max_weight, pixel);
    let pair_max = fmax(weight_fwd, weight_bwd);
    let new_max = fmax(pair_max, current_max);
    write_unchecked(max_weight, pixel, new_max);

    let first_word = pixel * CH;
    let current_first = read_unchecked(accum, first_word);
    let fwd_first = ffma(fwd_pixel.first, weight_fwd, current_first);
    let sum_first = ffma(bwd_pixel.first, weight_bwd, fwd_first);
    write_unchecked(accum, first_word, sum_first);

    if CH == 2 {
        let current_second = read_unchecked(accum, first_word + 1);
        let fwd_second = ffma(fwd_pixel.second, weight_fwd, current_second);
        let sum_second = ffma(bwd_pixel.second, weight_bwd, fwd_second);
        write_unchecked(accum, first_word + 1, sum_second);
    }

    let current_sum = read_unchecked(weight_sum, pixel);
    let pair_sum = fadd_unfused(weight_fwd, weight_bwd);
    let new_sum = fadd_unfused(current_sum, pair_sum);
    write_unchecked(weight_sum, pixel, new_sum);
}

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    nlm_accumulate(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(push_constant)] params: &AccumulateParams,
        #[spirv(spec_constant(id = 0))] width: u32,
        #[spirv(spec_constant(id = 1))] height: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] accum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] weight_sum: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weights: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] max_weight: &mut [f32],
    ),
    [
        (c1_32x16, (32, 16), 1),
        (c1_32x8, (32, 8), 1),
        (c2_32x16, (32, 16), 2),
        (c2_32x8, (32, 8), 2),
    ],
);

/// Push constants for the `nlm_finish` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FinishParams {
    /// The ring slot of the frame being denoised.
    pub centre_frame: u32,
    /// The ring slot of `output` the result goes to.
    pub output_frame: u32,
    /// The weight of the original pixel, as a share of the largest neighbour weight.
    pub wref: f32,
}

/// Turns the accumulated sums into the denoised output.
///
/// The result is `(original * self_weight + accum) / (self_weight + weight_sum)`, where
/// `self_weight` is `wref * max_weight`. A denominator near zero means no usable match, so the
/// original pixel is kept.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
fn nlm_finish<const CH: u32>(
    global_id: UVec3,
    params: &FinishParams,
    width: u32,
    height: u32,
    input: &[f32],
    output: &mut [f32],
    accum: &[f32],
    weight_sum: &[f32],
    max_weight: &[f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    if (x >= width) | (y >= height) {
        return;
    }

    let pixel = y * width + x;
    let centre_pixel = (params.centre_frame * height + y) * width + x;
    let output_pixel = (params.output_frame * height + y) * width + x;

    let largest = read_unchecked(max_weight, pixel);
    let self_weight = params.wref * largest;
    let neighbour_weight = read_unchecked(weight_sum, pixel);
    let denominator = fadd_unfused(self_weight, neighbour_weight);

    if denominator > 1e-30 {
        let inv_denominator = 1.0 / denominator;

        unroll!(LANE in 0..2 => {
            if LANE < CH {
                let original = read_unchecked(input, centre_pixel * CH + LANE);
                let accumulated = read_unchecked(accum, pixel * CH + LANE);
                let weighted = ffma(original, self_weight, accumulated);
                let value = weighted * inv_denominator;
                write_unchecked(output, output_pixel * CH + LANE, value);
            }
        });
    } else {
        unroll!(LANE in 0..2 => {
            if LANE < CH {
                let original = read_unchecked(input, centre_pixel * CH + LANE);
                write_unchecked(output, output_pixel * CH + LANE, original);
            }
        });
    }
}

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    nlm_finish(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(push_constant)] params: &FinishParams,
        #[spirv(spec_constant(id = 0))] width: u32,
        #[spirv(spec_constant(id = 1))] height: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] accum: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weight_sum: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] max_weight: &[f32],
    ),
    [(c1, (32, 8), 1), (c2, (32, 8), 2)],
);
