use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    read_unchecked,
    to_i32_fast,
    to_u32_fast,
    unroll,
    write_unchecked,
};

/// Push constants for [pass_extrapolate_seeds].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ExtrapolateSeedsParams {
    /// The level's blocks per row.
    pub blocks_x: u32,
    /// The level's blocks per column.
    pub blocks_y: u32,
    /// The fine grid's blocks per row.
    pub fine_blocks_x: u32,
    /// The fine grid's blocks per column.
    pub fine_blocks_y: u32,
}

/// Extrapolates the next lag's motion onto a level's grid.
///
/// One unit runs per block of the level. The fine field `2 * previous - before` is sampled
/// bilinearly at the block centre and rounded half up. When `has_before` is 0 the field is
/// `2 * previous` and `before` is never read. Positions past the outer fine block centres take the
/// edge block's value. `inverse_fine_step_bits` holds the bits of `1 / fine_step`.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn pass_extrapolate_seeds(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ExtrapolateSeedsParams,
    #[spirv(spec_constant(id = 0))] step: u32,
    #[spirv(spec_constant(id = 1))] fine_step: u32,
    #[spirv(spec_constant(id = 2))] inverse_fine_step_bits: u32,
    #[spirv(spec_constant(id = 3))] has_before: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] previous: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] before: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_seeds: &mut [i32],
) {
    let block = global_id.x;
    let blocks_x = params.blocks_x;
    let fine_blocks_x = params.fine_blocks_x;
    let fine_last_x = fine_blocks_x - 1;
    let fine_last_y = params.fine_blocks_y - 1;
    let last_x = fine_last_x as f32;
    let last_y = fine_last_y as f32;

    if block >= blocks_x * params.blocks_y {
        return;
    }

    let block_x = block % blocks_x;
    let block_y = block / blocks_x;
    let inverse_step = f32::from_bits(inverse_fine_step_bits);
    let offset = step / 2 - fine_step / 2;

    let centre_x = (block_x * step + offset) as f32;
    let centre_y = (block_y * step + offset) as f32;
    let scaled_x = centre_x * inverse_step;
    let scaled_y = centre_y * inverse_step;
    let position_x = clamp_fast(scaled_x, 0.0, last_x);
    let position_y = clamp_fast(scaled_y, 0.0, last_y);
    let low_x = ffloor(position_x);
    let low_y = ffloor(position_y);
    let blend_x = position_x - low_x;
    let blend_y = position_y - low_y;
    let left = to_u32_fast(low_x);
    let top = to_u32_fast(low_y);
    let right = (left + 1).min(fine_last_x);
    let bottom = (top + 1).min(fine_last_y);

    let top_left = (top * fine_blocks_x + left) * 2;
    let top_right = (top * fine_blocks_x + right) * 2;
    let bottom_left = (bottom * fine_blocks_x + left) * 2;
    let bottom_right = (bottom * fine_blocks_x + right) * 2;

    unroll!(AXIS in 0..2 => {
        let upper_left = extrapolated(previous, before, top_left + AXIS, has_before);
        let upper_right = extrapolated(previous, before, top_right + AXIS, has_before);
        let lower_left = extrapolated(previous, before, bottom_left + AXIS, has_before);
        let lower_right = extrapolated(previous, before, bottom_right + AXIS, has_before);
        let upper_span = upper_right - upper_left;
        let upper = ffma(upper_span, blend_x, upper_left);
        let lower_span = lower_right - lower_left;
        let lower = ffma(lower_span, blend_x, lower_left);
        let vertical_span = lower - upper;
        let value = ffma(vertical_span, blend_y, upper);
        let half_up = value + 0.5;
        let rounded = ffloor(half_up);
        let seed = to_i32_fast(rounded);

        write_unchecked(out_seeds, block * 2 + AXIS, seed);
    });
}

/// One word of `2 * previous - before`, or of `2 * previous` when `has_before` is 0.
#[inline(always)]
fn extrapolated(previous: &[i32], before: &[i32], index: u32, has_before: u32) -> f32 {
    let recent = read_unchecked(previous, index);
    let doubled = 2 * recent;
    let mut extrapolated = doubled;
    if has_before != 0 {
        let older = read_unchecked(before, index);
        extrapolated = doubled - older;
    }

    extrapolated as f32
}
