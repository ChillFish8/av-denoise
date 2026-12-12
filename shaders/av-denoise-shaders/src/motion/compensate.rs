use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::helpers::clamp_i32;
use crate::helpers::{read_unchecked, unroll, write_unchecked};

/// Push constants for [mc_warp].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct WarpParams {
    /// The frame slot read from `src` and written in `dst`.
    pub slot: u32,
}

/// Shifts a neighbour frame into line with the centre frame using a per-block motion field.
///
/// Each pixel takes the vector of block `pixel / step`, clamped to the grid, and reads its source
/// pixel clamped at the borders. Where blocks overlap, each pixel uses that one block's vector
/// alone. `src` and `dst` hold `channels` interleaved samples per pixel, one or two.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn mc_warp(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &WarpParams,
    #[spirv(spec_constant(id = 0))] step: u32,
    #[spirv(spec_constant(id = 1))] blocks_x: u32,
    #[spirv(spec_constant(id = 2))] blocks_y: u32,
    #[spirv(spec_constant(id = 3))] width: u32,
    #[spirv(spec_constant(id = 4))] height: u32,
    #[spirv(spec_constant(id = 5))] channels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &[i32],
) {
    let x = global_id.x;
    let y = global_id.y;

    if (x >= width) | (y >= height) {
        return;
    }

    let block_col = (x / step).min(blocks_x - 1);
    let block_row = (y / step).min(blocks_y - 1);

    let mv_index = (block_row * blocks_x + block_col) * 2;
    let mv_x = read_unchecked(mv_field, mv_index);
    let mv_y = read_unchecked(mv_field, mv_index + 1);

    let src_x = clamp_i32(x as i32 + mv_x, width as i32);
    let src_y = clamp_i32(y as i32 + mv_y, height as i32);

    let src_pixel = (params.slot * height + src_y as u32) * width + src_x as u32;
    let dst_pixel = (params.slot * height + y) * width + x;

    unroll!(LANE in 0..2 => {
        if LANE < channels {
            let sample = read_unchecked(src, src_pixel * channels + LANE);
            write_unchecked(dst, dst_pixel * channels + LANE, sample);
        }
    });
}
