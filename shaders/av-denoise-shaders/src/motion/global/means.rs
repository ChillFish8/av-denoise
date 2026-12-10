use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{read_unchecked, write_unchecked};

/// Writes each block's mean sample of `plane` to `out`, one `f32` per block in block-row-major order.
///
/// One thread handles one block and sums its pixels in row-major order, clamped to the frame.
/// A thread past the last block sums the last block and drops it, so the plane descriptor loads
/// ahead of any branch. `blksize` is at least 1, and `inverse_pixels_bits` holds the bits of
/// `1 / blksize²`.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn mc_block_means(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] blksize: u32,
    #[spirv(spec_constant(id = 3))] step: u32,
    #[spirv(spec_constant(id = 4))] blocks_x: u32,
    #[spirv(spec_constant(id = 5))] blocks_y: u32,
    #[spirv(spec_constant(id = 6))] inverse_pixels_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
) {
    let block = global_id.x;
    let blocks = blocks_x * blocks_y;
    let read_block = block.min(blocks - 1);
    let origin_x = (read_block % blocks_x) * step;
    let origin_y = (read_block / blocks_x) * step;
    let inverse_pixels = f32::from_bits(inverse_pixels_bits);
    let last_x = width - 1;
    let last_y = height - 1;
    let mut total = 0.0_f32;
    let mut pixel_y = 0;

    loop {
        let source_y = (origin_y + pixel_y).min(last_y);
        let row_base = source_y * width;
        let mut pixel_x = 0;

        loop {
            let source_x = (origin_x + pixel_x).min(last_x);
            total += read_unchecked(plane, row_base + source_x);
            pixel_x += 1;

            if pixel_x >= blksize {
                break;
            }
        }

        pixel_y += 1;

        if pixel_y >= blksize {
            break;
        }
    }

    if block >= blocks {
        return;
    }

    write_unchecked(out, block, total * inverse_pixels);
}
