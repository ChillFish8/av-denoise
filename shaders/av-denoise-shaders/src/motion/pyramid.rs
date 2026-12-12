use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{ffma, read_unchecked, sclamp, sync_cube, write_unchecked};

/// The side of one square workgroup of the box and high-pass filters.
const BOX_TILE_SIDE: u32 = 16;

/// The largest box radius staged in shared memory.
const MAX_BOX_RADIUS: u32 = 8;

/// The padded span of one shared box tile along the filter axis.
const BOX_TILE_SPAN: u32 = BOX_TILE_SIDE + 2 * MAX_BOX_RADIUS;

/// The elements of one shared box tile.
const BOX_TILE_AREA: usize = (BOX_TILE_SIDE * BOX_TILE_SPAN) as usize;

/// Push constants for [mc_extract_luma].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ExtractLumaParams {
    /// The frame slot of `src` to read.
    pub src_frame: u32,
}

/// Copies lane 0 of a packed frame into a flat luma array, which becomes level 0 of the pyramid.
///
/// `src` holds `channels` interleaved samples per pixel.
#[spirv(compute(threads(16, 16)))]
pub fn mc_extract_luma(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ExtractLumaParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;

    if (x >= width) | (y >= height) {
        return;
    }

    let src_pixel = (params.src_frame * height + y) * width + x;
    let sample = read_unchecked(src, src_pixel * channels);

    let dst_pixel = y * width + x;
    write_unchecked(dst, dst_pixel, sample);
}

/// Builds the next pyramid level by averaging each 2x2 group of luma pixels.
///
/// `src` and `dst` are the frame's slots on the two levels. An odd last row or column repeats its
/// edge pixel.
#[spirv(compute(threads(16, 16)))]
pub fn mc_downscale(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] src_width: u32,
    #[spirv(spec_constant(id = 1))] src_height: u32,
    #[spirv(spec_constant(id = 2))] dst_width: u32,
    #[spirv(spec_constant(id = 3))] dst_height: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;

    if (x >= dst_width) | (y >= dst_height) {
        return;
    }

    let src_x = x * 2;
    let src_y = y * 2;
    let src_x1 = if src_x + 1 < src_width { src_x + 1 } else { src_x };
    let src_y1 = if src_y + 1 < src_height { src_y + 1 } else { src_y };

    let top_row = src_y * src_width;
    let bottom_row = src_y1 * src_width;
    let top_left = read_unchecked(src, top_row + src_x);
    let top_right = read_unchecked(src, top_row + src_x1);
    let bottom_left = read_unchecked(src, bottom_row + src_x);
    let bottom_right = read_unchecked(src, bottom_row + src_x1);

    let total = top_left + top_right + bottom_left + bottom_right;
    let average = total * 0.25;
    write_unchecked(dst, y * dst_width + x, average);
}

/// Averages each pixel with its row neighbours up to `radius` either side, clamped to the frame.
///
/// The taps are summed left to right, so the result is the same on every run. `inverse_taps_bits`
/// holds the bits of `1 / (2 * radius + 1)`.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
pub fn mc_box_rows(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] radius: u32,
    #[spirv(spec_constant(id = 3))] inverse_taps_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; BOX_TILE_AREA],
) {
    let x = global_id.x;
    let y = global_id.y;
    let taps = 2 * radius + 1;
    let inverse_taps = f32::from_bits(inverse_taps_bits);
    let last_x = width as i32 - 1;
    let last_y = height as i32 - 1;

    if radius <= MAX_BOX_RADIUS {
        let local_x = local_id.x;
        let local_y = local_id.y;
        let tile_width = BOX_TILE_SIDE + 2 * radius;
        let clamped_y = sclamp(y as i32, 0, last_y) as u32;
        let source_row = clamped_y * width;
        let tile_row = local_y * BOX_TILE_SPAN;
        let tile_x0 = (workgroup_id.x * BOX_TILE_SIDE) as i32 - radius as i32;

        let first_x = sclamp(tile_x0 + local_x as i32, 0, last_x) as u32;
        let first_sample = read_unchecked(src, source_row + first_x);
        write_unchecked(tile, tile_row + local_x, first_sample);

        let second_col = local_x + BOX_TILE_SIDE;
        if second_col < tile_width {
            let second_x = sclamp(tile_x0 + second_col as i32, 0, last_x) as u32;
            let second_sample = read_unchecked(src, source_row + second_x);
            write_unchecked(tile, tile_row + second_col, second_sample);
        }

        sync_cube();

        if (x < width) & (y < height) {
            let mut total = 0.0_f32;
            let mut tap = 0;

            loop {
                total += read_unchecked(tile, tile_row + local_x + tap);
                tap += 1;

                if tap >= taps {
                    break;
                }
            }

            write_unchecked(dst, y * width + x, total * inverse_taps);
        }
    } else if (x < width) & (y < height) {
        let row_base = y * width;
        let first_x = x as i32 - radius as i32;
        let mut total = 0.0_f32;
        let mut tap = 0;

        loop {
            let source_x = first_x + tap as i32;
            let clamped_x = sclamp(source_x, 0, last_x) as u32;
            total += read_unchecked(src, row_base + clamped_x);
            tap += 1;

            if tap >= taps {
                break;
            }
        }

        write_unchecked(dst, row_base + x, total * inverse_taps);
    }
}

/// Writes `src` minus its local mean, the box `radius` either side on both axes, to `dst`.
///
/// `rows` holds `src` already averaged along each row by [mc_box_rows]. Taps are summed top to
/// bottom and clamped to the frame. `inverse_taps_bits` holds the bits of `1 / (2 * radius + 1)`.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
pub fn mc_high_pass_cols(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] radius: u32,
    #[spirv(spec_constant(id = 3))] inverse_taps_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] rows: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] dst: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; BOX_TILE_AREA],
) {
    let x = global_id.x;
    let y = global_id.y;
    let taps = 2 * radius + 1;
    let inverse_taps = f32::from_bits(inverse_taps_bits);
    let last_x = width as i32 - 1;
    let last_y = height as i32 - 1;

    if radius <= MAX_BOX_RADIUS {
        let local_x = local_id.x;
        let local_y = local_id.y;
        let tile_height = BOX_TILE_SIDE + 2 * radius;
        let clamped_x = sclamp(x as i32, 0, last_x) as u32;
        let tile_y0 = (workgroup_id.y * BOX_TILE_SIDE) as i32 - radius as i32;

        let first_y = sclamp(tile_y0 + local_y as i32, 0, last_y) as u32;
        let first_sample = read_unchecked(rows, first_y * width + clamped_x);
        write_unchecked(tile, local_y * BOX_TILE_SIDE + local_x, first_sample);

        let second_row = local_y + BOX_TILE_SIDE;
        if second_row < tile_height {
            let second_y = sclamp(tile_y0 + second_row as i32, 0, last_y) as u32;
            let second_sample = read_unchecked(rows, second_y * width + clamped_x);
            write_unchecked(tile, second_row * BOX_TILE_SIDE + local_x, second_sample);
        }

        sync_cube();

        if (x < width) & (y < height) {
            let mut total = 0.0_f32;
            let mut tap = 0;

            loop {
                total += read_unchecked(tile, (local_y + tap) * BOX_TILE_SIDE + local_x);
                tap += 1;

                if tap >= taps {
                    break;
                }
            }

            let index = y * width + x;
            let sample = read_unchecked(src, index);
            let high_passed = ffma(-total, inverse_taps, sample);
            write_unchecked(dst, index, high_passed);
        }
    } else if (x < width) & (y < height) {
        let first_y = y as i32 - radius as i32;
        let mut total = 0.0_f32;
        let mut tap = 0;

        loop {
            let source_y = first_y + tap as i32;
            let clamped_y = sclamp(source_y, 0, last_y) as u32;
            total += read_unchecked(rows, clamped_y * width + x);
            tap += 1;

            if tap >= taps {
                break;
            }
        }

        let index = y * width + x;
        let sample = read_unchecked(src, index);
        let high_passed = ffma(-total, inverse_taps, sample);
        write_unchecked(dst, index, high_passed);
    }
}
