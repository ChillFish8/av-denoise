use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::helpers::{read_line, read_neighbour, scaled_sum_sq};
use crate::helpers::write_unchecked;
use crate::sized::sized_entries;

/// Push constants for the `nlm_distance` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct DistanceParams {
    /// The ring slot both pixels are read from.
    pub frame_t: u32,
    /// The search offset's column.
    pub q_x: i32,
    /// The search offset's row.
    pub q_y: i32,
}

/// Whether the pixel at `x`, `y` lies inside a `width` by `height` frame.
#[inline(always)]
fn inside(x: i32, y: i32, width: u32, height: u32) -> bool {
    (x >= 0) & (x < width as i32) & (y >= 0) & (y < height as i32)
}

/// Writes the channel-scaled squared distance between each pixel and its neighbour at the offset.
///
/// `frames` is the input ring or the reference ring. Neighbours past the frame read clamped
/// pixels.
#[inline(always)]
fn nlm_distance<const CH: u32>(
    global_id: UVec3,
    params: &DistanceParams,
    width: u32,
    height: u32,
    frames: &[f32],
    dist: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    if (x >= width) | (y >= height) {
        return;
    }

    let centre = read_line::<CH>(frames, x, y, params.frame_t, width, height);

    let neighbour_x = x as i32 + params.q_x;
    let neighbour_y = y as i32 + params.q_y;
    let interior = inside(neighbour_x, neighbour_y, width, height);
    let neighbour = read_neighbour::<CH>(
        frames,
        neighbour_x,
        neighbour_y,
        params.frame_t,
        interior,
        width,
        height,
    );

    let diff = centre - neighbour;
    let distance = scaled_sum_sq::<CH>(diff);
    let pixel = y * width + x;
    write_unchecked(dist, pixel, distance);
}

sized_entries!(
    nlm_distance(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(push_constant)] params: &DistanceParams,
        #[spirv(spec_constant(id = 0))] width: u32,
        #[spirv(spec_constant(id = 1))] height: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frames: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dist: &mut [f32],
    ),
    [(c1, (32, 8), 1), (c2, (32, 8), 2)],
);

/// Push constants for the `nlm_distance_pair` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct DistancePairParams {
    /// The ring slot of the frame being denoised.
    pub frame_t: u32,
    /// The ring slot of the forward neighbour frame.
    pub frame_fwd: u32,
    /// The ring slot of the backward neighbour frame.
    pub frame_bwd: u32,
    /// The search offset's column.
    pub q_x: i32,
    /// The search offset's row.
    pub q_y: i32,
}

/// Writes each pixel's squared distances to its forward and backward neighbours in one pass.
///
/// The forward distance compares `frame_t` at the pixel with `frame_fwd` at the pixel plus the
/// offset. The backward one compares `frame_bwd` at the pixel with `frame_t` at the pixel plus the
/// offset, which is the backward neighbour's distance seen from its own position.
#[inline(always)]
fn nlm_distance_pair<const CH: u32>(
    global_id: UVec3,
    params: &DistancePairParams,
    width: u32,
    height: u32,
    frames: &[f32],
    dist_fwd: &mut [f32],
    dist_bwd: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    if (x >= width) | (y >= height) {
        return;
    }

    let fwd_centre = read_line::<CH>(frames, x, y, params.frame_t, width, height);
    let bwd_centre = read_line::<CH>(frames, x, y, params.frame_bwd, width, height);

    let neighbour_x = x as i32 + params.q_x;
    let neighbour_y = y as i32 + params.q_y;
    let interior = inside(neighbour_x, neighbour_y, width, height);
    let fwd_neighbour = read_neighbour::<CH>(
        frames,
        neighbour_x,
        neighbour_y,
        params.frame_fwd,
        interior,
        width,
        height,
    );
    let bwd_neighbour = read_neighbour::<CH>(
        frames,
        neighbour_x,
        neighbour_y,
        params.frame_t,
        interior,
        width,
        height,
    );

    let pixel = y * width + x;

    let fwd_diff = fwd_centre - fwd_neighbour;
    let fwd_distance = scaled_sum_sq::<CH>(fwd_diff);
    write_unchecked(dist_fwd, pixel, fwd_distance);

    let bwd_diff = bwd_centre - bwd_neighbour;
    let bwd_distance = scaled_sum_sq::<CH>(bwd_diff);
    write_unchecked(dist_bwd, pixel, bwd_distance);
}

sized_entries!(
    nlm_distance_pair(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(push_constant)] params: &DistancePairParams,
        #[spirv(spec_constant(id = 0))] width: u32,
        #[spirv(spec_constant(id = 1))] height: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frames: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dist_fwd: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] dist_bwd: &mut [f32],
    ),
    [(c1, (32, 8), 1), (c2, (32, 8), 2)],
);
