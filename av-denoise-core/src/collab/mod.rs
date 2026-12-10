pub mod geometry;
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(not(test), expect(dead_code, reason = "only the tests pick collab entries"))]
pub(crate) mod gpu;
pub mod kernels;

// The tests run against a real GPU runtime, so they need a wgpu-backed feature.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

use cubecl::prelude::*;
use cubecl::server::Handle;

use self::geometry::cell_map_len;
use crate::tune::DeviceLimits;

/// Side length of a collaborative patch in pixels.
pub const PATCH_SIZE: u32 = 8;
pub const PATCH_AREA: u32 = PATCH_SIZE * PATCH_SIZE;
/// Stride of the reference-patch grid.
pub const STEP: u32 = 4;
/// Hard ceiling on the group size.
///
/// A power of two, sized so a stack of 8x8 f32 patches stays small in shared memory.
pub const MAX_K: u32 = 8;
/// Hard ceiling on a cross-frame denoiser's temporal radius.
///
/// The widest cross-frame accumulator holds `2 * MAX_TEMPORAL_RADIUS + 1` frames, which bounds how
/// many passes can write into one pixel before it is read back.
pub const MAX_TEMPORAL_RADIUS: u32 = 8;

/// The group count every split search runs.
pub(crate) const SEARCH_GROUPS: u32 = 8;

/// Whether `client` only runs the fused kernel's uniform walk.
///
/// The fused kernel's searches are group-scoped. Eight lanes share one reference patch and finish
/// each distance with a shuffle across just those eight. CUDA lowers each shuffle to a
/// `__shfl_*_sync` over the whole 32-lane warp, which on Volta and later waits for every lane it
/// names. A group that leaves the clipped walk early never releases the ones still in it, so the
/// warp deadlocks. The wgpu and HIP backends reconverge on their own and run either walk.
pub fn needs_warp_uniform_search(client: &Client) -> bool {
    client.name() == "cuda"
}

/// Whether `client` can store f16 in buffers and compute with it, which the f16 search needs.
pub fn supports_f16_search(client: &Client) -> bool {
    let limits = DeviceLimits::from_client(client);
    limits.supports_f16_search()
}

/// A noise map for a `width` by `height` frame with no value in any cell.
pub fn nan_cell_map(client: &Client, width: u32, height: u32) -> Handle {
    let len = cell_map_len(width, height);
    let cells = vec![f32::NAN; len];
    let bytes = f32::as_bytes(&cells);

    client.create_from_slice(bytes)
}

/// Frames per volume in a cross-frame group at `temporal_radius`, which is at least 1.
///
/// A group holds `MAX_K` patches as `MAX_K / grid_frames` volumes. Panics when `temporal_radius`
/// is 0.
pub fn grid_frames(temporal_radius: u32) -> u32 {
    assert!(
        temporal_radius >= 1,
        "a cross-frame group needs a temporal radius of at least 1"
    );

    if temporal_radius == 1 { 2 } else { 4 }
}
