#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod aggregate;
pub mod constants;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod entries;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod filter;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod fused;
pub mod geometry;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod search;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use self::aggregate::{CollabAccumulators, CollabFrame};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use self::constants::{CollabVariant, FilterTranspose};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use self::filter::CollabFilterLaunch;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use self::fused::CollabFusedLaunch;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use self::geometry::cell_map_len;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use self::search::CollabSearchLaunch;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::sites::SearchVariant;

/// Extension methods for launching collaborative denoising kernels on a [GpuClient].
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub trait CollabClientExt {
    fn run_collab_zero_accum(
        &self,
        accumulators: &CollabAccumulators,
        frame_offset: u32,
        pixels: u32,
        channels: u32,
    ) -> Result<(), GpuError>;

    fn run_collab_zero_wsum(
        &self,
        accumulators: &CollabAccumulators,
        frame_offset: u32,
        pixels: u32,
    ) -> Result<(), GpuError>;

    #[cfg(any(test, feature = "bench-api"))]
    fn run_collab_normalise(
        &self,
        accumulators: &CollabAccumulators,
        kaiser: &GpuBuffer,
        output: &GpuBuffer,
        frame_offset: u32,
        frame: CollabFrame,
    ) -> Result<(), GpuError>;

    fn run_collab_normalise_at(
        &self,
        accumulators: &CollabAccumulators,
        kaiser: &GpuBuffer,
        output: &GpuBuffer,
        frame_offset: u32,
        output_offset_elems: u32,
        frame: CollabFrame,
    ) -> Result<(), GpuError>;

    fn run_collab_fused(&self, launch: &CollabFusedLaunch, variant: CollabVariant) -> Result<(), GpuError>;

    fn run_collab_search(&self, launch: &CollabSearchLaunch, variant: SearchVariant) -> Result<(), GpuError>;

    #[cfg(any(test, feature = "bench-api"))]
    fn run_collab_filter(&self, launch: &CollabFilterLaunch, groups: u32) -> Result<(), GpuError>;

    fn run_collab_filter_with(
        &self,
        launch: &CollabFilterLaunch,
        groups: u32,
        transpose: FilterTranspose,
    ) -> Result<(), GpuError>;
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl CollabClientExt for GpuClient {
    fn run_collab_zero_accum(
        &self,
        accumulators: &CollabAccumulators,
        frame_offset: u32,
        pixels: u32,
        channels: u32,
    ) -> Result<(), GpuError> {
        aggregate::run_collab_zero_accum(self, accumulators, frame_offset, pixels, channels)
    }

    fn run_collab_zero_wsum(
        &self,
        accumulators: &CollabAccumulators,
        frame_offset: u32,
        pixels: u32,
    ) -> Result<(), GpuError> {
        aggregate::run_collab_zero_wsum(self, accumulators, frame_offset, pixels)
    }

    #[cfg(any(test, feature = "bench-api"))]
    fn run_collab_normalise(
        &self,
        accumulators: &CollabAccumulators,
        kaiser: &GpuBuffer,
        output: &GpuBuffer,
        frame_offset: u32,
        frame: CollabFrame,
    ) -> Result<(), GpuError> {
        aggregate::run_collab_normalise(self, accumulators, kaiser, output, frame_offset, frame)
    }

    fn run_collab_normalise_at(
        &self,
        accumulators: &CollabAccumulators,
        kaiser: &GpuBuffer,
        output: &GpuBuffer,
        frame_offset: u32,
        output_offset_elems: u32,
        frame: CollabFrame,
    ) -> Result<(), GpuError> {
        aggregate::run_collab_normalise_at(
            self,
            accumulators,
            kaiser,
            output,
            frame_offset,
            output_offset_elems,
            frame,
        )
    }

    fn run_collab_fused(&self, launch: &CollabFusedLaunch, variant: CollabVariant) -> Result<(), GpuError> {
        fused::run_collab_fused(self, launch, variant)
    }

    fn run_collab_search(&self, launch: &CollabSearchLaunch, variant: SearchVariant) -> Result<(), GpuError> {
        search::run_collab_search(self, launch, variant)
    }

    #[cfg(any(test, feature = "bench-api"))]
    fn run_collab_filter(&self, launch: &CollabFilterLaunch, groups: u32) -> Result<(), GpuError> {
        filter::run_collab_filter(self, launch, groups)
    }

    fn run_collab_filter_with(
        &self,
        launch: &CollabFilterLaunch,
        groups: u32,
        transpose: FilterTranspose,
    ) -> Result<(), GpuError> {
        filter::run_collab_filter_with(self, launch, groups, transpose)
    }
}

/// Side length of a collaborative patch in pixels.
pub const PATCH_SIZE: u32 = 8;
#[cfg(test)]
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

/// A noise map for a `width` by `height` frame with no value in any cell.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub fn nan_cell_map(client: &GpuClient, width: u32, height: u32) -> Result<GpuBuffer, GpuError> {
    let len = cell_map_len(width, height);
    let cells = vec![f32::NAN; len];

    client.upload(&cells)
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
