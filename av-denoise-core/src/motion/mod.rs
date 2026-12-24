pub(crate) mod block_match;
pub(crate) mod chroma_map;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod compensate;
mod context;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod flow;
pub(crate) mod global;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod luma_ring;
pub(crate) mod pass;
pub(crate) mod pyramid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod shared;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::block_match::coarse_level;
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use self::chroma_map::FieldLayout;
pub(crate) use self::chroma_map::Subsampling;
pub(crate) use self::context::{MotionCtx, confidence_byte_offset, neighbour_idx_for_k};
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use self::global::HIGH_PASS_RADIUS;
pub use self::global::{AFFINE_WORDS, FIT_LANES, FIT_THREADS, MODEL_WORDS, compose_gaps};
#[cfg(any(test, feature = "bench-api"))]
pub use self::global::{
    FIT_INLIER_CAP,
    FIT_STAGE_GATE,
    FIT_STAGE_POLISH,
    FIT_STAGE_SCORE,
    FIT_STAGE_SOLVE,
    FIT_STAGE_WEIGH,
};
pub(crate) use self::global::{PRODUCER_BLKSIZE, PRODUCER_STEP};
pub use self::pyramid::MAX_PYRAMID_LEVELS;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::pyramid::level_dims;
pub(crate) use self::pyramid::pyramid_pixels_per_frame;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuError, KernelEntry};

/// The side of the square workgroup every motion image kernel runs.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) const IMAGE_TILE: u32 = 16;

/// The workgroups that cover a `width` by `height` image one [IMAGE_TILE] square each.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn image_groups(width: u32, height: u32) -> [u32; 3] {
    let groups_x = width.div_ceil(IMAGE_TILE);
    let groups_y = height.div_ceil(IMAGE_TILE);

    [groups_x, groups_y, 1]
}

/// The value of each of `kernel`'s spec ids, taken from `values` by id.
///
/// An entry that never reads a spec constant has it stripped, so its ids may skip some values.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn spec_values(kernel: &KernelEntry, values: &[u32]) -> Vec<u32> {
    kernel.spec_ids.iter().map(|id| values[*id as usize]).collect()
}

/// Fails with a frame slot mismatch of `kernel` unless `slot` is one of a ring's `frame_count`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn check_frame_slot(kernel: &KernelEntry, slot: u32, frame_count: u32) -> Result<(), GpuError> {
    if slot < frame_count {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what: "frame slots",
        expected: slot as usize + 1,
        got: frame_count as usize,
    })
}
