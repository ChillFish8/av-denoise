pub(crate) mod block_match;
pub(crate) mod chroma_map;
pub(crate) mod compensate;
pub(crate) mod compose;
pub(crate) mod fit;
pub(crate) mod luma_ring;
pub(crate) mod pass;
pub(crate) mod producer;
pub(crate) mod producer_kernels;
pub(crate) mod pyramid;
pub(crate) mod shared;
use crate::gpu::{GpuError, KernelEntry};

/// The side of the square workgroup every motion image kernel runs.
const IMAGE_TILE: u32 = 16;

/// The workgroups that cover a `width` by `height` image one [IMAGE_TILE] square each.
fn image_groups(width: u32, height: u32) -> [u32; 3] {
    let groups_x = width.div_ceil(IMAGE_TILE);
    let groups_y = height.div_ceil(IMAGE_TILE);

    [groups_x, groups_y, 1]
}

/// The value of each of `kernel`'s spec ids, taken from `values` by id.
///
/// An entry that never reads a spec constant has it stripped, so its ids may skip some values.
fn spec_values(kernel: &KernelEntry, values: &[u32]) -> Vec<u32> {
    kernel.spec_ids.iter().map(|id| values[*id as usize]).collect()
}

/// Fails with a frame slot mismatch of `kernel` unless `slot` is one of a ring's `frame_count`.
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
