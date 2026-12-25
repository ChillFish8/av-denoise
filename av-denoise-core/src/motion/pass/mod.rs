#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod clear;
pub(crate) mod constants;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod cut;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod fine;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gather;
pub(crate) mod grid;
pub(crate) mod guide;
pub(crate) mod params;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod plane;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod pool;
pub(crate) mod ring;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod run;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod search;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod seed;
pub(crate) mod stats;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod unrelated;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use self::ring::RingLayout;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::check_frame_slot;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuError, KernelEntry};

/// The buffers of a motion pass ring and where each centre slot and lag sits in them.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct PassRingBuffers<'a> {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    pub vectors: &'a GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    pub offsets: &'a GpuBuffer,
    /// Each fine block's forward-backward confidence.
    pub confidence: &'a GpuBuffer,
    /// The pair stats of each centre slot and lag.
    pub stats: &'a GpuBuffer,
    /// Where each centre slot and lag sits in the buffers.
    pub layout: &'a RingLayout,
}

/// Fails with a slot mismatch of `kernel` unless `centre_slot` is one of the ring's.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn check_centre_slot(kernel: &KernelEntry, layout: &RingLayout, centre_slot: u32) -> Result<(), GpuError> {
    let depth = layout.depth();

    check_frame_slot(kernel, centre_slot, depth)
}

/// Fails with a lag mismatch of `kernel` unless `lag` is non-zero and within the ring's span.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn check_lag(kernel: &KernelEntry, layout: &RingLayout, lag: i32) -> Result<(), GpuError> {
    let span = layout.span();
    let reach = lag.unsigned_abs();
    if lag != 0 && reach <= span {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what: "frames a non-zero lag reaches within the ring",
        expected: span as usize,
        got: reach as usize,
    })
}

/// Fails with a block mismatch of `kernel` unless each ring slice holds `blocks` fine blocks.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn check_ring_blocks(kernel: &KernelEntry, layout: &RingLayout, blocks: u64) -> Result<(), GpuError> {
    let vector_stride = layout.vector_stride();
    let cost_stride = layout.cost_stride();
    let vector_room = u64::from(vector_stride) / 2;
    let cost_room = u64::from(cost_stride);
    let room = vector_room.min(cost_room);
    if room >= blocks {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what: "fine blocks per ring slice",
        expected: blocks as usize,
        got: room as usize,
    })
}

/// Fails with a slice mismatch of `kernel` unless `slice` is one of a centre's.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn check_slice(kernel: &KernelEntry, layout: &RingLayout, slice: u32) -> Result<(), GpuError> {
    let span = layout.span();
    if slice < span {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what: "ring slices",
        expected: slice as usize + 1,
        got: span as usize,
    })
}
