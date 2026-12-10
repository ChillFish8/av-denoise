pub(crate) mod clear;
pub(crate) mod gather;
pub(crate) mod guide;
pub(crate) mod plane;
pub(crate) mod pool;
pub(crate) mod search;
pub(crate) mod seed;
pub(crate) mod stats;

use super::check_frame_slot;
use crate::gpu::{GpuBuffer, GpuError, KernelEntry};
use crate::motion::pass::ring::RingLayout;

/// The buffers of a motion pass ring and where each centre slot and lag sits in them.
pub(crate) struct PassRingBuffers<'a> {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    pub vectors: &'a GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    pub offsets: &'a GpuBuffer,
    /// Each fine block's match cost.
    pub costs: &'a GpuBuffer,
    /// The pair stats of each centre slot and lag.
    pub stats: &'a GpuBuffer,
    /// Where each centre slot and lag sits in the buffers.
    pub layout: &'a RingLayout,
}

/// Fails with a slot mismatch of `kernel` unless `centre_slot` is one of the ring's.
fn check_centre_slot(kernel: &KernelEntry, layout: &RingLayout, centre_slot: u32) -> Result<(), GpuError> {
    let depth = layout.depth();

    check_frame_slot(kernel, centre_slot, depth)
}

/// Fails with a slice mismatch of `kernel` unless `slice` is one of a centre's.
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
