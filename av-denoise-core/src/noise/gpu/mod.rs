pub(crate) mod colour;
pub(crate) mod colour_fit;
pub(crate) mod fold;
pub(crate) mod grain_autocov;
pub(crate) mod history;
pub(crate) mod select;
pub(crate) mod slot;
pub(crate) mod spatial;
pub(crate) mod spectrum;
pub(crate) mod temporal;
pub(crate) mod temporal_ring;

use crate::gpu::{BufferRange, GpuError};

/// The bytes of one `f32`, `u32` or `i32` word.
pub(crate) const WORD_BYTES: u64 = size_of::<f32>() as u64;

/// The size of one frame of an interleaved ring.
#[derive(Debug, Clone, Copy)]
pub struct FrameGeometry {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
}

/// Fails with a `what` mismatch of kernel `name` unless `range` holds at least `bytes`.
pub(crate) fn check_bytes(
    name: &'static str,
    what: &'static str,
    bytes: u64,
    range: BufferRange<'_>,
) -> Result<(), GpuError> {
    if range.bytes >= bytes {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name,
        what,
        expected: bytes as usize,
        got: range.bytes as usize,
    })
}
