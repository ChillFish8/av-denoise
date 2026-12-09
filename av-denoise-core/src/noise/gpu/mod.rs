pub(crate) mod spatial;

use crate::gpu::{GpuError, KernelEntry};

/// The size of one frame of an interleaved ring.
#[derive(Debug, Clone, Copy)]
pub struct FrameGeometry {
    pub width: u32,
    pub height: u32,
}

/// Fails unless `channels` is one or two, the only counts the noise kernels handle.
fn check_channels(kernel: &KernelEntry, channels: u32) -> Result<(), GpuError> {
    if (1..=2).contains(&channels) {
        return Ok(());
    }

    Err(GpuError::ChannelCount {
        name: kernel.name,
        channels,
    })
}
