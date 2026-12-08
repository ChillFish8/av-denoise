use crate::gpu::shaders::KernelEntry;
use crate::gpu::{GpuBuffer, GpuError};

/// One dispatch of a kernel, passed to [GpuClient::dispatch](crate::gpu::GpuClient::dispatch).
pub(crate) struct Launch<'a> {
    pub kernel: &'static KernelEntry,
    /// One value per spec id of the kernel, in ascending id order.
    pub spec: &'a [u32],
    /// The push constant bytes.
    pub push: &'a [u8],
    /// One buffer per binding, in binding order.
    pub bindings: &'a [&'a GpuBuffer],
    /// Workgroups on each axis.
    pub groups: [u32; 3],
}

/// Fails when a kernel's push constants do not fit the device's push constant space.
pub(crate) fn check_push_size(
    name: &'static str,
    push_bytes: u32,
    max_push_bytes: u32,
) -> Result<(), GpuError> {
    if push_bytes <= max_push_bytes {
        return Ok(());
    }

    Err(GpuError::PushTooLarge {
        name,
        bytes: push_bytes,
        limit: max_push_bytes,
    })
}
