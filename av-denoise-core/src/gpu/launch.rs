use crate::gpu::GpuBuffer;
use crate::gpu::shaders::KernelEntry;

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
