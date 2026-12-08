use std::time::Duration;

use crate::gpu::client::Backend;
use crate::gpu::{GpuClient, GpuError};

impl GpuClient {
    /// Runs `work` and returns its result with the time between two GPU timestamps around it.
    ///
    /// Every command queued before the call finishes before the first stamp. The time covers every
    /// command queued during `work`, including those from other threads, and any time the GPU sits
    /// idle while `work` blocks the host, such as during a read.
    ///
    /// Profiles on different threads take turns, and a profile inside another on the same thread
    /// fails with [GpuError::NestedProfile](crate::gpu::GpuError::NestedProfile). `work` must not
    /// wait on another thread that calls `profile`, as that thread blocks until this profile ends.
    pub fn profile<R>(
        &self,
        work: impl FnOnce(&GpuClient) -> Result<R, GpuError>,
    ) -> Result<(R, Duration), GpuError> {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let timer = vulkan.start_timer()?;
                let result = work(self)?;
                let elapsed = timer.stop()?;
                Ok((result, elapsed))
            },
        }
    }
}
