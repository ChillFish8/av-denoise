use std::time::Duration;

use crate::gpu::client::Backend;
use crate::gpu::{GpuClient, GpuError};

impl GpuClient {
    /// Runs `work` and returns its result with the time between two GPU timestamps around it.
    ///
    /// Every command queued before the call finishes before the first stamp. The time covers every
    /// command queued during `work`, including those from other threads, and any time the GPU sits
    /// idle while `work` blocks the host, such as during a read. A Metal device without timestamps
    /// measures the host time between waits for the GPU before and after `work` instead.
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
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let timer = metal.start_timer()?;
                let result = work(self)?;
                let elapsed = timer.stop()?;
                Ok((result, elapsed))
            },
        }
    }
}

/// The time from `start` to `end`, or `None` when the stamps cannot be trusted.
///
/// A stamp of zero or `u64::MAX` was never written, as Metal writes `u64::MAX` for a sample it
/// could not take. An end before its start is also rejected. Each tick lasts `period`
/// nanoseconds.
#[cfg_attr(
    not(any(test, feature = "metal")),
    expect(dead_code, reason = "used by Metal timing and tests")
)]
pub(crate) fn checked_elapsed(start: u64, end: u64, period: f32) -> Option<Duration> {
    let unwritten = |stamp: u64| stamp == 0 || stamp == u64::MAX;
    if unwritten(start) || unwritten(end) || end < start {
        return None;
    }

    let nanos = (end - start) as f64 * f64::from(period);
    let rounded = nanos.round() as u64;
    let elapsed = Duration::from_nanos(rounded);
    Some(elapsed)
}
