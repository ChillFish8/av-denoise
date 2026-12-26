use std::time::Duration;

use crate::client::Backend;
#[cfg(feature = "metal")]
use crate::metal::{MetalAsyncSpan, MetalPendingSpan};
#[cfg(feature = "vulkan")]
use crate::vulkan::{VulkanAsyncSpan, VulkanPendingSpan};
use crate::{GpuClient, GpuError};

/// An active non-blocking GPU timestamp span.
pub struct AsyncSpan {
    inner: AsyncSpanInner,
}

enum AsyncSpanInner {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanAsyncSpan),
    #[cfg(feature = "metal")]
    Metal(MetalAsyncSpan),
}

impl AsyncSpan {
    /// Ends the span without flushing or waiting and returns a [PendingSpan].
    pub fn end(self) -> Result<PendingSpan, GpuError> {
        let inner = match self.inner {
            #[cfg(feature = "vulkan")]
            AsyncSpanInner::Vulkan(span) => PendingSpanInner::Vulkan(span.end()?),
            #[cfg(feature = "metal")]
            AsyncSpanInner::Metal(span) => PendingSpanInner::Metal(span.end()?),
        };

        Ok(PendingSpan { inner })
    }
}

/// An ended non-blocking GPU timestamp span waiting for GPU completion.
pub struct PendingSpan {
    inner: PendingSpanInner,
}

enum PendingSpanInner {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanPendingSpan),
    #[cfg(feature = "metal")]
    Metal(MetalPendingSpan),
}

impl PendingSpan {
    /// Returns the measured duration once the GPU finishes, without blocking.
    pub fn try_finish(&mut self) -> Result<Option<Duration>, GpuError> {
        match &mut self.inner {
            #[cfg(feature = "vulkan")]
            PendingSpanInner::Vulkan(span) => span.try_finish(),
            #[cfg(feature = "metal")]
            PendingSpanInner::Metal(span) => span.try_finish(),
        }
    }

    /// Flushes if needed, waits for the GPU, and returns the measured duration.
    pub fn finish(self) -> Result<Duration, GpuError> {
        match self.inner {
            #[cfg(feature = "vulkan")]
            PendingSpanInner::Vulkan(span) => span.finish(),
            #[cfg(feature = "metal")]
            PendingSpanInner::Metal(span) => span.finish(),
        }
    }
}

impl GpuClient {
    /// Starts a non-blocking GPU timestamp span, or returns `None` when every slot is busy.
    pub fn begin_async_span(&self) -> Result<Option<AsyncSpan>, GpuError> {
        let inner = match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.begin_async_span()?.map(AsyncSpanInner::Vulkan),
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => metal.begin_async_span()?.map(AsyncSpanInner::Metal),
        };

        Ok(inner.map(|inner| AsyncSpan { inner }))
    }

    /// Runs `work` and returns its result with the time between two GPU timestamps around it.
    ///
    /// Every command queued before the call finishes before the first stamp. The time covers every
    /// command queued during `work`, including those from other threads, and any time the GPU sits
    /// idle while `work` blocks the host, such as during a read. A Metal device without timestamps
    /// measures the host time between waits for the GPU before and after `work` instead.
    ///
    /// Profiles on different threads take turns, and a profile inside another on the same thread
    /// fails with [GpuError::NestedProfile](crate::GpuError::NestedProfile). `work` must not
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

fn is_unwritten_stamp(stamp: u64) -> bool {
    stamp == 0 || stamp == u64::MAX
}

/// The time from `start` to `end`, or `None` when the stamps cannot be trusted.
///
/// A stamp of zero or `u64::MAX` was never written, as Metal writes `u64::MAX` for a sample it
/// could not take. An end before its start is also rejected. Each tick lasts `period`
/// nanoseconds.
pub fn checked_elapsed(start: u64, end: u64, period: f32) -> Option<Duration> {
    if is_unwritten_stamp(start) || is_unwritten_stamp(end) || end < start {
        return None;
    }

    let nanos = (end - start) as f64 * f64::from(period);
    let rounded = nanos.round() as u64;
    let elapsed = Duration::from_nanos(rounded);
    Some(elapsed)
}
