use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, Once, PoisonError};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use wgpu_hal::metal::{Device, QuerySet};
use wgpu_hal::{CommandEncoder as _, Device as _, PassTimestampWrites, Queue as _};
use wgpu_types::{QuerySetDescriptor, QueryType};

use super::memory::MetalMemory;
use super::pipeline::Binding;
use super::{Core, MetalBackend, backend_error, lock};
use crate::gpu::GpuError;
use crate::gpu::shader_index::COPY_WORDS;
use crate::gpu::timing::checked_elapsed;

/// The queries one profile writes, its start and its end.
const QUERIES: u32 = 2;

/// Bytes one resolved timestamp takes.
const STAMP_BYTES: u64 = 8;

/// The timestamp queries profiles share, made on first use.
///
/// Profiles on different threads take turns on the queries. A profile started inside another on
/// the same thread fails rather than waiting on itself.
pub(super) struct Timestamps {
    turn: Mutex<Option<StampSet>>,
    /// The thread running a profile, if one is.
    owner: Mutex<Option<ThreadId>>,
    unsupported_logged: Once,
    unwritten_logged: Once,
    /// Profiles timed by GPU stamps rather than the host clock.
    gpu_profiles: AtomicU64,
}

/// The timestamps a stamp pass writes.
pub(super) struct StampWrite<'a> {
    pub writes: PassTimestampWrites<'a, QuerySet>,
    /// Whether the pass waits on the GPU for everything recorded before it.
    pub after_queued: bool,
}

/// The query set a profile writes and the buffer its stamps resolve into.
struct StampSet {
    queries: QuerySet,
    resolved: MetalMemory,
}

impl Timestamps {
    pub fn new() -> Timestamps {
        Timestamps {
            turn: Mutex::new(None),
            owner: Mutex::new(None),
            unsupported_logged: Once::new(),
            unwritten_logged: Once::new(),
            gpu_profiles: AtomicU64::new(0),
        }
    }

    /// Destroys the query set and its buffer. The device must be idle.
    pub fn destroy(&mut self, device: &Device) {
        let turn = self.turn.get_mut();
        let turn = turn.unwrap_or_else(PoisonError::into_inner);

        if let Some(set) = turn.take() {
            // SAFETY: the device is idle, so no submission still writes to the set.
            unsafe { device.destroy_query_set(set.queries) };
        }
    }
}

/// A running profile. It holds the query set until it stops or drops.
///
/// Without a query set the profile times the host instead.
pub(crate) struct MetalTimer<'a> {
    core: &'a Core,
    /// When the GPU went idle before the work, on the host clock.
    host_start: Instant,
    turn: MutexGuard<'a, Option<StampSet>>,
}

impl MetalBackend {
    /// Starts a profile once every queued command has finished.
    ///
    /// A device without timestamps times the host instead, logging that once.
    pub(crate) fn start_timer(&self) -> Result<MetalTimer<'_>, GpuError> {
        let core = &*self.core;

        let current = thread::current().id();
        {
            let owner = lock(&core.timestamps.owner);
            if *owner == Some(current) {
                return Err(GpuError::NestedProfile);
            }
        }

        let mut turn = lock(&core.timestamps.turn);
        if core.device.timestamps && turn.is_none() {
            let set = core.create_stamp_set()?;
            *turn = Some(set);
        }

        {
            let mut owner = lock(&core.timestamps.owner);
            *owner = Some(current);
        }

        let mut timer = MetalTimer {
            core,
            host_start: Instant::now(),
            turn,
        };

        core.sync()?;
        timer.host_start = Instant::now();

        let Some(set) = timer.turn.as_ref() else {
            core.timestamps.unsupported_logged.call_once(|| {
                tracing::info!("the Metal device has no GPU timestamps, profiles time the host instead");
            });
            return Ok(timer);
        };

        core.record_stamp(set, Some(0), None)?;
        Ok(timer)
    }

    /// Starts a non-blocking GPU timestamp span.
    pub(crate) fn begin_async_span(&self) -> Result<Option<MetalAsyncSpan>, GpuError> {
        if !self.core.device.timestamps {
            return Err(GpuError::TimestampsUnsupported);
        }

        Ok(None)
    }

    /// Whether the device writes GPU timestamps.
    #[cfg(test)]
    pub(crate) fn has_timestamps(&self) -> bool {
        self.core.device.timestamps
    }

    /// Profiles timed by GPU stamps rather than the host clock.
    #[cfg(test)]
    pub(crate) fn gpu_profiles(&self) -> u64 {
        self.core.timestamps.gpu_profiles.load(Ordering::Relaxed)
    }
}

impl MetalTimer<'_> {
    /// Waits for every command queued since the start and returns the time it took.
    ///
    /// Stamps the GPU did not write fall back to the host time, logging that once.
    pub(crate) fn stop(self) -> Result<Duration, GpuError> {
        let core = self.core;

        let Some(set) = self.turn.as_ref() else {
            core.sync()?;
            return Ok(self.host_start.elapsed());
        };

        core.record_stamp(set, None, Some(1))?;

        let value = {
            let mut state = lock(&core.state);
            core.record_blit(&mut state, |encoder| {
                let stride = NonZeroU64::new(STAMP_BYTES).unwrap_or(NonZeroU64::MIN);
                // SAFETY: the encoder is recording with no pass open, and the buffer holds one
                // stamp per query.
                unsafe { encoder.copy_query_results(&set.queries, 0..QUERIES, &set.resolved.hal, 0, stride) };
            })?;
            core.flush(&mut state)?
        };

        core.wait(value)?;
        let host_elapsed = self.host_start.elapsed();
        core.reclaim()?;

        let mut stamps = [0_u64; QUERIES as usize];
        let stamp_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut stamps);
        // SAFETY: the submission that resolved the stamps has finished, and the buffer holds them.
        unsafe { set.resolved.copy_to(stamp_bytes) };

        // SAFETY: the queue is live.
        let period = unsafe { core.device.queue.get_timestamp_period() };
        let checked = checked_elapsed(stamps[0], stamps[1], period);
        if let Some(elapsed) = checked {
            core.timestamps.gpu_profiles.fetch_add(1, Ordering::Relaxed);
            return Ok(elapsed);
        }

        core.timestamps.unwritten_logged.call_once(|| {
            tracing::warn!("the Metal device wrote no usable timestamps, profiles time the host instead");
        });
        Ok(host_elapsed)
    }
}

/// Placeholder async timestamp span for Metal.
pub(crate) struct MetalAsyncSpan;

impl MetalAsyncSpan {
    pub(crate) fn end(self) -> Result<MetalPendingSpan, GpuError> {
        Ok(MetalPendingSpan)
    }
}

/// Placeholder pending timestamp span for Metal.
pub(crate) struct MetalPendingSpan;

impl MetalPendingSpan {
    pub(crate) fn try_finish(&mut self) -> Result<Option<Duration>, GpuError> {
        Ok(Some(Duration::ZERO))
    }

    pub(crate) fn finish(self) -> Result<Duration, GpuError> {
        Ok(Duration::ZERO)
    }
}

impl Drop for MetalTimer<'_> {
    fn drop(&mut self) {
        let mut owner = lock(&self.core.timestamps.owner);
        *owner = None;
    }
}

impl Core {
    fn create_stamp_set(&self) -> Result<StampSet, GpuError> {
        let device = &self.device.device;
        let set_info = QuerySetDescriptor {
            label: Some("profile"),
            ty: QueryType::Timestamp,
            count: QUERIES,
        };
        // SAFETY: the descriptor is valid for this device.
        let created = unsafe { device.create_query_set(&set_info) };
        let queries = created.map_err(|error| backend_error("create a timestamp query set", error))?;

        let resolved_bytes = STAMP_BYTES * u64::from(QUERIES);
        let created = MetalMemory::new(&self.device.raw, resolved_bytes);
        let resolved = match created {
            Ok(resolved) => resolved,
            Err(error) => {
                // SAFETY: nothing has used the set.
                unsafe { device.destroy_query_set(queries) };
                return Err(error);
            },
        };

        Ok(StampSet { queries, resolved })
    }

    /// Records a pass of its own that writes the stamps it is given at its start and end.
    ///
    /// The pass runs `copy_words` over zero words on one workgroup, so it is never empty and
    /// writes nothing. An end stamp's pass waits on the GPU for everything recorded before it.
    fn record_stamp(&self, set: &StampSet, start: Option<u32>, end: Option<u32>) -> Result<(), GpuError> {
        let writes = PassTimestampWrites {
            query_set: &set.queries,
            beginning_of_pass_write_index: start,
            end_of_pass_write_index: end,
        };
        let stamp = StampWrite {
            writes,
            after_queued: end.is_some(),
        };
        let push = [0_u32, COPY_WORDS.workgroup[0]];
        let push_bytes = bytemuck::cast_slice(&push);
        let resolved = Binding {
            buffer: &set.resolved.hal,
            offset: 0,
            bytes: set.resolved.length,
        };
        let bindings = [resolved, resolved];

        self.dispatch(&COPY_WORDS, &[], push_bytes, &bindings, [1, 1, 1], Some(stamp))
    }
}
