use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, Once};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLCounterDontSample,
    MTLCounterErrorValue,
    MTLCounterResultTimestamp,
    MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor,
    MTLDevice,
    MTLStorageMode,
};

use super::{Core, MetalBackend, backend_error, lock};
use crate::GpuError;
use crate::shaders::KernelEntry;
use crate::timing::checked_elapsed;

/// Minimal no-op compute kernel used to anchor Metal pass timestamps.
const STAMP_NOOP: KernelEntry = KernelEntry {
    name: "metal_stamp_noop",
    #[cfg(feature = "vulkan")]
    entry: "",
    #[cfg(feature = "vulkan")]
    spirv: &[],
    #[cfg(feature = "vulkan")]
    spirv_dict: None,
    msl_entry: "stamp_noop",
    msl: b"#include <metal_stdlib>\nusing namespace metal;\nkernel void stamp_noop() {}\n",
    msl_dict: None,
    spec_ids: &[],
    bindings: &[],
    writable_bindings: 0,
    push_bytes: 0,
    workgroup: [1, 1, 1],
    #[cfg(feature = "vulkan")]
    subgroup_size: None,
    needs_f16: false,
    source_hash: 0,
};

/// The queries one profile writes, its start and its end.
const QUERIES: usize = 2;

/// The timestamp counter buffer profiles share, made on first use.
///
/// Profiles on different threads take turns on the buffer. A profile started inside another on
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
    pub sample_buffer: &'a ProtocolObject<dyn MTLCounterSampleBuffer>,
    pub start: usize,
    pub end: usize,
    /// Whether the pass waits on the GPU for everything recorded before it.
    pub after_queued: bool,
}

/// The shared counter sample buffer a profile writes and resolves directly on the CPU.
struct StampSet {
    sample_buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
}

// SAFETY: `MTLCounterSampleBuffer` is thread-safe in Metal and guarded by `Timestamps::turn`.
unsafe impl Send for StampSet {}
// SAFETY: shared access is serialized by `Timestamps::turn`.
unsafe impl Sync for StampSet {}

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
}

/// A running profile. It holds the counter sample buffer until it stops or drops.
///
/// Without a counter sample buffer the profile times the host instead.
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

        core.record_stamp(set, 0, MTLCounterDontSample, false)?;
        Ok(timer)
    }

    /// Starts a non-blocking GPU timestamp span.
    pub(crate) fn begin_async_span(&self) -> Result<Option<MetalAsyncSpan>, GpuError> {
        if !self.core.device.timestamps {
            return Err(GpuError::TimestampsUnsupported);
        }

        Ok(None)
    }

    /// Profiles timed by GPU stamps rather than the host clock.
    #[cfg(any(test, feature = "test-support"))]
    pub fn gpu_profiles(&self) -> u64 {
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

        core.record_stamp(set, MTLCounterDontSample, 1, true)?;

        let value = {
            let mut state = lock(&core.state);
            core.flush(&mut state)?
        };

        core.wait(value)?;
        let host_elapsed = self.host_start.elapsed();
        core.reclaim()?;

        let elapsed = resolve_pair(&set.sample_buffer)
            .and_then(|stamps| checked_elapsed(stamps[0], stamps[1], core.device.timestamp_period));
        if let Some(elapsed) = elapsed {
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
        let Some(counter_set) = self.device.timestamp_counter_set.as_ref() else {
            return Err(backend_error(
                "create a timestamp counter buffer",
                "no timestamp counter set",
            ));
        };

        autoreleasepool(|_| {
            let descriptor = MTLCounterSampleBufferDescriptor::new();
            descriptor.setCounterSet(Some(counter_set));
            let label = NSString::from_str("profile");
            descriptor.setLabel(&label);
            descriptor.setStorageMode(MTLStorageMode::Shared);
            // SAFETY: `QUERIES` is a valid non-zero sample count.
            unsafe { descriptor.setSampleCount(QUERIES) };

            let created = self
                .device
                .raw
                .newCounterSampleBufferWithDescriptor_error(&descriptor);
            let sample_buffer = created.map_err(|error| {
                backend_error("create a timestamp counter buffer", error.localizedDescription())
            })?;

            Ok(StampSet { sample_buffer })
        })
    }

    /// Records a pass of its own that writes the stamps it is given at its start and end.
    ///
    /// The pass runs a one-thread no-op kernel so it is never empty and writes nothing. An end
    /// stamp's pass waits on the GPU for everything recorded before it.
    fn record_stamp(
        &self,
        set: &StampSet,
        start: usize,
        end: usize,
        after_queued: bool,
    ) -> Result<(), GpuError> {
        let stamp = StampWrite {
            sample_buffer: &set.sample_buffer,
            start,
            end,
            after_queued,
        };

        self.dispatch(&STAMP_NOOP, &[], &[], &[], [1, 1, 1], Some(stamp))
    }
}

/// Resolves sample indices `0..2` directly on the CPU.
fn resolve_pair(sample_buffer: &ProtocolObject<dyn MTLCounterSampleBuffer>) -> Option<[u64; 2]> {
    autoreleasepool(|_| {
        let range = NSRange::new(0, QUERIES);
        // SAFETY: `0..QUERIES` lies within the sample buffer's `sampleCount`.
        let data = unsafe { sample_buffer.resolveCounterRange(range) }?;
        let bytes = data.to_vec();
        let expected_len = size_of::<MTLCounterResultTimestamp>() * QUERIES;
        if bytes.len() < expected_len {
            return None;
        }

        let stamps: [u64; 2] = bytemuck::pod_read_unaligned(&bytes[..expected_len]);
        if stamps[0] == MTLCounterErrorValue || stamps[1] == MTLCounterErrorValue {
            return None;
        }

        Some(stamps)
    })
}
