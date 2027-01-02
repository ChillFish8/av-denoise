use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLCommandBuffer,
    MTLCommandEncoder,
    MTLComputeCommandEncoder,
    MTLComputePassDescriptor,
    MTLComputePipelineState,
    MTLCounterDontSample,
    MTLCounterErrorValue,
    MTLCounterResultTimestamp,
    MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor,
    MTLDevice,
    MTLDispatchType,
    MTLSize,
    MTLStorageMode,
};

use super::submissions::{PendingAsyncStart, ProfileStamp, State};
use super::{Core, MetalBackend, backend_error, lock};
use crate::GpuError;
use crate::shaders::KernelEntry;
use crate::timing::checked_elapsed;

/// Minimal no-op compute kernel used to anchor Metal pass timestamps when no real pass exists.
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

/// Samples written per timing span (start and end).
const QUERIES: usize = 2;

/// Number of concurrent non-blocking async timestamp spans in the ring pool.
const ASYNC_SPAN_SLOTS: usize = 64;

/// Total samples in the shared async counter sample buffer.
const ASYNC_SAMPLE_COUNT: usize = ASYNC_SPAN_SLOTS * QUERIES;

type SampleBuffer = Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>;

/// The timestamp counter buffer synchronous profiles share, made on first use.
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

/// The shared counter sample buffer a synchronous profile writes and resolves on the CPU.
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

/// One slot in the 64-slot async timestamp ring.
#[derive(Copy, Clone, Default)]
struct AsyncSlot {
    in_use: bool,
    /// Fence value of the latest command that touches this slot's sample indices.
    last_use: u64,
}

struct AsyncPoolState {
    sample_buffer: Option<SampleBuffer>,
    slots: [AsyncSlot; ASYNC_SPAN_SLOTS],
    next: usize,
}

// SAFETY: `MTLCounterSampleBuffer` is thread-safe in Metal and guarded by `AsyncTimestamps::state`.
unsafe impl Send for AsyncPoolState {}

/// 64-slot ring of stage-boundary timestamp samples for non-blocking span timing.
pub(super) struct AsyncTimestamps {
    state: Mutex<AsyncPoolState>,
}

impl AsyncTimestamps {
    pub fn new() -> AsyncTimestamps {
        AsyncTimestamps {
            state: Mutex::new(AsyncPoolState {
                sample_buffer: None,
                slots: [AsyncSlot::default(); ASYNC_SPAN_SLOTS],
                next: 0,
            }),
        }
    }

    /// Checks out a retired slot and lazily creates the shared counter sample buffer.
    fn checkout(&self, core: &Core, completed: u64) -> Result<Option<(SampleBuffer, usize)>, GpuError> {
        let mut state = lock(&self.state);
        if state.sample_buffer.is_none() {
            let buffer = core.create_sample_buffer("async_timestamps", ASYNC_SAMPLE_COUNT)?;
            state.sample_buffer = Some(buffer);
        }

        let start = state.next;
        let found = (0..ASYNC_SPAN_SLOTS).find_map(|offset| {
            let index = (start + offset) % ASYNC_SPAN_SLOTS;
            let slot = state.slots[index];
            let available = !slot.in_use && slot.last_use <= completed;
            available.then_some(index)
        });

        let Some(index) = found else {
            return Ok(None);
        };

        state.slots[index].in_use = true;
        state.next = (index + 1) % ASYNC_SPAN_SLOTS;
        let sample_buffer = state
            .sample_buffer
            .as_ref()
            .expect("async sample buffer initialized above")
            .clone();
        Ok(Some((sample_buffer, index)))
    }

    /// Returns a slot to the ring after `fence_value`.
    fn release_slot(&self, slot: usize, fence_value: u64) {
        let mut state = lock(&self.state);
        state.slots[slot].in_use = false;
        state.slots[slot].last_use = state.slots[slot].last_use.max(fence_value);
    }
}

/// A running synchronous profile. It holds the counter sample buffer until it stops or drops.
///
/// Without a counter sample buffer the profile times the host instead.
pub(crate) struct MetalTimer<'a> {
    core: &'a Core,
    /// When the GPU went idle before the work, on the host clock.
    host_start: Instant,
    turn: MutexGuard<'a, Option<StampSet>>,
}

/// An active non-blocking Metal GPU timestamp span.
pub(crate) struct MetalAsyncSpan {
    core: Arc<Core>,
    sample_buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    slot: usize,
    start_fence: u64,
    active: bool,
}

// SAFETY: `MetalAsyncSpan` only holds thread-safe `Arc<Core>` and `Retained<MTLCounterSampleBuffer>`.
unsafe impl Send for MetalAsyncSpan {}

/// A finished async Metal timestamp span waiting for its GPU submission to complete.
pub(crate) struct MetalPendingSpan {
    core: Arc<Core>,
    sample_buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    slot: usize,
    fence_value: u64,
    resolved: bool,
}

// SAFETY: `MetalPendingSpan` only holds thread-safe `Arc<Core>` and `Retained<MTLCounterSampleBuffer>`.
unsafe impl Send for MetalPendingSpan {}

impl MetalBackend {
    /// Starts a synchronous profile once every queued command has finished.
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
            let sample_buffer = core.create_sample_buffer("profile", QUERIES)?;
            *turn = Some(StampSet { sample_buffer });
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

        let mut state = lock(&core.state);
        state.profile_stamp = Some(ProfileStamp {
            sample_buffer: set.sample_buffer.clone(),
            start_claimed: false,
        });
        Ok(timer)
    }

    /// Starts a non-blocking GPU timestamp span, or returns `None` when every slot is busy.
    pub(crate) fn begin_async_span(&self) -> Result<Option<MetalAsyncSpan>, GpuError> {
        let core = &self.core;
        if !core.device.timestamps {
            return Err(GpuError::TimestampsUnsupported);
        }

        let completed = core.completed_fence_value()?;
        let Some((sample_buffer, slot)) = core.async_timestamps.checkout(core, completed)? else {
            return Ok(None);
        };

        let mut span = MetalAsyncSpan {
            core: Arc::clone(core),
            sample_buffer: sample_buffer.clone(),
            slot,
            start_fence: 0,
            active: true,
        };

        let noop_pipeline = core.stamp_noop_pipeline()?;
        let start_index = slot * QUERIES;
        let start_fence = {
            let mut state = lock(&core.state);
            state.close_pass(&core.fence);
            if let Some(previous) = state.pending_async_start.take() {
                core.encode_raw_stamp_noop(
                    &mut state,
                    &previous.noop_pipeline,
                    &previous.sample_buffer,
                    previous.start_index,
                    MTLCounterDontSample,
                )?;
            }

            state.pending_async_start = Some(PendingAsyncStart {
                sample_buffer,
                start_index,
                noop_pipeline,
            });
            state.last_use()
        };
        span.start_fence = start_fence;

        Ok(Some(span))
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

        let noop_pipeline = core.stamp_noop_pipeline()?;
        let value = {
            let mut state = lock(&core.state);
            if let Some(profile) = state.profile_stamp.take()
                && !profile.start_claimed
            {
                core.encode_raw_stamp_noop(&mut state, &noop_pipeline, &profile.sample_buffer, 0, 1)?;
            }

            core.flush(&mut state)?
        };

        core.wait(value)?;
        let host_elapsed = self.host_start.elapsed();
        core.reclaim()?;

        let elapsed = resolve_pair(&set.sample_buffer, 0)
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

impl Drop for MetalTimer<'_> {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.core.state);
            state.profile_stamp = None;
        }

        let mut owner = lock(&self.core.timestamps.owner);
        *owner = None;
    }
}

impl MetalAsyncSpan {
    /// Records the end timestamp in the open command buffer without flushing.
    pub(crate) fn end(mut self) -> Result<MetalPendingSpan, GpuError> {
        let noop_pipeline = self.core.stamp_noop_pipeline()?;
        let start_index = self.slot * QUERIES;
        let end_index = start_index + 1;

        let fence_value = {
            let mut state = lock(&self.core.state);
            let unclaimed = state
                .pending_async_start
                .as_ref()
                .is_some_and(|pending| pending.start_index == start_index);
            let start = if unclaimed {
                state.pending_async_start = None;
                start_index
            } else {
                MTLCounterDontSample
            };

            self.core.encode_raw_stamp_noop(
                &mut state,
                &noop_pipeline,
                &self.sample_buffer,
                start,
                end_index,
            )?;
            state.last_use()
        };

        self.active = false;
        Ok(MetalPendingSpan {
            core: Arc::clone(&self.core),
            sample_buffer: self.sample_buffer.clone(),
            slot: self.slot,
            fence_value,
            resolved: false,
        })
    }
}

impl Drop for MetalAsyncSpan {
    fn drop(&mut self) {
        if !self.active {
            return;
        }

        let start_index = self.slot * QUERIES;
        let last_use = {
            let mut state = lock(&self.core.state);
            if state
                .pending_async_start
                .as_ref()
                .is_some_and(|pending| pending.start_index == start_index)
            {
                state.pending_async_start = None;
            }
            state.last_use().max(self.start_fence)
        };
        self.core.async_timestamps.release_slot(self.slot, last_use);
    }
}

impl MetalPendingSpan {
    /// Resolves the span without blocking or flushing when its GPU submission has completed.
    pub(crate) fn try_finish(&mut self) -> Result<Option<Duration>, GpuError> {
        if self.resolved {
            return Ok(None);
        }

        let submitted = lock(&self.core.state).submitted;
        if submitted < self.fence_value {
            return Ok(None);
        }

        let completed = self.core.completed_fence_value()?;
        if completed < self.fence_value {
            return Ok(None);
        }

        let elapsed = self.resolve_and_release();
        Ok(Some(elapsed))
    }

    /// Flushes if needed, waits for completion, and returns the GPU duration.
    pub(crate) fn finish(mut self) -> Result<Duration, GpuError> {
        if self.resolved {
            return Ok(Duration::ZERO);
        }

        {
            let mut state = lock(&self.core.state);
            if state.submitted < self.fence_value {
                self.core.flush(&mut state)?;
            }
        }

        self.core.wait(self.fence_value)?;
        self.core.reclaim()?;
        Ok(self.resolve_and_release())
    }

    fn resolve_and_release(&mut self) -> Duration {
        let elapsed = resolve_pair(&self.sample_buffer, self.slot * QUERIES)
            .and_then(|stamps| checked_elapsed(stamps[0], stamps[1], self.core.device.timestamp_period))
            .unwrap_or(Duration::ZERO);
        self.resolved = true;
        self.core
            .async_timestamps
            .release_slot(self.slot, self.fence_value);
        elapsed
    }
}

impl Drop for MetalPendingSpan {
    fn drop(&mut self) {
        if !self.resolved {
            self.core
                .async_timestamps
                .release_slot(self.slot, self.fence_value);
        }
    }
}

impl Core {
    fn create_sample_buffer(
        &self,
        label: &str,
        sample_count: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>, GpuError> {
        let Some(counter_set) = self.device.timestamp_counter_set.as_ref() else {
            return Err(backend_error(
                "create a timestamp counter buffer",
                "no timestamp counter set",
            ));
        };

        autoreleasepool(|_| {
            let descriptor = MTLCounterSampleBufferDescriptor::new();
            descriptor.setCounterSet(Some(counter_set));
            let label_ns = NSString::from_str(label);
            descriptor.setLabel(&label_ns);
            descriptor.setStorageMode(MTLStorageMode::Shared);
            // SAFETY: `sample_count` is a valid non-zero sample count.
            unsafe { descriptor.setSampleCount(sample_count) };

            self.device
                .raw
                .newCounterSampleBufferWithDescriptor_error(&descriptor)
                .map_err(|error| {
                    backend_error("create a timestamp counter buffer", error.localizedDescription())
                })
        })
    }

    /// Pre-fetches or builds the `STAMP_NOOP` compute pipeline outside `Core::state`.
    pub(super) fn stamp_noop_pipeline(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, GpuError> {
        self.pipelines.get_or_build(
            &self.device.raw,
            self.pipeline_cache.as_ref(),
            self.device.properties.subgroup_size,
            &STAMP_NOOP,
            &[],
        )
    }

    /// Encodes a standalone 1×1×1 no-op compute pass writing `sample_buffer` at
    /// `(start_index, end_index)`, bypassing `profile_stamp` and `pending_async_start` hooks so
    /// recursion is structurally impossible.
    pub(super) fn encode_raw_stamp_noop(
        &self,
        state: &mut State,
        noop_pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        sample_buffer: &ProtocolObject<dyn MTLCounterSampleBuffer>,
        start_index: usize,
        end_index: usize,
    ) -> Result<(), GpuError> {
        self.check_faults()?;
        state.close_pass(&self.fence);
        state.begin(&self.device.queue)?;

        let wait_fence = state.needs_fence_wait();
        autoreleasepool(|_| {
            let Some(recording) = state.recording.as_ref() else {
                return Err(backend_error(
                    "encode a stamp pass",
                    "no command buffer is recording",
                ));
            };

            let descriptor = MTLComputePassDescriptor::new();
            descriptor.setDispatchType(MTLDispatchType::Serial);

            let attachments = descriptor.sampleBufferAttachments();
            // SAFETY: attachment index 0 is always valid on `MTLComputePassDescriptor`.
            let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
            attachment.setSampleBuffer(Some(sample_buffer));
            // SAFETY: `start_index` and `end_index` are `MTLCounterDontSample` or within the buffer.
            unsafe {
                attachment.setStartOfEncoderSampleIndex(start_index);
                attachment.setEndOfEncoderSampleIndex(end_index);
            }

            let created = recording
                .command_buffer
                .computeCommandEncoderWithDescriptor(&descriptor);
            let Some(encoder) = created else {
                return Err(backend_error(
                    "encode a stamp pass",
                    "computeCommandEncoderWithDescriptor returned nil",
                ));
            };

            if wait_fence {
                encoder.waitForFence(&self.fence);
            }
            encoder.setComputePipelineState(noop_pipeline);
            let one = MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(one, one);
            encoder.updateFence(&self.fence);
            encoder.endEncoding();
            Ok(())
        })?;
        state.cb_updated_fence = true;

        self.count_command(state)
    }

    /// Flushes `pending_async_start` via `encode_raw_stamp_noop` when `profile_stamp` is also
    /// active, preventing an attachment-0 collision on the pass about to open.
    pub(super) fn flush_conflicting_async_start(&self, state: &mut State) -> Result<(), GpuError> {
        if state.profile_stamp.is_some()
            && let Some(pending) = state.pending_async_start.take()
        {
            self.encode_raw_stamp_noop(
                state,
                &pending.noop_pipeline,
                &pending.sample_buffer,
                pending.start_index,
                MTLCounterDontSample,
            )?;
        }

        Ok(())
    }
}

/// Resolves sample indices `start_index..start_index + 2` directly on the CPU.
fn resolve_pair(
    sample_buffer: &ProtocolObject<dyn MTLCounterSampleBuffer>,
    start_index: usize,
) -> Option<[u64; 2]> {
    autoreleasepool(|_| {
        let range = NSRange::new(start_index, QUERIES);
        // SAFETY: `start_index..start_index + QUERIES` lies within the buffer's `sampleCount`.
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
