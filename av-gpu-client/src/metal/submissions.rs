use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer,
    MTLCommandBufferStatus,
    MTLCommandEncoder,
    MTLCommandQueue,
    MTLComputeCommandEncoder,
    MTLComputePassDescriptor,
    MTLComputePipelineState,
    MTLCounterDontSample,
    MTLCounterSampleBuffer,
    MTLDispatchType,
    MTLFence,
};

use super::backend_error;
use super::memory::MetalMemory;
use crate::GpuError;

/// Active synchronous `profile()` timestamp attachment state.
pub(super) struct ProfileStamp {
    pub sample_buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    pub start_claimed: bool,
}

/// Deferred start stamp for a `begin_async_span()` call, claimed by the next encoder pass.
pub(super) struct PendingAsyncStart {
    pub sample_buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    pub start_index: usize,
    pub noop_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// Resolved attachment-0 sample buffer and start/end indices for a compute or blit pass.
pub(super) struct PassStamp {
    pub sample_buffer: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    pub start: usize,
    pub end: usize,
}

/// What recording and freeing change, guarded by `Core::state`.
pub(super) struct State {
    pub app_name: String,
    /// The command buffer being recorded, if any.
    pub recording: Option<Recording>,
    /// The fence value of the latest submission.
    pub submitted: u64,
    /// Dropped buffers the GPU may still use.
    pub retired: Vec<Retired>,
    /// Whether at least one previously committed command buffer executed `updateFence`.
    pub fence_committed: bool,
    /// Whether a prior encoder in the currently recording command buffer executed `updateFence`.
    pub cb_updated_fence: bool,
    /// Active `profile()` sample buffer attached to compute and blit passes.
    pub profile_stamp: Option<ProfileStamp>,
    /// Pending `begin_async_span()` start sample index waiting for the next pass.
    pub pending_async_start: Option<PendingAsyncStart>,
}

// SAFETY: `State` is only accessed while holding `Core::state`, so its Metal command buffer,
// encoder, and sample buffer hooks are never touched concurrently.
unsafe impl Send for State {}

/// The command buffer being recorded.
pub(super) struct Recording {
    pub command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// The open compute pass encoder, which later dispatches join.
    pub compute_encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// Pointer identity of the last bound pipeline in the open compute pass, or `0` when none.
    pub last_pipeline_ptr: usize,
    /// Whether at least one dispatch has been recorded into the open compute pass.
    pub pass_dispatched: bool,
    pub commands: u32,
}

impl State {
    pub fn new(app_name: String) -> State {
        State {
            app_name,
            recording: None,
            submitted: 0,
            retired: Vec::new(),
            fence_committed: false,
            cb_updated_fence: false,
            profile_stamp: None,
            pending_async_start: None,
        }
    }

    /// The fence value the GPU passes once it has run everything recorded so far.
    pub fn last_use(&self) -> u64 {
        let pending = u64::from(self.recording.is_some());
        self.submitted + pending
    }

    /// Whether the next opened encoder must call `waitForFence` to synchronize against prior work.
    pub fn needs_fence_wait(&self) -> bool {
        self.fence_committed || self.cb_updated_fence
    }

    /// Starts a command buffer unless one is being recorded.
    pub fn begin(&mut self, queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<(), GpuError> {
        if self.recording.is_some() {
            return Ok(());
        }

        let command_buffer = autoreleasepool(|_| {
            let created = queue.commandBuffer();
            let Some(command_buffer) = created else {
                return Err(backend_error(
                    "begin a command buffer",
                    "commandBuffer returned nil",
                ));
            };

            let label = NSString::from_str(&self.app_name);
            command_buffer.setLabel(Some(&label));
            Ok(command_buffer)
        })?;

        self.recording = Some(Recording {
            command_buffer,
            compute_encoder: None,
            last_pipeline_ptr: 0,
            pass_dispatched: false,
            commands: 0,
        });
        Ok(())
    }

    pub fn pass_open(&self) -> bool {
        let recording = self.recording.as_ref();
        recording.is_some_and(|recording| recording.compute_encoder.is_some())
    }

    /// Claims the attachment-0 timestamp configuration for the pass about to open.
    ///
    /// Callers must flush any conflicting `pending_async_start` when `profile_stamp` is also
    /// active before calling this method.
    pub fn take_pass_stamp(&mut self) -> Option<PassStamp> {
        if let Some(profile) = self.profile_stamp.as_mut() {
            let start = if !profile.start_claimed {
                profile.start_claimed = true;
                0
            } else {
                MTLCounterDontSample
            };
            return Some(PassStamp {
                sample_buffer: profile.sample_buffer.clone(),
                start,
                end: 1,
            });
        }

        self.pending_async_start.take().map(|pending| PassStamp {
            sample_buffer: pending.sample_buffer,
            start: pending.start_index,
            end: MTLCounterDontSample,
        })
    }

    /// Opens a compute pass with optional attachment-0 `stamp`, ending any pass already open.
    pub fn open_pass(
        &mut self,
        fence: &ProtocolObject<dyn MTLFence>,
        stamp: Option<&PassStamp>,
    ) -> Result<(), GpuError> {
        self.close_pass(fence);

        let wait_fence = self.needs_fence_wait();
        let Some(recording) = self.recording.as_mut() else {
            return Ok(());
        };

        let encoder = autoreleasepool(|_| {
            let descriptor = MTLComputePassDescriptor::new();
            // Concurrent dispatch is required because Metal ignores `memoryBarrierWithScope:` on
            // serial encoders, while untracked buffers still need explicit buffer barriers between
            // consecutive dispatches.
            descriptor.setDispatchType(MTLDispatchType::Concurrent);

            if let Some(stamp) = stamp {
                let attachments = descriptor.sampleBufferAttachments();
                // SAFETY: attachment index 0 is always valid on `MTLComputePassDescriptor`.
                let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
                attachment.setSampleBuffer(Some(&stamp.sample_buffer));
                // SAFETY: sample indices are `MTLCounterDontSample` or within the sample buffer.
                unsafe {
                    attachment.setStartOfEncoderSampleIndex(stamp.start);
                    attachment.setEndOfEncoderSampleIndex(stamp.end);
                }
            }

            let created = recording
                .command_buffer
                .computeCommandEncoderWithDescriptor(&descriptor);
            let Some(encoder) = created else {
                return Err(backend_error(
                    "open a compute pass",
                    "computeCommandEncoderWithDescriptor returned nil",
                ));
            };

            let label = NSString::from_str(&self.app_name);
            encoder.setLabel(Some(&label));
            if wait_fence {
                encoder.waitForFence(fence);
            }

            Ok(encoder)
        })?;

        recording.compute_encoder = Some(encoder);
        recording.last_pipeline_ptr = 0;
        recording.pass_dispatched = false;
        Ok(())
    }

    /// Ends the open compute pass, if there is one, updating `fence` before closing.
    pub fn close_pass(&mut self, fence: &ProtocolObject<dyn MTLFence>) {
        let Some(recording) = self.recording.as_mut() else {
            return;
        };

        if let Some(encoder) = recording.compute_encoder.take() {
            encoder.updateFence(fence);
            encoder.endEncoding();
            recording.last_pipeline_ptr = 0;
            recording.pass_dispatched = false;
            self.cb_updated_fence = true;
        }
    }

    /// Drops an uncommitted recording without promoting `cb_updated_fence` into `fence_committed`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn discard_recording(&mut self) {
        if let Some(mut recording) = self.recording.take() {
            if let Some(encoder) = recording.compute_encoder.take() {
                encoder.endEncoding();
            }
            drop(recording.command_buffer);
        }

        self.cb_updated_fence = false;
    }
}

/// Submitted command buffers and the first GPU failure among them.
pub(super) struct Submissions {
    /// Command buffers the GPU may still run.
    pub in_flight: Vec<InFlight>,
    /// Why a command buffer failed. Once set, every later wait and recording fails with it.
    fault: Option<String>,
}

pub(super) struct InFlight {
    pub value: u64,
    /// The committed Metal command buffer, whose status shows completion or GPU failure.
    pub raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

// SAFETY: Metal command buffers may be retained, released and asked for their status on any thread.
unsafe impl Send for InFlight {}

impl Submissions {
    pub fn new() -> Submissions {
        Submissions {
            in_flight: Vec::new(),
            fault: None,
        }
    }

    /// Records the first failed command buffer among `in_flight`, and returns the fault if any.
    pub fn check(&mut self) -> Result<(), GpuError> {
        if self.fault.is_none() {
            let failed = self
                .in_flight
                .iter()
                .find(|submission| submission.raw.status() == MTLCommandBufferStatus::Error);
            if let Some(submission) = failed {
                let detail = submission
                    .raw
                    .error()
                    .map(|error| error.localizedDescription().to_string());
                let message = match detail {
                    Some(detail) => {
                        format!("command buffer {} failed on the GPU, {detail}", submission.value)
                    },
                    None => format!("command buffer {} failed on the GPU", submission.value),
                };
                self.fault = Some(message);
            }
        }

        match &self.fault {
            Some(message) => Err(GpuError::Device(message.clone())),
            None => Ok(()),
        }
    }
}

pub(super) struct Retired {
    #[expect(dead_code, reason = "kept alive until the retired GPU work finishes")]
    pub memory: MetalMemory,
    pub last_use: u64,
}
