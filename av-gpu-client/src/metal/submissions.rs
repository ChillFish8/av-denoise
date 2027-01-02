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
    MTLDispatchType,
};

use super::backend_error;
use super::memory::{MetalMemory, PushPage};
use super::timestamps::StampWrite;
use crate::GpuError;

/// What recording and freeing change, guarded by `Core::state`.
pub(super) struct State {
    pub app_name: String,
    /// The command buffer being recorded, if any.
    pub recording: Option<Recording>,
    /// The fence value of the latest submission.
    pub submitted: u64,
    /// Dropped buffers the GPU may still use.
    pub retired: Vec<Retired>,
    /// The page push constants are written into, made on first use.
    pub push: Option<PushPage>,
}

// SAFETY: `State` is only accessed while holding `Core::state`, so its Metal command buffer and
// encoder are never touched concurrently.
unsafe impl Send for State {}

/// The command buffer being recorded.
pub(super) struct Recording {
    pub command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// The open compute pass encoder, which later dispatches join.
    pub compute_encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    pub commands: u32,
}

impl State {
    pub fn new(app_name: String) -> State {
        State {
            app_name,
            recording: None,
            submitted: 0,
            retired: Vec::new(),
            push: None,
        }
    }

    /// The fence value the GPU passes once it has run everything recorded so far.
    pub fn last_use(&self) -> u64 {
        let pending = u64::from(self.recording.is_some());
        self.submitted + pending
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
            commands: 0,
        });
        Ok(())
    }

    pub fn pass_open(&self) -> bool {
        let recording = self.recording.as_ref();
        recording.is_some_and(|recording| recording.compute_encoder.is_some())
    }

    /// Opens a compute pass that writes `stamps`, ending any pass already open.
    pub fn open_pass(&mut self, stamps: Option<&StampWrite<'_>>) -> Result<(), GpuError> {
        self.close_pass();

        let Some(recording) = self.recording.as_mut() else {
            return Ok(());
        };

        let encoder = autoreleasepool(|_| {
            let descriptor = MTLComputePassDescriptor::new();
            descriptor.setDispatchType(MTLDispatchType::Serial);

            if let Some(stamps) = stamps {
                let attachments = descriptor.sampleBufferAttachments();
                // SAFETY: attachment index 0 is always valid on `MTLComputePassDescriptor`.
                let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
                attachment.setSampleBuffer(Some(stamps.sample_buffer));
                // SAFETY: sample indices are `MTLCounterDontSample` or within the sample buffer.
                unsafe {
                    attachment.setStartOfEncoderSampleIndex(stamps.start);
                    attachment.setEndOfEncoderSampleIndex(stamps.end);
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
            Ok(encoder)
        })?;

        recording.compute_encoder = Some(encoder);
        Ok(())
    }

    /// Ends the open compute pass, if there is one.
    pub fn close_pass(&mut self) {
        let Some(recording) = self.recording.as_mut() else {
            return;
        };

        if let Some(encoder) = recording.compute_encoder.take() {
            encoder.endEncoding();
        }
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
