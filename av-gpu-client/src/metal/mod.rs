mod device;
mod memory;
mod pipeline;
mod readback;
mod submissions;
mod timestamps;

use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once, PoisonError};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder,
    MTLCommandBuffer,
    MTLCommandBufferStatus,
    MTLCommandEncoder,
    MTLComputeCommandEncoder,
    MTLDevice,
    MTLEvent,
    MTLSharedEvent,
};

use self::device::MetalDevice;
use self::memory::{MetalMemory, PushPage, check_fit};
use self::pipeline::{Binding, Pipelines, record_dispatch, record_dispatch_indirect};
pub(crate) use self::readback::MetalPendingBatch;
use self::readback::Readback;
use self::submissions::{InFlight, Retired, State, Submissions};
pub(crate) use self::timestamps::{MetalAsyncSpan, MetalPendingSpan};
use self::timestamps::{StampWrite, Timestamps};
use crate::client::MAX_BINDINGS;
use crate::features::sanitize_app_name;
use crate::shaders::KernelEntry;
use crate::{
    BoundRange,
    CopyRegion,
    Device,
    DeviceProperties,
    EnumeratedDevice,
    GpuError,
    OpenOptions,
    Placement,
};

/// Commands recorded before the open command buffer is submitted.
const COMMANDS_PER_BATCH: u32 = 256;

/// How long a wait for the GPU blocks before checking for failed command buffers, in milliseconds.
const FAULT_POLL_MS: u64 = 100;

/// The Metal side of a [GpuClient](crate::GpuClient).
///
/// Commands are recorded into one command buffer, which is submitted once it holds
/// [COMMANDS_PER_BATCH] commands or when the host waits on the GPU. Every buffer is hazard
/// tracked, so Metal orders the commands that share one.
pub struct MetalBackend {
    core: Arc<Core>,
}

/// A buffer on a [MetalBackend], released once the GPU is done with it.
pub(crate) struct MetalBuffer {
    core: Arc<Core>,
    memory: ManuallyDrop<MetalMemory>,
    bytes: u64,
    host_writable: bool,
    pub(super) last_use: AtomicU64,
    write_lock: Mutex<()>,
}

impl MetalBuffer {
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Always [Placement::HostMappedDevice], as Apple GPUs share memory with the host.
    pub(crate) fn placement(&self) -> Placement {
        Placement::HostMappedDevice
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        // SAFETY: the memory is taken once, here, and never touched again.
        let memory = unsafe { ManuallyDrop::take(&mut self.memory) };
        self.core.release(memory);
    }
}

/// The device and everything made on it, shared by a client and its buffers.
struct Core {
    device: MetalDevice,
    /// Shared event signaled after each committed command buffer, when supported.
    shared_event: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    /// Highest fence value known to have completed on the GPU.
    last_completed: AtomicU64,
    /// The most bytes the device may hold in buffers.
    budget: u64,
    pipelines: Pipelines,
    timestamps: Timestamps,
    state: Mutex<State>,
    /// Locked after `state` when both are held.
    submissions: Mutex<Submissions>,
    /// Locked before `state` when both are held.
    readback: Readback,
    /// Logs the first failure to free dropped buffers.
    free_warning: Once,
}

// SAFETY: `MTLSharedEvent` is thread-safe in Metal and all mutable state is mutex-protected.
unsafe impl Send for Core {}
// SAFETY: `MTLSharedEvent` supports concurrent waiting and signaling reads across threads.
unsafe impl Sync for Core {}

impl MetalBackend {
    pub(crate) fn enumerate() -> Result<Vec<EnumeratedDevice>, GpuError> {
        MetalDevice::enumerate()
    }

    pub(crate) fn open(selector: Device, options: &OpenOptions) -> Result<MetalBackend, GpuError> {
        let app_name = sanitize_app_name(options.app_name.as_deref());
        let device = MetalDevice::open(selector, options)?;
        let shared_event = device.raw.newSharedEvent();

        let budget = options.heap_budget_override.unwrap_or(device.working_set);
        let state = State::new(app_name.to_string());
        let submissions = Submissions::new();
        let core = Core {
            device,
            shared_event,
            last_completed: AtomicU64::new(0),
            budget,
            pipelines: Pipelines::new(),
            timestamps: Timestamps::new(),
            state: Mutex::new(state),
            submissions: Mutex::new(submissions),
            readback: Readback::new(),
            free_warning: Once::new(),
        };

        let core = Arc::new(core);
        Ok(MetalBackend { core })
    }

    pub(crate) fn properties(&self) -> &DeviceProperties {
        &self.core.device.properties
    }

    pub fn has_timestamps(&self) -> bool {
        self.core.device.timestamps
    }

    /// Copies `data` into a new buffer, writing it in place.
    pub(crate) fn upload(&self, data: &[u8]) -> Result<MetalBuffer, GpuError> {
        let bytes = data.len() as u64;
        let buffer = self.alloc(bytes)?;

        // SAFETY: the buffer is new, so no GPU work uses it, and `data` fits inside it.
        unsafe { buffer.memory.write(0, data) };
        Ok(buffer)
    }

    /// Same as [MetalBackend::upload], as every Metal buffer lives in shared memory.
    pub(crate) fn upload_read_only(&self, data: &[u8]) -> Result<MetalBuffer, GpuError> {
        self.upload(data)
    }

    /// Copies `data` into the start of `target`.
    ///
    /// Host-writable buffers wait for their last recorded GPU use and write directly into shared
    /// memory; all other buffers stage through a fresh buffer and blit copy.
    pub(crate) fn upload_into(&self, target: &MetalBuffer, data: &[u8]) -> Result<(), GpuError> {
        self.check_owned(target)?;

        let bytes = data.len() as u64;
        if bytes > target.bytes {
            return Err(GpuError::BindingRange {
                offset: 0,
                bytes,
                size: target.bytes,
            });
        }

        if bytes == 0 {
            return Ok(());
        }

        if target.host_writable {
            let _guard = lock(&target.write_lock);
            let last_use = target.last_use.load(Ordering::Acquire);
            if last_use > 0 && last_use > self.core.last_completed.load(Ordering::Acquire) {
                {
                    let mut state = lock(&self.core.state);
                    if last_use > state.submitted {
                        self.core.flush(&mut state)?;
                    }
                }
                self.core.wait(last_use)?;
            }

            // SAFETY: `write_lock` serializes host writes, `last_use` has completed on the GPU,
            // and `data.len() <= target.bytes` was checked above.
            unsafe { target.memory.write(0, data) };
            return Ok(());
        }

        let staging = self.upload(data)?;
        let region = CopyRegion {
            source_offset: 0,
            target_offset: 0,
            bytes,
        };
        self.copy_range(&staging, target, &region)
    }

    /// Allocates a buffer of `bytes`. Its contents are undefined.
    ///
    /// Dropped buffers the GPU has finished with are freed first, so they do not count against
    /// the budget.
    pub(crate) fn alloc(&self, bytes: u64) -> Result<MetalBuffer, GpuError> {
        self.alloc_inner(bytes, false)
    }

    /// Allocates a host-writable shared-memory buffer of `bytes`.
    pub(crate) fn alloc_host_writable(&self, bytes: u64) -> Result<MetalBuffer, GpuError> {
        self.alloc_inner(bytes, true)
    }

    fn alloc_inner(&self, bytes: u64, host_writable: bool) -> Result<MetalBuffer, GpuError> {
        let memory = {
            let mut state = lock(&self.core.state);
            self.core.reclaim_locked(&mut state)?;

            let raw = &self.core.device.raw;
            check_fit(raw, self.core.budget, bytes)?;
            MetalMemory::new(raw, bytes)?
        };

        Ok(MetalBuffer {
            core: Arc::clone(&self.core),
            memory: ManuallyDrop::new(memory),
            bytes,
            host_writable,
            last_use: AtomicU64::new(0),
            write_lock: Mutex::new(()),
        })
    }

    /// Queues a copy of `region` from `source` into `target`.
    ///
    /// The caller has checked the region lies inside both buffers and the source and target
    /// windows do not overlap.
    pub(crate) fn copy_range(
        &self,
        source: &MetalBuffer,
        target: &MetalBuffer,
        region: &CopyRegion,
    ) -> Result<(), GpuError> {
        self.check_owned(source)?;
        self.check_owned(target)?;

        if region.bytes == 0 {
            return Ok(());
        }

        let mut state = lock(&self.core.state);
        self.core.record_blit(&mut state, |encoder| {
            // SAFETY: the blit encoder is open, the region lies inside both live buffers, and the
            // source and target windows do not overlap.
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &source.memory.raw,
                    region.source_offset as usize,
                    &target.memory.raw,
                    region.target_offset as usize,
                    region.bytes as usize,
                );
            }
        })?;
        let last_use = state.last_use();
        source.last_use.fetch_max(last_use, Ordering::Release);
        target.last_use.fetch_max(last_use, Ordering::Release);

        Ok(())
    }

    /// Queues a staged copy of `data` to the start of `target`.
    ///
    /// The caller has checked `data` is a multiple of 4 bytes, at most 65,536 bytes, and fits
    /// inside `target`. Writing through a fresh staging buffer and blit copy avoids racing with
    /// queued GPU reads of `target`.
    pub(crate) fn write_small(&self, target: &MetalBuffer, data: &[u8]) -> Result<(), GpuError> {
        self.check_owned(target)?;

        let bytes = data.len() as u64;
        if bytes == 0 {
            return Ok(());
        }

        let staging = self.upload(data)?;
        let region = CopyRegion {
            source_offset: 0,
            target_offset: 0,
            bytes,
        };
        self.copy_range(&staging, target, &region)
    }

    /// Queues one dispatch of `kernel` with `buffers[n]` bound at slot `n`.
    ///
    /// The caller has checked the spec, push and binding counts against the kernel.
    pub(crate) fn dispatch(
        &self,
        kernel: &'static KernelEntry,
        spec: &[u32],
        push: &[u8],
        buffers: &[BoundRange<'_, MetalBuffer>],
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        let count = buffers.len();
        if count > MAX_BINDINGS {
            return Err(GpuError::LaunchMismatch {
                name: kernel.name,
                what: "bindings or fewer",
                expected: MAX_BINDINGS,
                got: count,
            });
        }

        for bound in buffers {
            self.check_owned(bound.buffer)?;
        }

        self.core.dispatch(kernel, spec, push, buffers, groups, None)
    }

    /// Queues one indirect dispatch of `kernel` reading `[x, y, z]` group counts from `indirect`.
    pub(crate) fn dispatch_indirect(
        &self,
        kernel: &'static KernelEntry,
        spec: &[u32],
        push: &[u8],
        buffers: &[BoundRange<'_, MetalBuffer>],
        indirect: &MetalBuffer,
        indirect_offset: u64,
    ) -> Result<(), GpuError> {
        let count = buffers.len();
        if count > MAX_BINDINGS {
            return Err(GpuError::LaunchMismatch {
                name: kernel.name,
                what: "bindings or fewer",
                expected: MAX_BINDINGS,
                got: count,
            });
        }

        self.check_owned(indirect)?;

        for bound in buffers {
            self.check_owned(bound.buffer)?;
        }

        self.core
            .dispatch_indirect(kernel, spec, push, buffers, indirect, indirect_offset)
    }

    /// Builds the compute pipeline for `kernel` with `spec` without recording a dispatch.
    pub(crate) fn prebuild(&self, kernel: &'static KernelEntry, spec: &[u32]) -> Result<(), GpuError> {
        self.core
            .pipelines
            .get_or_build(&self.core.device.raw, kernel, spec)?;
        Ok(())
    }

    /// Pipelines built since the client opened.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn pipeline_builds(&self) -> u64 {
        self.core.pipelines.builds()
    }

    /// Submits any open command buffer without waiting for it to finish.
    pub(crate) fn flush(&self) -> Result<(), GpuError> {
        let mut state = lock(&self.core.state);
        self.core.flush(&mut state)?;
        Ok(())
    }

    /// Waits for every queued command to finish.
    pub(crate) fn sync(&self) -> Result<(), GpuError> {
        self.core.sync()
    }

    /// Dropped buffers waiting for the GPU to finish with them.
    #[cfg(any(test, feature = "test-support"))]
    pub fn pending_frees(&self) -> usize {
        let state = lock(&self.core.state);
        state.retired.len()
    }

    fn check_owned(&self, buffer: &MetalBuffer) -> Result<(), GpuError> {
        if Arc::ptr_eq(&self.core, &buffer.core) {
            return Ok(());
        }

        let message = "the buffer belongs to another client".to_string();
        Err(GpuError::Backend(message))
    }
}

impl Core {
    /// Records one dispatch of `kernel` with `buffers` bound in binding order.
    ///
    /// The push constants bind after the last of `buffers`. `stamp` names the timestamps the
    /// dispatch's pass writes, and whether the pass waits on the GPU for everything recorded before
    /// it.
    fn dispatch(
        &self,
        kernel: &'static KernelEntry,
        spec: &[u32],
        push: &[u8],
        buffers: &[BoundRange<'_, MetalBuffer>],
        groups: [u32; 3],
        stamp: Option<StampWrite<'_>>,
    ) -> Result<(), GpuError> {
        let pipeline = self.pipelines.get_or_build(&self.device.raw, kernel, spec)?;
        let mut state = lock(&self.state);
        let after_queued = stamp.as_ref().is_some_and(|stamp| stamp.after_queued);
        if after_queued {
            self.record_barrier(&mut state)?;
        }

        let page = self.push_page(&mut state, push)?;

        let mut all_bindings: [MaybeUninit<Binding<'_>>; MAX_BINDINGS + 1] =
            [const { MaybeUninit::uninit() }; MAX_BINDINGS + 1];
        let mut count = buffers.len();
        for (slot, bound_range) in all_bindings[..count].iter_mut().zip(buffers) {
            slot.write(Binding {
                buffer: &bound_range.buffer.memory.raw,
                offset: bound_range.offset,
            });
        }

        if let Some((page, offset)) = &page {
            all_bindings[count].write(Binding {
                buffer: &page.memory.raw,
                offset: *offset,
            });
            count += 1;
        }
        let ptr = all_bindings.as_ptr().cast::<Binding<'_>>();
        // SAFETY: every element in `..count` was initialised above.
        let all_bindings = unsafe { std::slice::from_raw_parts(ptr, count) };

        let recorded = self.record_compute(&mut state, stamp.as_ref(), |encoder| {
            record_dispatch(encoder, kernel, &pipeline, all_bindings, groups);
        });

        if recorded.is_ok() {
            let last_use = state.last_use();
            for bound_range in buffers {
                bound_range.buffer.last_use.fetch_max(last_use, Ordering::Release);
            }
        }

        if let Some((page, _)) = page {
            state.push = Some(page);
        }

        recorded
    }

    /// Records one indirect dispatch of `kernel` with `buffers` bound in binding order.
    fn dispatch_indirect(
        &self,
        kernel: &'static KernelEntry,
        spec: &[u32],
        push: &[u8],
        buffers: &[BoundRange<'_, MetalBuffer>],
        indirect: &MetalBuffer,
        indirect_offset: u64,
    ) -> Result<(), GpuError> {
        let pipeline = self.pipelines.get_or_build(&self.device.raw, kernel, spec)?;
        let mut state = lock(&self.state);
        let page = self.push_page(&mut state, push)?;

        let mut all_bindings: [MaybeUninit<Binding<'_>>; MAX_BINDINGS + 1] =
            [const { MaybeUninit::uninit() }; MAX_BINDINGS + 1];
        let mut count = buffers.len();
        for (slot, bound_range) in all_bindings[..count].iter_mut().zip(buffers) {
            slot.write(Binding {
                buffer: &bound_range.buffer.memory.raw,
                offset: bound_range.offset,
            });
        }

        if let Some((page, offset)) = &page {
            all_bindings[count].write(Binding {
                buffer: &page.memory.raw,
                offset: *offset,
            });
            count += 1;
        }
        let ptr = all_bindings.as_ptr().cast::<Binding<'_>>();
        // SAFETY: every element in `..count` was initialised above.
        let all_bindings = unsafe { std::slice::from_raw_parts(ptr, count) };

        let recorded = self.record_compute(&mut state, None, |encoder| {
            record_dispatch_indirect(
                encoder,
                kernel,
                &pipeline,
                all_bindings,
                &indirect.memory.raw,
                indirect_offset,
            );
        });

        if recorded.is_ok() {
            let last_use = state.last_use();
            for bound_range in buffers {
                bound_range.buffer.last_use.fetch_max(last_use, Ordering::Release);
            }
            indirect.last_use.fetch_max(last_use, Ordering::Release);
        }

        if let Some((page, _)) = page {
            state.push = Some(page);
        }

        recorded
    }

    /// Records `command` into the open compute pass, opening one when needed.
    ///
    /// A pass that writes `stamps` holds only this command, so its stamps fall around it.
    fn record_compute(
        &self,
        state: &mut State,
        stamps: Option<&StampWrite<'_>>,
        command: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    ) -> Result<(), GpuError> {
        self.check_faults()?;

        state.begin(&self.device.queue)?;

        let stamped = stamps.is_some();
        if stamped || !state.pass_open() {
            state.open_pass(stamps)?;
        }

        let Some(encoder) = state
            .recording
            .as_ref()
            .and_then(|recording| recording.compute_encoder.as_ref())
        else {
            return Err(backend_error("record compute", "no compute pass is open"));
        };
        command(encoder);

        if stamped {
            state.close_pass();
        }

        self.count_command(state)
    }

    /// Records `command`, which encodes copies, outside any compute pass.
    fn record_blit(
        &self,
        state: &mut State,
        command: impl FnOnce(&ProtocolObject<dyn MTLBlitCommandEncoder>),
    ) -> Result<(), GpuError> {
        self.check_faults()?;

        state.begin(&self.device.queue)?;
        state.close_pass();

        autoreleasepool(|_| {
            let Some(recording) = state.recording.as_ref() else {
                return Err(backend_error(
                    "open a blit pass",
                    "no command buffer is recording",
                ));
            };

            let created = recording.command_buffer.blitCommandEncoder();
            let Some(encoder) = created else {
                return Err(backend_error(
                    "open a blit pass",
                    "blitCommandEncoder returned nil",
                ));
            };

            command(&encoder);
            encoder.endEncoding();
            Ok(())
        })?;

        self.count_command(state)
    }

    /// Counts one recorded command, submitting the command buffer once it is full.
    fn count_command(&self, state: &mut State) -> Result<(), GpuError> {
        let Some(recording) = state.recording.as_mut() else {
            return Ok(());
        };

        recording.commands += 1;
        if recording.commands >= COMMANDS_PER_BATCH {
            self.flush(state)?;
        }

        Ok(())
    }

    /// Submits the command buffer being recorded and returns the fence value that covers every
    /// command recorded so far.
    ///
    /// Finished command buffers and dropped buffers are freed after the submission.
    fn flush(&self, state: &mut State) -> Result<u64, GpuError> {
        state.close_pass();
        let Some(recording) = state.recording.take() else {
            return Ok(state.submitted);
        };

        let value = state.submitted + 1;
        autoreleasepool(|_| {
            if let Some(event) = &self.shared_event {
                let event_ref: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&**event);
                recording.command_buffer.encodeSignalEvent_value(event_ref, value);
            }

            recording.command_buffer.commit();
        });

        state.submitted = value;

        {
            let mut submissions = lock(&self.submissions);
            submissions.in_flight.push(InFlight {
                value,
                raw: recording.command_buffer,
            });
        }

        self.reclaim_locked(state)?;
        Ok(value)
    }

    /// Submits everything recorded and starts a command buffer that waits on the GPU for it.
    ///
    /// Commands recorded next start only once the earlier work has finished. Without a shared
    /// event the host waits instead.
    fn record_barrier(&self, state: &mut State) -> Result<(), GpuError> {
        let value = self.flush(state)?;
        let Some(event) = &self.shared_event else {
            return self.wait(value);
        };

        state.begin(&self.device.queue)?;
        let Some(recording) = state.recording.as_ref() else {
            return self.wait(value);
        };

        let event_ref: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&**event);
        recording
            .command_buffer
            .encodeWaitForEvent_value(event_ref, value);
        Ok(())
    }

    /// Takes the push page with `push` written into it, or `None` when there is no push data.
    ///
    /// A full page is freed once the GPU is done with it, and a new one takes its place.
    fn push_page(&self, state: &mut State, push: &[u8]) -> Result<Option<(PushPage, u64)>, GpuError> {
        if push.is_empty() {
            return Ok(None);
        }

        if let Some(mut page) = state.push.take() {
            let written = page.write(push);
            if let Some(offset) = written {
                return Ok(Some((page, offset)));
            }

            let last_use = state.last_use();
            self.retire(state, page.memory, last_use);
        }

        let mut page = PushPage::new(&self.device.raw)?;
        let written = page.write(push);
        let Some(offset) = written else {
            let message = format!("{} push constant bytes do not fit a fresh page", push.len());
            return Err(GpuError::Backend(message));
        };

        Ok(Some((page, offset)))
    }

    /// Blocks until the GPU reaches `value`, or fails once a command buffer has failed on the GPU.
    ///
    /// The wait checks for failures every [FAULT_POLL_MS], so it fails soon after a fault rather
    /// than once the queue drains.
    fn wait(&self, value: u64) -> Result<(), GpuError> {
        if value == 0 {
            return self.check_faults();
        }

        if let Some(event) = &self.shared_event {
            loop {
                let reached = event.waitUntilSignaledValue_timeoutMS(value, FAULT_POLL_MS);
                self.check_faults()?;

                if reached {
                    self.last_completed.fetch_max(value, Ordering::Release);
                    return Ok(());
                }
            }
        }

        let target = {
            let submissions = lock(&self.submissions);
            submissions
                .in_flight
                .iter()
                .rev()
                .find(|submission| submission.value <= value)
                .map(|submission| submission.raw.clone())
        };
        if let Some(command_buffer) = target {
            command_buffer.waitUntilCompleted();
        }

        self.check_faults()?;
        self.last_completed.fetch_max(value, Ordering::Release);
        Ok(())
    }

    /// Fails when any command buffer has failed on the GPU.
    fn check_faults(&self) -> Result<(), GpuError> {
        let mut submissions = lock(&self.submissions);
        submissions.check()
    }

    /// Submits everything recorded and waits for it to finish.
    fn sync(&self) -> Result<(), GpuError> {
        let value = {
            let mut state = lock(&self.state);
            self.flush(&mut state)?
        };

        self.wait(value)?;
        self.reclaim()
    }

    /// Frees a dropped buffer now, or once the GPU finishes the work that may use it.
    fn release(&self, memory: MetalMemory) {
        let mut state = lock(&self.state);
        let last_use = state.last_use();
        self.retire(&mut state, memory, last_use);
    }

    /// Frees `memory` once the GPU passes `last_use`.
    fn retire(&self, state: &mut State, memory: MetalMemory, last_use: u64) {
        state.retired.push(Retired { memory, last_use });

        let reclaimed = self.reclaim_locked(state);
        if let Err(error) = reclaimed {
            self.free_warning.call_once(|| {
                tracing::warn!("cannot free dropped buffers, {error}");
            });
        }
    }

    fn reclaim(&self) -> Result<(), GpuError> {
        let mut state = lock(&self.state);
        self.reclaim_locked(&mut state)
    }

    /// Latest fence value the GPU has reached.
    pub(super) fn completed_fence_value(&self) -> Result<u64, GpuError> {
        if let Some(event) = &self.shared_event {
            let value = event.signaledValue();
            self.last_completed.fetch_max(value, Ordering::Release);
            return Ok(value);
        }

        let submissions = lock(&self.submissions);
        let mut completed = self.last_completed.load(Ordering::Acquire);
        for submission in &submissions.in_flight {
            let status = submission.raw.status();
            if status == MTLCommandBufferStatus::Completed || status == MTLCommandBufferStatus::Error {
                completed = completed.max(submission.value);
            }
        }
        self.last_completed.fetch_max(completed, Ordering::Release);
        Ok(completed)
    }

    /// Frees every retired buffer and command buffer the GPU has finished with, without blocking.
    ///
    /// Fails after freeing when a command buffer has failed on the GPU.
    fn reclaim_locked(&self, state: &mut State) -> Result<(), GpuError> {
        let completed = self.completed_fence_value()?;

        let fault = {
            let mut submissions = lock(&self.submissions);
            let fault = submissions.check();
            submissions
                .in_flight
                .retain(|submission| submission.value > completed);
            fault
        };

        state.retired.retain(|retired| retired.last_use > completed);
        fault
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        autoreleasepool(|_| {
            let submitted = {
                let mut state = lock(&self.state);
                let flushed = self.flush(&mut state);
                if let Err(error) = flushed {
                    tracing::warn!("cannot submit the last commands, {error}");
                }

                state.submitted
            };

            let waited = self.wait(submitted);
            if let Err(error) = waited {
                tracing::warn!("cannot wait for the GPU to finish, {error}");
            }

            let state = self.state.get_mut();
            let state = state.unwrap_or_else(PoisonError::into_inner);
            let submissions = self.submissions.get_mut();
            let submissions = submissions.unwrap_or_else(PoisonError::into_inner);

            submissions.in_flight.clear();
            state.retired.clear();
            state.push = None;
            self.readback.clear();
        });
    }
}

/// Locks `mutex`, carrying on past a panic on another thread.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn backend_error(action: &str, error: impl std::fmt::Display) -> GpuError {
    let message = format!("cannot {action}, {error}");
    GpuError::Backend(message)
}
