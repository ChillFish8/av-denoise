use std::collections::VecDeque;

use ash::vk;

use crate::GpuError;

/// Commands recorded before the open command buffer is submitted.
const COMMANDS_PER_SUBMIT: u32 = 512;

/// The kind of work a submission carries.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum QueueRole {
    Compute,
    Upload,
    Readback,
}

/// The device's queues, the role each serves, and the timeline semaphore every submission signals.
///
/// Every role maps to the lane's one queue, and each lane has its own timeline.
pub(super) struct QueueSet {
    family: u32,
    queues: Vec<vk::Queue>,
    timeline: vk::Semaphore,
}

impl QueueSet {
    /// Takes queue `index` of `family` for one lane.
    pub fn new(device: &ash::Device, family: u32, index: u32) -> Result<QueueSet, GpuError> {
        // SAFETY: the device was created with more than `index` queues in `family`.
        let compute = unsafe { device.get_device_queue(family, index) };

        let mut timeline_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline_info);
        // SAFETY: timeline semaphores are enabled, and the create info chain outlives the call.
        let created = unsafe { device.create_semaphore(&create_info, None) };
        let timeline = created.map_err(|error| backend_error("create the timeline semaphore", error))?;

        Ok(QueueSet {
            family,
            queues: vec![compute],
            timeline,
        })
    }

    /// The index of the queue `role` submits to.
    pub fn lane(&self, role: QueueRole) -> usize {
        match role {
            QueueRole::Compute | QueueRole::Upload | QueueRole::Readback => 0,
        }
    }

    pub fn queues(&self) -> &[vk::Queue] {
        &self.queues
    }

    pub fn family(&self) -> u32 {
        self.family
    }

    /// The highest timeline value the GPU has finished.
    pub fn completed(&self, device: &ash::Device) -> Result<u64, GpuError> {
        // SAFETY: the semaphore is a live timeline semaphore on this device.
        let counter = unsafe { device.get_semaphore_counter_value(self.timeline) };
        counter.map_err(|error| backend_error("read the timeline semaphore", error))
    }

    /// Blocks until the GPU finishes the submission that signals `value`.
    ///
    /// `value` must already be submitted.
    pub fn wait(&self, device: &ash::Device, value: u64) -> Result<(), GpuError> {
        let semaphores = [self.timeline];
        let values = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);

        // SAFETY: the semaphore is live, and every value waited on is already submitted, so the
        // wait ends unless the device is lost.
        let waited = unsafe { device.wait_semaphores(&wait_info, u64::MAX) };
        waited.map_err(|error| backend_error("wait for the GPU", error))
    }

    /// Submits `command_buffer` to `queue`, signalling `value` when it finishes.
    ///
    /// The caller holds the lock that guards every submission.
    fn submit(
        &self,
        device: &ash::Device,
        queue: vk::Queue,
        command_buffer: vk::CommandBuffer,
        value: u64,
    ) -> Result<(), GpuError> {
        let command_buffers = [command_buffer];
        let semaphores = [self.timeline];
        let values = [value];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
        let submit_info = vk::SubmitInfo::default()
            .command_buffers(&command_buffers)
            .signal_semaphores(&semaphores)
            .push_next(&mut timeline_info);

        // SAFETY: the command buffer is fully recorded, the caller serialises access to the
        // queue, and `value` is higher than every value signalled before.
        let submitted = unsafe { device.queue_submit(queue, &[submit_info], vk::Fence::null()) };
        submitted.map_err(|error| backend_error("submit work", error))
    }

    /// Destroys the semaphore. Every submission on this lane must have finished.
    pub fn destroy(&self, device: &ash::Device) {
        // SAFETY: every submission on this lane has finished, so none still uses the semaphore.
        unsafe { device.destroy_semaphore(self.timeline, None) };
    }
}

/// Records commands for one queue into an open command buffer.
///
/// Tracks per-buffer reads and writes inside the open command buffer and emits barriers only when
/// an access hazard or submission boundary requires one.
pub(super) struct Recorder {
    queue: vk::Queue,
    pool: vk::CommandPool,
    open: Option<vk::CommandBuffer>,
    commands: u32,
    /// Submitted command buffers and the timeline value each signals, oldest first.
    in_flight: VecDeque<(vk::CommandBuffer, u64)>,
    /// The timestamp query the next command writes after its barrier, with its pool.
    start_stamp: Option<(vk::QueryPool, u32)>,
    /// Buffers written in the open command buffer since the last full barrier, with their stage.
    pending_writes: Vec<(vk::Buffer, vk::PipelineStageFlags)>,
    /// Buffers read in the open command buffer since the last covering barrier, with their stage.
    pending_reads: Vec<(vk::Buffer, vk::PipelineStageFlags)>,
    /// Whether an earlier submission may have writes not yet made visible in this command buffer.
    needs_cross_submit_barrier: bool,
    /// Whether any command buffer has been submitted on this recorder.
    has_submitted: bool,
    /// The compute pipeline currently bound in the open command buffer.
    bound_pipeline: Option<vk::Pipeline>,
    /// Pipeline barriers emitted on this recorder.
    #[cfg(any(test, feature = "test-support"))]
    barriers_emitted: u64,
}

impl Recorder {
    pub fn new(device: &ash::Device, queues: &QueueSet, queue: vk::Queue) -> Result<Recorder, GpuError> {
        let create_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queues.family())
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: the create info is valid for this device.
        let created = unsafe { device.create_command_pool(&create_info, None) };
        let pool = created.map_err(|error| backend_error("create a command pool", error))?;

        Ok(Recorder {
            queue,
            pool,
            open: None,
            commands: 0,
            in_flight: VecDeque::new(),
            start_stamp: None,
            pending_writes: Vec::with_capacity(64),
            pending_reads: Vec::with_capacity(64),
            needs_cross_submit_barrier: false,
            has_submitted: false,
            bound_pipeline: None,
            #[cfg(any(test, feature = "test-support"))]
            barriers_emitted: 0,
        })
    }

    pub fn has_commands(&self) -> bool {
        self.commands > 0
    }

    pub fn is_full(&self) -> bool {
        self.commands >= COMMANDS_PER_SUBMIT
    }

    /// Pipeline barriers emitted on this recorder so far.
    #[cfg(any(test, feature = "test-support"))]
    pub fn barriers_emitted(&self) -> u64 {
        self.barriers_emitted
    }

    /// Marks `pipeline` as bound in the open command buffer and returns whether a bind is needed.
    pub fn select_pipeline(&mut self, pipeline: vk::Pipeline) -> bool {
        if self.bound_pipeline == Some(pipeline) {
            return false;
        }

        self.bound_pipeline = Some(pipeline);
        true
    }

    /// Opens a command buffer if none is, and emits any barrier needed for `reads` and `writes`.
    ///
    /// The returned command buffer takes exactly one command, then [Recorder::finish_command].
    pub fn begin_command(
        &mut self,
        device: &ash::Device,
        queues: &QueueSet,
        reads: &[vk::Buffer],
        writes: &[vk::Buffer],
        dst_stage: vk::PipelineStageFlags,
    ) -> Result<vk::CommandBuffer, GpuError> {
        let command_buffer = match self.open {
            Some(open) => open,
            None => self.open_command_buffer(device, queues)?,
        };

        self.prepare_access(device, command_buffer, reads, writes, dst_stage);
        self.write_start_stamp(device, command_buffer);
        Ok(command_buffer)
    }

    /// Emits the minimal barrier needed before a command at `dst_stage` accesses `reads` and `writes`.
    fn prepare_access(
        &mut self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        reads: &[vk::Buffer],
        writes: &[vk::Buffer],
        dst_stage: vk::PipelineStageFlags,
    ) {
        let read_after_write = reads
            .iter()
            .any(|buffer| has_pending(&self.pending_writes, *buffer));
        let write_after_write = writes
            .iter()
            .any(|buffer| has_pending(&self.pending_writes, *buffer));
        let raw_or_waw = self.needs_cross_submit_barrier || read_after_write || write_after_write;
        let war = writes
            .iter()
            .any(|buffer| has_pending(&self.pending_reads, *buffer));

        let all_stages = vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER
            | vk::PipelineStageFlags::DRAW_INDIRECT;

        if raw_or_waw {
            let mut src_stage = if self.needs_cross_submit_barrier {
                all_stages
            } else {
                vk::PipelineStageFlags::empty()
            };

            for &(_, stage) in &self.pending_writes {
                src_stage |= stage;
            }

            if war {
                for &(buffer, stage) in &self.pending_reads {
                    if writes.contains(&buffer) {
                        src_stage |= stage;
                    }
                }
            }

            let mut src_access = vk::AccessFlags::empty();
            if src_stage.contains(vk::PipelineStageFlags::COMPUTE_SHADER) {
                src_access |= vk::AccessFlags::SHADER_WRITE;
            }

            if src_stage.contains(vk::PipelineStageFlags::TRANSFER) {
                src_access |= vk::AccessFlags::TRANSFER_WRITE;
            }

            let full_dst_access = vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE
                | vk::AccessFlags::INDIRECT_COMMAND_READ;
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(full_dst_access);

            // SAFETY: the command buffer is in the recording state and only used under the lock.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    src_stage,
                    all_stages,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }

            #[cfg(any(test, feature = "test-support"))]
            {
                self.barriers_emitted += 1;
            }
            self.pending_writes.clear();
            self.pending_reads
                .retain(|(_, stage)| !src_stage.contains(*stage));
            self.needs_cross_submit_barrier = false;
        } else if war {
            let mut src_stage = vk::PipelineStageFlags::empty();
            for &(buffer, stage) in &self.pending_reads {
                if writes.contains(&buffer) {
                    src_stage |= stage;
                }
            }

            // SAFETY: the command buffer is in the recording state and only used under the lock.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    src_stage,
                    all_stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[],
                );
            }

            #[cfg(any(test, feature = "test-support"))]
            {
                self.barriers_emitted += 1;
            }
            self.pending_reads
                .retain(|(_, stage)| !src_stage.contains(*stage));
        }

        for &buffer in reads {
            record_pending(&mut self.pending_reads, buffer, dst_stage);
        }

        for &buffer in writes {
            record_pending(&mut self.pending_writes, buffer, dst_stage);
        }
    }

    /// Opens a command buffer if none is, without the barrier [Recorder::begin_command] records.
    ///
    /// Only for a command that needs no ordering against earlier writes, such as a bottom-of-pipe
    /// timestamp. The returned command buffer takes exactly one command, then
    /// [Recorder::finish_command].
    pub fn begin_unbarriered_command(
        &mut self,
        device: &ash::Device,
        queues: &QueueSet,
    ) -> Result<vk::CommandBuffer, GpuError> {
        let command_buffer = match self.open {
            Some(open) => open,
            None => self.open_command_buffer(device, queues)?,
        };

        self.write_start_stamp(device, command_buffer);
        Ok(command_buffer)
    }

    pub fn finish_command(&mut self) {
        self.commands += 1;
    }

    /// Has the next command write timestamp `query` of `pool` right after its barrier.
    pub fn stamp_next_command(&mut self, pool: vk::QueryPool, query: u32) {
        self.start_stamp = Some((pool, query));
    }

    /// Drops a timestamp [Recorder::stamp_next_command] asked for that no command has written yet.
    pub fn cancel_start_stamp(&mut self) {
        self.start_stamp = None;
    }

    /// Whether a timestamp [Recorder::stamp_next_command] asked for is still waiting for a command.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_start_stamp(&self) -> bool {
        self.start_stamp.is_some()
    }

    fn write_start_stamp(&mut self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let Some((pool, query)) = self.start_stamp.take() else {
            return;
        };

        // SAFETY: the command buffer is recording under the lock, and the query was reset before
        // the stamp was asked for.
        unsafe {
            device.cmd_write_timestamp(
                command_buffer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                pool,
                query,
            );
        }
    }

    /// Submits the open command buffer, signalling `value`.
    ///
    /// Returns false when there was nothing to submit.
    pub fn submit(&mut self, device: &ash::Device, queues: &QueueSet, value: u64) -> Result<bool, GpuError> {
        let Some(command_buffer) = self.open.take() else {
            return Ok(false);
        };
        self.commands = 0;
        self.pending_writes.clear();
        self.pending_reads.clear();
        self.bound_pipeline = None;

        // SAFETY: the command buffer is in the recording state.
        let ended = unsafe { device.end_command_buffer(command_buffer) };
        ended.map_err(|error| backend_error("end a command buffer", error))?;

        queues.submit(device, self.queue, command_buffer, value)?;
        self.in_flight.push_back((command_buffer, value));
        self.has_submitted = true;

        Ok(true)
    }

    /// Opens a command buffer, reusing one the GPU has finished with when there is one.
    fn open_command_buffer(
        &mut self,
        device: &ash::Device,
        queues: &QueueSet,
    ) -> Result<vk::CommandBuffer, GpuError> {
        let finished = self.take_finished(device, queues)?;

        let command_buffer = if let Some(finished) = finished {
            // SAFETY: the GPU has finished the submission that used this command buffer.
            let reset =
                unsafe { device.reset_command_buffer(finished, vk::CommandBufferResetFlags::empty()) };
            reset.map_err(|error| backend_error("reset a command buffer", error))?;
            finished
        } else {
            let allocate_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: the pool is live and only used under the lock.
            let allocated = unsafe { device.allocate_command_buffers(&allocate_info) };
            let mut allocated =
                allocated.map_err(|error| backend_error("allocate a command buffer", error))?;
            allocated.remove(0)
        };

        let begin_info =
            vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer is in the initial state.
        let begun = unsafe { device.begin_command_buffer(command_buffer, &begin_info) };
        begun.map_err(|error| backend_error("begin a command buffer", error))?;

        self.open = Some(command_buffer);
        self.pending_writes.clear();
        self.pending_reads.clear();
        self.bound_pipeline = None;
        self.needs_cross_submit_barrier = self.has_submitted;
        Ok(command_buffer)
    }

    /// Takes the oldest submitted command buffer if the GPU has finished it.
    fn take_finished(
        &mut self,
        device: &ash::Device,
        queues: &QueueSet,
    ) -> Result<Option<vk::CommandBuffer>, GpuError> {
        let Some((command_buffer, value)) = self.in_flight.front().copied() else {
            return Ok(None);
        };

        let completed = queues.completed(device)?;
        if value > completed {
            return Ok(None);
        }

        self.in_flight.pop_front();
        Ok(Some(command_buffer))
    }

    /// Destroys the pool and every command buffer in it. Every submission on this lane must have
    /// finished.
    pub fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: every submission on this lane has finished, so none still uses the pool's
        // command buffers.
        unsafe { device.destroy_command_pool(self.pool, None) };
        self.open = None;
        self.in_flight.clear();
        self.pending_writes.clear();
        self.pending_reads.clear();
        self.bound_pipeline = None;
        self.needs_cross_submit_barrier = false;
    }
}

fn has_pending(entries: &[(vk::Buffer, vk::PipelineStageFlags)], buffer: vk::Buffer) -> bool {
    entries.iter().any(|(pending, _)| *pending == buffer)
}

fn record_pending(
    entries: &mut Vec<(vk::Buffer, vk::PipelineStageFlags)>,
    buffer: vk::Buffer,
    stage: vk::PipelineStageFlags,
) {
    let entry = (buffer, stage);
    if !entries.contains(&entry) {
        entries.push(entry);
    }
}

pub(super) fn backend_error(action: &str, error: vk::Result) -> GpuError {
    let message = format!("cannot {action}, {error}");
    GpuError::Backend(message)
}

/// Records an inline update of `data` at the start of `target`.
///
/// The caller has checked `data` is non-empty, a multiple of 4 bytes, at most 65,536 bytes, and
/// fits inside `target`.
pub(super) fn record_update_buffer(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    target: vk::Buffer,
    data: &[u8],
) {
    // SAFETY: the command buffer is recording under the lock, `target` is live with
    // `TRANSFER_DST`, and `data` is non-empty, 4-byte aligned in length, at most 65,536 bytes, and
    // fits inside `target`.
    unsafe { device.cmd_update_buffer(command_buffer, target, 0, data) };
}
