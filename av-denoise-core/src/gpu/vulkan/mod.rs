mod device;
mod memory;
mod pipeline;
mod pipeline_cache;
mod queue;
mod timestamps;
mod transfer;

use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};

#[cfg(test)]
pub(crate) use self::device::SubgroupControl;
use self::device::VulkanDevice;
#[cfg(test)]
pub(crate) use self::memory::HeapBudget;
use self::memory::{BufferMemory, query_budgets};
pub(crate) use self::memory::{FitCheck, Intent};
use self::pipeline::{Pipelines, record_dispatch};
#[cfg(test)]
pub(crate) use self::pipeline_cache::{
    CacheIdentity,
    ENVELOPE_BYTES,
    cache_file,
    is_stale_sibling,
    seal,
    unseal,
};
use self::queue::{QueueRole, QueueSet, Recorder, record_update_buffer};
use self::timestamps::Timestamps;
#[cfg(test)]
pub(crate) use self::timestamps::elapsed_between;
#[cfg(test)]
pub(crate) use self::transfer::RING_SLOTS;
use self::transfer::{Ring, Slot, record_copy, record_copy_region, record_host_read_barrier};
use crate::gpu::client::MAX_BINDINGS;
use crate::gpu::shaders::KernelEntry;
use crate::gpu::{
    BoundRange,
    CopyRegion,
    Device,
    DeviceProperties,
    EnumeratedDevice,
    GpuError,
    OpenOptions,
    Placement,
};

/// The Vulkan side of a [GpuClient](crate::gpu::GpuClient).
pub(crate) struct VulkanBackend {
    core: Arc<Core>,
}

/// A buffer on a [VulkanBackend], released once the GPU is done with it.
pub(crate) struct VulkanBuffer {
    core: Arc<Core>,
    buffer: vk::Buffer,
    memory: Option<BufferMemory>,
    bytes: u64,
    placement: Placement,
}

impl VulkanBuffer {
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn placement(&self) -> Placement {
        self.placement
    }

    /// Whether the host can map the buffer's memory.
    #[cfg(test)]
    pub(crate) fn is_host_visible(&self) -> bool {
        self.memory.as_ref().is_some_and(BufferMemory::is_host_visible)
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        if let Some(memory) = self.memory.take() {
            self.core.release(memory, self.placement);
        }
    }
}

/// A slot made for one read. It is freed once the GPU is done with it, even when the reader panics.
struct OneOffSlot<'a> {
    core: &'a Core,
    slot: Slot,
}

impl Drop for OneOffSlot<'_> {
    fn drop(&mut self) {
        let slot = std::mem::take(&mut self.slot);
        self.core.retire_slot(slot);
    }
}

/// The device and everything made on it, shared by a client and its buffers.
struct Core {
    device: VulkanDevice,
    queues: QueueSet,
    staging: Ring,
    readback: Ring,
    pipelines: Pipelines,
    timestamps: Timestamps,
    state: Mutex<State>,
}

/// What recording and allocating change, guarded by one lock.
struct State {
    allocator: ManuallyDrop<Allocator>,
    fit: FitCheck,
    /// One recorder per queue, in [QueueSet::queues] order.
    recorders: Vec<Recorder>,
    /// The timeline value of the latest submission.
    submitted: u64,
    /// Dropped buffers the GPU may still use.
    retired: Vec<Retired>,
}

struct Retired {
    memory: BufferMemory,
    /// The heap the memory is tracked against.
    heap: Option<usize>,
    last_use: u64,
}

impl State {
    /// The timeline value after which everything recorded so far has finished.
    fn pending_value(&self) -> u64 {
        let open = self
            .recorders
            .iter()
            .filter(|recorder| recorder.has_commands())
            .count();

        self.submitted + open as u64
    }
}

impl VulkanBackend {
    pub(crate) fn enumerate() -> Result<Vec<EnumeratedDevice>, GpuError> {
        VulkanDevice::enumerate()
    }

    pub(crate) fn open(selector: Device, options: &OpenOptions) -> Result<VulkanBackend, GpuError> {
        let device = VulkanDevice::open(selector, options.disable_f16)?;
        let queues = QueueSet::new(&device.device, device.family)?;

        let resolved_cache_dir = if options.disable_pipeline_cache {
            None
        } else {
            options
                .pipeline_cache_dir
                .clone()
                .or_else(pipeline_cache::default_dir)
        };
        let cache_dir = resolved_cache_dir.as_deref();
        let created = Pipelines::new(&device, cache_dir);
        let mut pipelines = match created {
            Ok(pipelines) => pipelines,
            Err(error) => {
                queues.destroy(&device.device);
                return Err(error);
            },
        };

        let allocator_info = AllocatorCreateDesc {
            instance: device.instance.clone(),
            device: device.device.clone(),
            physical_device: device.physical,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        };
        let created = Allocator::new(&allocator_info);
        let allocator = match created {
            Ok(allocator) => allocator,
            Err(error) => {
                pipelines.destroy(&device.device);
                queues.destroy(&device.device);
                let message = format!("cannot create the allocator, {error}");
                return Err(GpuError::Device(message));
            },
        };

        let fit = FitCheck::new(&device.memory, options.heap_budget_override);
        let state = State {
            allocator: ManuallyDrop::new(allocator),
            fit,
            recorders: Vec::new(),
            submitted: 0,
            retired: Vec::new(),
        };
        let core = Core {
            device,
            queues,
            staging: Ring::new(),
            readback: Ring::new(),
            pipelines,
            timestamps: Timestamps::new(),
            state: Mutex::new(state),
        };

        {
            let mut state = lock(&core.state);
            for queue in core.queues.queues() {
                let recorder = Recorder::new(&core.device.device, &core.queues, *queue)?;
                state.recorders.push(recorder);
            }
        }

        let core = Arc::new(core);
        Ok(VulkanBackend { core })
    }

    pub(crate) fn properties(&self) -> &DeviceProperties {
        &self.core.device.properties
    }

    pub(crate) fn has_timestamps(&self) -> bool {
        self.core.device.timestamp_valid_bits > 0
    }

    /// Copies `data` into a new device-only buffer through the staging ring.
    pub(crate) fn upload(&self, data: &[u8]) -> Result<VulkanBuffer, GpuError> {
        self.upload_staged(data)
    }

    /// Copies `data` into a new buffer, writing it in place when host-mapped device memory fits.
    pub(crate) fn upload_read_only(&self, data: &[u8]) -> Result<VulkanBuffer, GpuError> {
        let bytes = data.len() as u64;

        let placement = {
            let mut state = lock(&self.core.state);
            self.core.refresh_budgets(&mut state);
            state.fit.choose(bytes, Intent::HostWrite)
        };

        if placement == Placement::HostMappedDevice {
            let mapped = self.upload_mapped(data)?;
            if let Some(buffer) = mapped {
                return Ok(buffer);
            }
        }

        self.upload_staged(data)
    }

    /// Allocates a device buffer of `bytes`. Its contents are undefined.
    pub(crate) fn alloc(&self, bytes: u64) -> Result<VulkanBuffer, GpuError> {
        self.allocate(bytes, Placement::Device)
    }

    /// Queues a copy of `region` from `source` into `target`.
    ///
    /// The caller has checked the region lies inside both buffers and the source and target
    /// windows do not overlap.
    pub(crate) fn copy_range(
        &self,
        source: &VulkanBuffer,
        target: &VulkanBuffer,
        region: &CopyRegion,
    ) -> Result<(), GpuError> {
        self.check_owned(source)?;
        self.check_owned(target)?;

        let copy = vk::BufferCopy {
            src_offset: region.source_offset,
            dst_offset: region.target_offset,
            size: region.bytes,
        };

        let device = &self.core.device.device;
        let mut state = lock(&self.core.state);
        self.core.record(
            &mut state,
            QueueRole::Compute,
            &[source.buffer],
            &[target.buffer],
            vk::PipelineStageFlags::TRANSFER,
            |command_buffer, _| {
                record_copy_region(device, command_buffer, source.buffer, target.buffer, copy);
            },
        )?;

        Ok(())
    }

    /// Queues an inline update of `data` at the start of `target`.
    ///
    /// The caller has checked `data` is non-empty, a multiple of 4 bytes, at most 65,536 bytes,
    /// and fits inside `target`.
    pub(crate) fn write_small(&self, target: &VulkanBuffer, data: &[u8]) -> Result<(), GpuError> {
        self.check_owned(target)?;

        let device = &self.core.device.device;
        let mut state = lock(&self.core.state);
        self.core.record(
            &mut state,
            QueueRole::Compute,
            &[],
            &[target.buffer],
            vk::PipelineStageFlags::TRANSFER,
            |command_buffer, _| {
                record_update_buffer(device, command_buffer, target.buffer, data);
            },
        )?;

        Ok(())
    }

    /// Queues one dispatch of `kernel` with `buffers[n]` bound at each binding number `n` the
    /// kernel reads.
    ///
    /// The caller has checked the spec, push and binding counts against the kernel, and every
    /// binding window against its buffer.
    pub(crate) fn dispatch(
        &self,
        kernel: &'static KernelEntry,
        spec: &[u32],
        push: &[u8],
        buffers: &[BoundRange<'_, VulkanBuffer>],
        groups: [u32; 3],
    ) -> Result<(), GpuError> {
        let count = kernel.bindings.len();
        if count > MAX_BINDINGS {
            return Err(GpuError::LaunchMismatch {
                name: kernel.name,
                what: "bindings or fewer",
                expected: MAX_BINDINGS,
                got: count,
            });
        }

        let mut infos = [vk::DescriptorBufferInfo::default(); MAX_BINDINGS];
        let mut reads = [vk::Buffer::null(); MAX_BINDINGS];
        let mut read_count = 0;
        let mut writes = [vk::Buffer::null(); MAX_BINDINGS];
        let mut write_count = 0;

        for (slot, &binding) in infos[..count].iter_mut().zip(kernel.bindings) {
            let bound = &buffers[binding as usize];
            self.check_owned(bound.buffer)?;

            let raw = bound.buffer.buffer;
            let range = if bound.whole { vk::WHOLE_SIZE } else { bound.bytes };
            *slot = vk::DescriptorBufferInfo {
                buffer: raw,
                offset: bound.offset,
                range,
            };

            if kernel.is_writable_binding(binding) {
                writes[write_count] = raw;
                write_count += 1;
            } else {
                reads[read_count] = raw;
                read_count += 1;
            }
        }

        let device = &self.core.device;
        let pipeline = self.core.pipelines.get(&device.device, kernel, spec)?;
        let infos = &infos[..count];
        let reads = &reads[..read_count];
        let writes = &writes[..write_count];

        let mut state = lock(&self.core.state);
        self.core.record(
            &mut state,
            QueueRole::Compute,
            reads,
            writes,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            |command_buffer, recorder| {
                let bind = recorder.select_pipeline(pipeline.pipeline);
                let descriptors = kernel.bindings.iter().copied().zip(infos);
                record_dispatch(device, command_buffer, pipeline, bind, descriptors, push, groups);
            },
        )?;

        Ok(())
    }

    /// Builds the compute pipeline for `kernel` with `spec` without recording a dispatch.
    pub(crate) fn prebuild(&self, kernel: &'static KernelEntry, spec: &[u32]) -> Result<(), GpuError> {
        let device = &self.core.device.device;
        self.core.pipelines.get(device, kernel, spec)?;
        Ok(())
    }

    /// Pipelines built since the client opened.
    #[cfg_attr(not(test), expect(dead_code, reason = "used by pipeline cache tests"))]
    pub(crate) fn pipeline_builds(&self) -> u64 {
        self.core.pipelines.builds()
    }

    /// Runs `reader` over the buffer's bytes once every queued write to it has finished.
    ///
    /// A reader holds its slot until it returns. When every ring slot is held, the read goes
    /// through a slot made for it alone, so one reader never waits on another.
    pub(crate) fn read_with<R>(
        &self,
        buffer: &VulkanBuffer,
        reader: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, GpuError> {
        self.check_owned(buffer)?;

        if buffer.bytes == 0 {
            return Ok(reader(&[]));
        }

        let free = self.core.readback.try_free_slot();
        if let Some(mut slot) = free {
            let grown = self.core.readback.grown_size(buffer.bytes);
            return self.read_through(&mut slot, grown, buffer, reader);
        }

        let mut one_off = OneOffSlot {
            core: &self.core,
            slot: Slot::default(),
        };
        self.read_through(&mut one_off.slot, buffer.bytes, buffer, reader)
    }

    /// Copies `buffer` into `slot`, waits for the copy, then runs `reader` over the slot.
    ///
    /// The slot grows to `grown` bytes when it is too small.
    fn read_through<R>(
        &self,
        slot: &mut Slot,
        grown: u64,
        buffer: &VulkanBuffer,
        reader: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, GpuError> {
        let device = &self.core.device.device;
        self.core.prepare_slot(slot, buffer.bytes, grown)?;
        let slot_buffer = slot.buffer();

        let value = {
            let mut state = lock(&self.core.state);
            let last_use = self.core.record(
                &mut state,
                QueueRole::Readback,
                &[buffer.buffer],
                &[slot_buffer],
                vk::PipelineStageFlags::TRANSFER,
                |command_buffer, _| {
                    record_copy(device, command_buffer, buffer.buffer, slot_buffer, buffer.bytes);
                    record_host_read_barrier(device, command_buffer);
                },
            )?;
            slot.last_use = last_use;
            self.core.flush(&mut state)?;

            last_use
        };

        self.core.queues.wait(device, value)?;
        self.core.reclaim()?;

        let mapped = slot.mapped(buffer.bytes as usize)?;
        Ok(reader(mapped))
    }

    /// Bytes the transfer rings and one-off read slots hold.
    #[cfg(test)]
    pub(crate) fn transfer_bytes(&self) -> u64 {
        let state = lock(&self.core.state);
        let heap = state.fit.transfer_heap();
        state.fit.tracked_in(heap)
    }

    /// Pipeline barriers emitted across all recorders so far.
    #[cfg(test)]
    pub(crate) fn barriers_emitted(&self) -> u64 {
        let state = lock(&self.core.state);
        state.recorders.iter().map(Recorder::barriers_emitted).sum()
    }

    /// Submits everything queued and waits for the GPU to finish it.
    pub(crate) fn sync(&self) -> Result<(), GpuError> {
        let value = {
            let mut state = lock(&self.core.state);
            self.core.flush(&mut state)?
        };

        if value > 0 {
            self.core.queues.wait(&self.core.device.device, value)?;
        }

        self.core.reclaim()
    }

    /// Writes `data` straight into host-mapped device memory.
    ///
    /// The buffer gets its own memory object, so the heap commits exactly what the fit check
    /// counted. Returns `None` when the memory cannot be had, so the caller stages the upload instead.
    fn upload_mapped(&self, data: &[u8]) -> Result<Option<VulkanBuffer>, GpuError> {
        let bytes = data.len() as u64;
        let device = &self.core.device.device;

        let memory = {
            let mut state = lock(&self.core.state);
            let created = BufferMemory::new(
                device,
                &mut state.allocator,
                bytes,
                MemoryLocation::CpuToGpu,
                true,
            );
            let memory = match created {
                Ok(memory) => memory,
                Err(GpuError::OutOfMemory { .. }) => return Ok(None),
                Err(other) => return Err(other),
            };

            if !memory.is_device_local() {
                memory.destroy(device, &mut state.allocator);
                return Ok(None);
            }

            state.fit.track(Placement::HostMappedDevice, memory.size());
            memory
        };

        let mut buffer = self.wrap(memory, bytes, Placement::HostMappedDevice);
        let mapped = buffer.memory.as_mut().and_then(BufferMemory::mapped_mut);
        let Some(mapped) = mapped else {
            return Ok(None);
        };

        mapped[..data.len()].copy_from_slice(data);
        Ok(Some(buffer))
    }

    /// Copies `data` into a device buffer through the staging ring.
    fn upload_staged(&self, data: &[u8]) -> Result<VulkanBuffer, GpuError> {
        let bytes = data.len() as u64;
        let buffer = self.allocate(bytes, Placement::DeviceWithStaging)?;
        if bytes == 0 {
            return Ok(buffer);
        }

        let mut slot = self.core.staging.next_slot();
        let grown = self.core.staging.grown_size(bytes);
        self.core.prepare_slot(&mut slot, bytes, grown)?;
        let staged = slot.mapped_mut(data.len())?;
        staged.copy_from_slice(data);
        let slot_buffer = slot.buffer();

        let device = &self.core.device.device;
        let mut state = lock(&self.core.state);
        let last_use = self.core.record(
            &mut state,
            QueueRole::Upload,
            &[slot_buffer],
            &[buffer.buffer],
            vk::PipelineStageFlags::TRANSFER,
            |command_buffer, _| {
                record_copy(device, command_buffer, slot_buffer, buffer.buffer, bytes);
            },
        )?;
        slot.last_use = last_use;

        Ok(buffer)
    }

    fn allocate(&self, bytes: u64, placement: Placement) -> Result<VulkanBuffer, GpuError> {
        let device = &self.core.device.device;

        let memory = {
            let mut state = lock(&self.core.state);
            let memory = BufferMemory::new(
                device,
                &mut state.allocator,
                bytes,
                MemoryLocation::GpuOnly,
                false,
            )?;
            state.fit.track(placement, memory.size());
            memory
        };

        Ok(self.wrap(memory, bytes, placement))
    }

    fn wrap(&self, memory: BufferMemory, bytes: u64, placement: Placement) -> VulkanBuffer {
        VulkanBuffer {
            core: Arc::clone(&self.core),
            buffer: memory.buffer,
            memory: Some(memory),
            bytes,
            placement,
        }
    }

    fn check_owned(&self, buffer: &VulkanBuffer) -> Result<(), GpuError> {
        if Arc::ptr_eq(&self.core, &buffer.core) {
            return Ok(());
        }

        let message = "the buffer belongs to another client".to_string();
        Err(GpuError::Backend(message))
    }
}

impl Core {
    /// Records one command for `role` with hazard-tracked barriers and returns its timeline value.
    fn record(
        &self,
        state: &mut State,
        role: QueueRole,
        reads: &[vk::Buffer],
        writes: &[vk::Buffer],
        dst_stage: vk::PipelineStageFlags,
        command: impl FnOnce(vk::CommandBuffer, &mut Recorder),
    ) -> Result<u64, GpuError> {
        let device = &self.device.device;
        let lane = self.queues.lane(role);

        let recorder = &mut state.recorders[lane];
        let command_buffer = recorder.begin_command(device, &self.queues, reads, writes, dst_stage)?;
        command(command_buffer, recorder);
        recorder.finish_command();
        let full = recorder.is_full();

        let last_use = state.pending_value();
        if full {
            self.flush(state)?;
        }

        Ok(last_use)
    }

    /// Records a command without buffer hazard tracking or barriers.
    ///
    /// Only for a command that needs no ordering against earlier writes.
    fn record_unbarriered(
        &self,
        state: &mut State,
        role: QueueRole,
        command: impl FnOnce(vk::CommandBuffer),
    ) -> Result<u64, GpuError> {
        let device = &self.device.device;
        let lane = self.queues.lane(role);

        let recorder = &mut state.recorders[lane];
        let command_buffer = recorder.begin_unbarriered_command(device, &self.queues)?;
        command(command_buffer);
        recorder.finish_command();
        let full = recorder.is_full();

        let last_use = state.pending_value();
        if full {
            self.flush(state)?;
        }

        Ok(last_use)
    }

    /// Submits every open command buffer and returns the latest timeline value.
    fn flush(&self, state: &mut State) -> Result<u64, GpuError> {
        let device = &self.device.device;

        for recorder in &mut state.recorders {
            let value = state.submitted + 1;
            let submitted = recorder.submit(device, &self.queues, value)?;
            if submitted {
                state.submitted = value;
            }
        }

        Ok(state.submitted)
    }

    /// Blocks until the GPU reaches `value`, submitting it first if it is still open.
    fn wait_for(&self, value: u64) -> Result<(), GpuError> {
        if value == 0 {
            return Ok(());
        }

        {
            let mut state = lock(&self.state);
            if value > state.submitted {
                self.flush(&mut state)?;
            }
        }

        self.queues.wait(&self.device.device, value)
    }

    /// Waits until the GPU is done with `slot`, then grows it to `grown` bytes if it holds less
    /// than `bytes`.
    ///
    /// Slots use host-cached memory, which suits both the staging writes and the readback reads.
    fn prepare_slot(&self, slot: &mut Slot, bytes: u64, grown: u64) -> Result<(), GpuError> {
        self.wait_for(slot.last_use)?;

        if slot.capacity() >= bytes {
            return Ok(());
        }

        let device = &self.device.device;
        let mut state = lock(&self.state);
        let heap = state.fit.transfer_heap();
        if let Some(previous) = slot.memory.take() {
            let previous_bytes = previous.size();
            previous.destroy(device, &mut state.allocator);
            state.fit.untrack_heap(heap, previous_bytes);
        }

        let memory = BufferMemory::new(
            device,
            &mut state.allocator,
            grown,
            MemoryLocation::GpuToCpu,
            false,
        )?;
        state.fit.track_heap(heap, memory.size());
        slot.memory = Some(memory);

        Ok(())
    }

    /// Frees a slot made for one read, once the GPU is done with it.
    fn retire_slot(&self, slot: Slot) {
        let Some(memory) = slot.memory else {
            return;
        };

        let mut state = lock(&self.state);
        let heap = state.fit.transfer_heap();
        self.retire(&mut state, memory, heap, slot.last_use);
    }

    /// Updates the fit check with the heap budgets the driver reports, when it reports them.
    fn refresh_budgets(&self, state: &mut State) {
        if !self.device.memory_budget {
            return;
        }

        let budgets = query_budgets(&self.device.instance, self.device.physical);
        state.fit.set_budgets(budgets);
    }

    /// Frees a dropped buffer now, or once the GPU finishes the work that may use it.
    fn release(&self, memory: BufferMemory, placement: Placement) {
        let mut state = lock(&self.state);
        let last_use = state.pending_value();
        let heap = state.fit.heap_of(placement);
        self.retire(&mut state, memory, heap, last_use);
    }

    /// Frees `memory` once the GPU passes `last_use`.
    fn retire(&self, state: &mut State, memory: BufferMemory, heap: Option<usize>, last_use: u64) {
        state.retired.push(Retired {
            memory,
            heap,
            last_use,
        });

        let reclaimed = self.reclaim_locked(state);
        if let Err(error) = reclaimed {
            tracing::warn!("cannot free dropped buffers, {error}");
        }
    }

    fn reclaim(&self) -> Result<(), GpuError> {
        let mut state = lock(&self.state);
        self.reclaim_locked(&mut state)
    }

    /// Frees every retired buffer the GPU has finished with.
    fn reclaim_locked(&self, state: &mut State) -> Result<(), GpuError> {
        if state.retired.is_empty() {
            return Ok(());
        }

        let device = &self.device.device;
        let completed = self.queues.completed(device)?;

        let mut index = 0;
        while index < state.retired.len() {
            if state.retired[index].last_use > completed {
                index += 1;
                continue;
            }

            let retired = state.retired.swap_remove(index);
            let bytes = retired.memory.size();
            retired.memory.destroy(device, &mut state.allocator);
            state.fit.untrack_heap(retired.heap, bytes);
        }

        Ok(())
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        let device = &self.device.device;

        // SAFETY: waiting for idle has no preconditions beyond a live device.
        let idle = unsafe { device.device_wait_idle() };
        if let Err(error) = idle {
            tracing::warn!("cannot wait for the GPU to finish, {error}");
        }

        self.pipelines.save_if_changed(device);
        self.pipelines.destroy(device);
        self.timestamps.destroy(device);

        let state = self.state.get_mut();
        let state = state.unwrap_or_else(PoisonError::into_inner);

        for retired in state.retired.drain(..) {
            retired.memory.destroy(device, &mut state.allocator);
        }

        let slots = self.staging.slots_mut().chain(self.readback.slots_mut());
        for slot in slots {
            if let Some(memory) = slot.memory.take() {
                memory.destroy(device, &mut state.allocator);
            }
        }

        for recorder in &mut state.recorders {
            recorder.destroy(device);
        }

        self.queues.destroy(device);

        // SAFETY: every allocation is freed above and the allocator is never used again. It is
        // dropped before the device it was made on.
        unsafe { ManuallyDrop::drop(&mut state.allocator) };
    }
}

/// Locks `mutex`, carrying on past a panic on another thread.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
