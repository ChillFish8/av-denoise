mod device;
mod memory;
mod pipeline;
mod pipeline_cache;
mod queue;
mod timestamps;
mod transfer;

use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use gpu_allocator::{AllocationSizes, MemoryLocation};

#[cfg(any(test, feature = "test-support"))]
pub use self::device::SubgroupControl;
use self::device::VulkanDevice;
#[cfg(any(test, feature = "test-support"))]
pub use self::memory::HeapBudget;
use self::memory::{BufferMemory, query_budgets};
pub use self::memory::{FitCheck, Intent};
use self::pipeline::{FastPipelineCache, Pipelines, record_dispatch, record_dispatch_indirect};
#[cfg(any(test, feature = "test-support"))]
pub use self::pipeline_cache::{CacheIdentity, ENVELOPE_BYTES, cache_file, is_stale_sibling, seal, unseal};
use self::queue::{QueueRole, QueueSet, Recorder, record_update_buffer};
#[cfg(any(test, feature = "test-support"))]
pub use self::timestamps::elapsed_between;
use self::timestamps::{AsyncTimestamps, Timestamps};
pub(crate) use self::timestamps::{VulkanAsyncSpan, VulkanPendingSpan};
#[cfg(any(test, feature = "test-support"))]
pub use self::transfer::RING_SLOTS;
use self::transfer::{
    MAX_POOLED_TRANSFER_BYTES,
    ReadbackPool,
    Ring,
    Slot,
    record_copy,
    record_copy_region,
    record_host_read_barrier,
};
use crate::client::MAX_BINDINGS;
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

/// The Vulkan side of a [GpuClient](crate::GpuClient), bound to one queue lane.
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
    #[cfg(any(test, feature = "test-support"))]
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

/// Byte alignment for every slice packed into a batched readback staging buffer.
const READBACK_ALIGN: u64 = 16;

/// Largest device-local heap size at or below which smaller allocator blocks are used.
const LOW_VRAM_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Device memory block size for low-VRAM GPUs.
const LOW_VRAM_DEVICE_BLOCK_BYTES: u64 = 64 * 1024 * 1024;

/// Host memory block size for low-VRAM GPUs.
const LOW_VRAM_HOST_BLOCK_BYTES: u64 = 32 * 1024 * 1024;

/// One packed slice inside a batched readback staging buffer.
#[derive(Copy, Clone)]
struct ReadSlice {
    offset: usize,
    bytes: usize,
}

/// An in-flight batched Vulkan readback that owns its staging slot until finished or dropped.
pub(crate) struct VulkanPendingBatch {
    core: Arc<Core>,
    slot: Option<Slot>,
    pooled: bool,
    timeline_value: u64,
    total_bytes: usize,
    slices: Vec<ReadSlice>,
}

impl VulkanPendingBatch {
    /// Whether the readback copy has finished on the GPU without blocking.
    pub(crate) fn is_ready(&self) -> Result<bool, GpuError> {
        if self.timeline_value == 0 {
            return Ok(true);
        }

        let completed = self.core.queues.completed(&self.core.device.device)?;
        Ok(completed >= self.timeline_value)
    }

    /// Waits for the readback copy and runs `reader` over every packed slice in order.
    pub(crate) fn finish_with<R>(self, reader: impl FnOnce(&[&[u8]]) -> R) -> Result<R, GpuError> {
        if self.timeline_value > 0 {
            let device = &self.core.device.device;
            self.core.queues.wait(device, self.timeline_value)?;
            self.core.reclaim()?;
        }

        let mapped = match self.slot.as_ref() {
            Some(slot) => slot.mapped(self.total_bytes)?,
            None => &[],
        };

        let mut views = Vec::with_capacity(self.slices.len());
        for slice in &self.slices {
            let end = slice.offset + slice.bytes;
            views.push(&mapped[slice.offset..end]);
        }

        Ok(reader(&views))
    }
}

impl Drop for VulkanPendingBatch {
    fn drop(&mut self) {
        let Some(mut slot) = self.slot.take() else {
            return;
        };

        slot.last_use = slot.last_use.max(self.timeline_value);
        if let Some(retired) = self.core.readback.checkin(slot, self.pooled) {
            self.core.retire_slot(retired);
        }
    }
}

/// What every queue lane of a device shares.
struct Shared {
    memory: Mutex<Memory>,
    pipelines: Pipelines,
    device: VulkanDevice,
}

/// What allocating changes, guarded by one lock. Taken after a lane's own lock, never before.
struct Memory {
    allocator: ManuallyDrop<Allocator>,
    fit: FitCheck,
}

/// One queue lane: its queue, timeline, staging rings and recorder, plus the shared device.
///
/// Each worker's client submits to its own lane, so lanes never contend with each other.
struct Core {
    queues: QueueSet,
    staging: Ring,
    readback: ReadbackPool,
    timestamps: Timestamps,
    async_timestamps: AsyncTimestamps,
    state: Mutex<State>,
    shared: Arc<Shared>,
}

impl Deref for Core {
    type Target = Shared;

    fn deref(&self) -> &Shared {
        &self.shared
    }
}

/// What recording changes on one lane, guarded by one lock.
struct State {
    /// One recorder per queue, in [QueueSet::queues] order.
    recorders: Vec<Recorder>,
    /// Lane-local pipeline cache populated on demand from [Shared::pipelines].
    pipeline_cache: FastPipelineCache,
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

    /// Opens the device and returns one backend per queue lane.
    pub(crate) fn open(selector: Device, options: &OpenOptions) -> Result<Vec<VulkanBackend>, GpuError> {
        let requested = requested_queues(options);
        let device = VulkanDevice::open(selector, options.disable_f16, requested)?;
        let lanes = device.queue_count;

        let resolved_cache_dir = if options.disable_pipeline_cache {
            None
        } else {
            options
                .pipeline_cache_dir
                .clone()
                .or_else(pipeline_cache::default_dir)
        };
        let cache_dir = resolved_cache_dir.as_deref();
        let mut pipelines = Pipelines::new(&device, cache_dir)?;

        let sizes = allocation_sizes(&device.memory);
        let allocator_info = AllocatorCreateDesc {
            instance: device.instance.clone(),
            device: device.device.clone(),
            physical_device: device.physical,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: sizes,
        };
        let created = Allocator::new(&allocator_info);
        let allocator = match created {
            Ok(allocator) => allocator,
            Err(error) => {
                pipelines.destroy(&device.device);
                let message = format!("cannot create the allocator, {error}");
                return Err(GpuError::Device(message));
            },
        };

        let fit = FitCheck::new(&device.memory, options.heap_budget_override);
        let memory = Memory {
            allocator: ManuallyDrop::new(allocator),
            fit,
        };
        let shared = Arc::new(Shared {
            memory: Mutex::new(memory),
            pipelines,
            device,
        });

        let mut backends = Vec::with_capacity(lanes as usize);
        for index in 0..lanes {
            let core = Core::new(&shared, index)?;
            backends.push(VulkanBackend { core: Arc::new(core) });
        }

        Ok(backends)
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
            let mut memory = lock(&self.core.memory);
            self.core.refresh_budgets(&mut memory);
            memory.fit.choose(bytes, Intent::HostWrite)
        };

        if placement == Placement::HostMappedDevice {
            let mapped = self.upload_mapped(data)?;
            if let Some(buffer) = mapped {
                return Ok(buffer);
            }
        }

        self.upload_staged(data)
    }

    /// Copies `data` into the start of `target` through the staging ring.
    pub(crate) fn upload_into(&self, target: &VulkanBuffer, data: &[u8]) -> Result<(), GpuError> {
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

        if bytes > MAX_POOLED_TRANSFER_BYTES {
            let mut slot = Slot::default();
            let recorded = self.record_upload(&mut slot, target, data);
            self.core.retire_slot(slot);
            return recorded;
        }

        let mut slot = self.core.staging.next_slot();
        self.record_upload(&mut slot, target, data)
    }

    fn record_upload(&self, slot: &mut Slot, target: &VulkanBuffer, data: &[u8]) -> Result<(), GpuError> {
        let bytes = data.len() as u64;
        self.core.prepare_slot(slot, bytes)?;
        let staged = slot.mapped_mut(data.len())?;
        staged.copy_from_slice(data);
        let slot_buffer = slot.buffer();

        let device = &self.core.device.device;
        let mut state = lock(&self.core.state);
        let last_use = self.core.record(
            &mut state,
            QueueRole::Upload,
            &[slot_buffer],
            &[target.buffer],
            vk::PipelineStageFlags::TRANSFER,
            |command_buffer, _| {
                record_copy(device, command_buffer, slot_buffer, target.buffer, bytes);
            },
        )?;
        slot.last_use = last_use;

        Ok(())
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
        let infos = &infos[..count];
        let reads = &reads[..read_count];
        let writes = &writes[..write_count];

        let mut state = lock(&self.core.state);
        let pipeline = state
            .pipeline_cache
            .get(&self.core.pipelines, &device.device, kernel, spec)?;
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

    /// Queues one indirect dispatch of `kernel` using `[x, y, z]` group counts from `indirect`.
    pub(crate) fn dispatch_indirect(
        &self,
        kernel: &'static KernelEntry,
        spec: &[u32],
        push: &[u8],
        buffers: &[BoundRange<'_, VulkanBuffer>],
        indirect: &VulkanBuffer,
        indirect_offset: u64,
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

        self.check_owned(indirect)?;

        let mut infos = [vk::DescriptorBufferInfo::default(); MAX_BINDINGS];
        let mut reads = [vk::Buffer::null(); MAX_BINDINGS + 1];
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

        reads[read_count] = indirect.buffer;
        read_count += 1;

        let device = &self.core.device;
        let infos = &infos[..count];
        let reads = &reads[..read_count];
        let writes = &writes[..write_count];
        let dst_stage = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT;

        let mut state = lock(&self.core.state);
        let pipeline = state
            .pipeline_cache
            .get(&self.core.pipelines, &device.device, kernel, spec)?;
        self.core.record(
            &mut state,
            QueueRole::Compute,
            reads,
            writes,
            dst_stage,
            |command_buffer, recorder| {
                let bind = recorder.select_pipeline(pipeline.pipeline);
                let descriptors = kernel.bindings.iter().copied().zip(infos);
                record_dispatch_indirect(
                    device,
                    command_buffer,
                    pipeline,
                    bind,
                    descriptors,
                    push,
                    indirect.buffer,
                    indirect_offset,
                );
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
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn pipeline_builds(&self) -> u64 {
        self.core.pipelines.builds()
    }

    /// Runs `reader` over the buffer's bytes once every queued write to it has finished.
    ///
    /// A reader holds its slot until it returns. When every pool slot is checked out, the read goes
    /// through a one-off slot so one reader never waits on another.
    pub(crate) fn read_with<R>(
        &self,
        buffer: &VulkanBuffer,
        reader: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, GpuError> {
        let range = BoundRange {
            buffer,
            offset: 0,
            bytes: buffer.bytes,
            whole: true,
        };
        let pending = self.read_async_batch(&[range])?;
        pending.finish_with(|slices| reader(slices[0]))
    }

    /// Queues a single batched copy of `ranges` into one staging buffer and flushes it.
    pub(crate) fn read_async_batch(
        &self,
        ranges: &[BoundRange<'_, VulkanBuffer>],
    ) -> Result<VulkanPendingBatch, GpuError> {
        let mut slices = Vec::with_capacity(ranges.len());
        let mut reads = Vec::with_capacity(ranges.len());
        let mut total_bytes: u64 = 0;

        for range in ranges {
            self.check_owned(range.buffer)?;

            let offset = total_bytes.next_multiple_of(READBACK_ALIGN);
            slices.push(ReadSlice {
                offset: offset as usize,
                bytes: range.bytes as usize,
            });
            if range.bytes > 0 {
                total_bytes = offset + range.bytes;
                reads.push(range.buffer.buffer);
            }
        }

        if reads.is_empty() {
            return Ok(VulkanPendingBatch {
                core: Arc::clone(&self.core),
                slot: None,
                pooled: false,
                timeline_value: 0,
                total_bytes: 0,
                slices,
            });
        }

        let (slot, pooled) = if total_bytes > MAX_POOLED_TRANSFER_BYTES {
            (Slot::default(), false)
        } else {
            self.core.readback.checkout()
        };
        let mut pending = VulkanPendingBatch {
            core: Arc::clone(&self.core),
            slot: Some(slot),
            pooled,
            timeline_value: 0,
            total_bytes: total_bytes as usize,
            slices,
        };

        let slot = pending.slot.as_mut().expect("checked-out slot is present");
        self.core.prepare_slot(slot, total_bytes)?;
        let slot_buffer = slot.buffer();
        let device = &self.core.device.device;

        {
            let mut state = lock(&self.core.state);
            let last_use = self.core.record(
                &mut state,
                QueueRole::Readback,
                &reads,
                &[slot_buffer],
                vk::PipelineStageFlags::TRANSFER,
                |command_buffer, _| {
                    for (range, slice) in ranges.iter().zip(&pending.slices) {
                        if range.bytes == 0 {
                            continue;
                        }

                        let region = vk::BufferCopy {
                            src_offset: range.offset,
                            dst_offset: slice.offset as u64,
                            size: range.bytes,
                        };
                        record_copy_region(device, command_buffer, range.buffer.buffer, slot_buffer, region);
                    }
                    record_host_read_barrier(device, command_buffer);
                },
            )?;
            slot.last_use = last_use;
            pending.timeline_value = last_use;
            self.core.flush(&mut state)?;
        }

        Ok(pending)
    }

    /// Bytes the transfer rings and one-off read slots hold.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn transfer_bytes(&self) -> u64 {
        let memory = lock(&self.core.memory);
        let heap = memory.fit.transfer_heap();
        memory.fit.tracked_in(heap)
    }

    /// Pipeline barriers emitted across all recorders so far.
    #[cfg(any(test, feature = "test-support"))]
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
            let mut memory = lock(&self.core.memory);
            let created = BufferMemory::new(
                device,
                &mut memory.allocator,
                bytes,
                MemoryLocation::CpuToGpu,
                true,
            );
            let buffer_memory = match created {
                Ok(buffer_memory) => buffer_memory,
                Err(GpuError::OutOfMemory { .. }) => return Ok(None),
                Err(other) => return Err(other),
            };

            if !buffer_memory.is_device_local() {
                buffer_memory.destroy(device, &mut memory.allocator);
                return Ok(None);
            }

            memory
                .fit
                .track(Placement::HostMappedDevice, buffer_memory.size());
            buffer_memory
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
        self.upload_into(&buffer, data)?;
        Ok(buffer)
    }

    fn allocate(&self, bytes: u64, placement: Placement) -> Result<VulkanBuffer, GpuError> {
        let device = &self.core.device.device;

        let memory = {
            let mut memory = lock(&self.core.memory);
            let buffer_memory = BufferMemory::new(
                device,
                &mut memory.allocator,
                bytes,
                MemoryLocation::GpuOnly,
                false,
            )?;
            memory.fit.track(placement, buffer_memory.size());
            buffer_memory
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

    /// Waits until the GPU is done with `slot`, then grows it to `bytes` if its capacity is smaller.
    ///
    /// Slots use host-cached memory, which suits both the staging writes and the readback reads.
    fn prepare_slot(&self, slot: &mut Slot, bytes: u64) -> Result<(), GpuError> {
        self.wait_for(slot.last_use)?;

        if slot.capacity() >= bytes {
            return Ok(());
        }

        let device = &self.device.device;
        let mut memory = lock(&self.memory);
        let heap = memory.fit.transfer_heap();
        if let Some(previous) = slot.memory.take() {
            let previous_bytes = previous.size();
            previous.destroy(device, &mut memory.allocator);
            memory.fit.untrack_heap(heap, previous_bytes);
        }

        let created = BufferMemory::new(
            device,
            &mut memory.allocator,
            bytes,
            MemoryLocation::GpuToCpu,
            false,
        )?;
        memory.fit.track_heap(heap, created.size());
        slot.memory = Some(created);

        Ok(())
    }

    /// Frees a one-off transfer slot once the GPU is done with it.
    fn retire_slot(&self, slot: Slot) {
        let Some(memory) = slot.memory else {
            return;
        };

        let mut state = lock(&self.state);
        let heap = lock(&self.memory).fit.transfer_heap();
        self.retire(&mut state, memory, heap, slot.last_use);
    }

    /// Updates the fit check with the heap budgets the driver reports, when it reports them.
    fn refresh_budgets(&self, memory: &mut Memory) {
        if !self.device.memory_budget {
            return;
        }

        let budgets = query_budgets(&self.device.instance, self.device.physical);
        memory.fit.set_budgets(budgets);
    }

    /// Frees a dropped buffer now, or once the GPU finishes the work that may use it.
    fn release(&self, memory: BufferMemory, placement: Placement) {
        let mut state = lock(&self.state);
        let last_use = state.pending_value();
        let heap = lock(&self.memory).fit.heap_of(placement);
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
            let mut memory = lock(&self.memory);
            retired.memory.destroy(device, &mut memory.allocator);
            memory.fit.untrack_heap(retired.heap, bytes);
        }

        Ok(())
    }
}

impl Core {
    fn new(shared: &Arc<Shared>, index: u32) -> Result<Core, GpuError> {
        let queues = QueueSet::new(&shared.device.device, shared.device.family, index)?;
        let state = State {
            recorders: Vec::new(),
            pipeline_cache: FastPipelineCache::new(),
            submitted: 0,
            retired: Vec::new(),
        };
        let core = Core {
            queues,
            staging: Ring::new(),
            readback: ReadbackPool::new(),
            timestamps: Timestamps::new(),
            async_timestamps: AsyncTimestamps::new(),
            state: Mutex::new(state),
            shared: Arc::clone(shared),
        };

        for queue in core.queues.queues() {
            let recorder = Recorder::new(&core.device.device, &core.queues, *queue)?;
            lock(&core.state).recorders.push(recorder);
        }

        Ok(core)
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        let device = &self.shared.device.device;
        let state = self.state.get_mut();
        let state = state.unwrap_or_else(PoisonError::into_inner);

        if state.submitted > 0
            && let Err(error) = self.queues.wait(device, state.submitted)
        {
            tracing::warn!("cannot wait for the GPU to finish, {error}");
        }

        self.timestamps.destroy(device);
        self.async_timestamps.destroy(device);

        let mut memory = lock(&self.shared.memory);

        for retired in state.retired.drain(..) {
            retired.memory.destroy(device, &mut memory.allocator);
        }

        let slots = self.staging.slots_mut().chain(self.readback.slots_mut());
        for slot in slots {
            if let Some(buffer_memory) = slot.memory.take() {
                buffer_memory.destroy(device, &mut memory.allocator);
            }
        }

        for recorder in &mut state.recorders {
            recorder.destroy(device);
        }

        self.queues.destroy(device);
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let device = &self.device.device;

        self.pipelines.save_if_changed(device);
        self.pipelines.destroy(device);

        let memory = self.memory.get_mut();
        let memory = memory.unwrap_or_else(PoisonError::into_inner);

        // SAFETY: every lane freed its allocations before this drop, and the allocator is never
        // used again. It is dropped before the device it was made on.
        unsafe { ManuallyDrop::drop(&mut memory.allocator) };
    }
}

/// The queue count a client asks for, at least one.
fn requested_queues(options: &OpenOptions) -> u32 {
    options.requested_queues.max(1)
}

/// Returns the largest `DEVICE_LOCAL` heap size in bytes, or zero when none exist.
fn largest_device_heap(memory: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    memory
        .memory_heaps_as_slice()
        .iter()
        .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|heap| heap.size)
        .max()
        .unwrap_or(0)
}

/// Chooses `gpu-allocator` block sizes based on the device's largest `DEVICE_LOCAL` heap.
fn allocation_sizes(memory: &vk::PhysicalDeviceMemoryProperties) -> AllocationSizes {
    if largest_device_heap(memory) <= LOW_VRAM_THRESHOLD_BYTES {
        AllocationSizes::new(LOW_VRAM_DEVICE_BLOCK_BYTES, LOW_VRAM_HOST_BLOCK_BYTES)
    } else {
        AllocationSizes::default()
    }
}

/// Locks `mutex`, carrying on past a panic on another thread.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use gpu_allocator::AllocationSizes;

    use super::{
        LOW_VRAM_DEVICE_BLOCK_BYTES,
        LOW_VRAM_HOST_BLOCK_BYTES,
        LOW_VRAM_THRESHOLD_BYTES,
        allocation_sizes,
        largest_device_heap,
    };

    fn memory_with_heaps(heaps: &[(u64, vk::MemoryHeapFlags)]) -> vk::PhysicalDeviceMemoryProperties {
        let mut memory = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: heaps.len() as u32,
            ..Default::default()
        };
        for (index, &(size, flags)) in heaps.iter().enumerate() {
            memory.memory_heaps[index] = vk::MemoryHeap { size, flags };
        }
        memory
    }

    #[test]
    fn allocation_sizes_scales_down_for_low_vram_heaps() {
        let low_vram_expected = format!(
            "{:?}",
            AllocationSizes::new(LOW_VRAM_DEVICE_BLOCK_BYTES, LOW_VRAM_HOST_BLOCK_BYTES)
        );
        let default_expected = format!("{:?}", AllocationSizes::default());

        let exact_8_gib = memory_with_heaps(&[
            (LOW_VRAM_THRESHOLD_BYTES, vk::MemoryHeapFlags::DEVICE_LOCAL),
            (32 * 1024 * 1024 * 1024, vk::MemoryHeapFlags::empty()),
        ]);
        assert_eq!(largest_device_heap(&exact_8_gib), LOW_VRAM_THRESHOLD_BYTES);
        let sizes_8_gib = allocation_sizes(&exact_8_gib);
        assert_eq!(format!("{sizes_8_gib:?}"), low_vram_expected);

        let small_4_gib = memory_with_heaps(&[(4 * 1024 * 1024 * 1024, vk::MemoryHeapFlags::DEVICE_LOCAL)]);
        let sizes_4_gib = allocation_sizes(&small_4_gib);
        assert_eq!(format!("{sizes_4_gib:?}"), low_vram_expected);

        let large_16_gib = memory_with_heaps(&[
            (256 * 1024 * 1024, vk::MemoryHeapFlags::DEVICE_LOCAL),
            (16 * 1024 * 1024 * 1024, vk::MemoryHeapFlags::DEVICE_LOCAL),
        ]);
        assert_eq!(largest_device_heap(&large_16_gib), 16 * 1024 * 1024 * 1024);
        let sizes_16_gib = allocation_sizes(&large_16_gib);
        assert_eq!(format!("{sizes_16_gib:?}"), default_expected);

        let just_over_8_gib =
            memory_with_heaps(&[(LOW_VRAM_THRESHOLD_BYTES + 1, vk::MemoryHeapFlags::DEVICE_LOCAL)]);
        let sizes_over_8_gib = allocation_sizes(&just_over_8_gib);
        assert_eq!(format!("{sizes_over_8_gib:?}"), default_expected);
    }
}
