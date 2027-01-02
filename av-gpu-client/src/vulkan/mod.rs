mod buffer;
mod core;
mod device;
mod memory;
mod pipeline;
mod pipeline_cache;
mod queue;
#[cfg(test)]
mod tests;
mod timestamps;
mod transfer;

use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};

use self::buffer::ReadSlice;
pub(crate) use self::buffer::{VulkanBuffer, VulkanPendingBatch};
use self::core::{Core, Memory, Shared};
#[cfg(any(test, feature = "test-support"))]
pub use self::device::SubgroupControl;
use self::device::VulkanDevice;
#[cfg(any(test, feature = "test-support"))]
pub use self::memory::HeapBudget;
use self::memory::{BufferMemory, allocation_sizes};
pub use self::memory::{FitCheck, Intent};
use self::pipeline::{Pipelines, record_dispatch, record_dispatch_indirect};
#[cfg(any(test, feature = "test-support"))]
pub use self::pipeline_cache::{CacheIdentity, ENVELOPE_BYTES, cache_file, is_stale_sibling, seal, unseal};
#[cfg(any(test, feature = "test-support"))]
use self::queue::Recorder;
use self::queue::{QueueRole, record_update_buffer};
#[cfg(any(test, feature = "test-support"))]
pub use self::timestamps::elapsed_between;
pub(crate) use self::timestamps::{VulkanAsyncSpan, VulkanPendingSpan};
#[cfg(any(test, feature = "test-support"))]
pub use self::transfer::RING_SLOTS;
use self::transfer::{
    MAX_POOLED_TRANSFER_BYTES,
    Slot,
    record_copy,
    record_copy_region,
    record_host_read_barrier,
};
use crate::client::{MAX_BINDINGS, MAX_WRITE_SMALL_BYTES};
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

/// Byte alignment for every slice packed into a batched readback staging buffer.
const READBACK_ALIGN: u64 = 16;

/// The Vulkan side of a [GpuClient](crate::GpuClient), bound to one queue lane.
pub(crate) struct VulkanBackend {
    core: Arc<Core>,
}

impl VulkanBackend {
    pub(crate) fn enumerate() -> Result<Vec<EnumeratedDevice>, GpuError> {
        VulkanDevice::enumerate()
    }

    /// Opens the device and returns one backend per queue lane.
    pub(crate) fn open(selector: Device, options: &OpenOptions) -> Result<Vec<VulkanBackend>, GpuError> {
        let requested = requested_queues(options);
        let device = VulkanDevice::open(selector, options, requested)?;
        let lanes = device.queue_count;
        let app_name = sanitize_app_name(options.app_name.as_deref());

        let resolved_cache_dir = if options.disable_pipeline_cache {
            None
        } else {
            options
                .pipeline_cache_dir
                .clone()
                .or_else(|| pipeline_cache::default_dir(app_name))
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

        if target.placement == Placement::HostMappedDevice {
            let _guard = lock(&target.write_lock);
            let last_use = target.last_use.load(Ordering::Acquire);
            self.core.wait_for(last_use)?;

            let Some(mapped) = target.memory.as_ref().and_then(BufferMemory::mapped_ptr) else {
                let message = "host-mapped buffer has no mapped pointer".to_string();
                return Err(GpuError::Backend(message));
            };

            // SAFETY: `write_lock` serializes host writes, `wait_for(last_use)` guarantees the GPU
            // has finished all prior commands referencing `target`, `target` is host-coherent, and
            // `data.len() <= target.bytes <= mapped allocation size` was checked above.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.as_ptr().cast::<u8>(), data.len());
            }

            return Ok(());
        }

        if bytes <= MAX_WRITE_SMALL_BYTES as u64 && bytes.is_multiple_of(4) {
            return self.write_small(target, data);
        }

        if bytes > MAX_POOLED_TRANSFER_BYTES {
            let mut slot = Slot::default();
            let recorded = self.record_upload(&mut slot, target, data);
            self.core.retire_slot(slot);
            return recorded;
        }

        let mut slot = match self
            .core
            .staging
            .try_completed_fit_slot(self.core.cached_completed(), bytes)
        {
            Some(slot) => slot,
            None => {
                let refreshed = self.core.completed()?;
                self.core.staging.next_slot_preferring(refreshed, bytes)
            },
        };
        self.record_upload(&mut slot, target, data)
    }

    fn record_upload(&self, slot: &mut Slot, target: &VulkanBuffer, data: &[u8]) -> Result<(), GpuError> {
        let bytes = data.len() as u64;

        #[cfg(any(test, feature = "test-support"))]
        if slot.last_use > 0 && slot.last_use > self.core.cached_completed() {
            let completed = self.core.completed()?;
            if slot.last_use > completed {
                self.core.staging_waits.fetch_add(1, Ordering::Relaxed);
            }
        }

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
        target.last_use.fetch_max(last_use, Ordering::Release);

        Ok(())
    }

    /// Allocates a device buffer of `bytes`. Its contents are undefined.
    pub(crate) fn alloc(&self, bytes: u64) -> Result<VulkanBuffer, GpuError> {
        self.allocate(bytes, Placement::Device)
    }

    /// Allocates a host-writable buffer of `bytes`, placing it in ReBAR host-mapped device memory
    /// when available with headroom, or falling back to staged device memory.
    pub(crate) fn alloc_host_writable(&self, bytes: u64) -> Result<VulkanBuffer, GpuError> {
        let placement = {
            let mut memory = lock(&self.core.memory);
            self.core.refresh_budgets(&mut memory);
            memory.fit.choose_host_writable(bytes)
        };

        if placement != Placement::HostMappedDevice {
            return self.allocate(bytes, Placement::DeviceWithStaging);
        }

        let device = &self.core.device.device;
        let memory = {
            let mut memory = lock(&self.core.memory);
            let label = &self.core.device.buffer_label;
            let created = BufferMemory::new(
                device,
                &mut memory.allocator,
                label,
                bytes,
                MemoryLocation::CpuToGpu,
                true,
            );
            let buffer_memory = match created {
                Ok(buffer_memory) => buffer_memory,
                Err(GpuError::OutOfMemory { .. }) => {
                    drop(memory);
                    return self.allocate(bytes, Placement::DeviceWithStaging);
                },
                Err(other) => return Err(other),
            };

            let valid_host_mapped = buffer_memory.is_device_local()
                && buffer_memory.is_host_coherent()
                && buffer_memory.mapped_ptr().is_some();
            if !valid_host_mapped {
                buffer_memory.destroy(device, &mut memory.allocator);
                drop(memory);
                return self.allocate(bytes, Placement::DeviceWithStaging);
            }

            memory
                .fit
                .track(Placement::HostMappedDevice, buffer_memory.size());
            buffer_memory
        };

        Ok(self.wrap(memory, bytes, Placement::HostMappedDevice))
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
        let last_use = self.core.record(
            &mut state,
            QueueRole::Compute,
            &[source.buffer],
            &[target.buffer],
            vk::PipelineStageFlags::TRANSFER,
            |command_buffer, _| {
                record_copy_region(device, command_buffer, source.buffer, target.buffer, copy);
            },
        )?;
        source.last_use.fetch_max(last_use, Ordering::Release);
        target.last_use.fetch_max(last_use, Ordering::Release);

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
        let last_use = self.core.record(
            &mut state,
            QueueRole::Compute,
            &[],
            &[target.buffer],
            vk::PipelineStageFlags::TRANSFER,
            |command_buffer, _| {
                record_update_buffer(device, command_buffer, target.buffer, data);
            },
        )?;
        target.last_use.fetch_max(last_use, Ordering::Release);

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
        let last_use = self.core.record(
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
        for &binding in kernel.bindings {
            buffers[binding as usize]
                .buffer
                .last_use
                .fetch_max(last_use, Ordering::Release);
        }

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
        let last_use = self.core.record(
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
        for &binding in kernel.bindings {
            buffers[binding as usize]
                .buffer
                .last_use
                .fetch_max(last_use, Ordering::Release);
        }
        indirect.last_use.fetch_max(last_use, Ordering::Release);

        Ok(())
    }

    /// Builds the compute pipeline for `kernel` with `spec` without recording a dispatch.
    pub(crate) fn prebuild(&self, kernel: &'static KernelEntry, spec: &[u32]) -> Result<(), GpuError> {
        let device = &self.core.device.device;
        self.core.pipelines.get(device, kernel, spec)?;
        Ok(())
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
        self.read_async_batch_inner(ranges, true)
    }

    /// Queues a single batched copy of `ranges` into one staging buffer without flushing.
    pub(crate) fn read_async_batch_deferred(
        &self,
        ranges: &[BoundRange<'_, VulkanBuffer>],
    ) -> Result<VulkanPendingBatch, GpuError> {
        self.read_async_batch_inner(ranges, false)
    }

    fn read_async_batch_inner(
        &self,
        ranges: &[BoundRange<'_, VulkanBuffer>],
        flush_now: bool,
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
            for range in ranges {
                if range.bytes > 0 {
                    range.buffer.last_use.fetch_max(last_use, Ordering::Release);
                }
            }
            pending.timeline_value = last_use;
            if flush_now {
                self.core.flush(&mut state)?;
            }
        }

        Ok(pending)
    }

    /// Submits any open command buffer without waiting for it to finish.
    pub(crate) fn flush(&self) -> Result<(), GpuError> {
        let mut state = lock(&self.core.state);
        self.core.flush(&mut state)?;
        Ok(())
    }

    /// Submits everything queued and waits for the GPU to finish it.
    pub(crate) fn sync(&self) -> Result<(), GpuError> {
        let value = {
            let mut state = lock(&self.core.state);
            self.core.flush(&mut state)?
        };

        if value > 0 {
            self.core.wait_for(value)?;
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
            let label = &self.core.device.buffer_label;
            let created = BufferMemory::new(
                device,
                &mut memory.allocator,
                label,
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
            let label = &self.core.device.buffer_label;
            let buffer_memory = BufferMemory::new(
                device,
                &mut memory.allocator,
                label,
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
            last_use: AtomicU64::new(0),
            write_lock: Mutex::new(()),
        }
    }

    fn check_owned(&self, buffer: &VulkanBuffer) -> Result<(), GpuError> {
        if Arc::ptr_eq(&self.core, &buffer.core) {
            return Ok(());
        }

        let message = "the buffer belongs to another client".to_string();
        Err(GpuError::Backend(message))
    }

    /// Pipelines built since the client opened.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn pipeline_builds(&self) -> u64 {
        self.core.pipelines.builds()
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

    /// Blocking waits incurred on incomplete upload staging slots so far.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn staging_waits(&self) -> u64 {
        self.core.staging_waits.load(Ordering::Relaxed)
    }
}

/// The queue count a client asks for, at least one.
fn requested_queues(options: &OpenOptions) -> u32 {
    options.requested_queues.max(1)
}

/// Locks `mutex`, carrying on past a panic on another thread.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
