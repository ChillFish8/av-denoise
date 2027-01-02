use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocator;

use super::device::VulkanDevice;
use super::lock;
use super::memory::{BufferMemory, FitCheck, query_budgets};
use super::pipeline::{FastPipelineCache, Pipelines};
use super::queue::{QueueRole, QueueSet, Recorder};
use super::timestamps::{AsyncTimestamps, Timestamps};
use super::transfer::{ReadbackPool, Ring, Slot};
use crate::{GpuError, Placement};

/// What every queue lane of a device shares.
pub(super) struct Shared {
    pub(super) memory: Mutex<Memory>,
    pub(super) pipelines: Pipelines,
    pub(super) device: VulkanDevice,
}

/// What allocating changes, guarded by one lock. Taken after a lane's own lock, never before.
pub(super) struct Memory {
    pub(super) allocator: ManuallyDrop<Allocator>,
    pub(super) fit: FitCheck,
}

/// One queue lane: its queue, timeline, staging rings and recorder, plus the shared device.
///
/// Each worker's client submits to its own lane, so lanes never contend with each other.
pub(super) struct Core {
    pub(super) queues: QueueSet,
    pub(super) staging: Ring,
    pub(super) readback: ReadbackPool,
    pub(super) timestamps: Timestamps,
    pub(super) async_timestamps: AsyncTimestamps,
    pub(super) last_completed: AtomicU64,
    #[cfg(any(test, feature = "test-support"))]
    pub(super) staging_waits: AtomicU64,
    pub(super) state: Mutex<State>,
    pub(super) shared: Arc<Shared>,
}

impl Deref for Core {
    type Target = Shared;

    fn deref(&self) -> &Shared {
        &self.shared
    }
}

/// What recording changes on one lane, guarded by one lock.
pub(super) struct State {
    /// One recorder per queue, in [QueueSet::queues] order.
    pub(super) recorders: Vec<Recorder>,
    /// Lane-local pipeline cache populated on demand from [Shared::pipelines].
    pub(super) pipeline_cache: FastPipelineCache,
    /// The timeline value of the latest submission.
    pub(super) submitted: u64,
    /// Dropped buffers the GPU may still use.
    pub(super) retired: Vec<Retired>,
}

pub(super) struct Retired {
    memory: BufferMemory,
    /// The heap the memory is tracked against.
    heap: Option<usize>,
    last_use: u64,
}

impl State {
    /// The timeline value after which everything recorded so far has finished.
    pub(super) fn pending_value(&self) -> u64 {
        let open = self
            .recorders
            .iter()
            .filter(|recorder| recorder.has_commands())
            .count();

        self.submitted + open as u64
    }
}

impl Core {
    pub(super) fn new(shared: &Arc<Shared>, index: u32) -> Result<Core, GpuError> {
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
            last_completed: AtomicU64::new(0),
            #[cfg(any(test, feature = "test-support"))]
            staging_waits: AtomicU64::new(0),
            state: Mutex::new(state),
            shared: Arc::clone(shared),
        };

        for queue in core.queues.queues() {
            let recorder = Recorder::new(&core.device.device, &core.queues, *queue)?;
            lock(&core.state).recorders.push(recorder);
        }

        Ok(core)
    }

    /// Records one command for `role` with hazard-tracked barriers and returns its timeline value.
    pub(super) fn record(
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
    pub(super) fn record_unbarriered(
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
    pub(super) fn flush(&self, state: &mut State) -> Result<u64, GpuError> {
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

    /// Queries the latest completed timeline value from the device and caches it.
    pub(super) fn completed(&self) -> Result<u64, GpuError> {
        let value = self.queues.completed(&self.device.device)?;
        self.last_completed.fetch_max(value, Ordering::Release);
        Ok(value)
    }

    /// Returns the most recently observed completed timeline value without a device query.
    pub(super) fn cached_completed(&self) -> u64 {
        self.last_completed.load(Ordering::Acquire)
    }

    /// Blocks until the GPU reaches `value`, submitting it first if it is still open.
    pub(super) fn wait_for(&self, value: u64) -> Result<(), GpuError> {
        if value == 0 || value <= self.cached_completed() {
            return Ok(());
        }

        {
            let mut state = lock(&self.state);
            if value > state.submitted {
                self.flush(&mut state)?;
            }
        }

        self.queues.wait(&self.device.device, value)?;
        self.last_completed.fetch_max(value, Ordering::Release);
        Ok(())
    }

    /// Waits until the GPU is done with `slot`, then grows it to `bytes` if its capacity is smaller.
    ///
    /// Slots use host-cached memory, which suits both the staging writes and the readback reads.
    pub(super) fn prepare_slot(&self, slot: &mut Slot, bytes: u64) -> Result<(), GpuError> {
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

        let label = &self.device.buffer_label;
        let created = BufferMemory::new(
            device,
            &mut memory.allocator,
            label,
            bytes,
            MemoryLocation::GpuToCpu,
            false,
        )?;
        memory.fit.track_heap(heap, created.size());
        slot.memory = Some(created);

        Ok(())
    }

    /// Frees a one-off transfer slot once the GPU is done with it.
    pub(super) fn retire_slot(&self, slot: Slot) {
        let Some(memory) = slot.memory else {
            return;
        };

        let mut state = lock(&self.state);
        let heap = lock(&self.memory).fit.transfer_heap();
        self.retire(&mut state, memory, heap, slot.last_use);
    }

    /// Updates the fit check with the heap budgets the driver reports, when it reports them.
    pub(super) fn refresh_budgets(&self, memory: &mut Memory) {
        if !self.device.memory_budget {
            return;
        }

        let budgets = query_budgets(&self.device.instance, self.device.physical);
        memory.fit.set_budgets(budgets);
    }

    /// Frees a dropped buffer now, or once the GPU finishes the work that may use it.
    pub(super) fn release(&self, memory: BufferMemory, placement: Placement) {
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

    pub(super) fn reclaim(&self) -> Result<(), GpuError> {
        let mut state = lock(&self.state);
        self.reclaim_locked(&mut state)
    }

    /// Frees every retired buffer the GPU has finished with.
    fn reclaim_locked(&self, state: &mut State) -> Result<(), GpuError> {
        if state.retired.is_empty() {
            return Ok(());
        }

        let completed = self.completed()?;
        if !state.retired.iter().any(|retired| retired.last_use <= completed) {
            return Ok(());
        }

        let device = &self.device.device;
        let mut memory = lock(&self.memory);
        let mut index = 0;
        while index < state.retired.len() {
            if state.retired[index].last_use > completed {
                index += 1;
                continue;
            }

            let retired = state.retired.swap_remove(index);
            let bytes = retired.memory.size();
            retired.memory.destroy(device, &mut memory.allocator);
            memory.fit.untrack_heap(retired.heap, bytes);
        }

        Ok(())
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
