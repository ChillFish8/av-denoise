use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use ash::vk;

use super::lock;
use super::memory::BufferMemory;
use crate::GpuError;

/// Pooled slots in the readback ring.
pub const RING_SLOTS: usize = 16;

/// Slots in the upload staging ring.
pub(super) const STAGING_SLOTS: usize = 24;

/// Transfers larger than this bypass the staging and readback pools.
pub(super) const MAX_POOLED_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;

/// One mapped buffer in a [Ring].
#[derive(Default)]
pub(super) struct Slot {
    pub memory: Option<BufferMemory>,
    /// The timeline value of the last submission that touches the slot.
    pub last_use: u64,
}

impl Slot {
    pub fn capacity(&self) -> u64 {
        self.memory.as_ref().map_or(0, BufferMemory::buffer_size)
    }

    /// The slot's buffer. It is null until the slot first grows.
    pub fn buffer(&self) -> vk::Buffer {
        self.memory
            .as_ref()
            .map_or(vk::Buffer::null(), |memory| memory.buffer)
    }

    /// The first `bytes` of the slot's mapping.
    pub fn mapped(&self, bytes: usize) -> Result<&[u8], GpuError> {
        let mapped = self.memory.as_ref().and_then(BufferMemory::mapped);
        let mapped = mapped.ok_or_else(unmapped_slot)?;
        Ok(&mapped[..bytes])
    }

    /// The first `bytes` of the slot's mapping, for writing.
    pub fn mapped_mut(&mut self, bytes: usize) -> Result<&mut [u8], GpuError> {
        let mapped = self.memory.as_mut().and_then(BufferMemory::mapped_mut);
        let mapped = mapped.ok_or_else(unmapped_slot)?;
        Ok(&mut mapped[..bytes])
    }
}

fn unmapped_slot() -> GpuError {
    let message = "a transfer slot has no host mapping".to_string();
    GpuError::Backend(message)
}

/// Mapped transfer buffers used in turn, each grown to fit the transfers it carries.
pub(super) struct Ring {
    slots: [Mutex<Slot>; STAGING_SLOTS],
    next: AtomicUsize,
}

impl Ring {
    pub fn new() -> Ring {
        Ring {
            slots: Default::default(),
            next: AtomicUsize::new(0),
        }
    }

    fn try_lock_slot(&self, index: usize) -> Option<MutexGuard<'_, Slot>> {
        match self.slots[index].try_lock() {
            Ok(slot) => Some(slot),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Locks the first free slot, starting from the next one in turn.
    pub fn try_free_slot(&self) -> Option<MutexGuard<'_, Slot>> {
        let turn = self.next.fetch_add(1, Ordering::Relaxed);

        (0..STAGING_SLOTS).find_map(|offset| {
            let index = (turn + offset) % STAGING_SLOTS;
            self.try_lock_slot(index)
        })
    }

    /// Locks the smallest already-allocated completed slot that fits `bytes`.
    pub fn try_completed_fit_slot(&self, completed: u64, bytes: u64) -> Option<MutexGuard<'_, Slot>> {
        let mut best: Option<(u64, MutexGuard<'_, Slot>)> = None;

        for index in 0..STAGING_SLOTS {
            let Some(slot) = self.try_lock_slot(index) else {
                continue;
            };

            let capacity = slot.capacity();
            if slot.memory.is_none() || slot.last_use > completed || capacity < bytes {
                continue;
            }

            let is_smaller = best.as_ref().is_none_or(|(best_cap, _)| capacity < *best_cap);
            if is_smaller {
                best = Some((capacity, slot));
            }
        }

        best.map(|(_, slot)| slot)
    }

    /// Locks an unlocked slot preferring completed best-fit reuse, lazy growth, completed
    /// reallocation, any unlocked slot, and finally the next slot in turn.
    pub fn next_slot_preferring(&self, completed: u64, bytes: u64) -> MutexGuard<'_, Slot> {
        if let Some(slot) = self.try_completed_fit_slot(completed, bytes) {
            return slot;
        }

        let unallocated = (0..STAGING_SLOTS).find_map(|index| {
            let slot = self.try_lock_slot(index)?;
            slot.memory.is_none().then_some(slot)
        });
        if let Some(slot) = unallocated {
            return slot;
        }

        let completed_slot = (0..STAGING_SLOTS).find_map(|index| {
            let slot = self.try_lock_slot(index)?;
            (slot.last_use <= completed).then_some(slot)
        });
        if let Some(slot) = completed_slot {
            return slot;
        }

        if let Some(slot) = self.try_free_slot() {
            return slot;
        }

        let turn = self.next.fetch_add(1, Ordering::Relaxed);
        let index = turn % STAGING_SLOTS;
        lock(&self.slots[index])
    }

    pub fn slots_mut(&mut self) -> impl Iterator<Item = &mut Slot> {
        self.slots.iter_mut().map(|slot| {
            let inner = slot.get_mut();
            inner.unwrap_or_else(PoisonError::into_inner)
        })
    }
}

/// Pooled readback slots that callers check out by value and return on drop.
pub(super) struct ReadbackPool {
    state: Mutex<PoolState>,
}

#[derive(Default)]
struct PoolState {
    free: VecDeque<Slot>,
    /// Pooled slots currently checked out.
    checked_out: usize,
}

impl ReadbackPool {
    pub fn new() -> ReadbackPool {
        ReadbackPool {
            state: Mutex::new(PoolState::default()),
        }
    }

    /// Checks out an owned slot and whether it belongs to the reusable pool.
    ///
    /// When every pooled slot is already checked out, returns a one-off slot marked unpooled.
    pub fn checkout(&self) -> (Slot, bool) {
        let mut state = lock(&self.state);
        if let Some(slot) = state.free.pop_front() {
            state.checked_out += 1;
            return (slot, true);
        }

        if state.checked_out < RING_SLOTS {
            state.checked_out += 1;
            return (Slot::default(), true);
        }

        (Slot::default(), false)
    }

    /// Returns a checked-out slot to the pool, or hands back a one-off slot for retirement.
    pub fn checkin(&self, slot: Slot, pooled: bool) -> Option<Slot> {
        if !pooled {
            return Some(slot);
        }

        let mut state = lock(&self.state);
        state.checked_out = state.checked_out.saturating_sub(1);
        state.free.push_back(slot);
        None
    }

    pub fn slots_mut(&mut self) -> impl Iterator<Item = &mut Slot> {
        let state = self.state.get_mut();
        let state = state.unwrap_or_else(PoisonError::into_inner);
        state.free.iter_mut()
    }
}

/// Records a copy of the first `bytes` of `source` into `target`.
pub(super) fn record_copy(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    source: vk::Buffer,
    target: vk::Buffer,
    bytes: u64,
) {
    let region = vk::BufferCopy::default().size(bytes);
    record_copy_region(device, command_buffer, source, target, region);
}

/// Records a copy of `region` from `source` into `target`.
pub(super) fn record_copy_region(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    source: vk::Buffer,
    target: vk::Buffer,
    region: vk::BufferCopy,
) {
    // SAFETY: the command buffer is recording under the lock, both buffers are live, the region
    // lies inside both, and the source and target windows do not overlap.
    unsafe { device.cmd_copy_buffer(command_buffer, source, target, &[region]) };
}

/// Records a barrier that makes earlier transfer writes visible to host reads.
pub(super) fn record_host_read_barrier(device: &ash::Device, command_buffer: vk::CommandBuffer) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ);

    // SAFETY: the command buffer is recording under the lock.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}
