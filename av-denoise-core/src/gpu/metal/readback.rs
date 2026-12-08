use std::iter;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use wgpu_hal::{BufferCopy, CommandEncoder as _};

use super::memory::MetalMemory;
use super::{Core, MetalBackend, MetalBuffer, State, lock};
use crate::gpu::GpuError;

/// Slots in the readback ring.
const READ_SLOTS: usize = 4;

/// The largest slot kept for later reads. A bigger one is freed once its read finishes.
const MAX_KEPT_SLOT_BYTES: u64 = 64 << 20;

/// Shared buffers that reads copy into, used in turn.
pub(super) struct Readback {
    slots: [Mutex<ReadSlot>; READ_SLOTS],
    next: AtomicUsize,
}

/// One shared buffer a read copies into.
#[derive(Default)]
struct ReadSlot {
    memory: Option<MetalMemory>,
    /// The fence value of the last submission that writes the slot.
    last_use: u64,
}

impl ReadSlot {
    fn capacity(&self) -> u64 {
        self.memory.as_ref().map_or(0, |memory| memory.length)
    }
}

/// A slot held by one read, from the ring or made for that read alone.
enum SlotHold<'a> {
    Pooled(MutexGuard<'a, ReadSlot>),
    OneOff(ReadSlot),
}

/// A held slot that frees its buffer on drop, even when the reader panics, unless the ring keeps it.
struct HeldSlot<'a> {
    core: &'a Core,
    hold: SlotHold<'a>,
}

impl HeldSlot<'_> {
    fn slot(&mut self) -> &mut ReadSlot {
        match &mut self.hold {
            SlotHold::Pooled(slot) => slot,
            SlotHold::OneOff(slot) => slot,
        }
    }
}

impl Drop for HeldSlot<'_> {
    fn drop(&mut self) {
        let pooled = matches!(self.hold, SlotHold::Pooled(_));
        let core = self.core;
        let slot = self.slot();
        if pooled && slot.capacity() <= MAX_KEPT_SLOT_BYTES {
            return;
        }

        let last_use = slot.last_use;
        if let Some(memory) = slot.memory.take() {
            core.release_after(memory, last_use);
        }
    }
}

impl Readback {
    pub fn new() -> Readback {
        Readback {
            slots: Default::default(),
            next: AtomicUsize::new(0),
        }
    }

    /// Locks the first free slot, starting from the next one in turn.
    fn try_free_slot(&self) -> Option<MutexGuard<'_, ReadSlot>> {
        let turn = self.next.fetch_add(1, Ordering::Relaxed);

        (0..READ_SLOTS).find_map(|offset| {
            let index = (turn + offset) % READ_SLOTS;
            let attempt = self.slots[index].try_lock();
            match attempt {
                Ok(slot) => Some(slot),
                Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
                Err(TryLockError::WouldBlock) => None,
            }
        })
    }

    /// Bytes the ring's slots hold.
    #[cfg(test)]
    fn held_bytes(&self) -> u64 {
        let capacities = self.slots.iter().map(|slot| lock(slot).capacity());
        capacities.sum()
    }

    /// Drops every slot's buffer. The device must be idle.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            let slot = slot.get_mut();
            let slot = slot.unwrap_or_else(PoisonError::into_inner);
            slot.memory = None;
        }
    }
}

impl MetalBackend {
    /// Bytes the readback slots hold.
    #[cfg(test)]
    pub(crate) fn transfer_bytes(&self) -> u64 {
        self.core.readback.held_bytes()
    }

    /// Runs `reader` over a copy of the buffer's bytes, taken once every queued write to it has
    /// finished.
    ///
    /// The copy is a GPU blit into a shared slot. The state lock is held only to record it, so
    /// other threads keep recording while the read waits. A reader holds its slot until it
    /// returns. When every ring slot is held, the read goes through a slot made for it alone, so
    /// one reader never waits on another.
    pub(crate) fn read_with<R>(
        &self,
        buffer: &MetalBuffer,
        reader: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, GpuError> {
        self.check_owned(buffer)?;

        if buffer.bytes == 0 {
            return Ok(reader(&[]));
        }

        let free = self.core.readback.try_free_slot();
        let hold = match free {
            Some(slot) => SlotHold::Pooled(slot),
            None => SlotHold::OneOff(ReadSlot::default()),
        };
        let mut held = HeldSlot {
            core: &self.core,
            hold,
        };

        let slot = held.slot();
        let value = {
            let mut state = lock(&self.core.state);
            self.core.record_read(&mut state, buffer, slot)?;
            self.core.flush(&mut state)?
        };

        self.core.wait(value)?;
        self.core.reclaim()?;

        let Some(memory) = slot.memory.as_ref() else {
            let message = "a read slot has no buffer after its copy".to_string();
            return Err(GpuError::Backend(message));
        };

        // SAFETY: the copy into the slot has finished, and only this read records work that
        // writes the slot. The buffer's size fits the slot, as `record_read` grew it.
        let bytes = unsafe { memory.bytes(buffer.bytes as usize) };
        Ok(reader(bytes))
    }
}

impl Core {
    /// Records a copy of all of `buffer` into `slot`, growing the slot first when it is too small.
    fn record_read(
        &self,
        state: &mut State,
        buffer: &MetalBuffer,
        slot: &mut ReadSlot,
    ) -> Result<(), GpuError> {
        if slot.capacity() < buffer.bytes {
            if let Some(old) = slot.memory.take() {
                self.retire(state, old, slot.last_use);
            }

            let memory = MetalMemory::new(&self.device.raw, buffer.bytes)?;
            slot.memory = Some(memory);
        }

        let Some(memory) = slot.memory.as_ref() else {
            let message = "a read slot has no buffer".to_string();
            return Err(GpuError::Backend(message));
        };

        let Some(size) = NonZeroU64::new(buffer.bytes) else {
            return Ok(());
        };

        let region = BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size,
        };
        let regions = iter::once(region);
        self.record_blit(state, |encoder| {
            // SAFETY: the encoder is recording with no pass open, and the region lies inside
            // both buffers.
            unsafe { encoder.copy_buffer_to_buffer(&buffer.memory.hal, &memory.hal, regions) };
        })?;

        slot.last_use = state.last_use();
        Ok(())
    }

    /// Frees `memory` once the GPU passes `last_use`.
    fn release_after(&self, memory: MetalMemory, last_use: u64) {
        let mut state = lock(&self.state);
        self.retire(&mut state, memory, last_use);
    }
}
