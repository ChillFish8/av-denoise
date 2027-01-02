use std::collections::VecDeque;
use std::iter;
use std::num::NonZeroU64;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use wgpu_hal::{BufferCopy, CommandEncoder as _};

use super::memory::MetalMemory;
use super::{Core, MetalBackend, MetalBuffer, State, lock};
use crate::{BoundRange, GpuError};

/// Slots in the readback pool.
const READ_SLOTS: usize = 16;

/// The largest slot kept for later reads. A bigger one is freed once its read finishes.
const MAX_KEPT_SLOT_BYTES: u64 = 64 << 20;

/// Byte alignment for every slice packed into a batched readback staging buffer.
const READBACK_ALIGN: u64 = 16;

/// One packed slice inside a batched readback staging buffer.
#[derive(Copy, Clone)]
struct ReadSlice {
    offset: usize,
    bytes: usize,
}

/// Shared buffers that reads copy into, checked out by value and returned on drop.
pub(super) struct Readback {
    state: Mutex<PoolState>,
}

#[derive(Default)]
struct PoolState {
    free: VecDeque<ReadSlot>,
    /// Pooled slots currently checked out.
    checked_out: usize,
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

/// An in-flight batched Metal readback that owns its staging slot until finished or dropped.
pub(crate) struct MetalPendingBatch {
    core: Arc<Core>,
    slot: Option<ReadSlot>,
    pooled: bool,
    fence_value: u64,
    total_bytes: usize,
    slices: Vec<ReadSlice>,
}

impl MetalPendingBatch {
    /// Whether the readback blit has finished on the GPU without blocking or flushing.
    pub(crate) fn is_ready(&self) -> Result<bool, GpuError> {
        if self.fence_value == 0 {
            return Ok(true);
        }

        let submitted = lock(&self.core.state).submitted;
        if submitted < self.fence_value {
            return Ok(false);
        }

        let completed = self.core.completed_fence_value()?;
        Ok(completed >= self.fence_value)
    }

    /// Waits for the readback blit and runs `reader` over every packed slice in order.
    pub(crate) fn finish_with<R>(self, reader: impl FnOnce(&[&[u8]]) -> R) -> Result<R, GpuError> {
        if self.fence_value > 0 {
            {
                let mut state = lock(&self.core.state);
                if state.submitted < self.fence_value {
                    self.core.flush(&mut state)?;
                }
            }

            self.core.wait(self.fence_value)?;
            self.core.reclaim()?;
        }

        let mapped: &[u8] = match self.slot.as_ref() {
            Some(slot) => {
                let Some(memory) = slot.memory.as_ref() else {
                    let message = "a read slot has no buffer after its copy".to_string();
                    return Err(GpuError::Backend(message));
                };

                // SAFETY: the copy into the slot has finished, and only this read writes the slot.
                unsafe { memory.bytes(self.total_bytes) }
            },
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

impl Drop for MetalPendingBatch {
    fn drop(&mut self) {
        let Some(mut slot) = self.slot.take() else {
            return;
        };

        slot.last_use = slot.last_use.max(self.fence_value);
        if let Some(retired) = self.core.readback.checkin(slot, self.pooled)
            && let Some(memory) = retired.memory
        {
            self.core.release_after(memory, retired.last_use);
        }
    }
}

impl Readback {
    pub fn new() -> Readback {
        Readback {
            state: Mutex::new(PoolState::default()),
        }
    }

    /// Checks out an owned slot and whether it belongs to the reusable pool.
    fn checkout(&self) -> (ReadSlot, bool) {
        let mut state = lock(&self.state);
        if let Some(slot) = state.free.pop_front() {
            state.checked_out += 1;
            return (slot, true);
        }

        if state.checked_out < READ_SLOTS {
            state.checked_out += 1;
            return (ReadSlot::default(), true);
        }

        (ReadSlot::default(), false)
    }

    /// Returns a checked-out slot to the pool, or hands back an oversized or one-off slot.
    fn checkin(&self, slot: ReadSlot, pooled: bool) -> Option<ReadSlot> {
        if !pooled {
            return Some(slot);
        }

        let mut state = lock(&self.state);
        state.checked_out = state.checked_out.saturating_sub(1);
        if slot.capacity() <= MAX_KEPT_SLOT_BYTES {
            state.free.push_back(slot);
            return None;
        }

        Some(slot)
    }

    /// Bytes the pool's free slots hold.
    #[cfg(any(test, feature = "test-support"))]
    fn held_bytes(&self) -> u64 {
        let state = lock(&self.state);
        state.free.iter().map(ReadSlot::capacity).sum()
    }

    /// Drops every slot's buffer. The device must be idle.
    pub fn clear(&mut self) {
        let state = self.state.get_mut();
        let state = state.unwrap_or_else(PoisonError::into_inner);
        state.free.clear();
    }
}

impl MetalBackend {
    /// Bytes the readback slots hold.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn transfer_bytes(&self) -> u64 {
        self.core.readback.held_bytes()
    }

    /// Runs `reader` over a copy of the buffer's bytes, taken once every queued write to it has
    /// finished.
    ///
    /// The copy is a GPU blit into a shared slot. The state lock is held only to record it, so
    /// other threads keep recording while the read waits. A reader holds its slot until it
    /// returns. When every pool slot is checked out, the read goes through a one-off slot so one
    /// reader never waits on another.
    pub(crate) fn read_with<R>(
        &self,
        buffer: &MetalBuffer,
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

    /// Queues a batched blit of `ranges` into one staging buffer and flushes it.
    pub(crate) fn read_async_batch(
        &self,
        ranges: &[BoundRange<'_, MetalBuffer>],
    ) -> Result<MetalPendingBatch, GpuError> {
        self.read_async_batch_inner(ranges, true)
    }

    /// Queues a batched blit of `ranges` into one staging buffer without flushing.
    pub(crate) fn read_async_batch_deferred(
        &self,
        ranges: &[BoundRange<'_, MetalBuffer>],
    ) -> Result<MetalPendingBatch, GpuError> {
        self.read_async_batch_inner(ranges, false)
    }

    fn read_async_batch_inner(
        &self,
        ranges: &[BoundRange<'_, MetalBuffer>],
        flush_now: bool,
    ) -> Result<MetalPendingBatch, GpuError> {
        let mut slices = Vec::with_capacity(ranges.len());
        let mut total_bytes: u64 = 0;
        let mut has_copy = false;

        for range in ranges {
            self.check_owned(range.buffer)?;

            let offset = total_bytes.next_multiple_of(READBACK_ALIGN);
            slices.push(ReadSlice {
                offset: offset as usize,
                bytes: range.bytes as usize,
            });
            if range.bytes > 0 {
                total_bytes = offset + range.bytes;
                has_copy = true;
            }
        }

        if !has_copy {
            return Ok(MetalPendingBatch {
                core: Arc::clone(&self.core),
                slot: None,
                pooled: false,
                fence_value: 0,
                total_bytes: 0,
                slices,
            });
        }

        let (slot, pooled) = self.core.readback.checkout();
        let mut pending = MetalPendingBatch {
            core: Arc::clone(&self.core),
            slot: Some(slot),
            pooled,
            fence_value: 0,
            total_bytes: total_bytes as usize,
            slices,
        };

        {
            let slot = pending.slot.as_mut().expect("checked-out slot is present");
            let mut state = lock(&self.core.state);
            self.core
                .record_read_batch(&mut state, ranges, &pending.slices, total_bytes, slot)?;
            let value = if flush_now {
                self.core.flush(&mut state)?
            } else {
                state.last_use()
            };
            slot.last_use = value;
            pending.fence_value = value;
        }

        Ok(pending)
    }
}

impl Core {
    /// Records batched copies of `ranges` into `slot`, growing the slot first when it is too small.
    fn record_read_batch(
        &self,
        state: &mut State,
        ranges: &[BoundRange<'_, MetalBuffer>],
        slices: &[ReadSlice],
        total_bytes: u64,
        slot: &mut ReadSlot,
    ) -> Result<(), GpuError> {
        if slot.capacity() < total_bytes {
            if let Some(old) = slot.memory.take() {
                self.retire(state, old, slot.last_use);
            }

            let memory = MetalMemory::new(&self.device.raw, total_bytes)?;
            slot.memory = Some(memory);
        }

        let Some(memory) = slot.memory.as_ref() else {
            let message = "a read slot has no buffer".to_string();
            return Err(GpuError::Backend(message));
        };

        self.record_blit(state, |encoder| {
            for (range, slice) in ranges.iter().zip(slices) {
                let Some(size) = NonZeroU64::new(range.bytes) else {
                    continue;
                };

                let region = BufferCopy {
                    src_offset: range.offset,
                    dst_offset: slice.offset as u64,
                    size,
                };
                let regions = iter::once(region);
                // SAFETY: the encoder is recording with no pass open, and the region lies inside
                // both buffers.
                unsafe { encoder.copy_buffer_to_buffer(&range.buffer.memory.hal, &memory.hal, regions) };
            }
        })?;

        let last_use = state.last_use();
        for range in ranges {
            if range.bytes > 0 {
                range.buffer.last_use.fetch_max(last_use, Ordering::Release);
            }
        }
        slot.last_use = last_use;
        Ok(())
    }

    /// Frees `memory` once the GPU passes `last_use`.
    fn release_after(&self, memory: MetalMemory, last_use: u64) {
        let mut state = lock(&self.state);
        self.retire(&mut state, memory, last_use);
    }
}
