use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use ash::vk;

use super::core::Core;
use super::lock;
use super::memory::BufferMemory;
use super::transfer::Slot;
use crate::{GpuError, Placement};

/// A buffer on a [VulkanBackend](super::VulkanBackend), released once the GPU is done with it.
pub(crate) struct VulkanBuffer {
    pub(super) core: Arc<Core>,
    pub(super) buffer: vk::Buffer,
    pub(super) memory: Option<BufferMemory>,
    pub(super) bytes: u64,
    pub(super) placement: Placement,
    pub(super) last_use: AtomicU64,
    pub(super) write_lock: Mutex<()>,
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

/// One packed slice inside a batched readback staging buffer.
#[derive(Copy, Clone)]
pub(super) struct ReadSlice {
    pub(super) offset: usize,
    pub(super) bytes: usize,
}

/// An in-flight batched Vulkan readback that owns its staging slot until finished or dropped.
pub(crate) struct VulkanPendingBatch {
    pub(super) core: Arc<Core>,
    pub(super) slot: Option<Slot>,
    pub(super) pooled: bool,
    pub(super) timeline_value: u64,
    pub(super) total_bytes: usize,
    pub(super) slices: Vec<ReadSlice>,
}

impl VulkanPendingBatch {
    /// Whether the readback copy has finished on the GPU without blocking or flushing.
    pub(crate) fn is_ready(&self) -> Result<bool, GpuError> {
        if self.timeline_value == 0 {
            return Ok(true);
        }

        let submitted = lock(&self.core.state).submitted;
        if submitted < self.timeline_value {
            return Ok(false);
        }

        let completed = self.core.completed()?;
        Ok(completed >= self.timeline_value)
    }

    /// Waits for the readback copy and runs `reader` over every packed slice in order.
    pub(crate) fn finish_with<R>(self, reader: impl FnOnce(&[&[u8]]) -> R) -> Result<R, GpuError> {
        if self.timeline_value > 0 {
            self.core.wait_for(self.timeline_value)?;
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
