use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::Pod;

use super::Backend;
#[cfg(feature = "metal")]
use crate::metal::{MetalBuffer, MetalPendingBatch};
#[cfg(feature = "vulkan")]
use crate::vulkan::{VulkanBuffer, VulkanPendingBatch};
use crate::{BufferRange, GpuError};

/// The next [GpuBuffer::id] to hand out, across every client.
static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

/// Where a buffer's memory lives and how the host fills it.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Placement {
    /// Device-local memory the host writes through a mapping.
    HostMappedDevice,
    /// Device-local memory the host never writes.
    Device,
    /// Device-local memory filled through a staging copy.
    DeviceWithStaging,
}

/// An in-flight async readback of one [GpuBuffer].
pub struct PendingRead {
    pub(super) batch: PendingBatchRead,
    pub(super) bytes: u64,
}

impl PendingRead {
    /// Blocks until the readback finishes and returns its values as `T`.
    pub fn finish<T: Pod>(self) -> Result<Vec<T>, GpuError> {
        let value_bytes = size_of::<T>() as u64;
        if value_bytes == 0 || !self.bytes.is_multiple_of(value_bytes) {
            let message = format!("{} bytes do not split into {value_bytes} byte values", self.bytes);
            return Err(GpuError::Backend(message));
        }

        self.finish_with(bytemuck::pod_collect_to_vec::<u8, T>)
    }

    /// Blocks until the readback finishes and runs `reader` over the mapped bytes.
    pub fn finish_with<R>(self, reader: impl FnOnce(&[u8]) -> R) -> Result<R, GpuError> {
        self.batch.finish_with(|slices| reader(slices[0]))
    }
}

/// An in-flight async batched readback of one or more [BufferRange] windows.
pub struct PendingBatchRead {
    pub(super) inner: PendingBatchInner,
}

pub(super) enum PendingBatchInner {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanPendingBatch),
    #[cfg(feature = "metal")]
    Metal(MetalPendingBatch),
}

impl PendingBatchRead {
    /// Whether the GPU has finished copying every slice without blocking.
    pub fn is_ready(&self) -> Result<bool, GpuError> {
        match &self.inner {
            #[cfg(feature = "vulkan")]
            PendingBatchInner::Vulkan(batch) => batch.is_ready(),
            #[cfg(feature = "metal")]
            PendingBatchInner::Metal(batch) => batch.is_ready(),
        }
    }

    /// Blocks until the readback finishes and runs `reader` over every slice in order.
    pub fn finish_with<R>(self, reader: impl FnOnce(&[&[u8]]) -> R) -> Result<R, GpuError> {
        match self.inner {
            #[cfg(feature = "vulkan")]
            PendingBatchInner::Vulkan(batch) => batch.finish_with(reader),
            #[cfg(feature = "metal")]
            PendingBatchInner::Metal(batch) => batch.finish_with(reader),
        }
    }

    /// Blocks until the readback finishes and copies every slice into its own byte buffer.
    pub fn finish_bytes(self) -> Result<Vec<Vec<u8>>, GpuError> {
        self.finish_with(|slices| slices.iter().map(|slice| slice.to_vec()).collect())
    }
}

/// A buffer of device memory, shared by cloning.
///
/// The memory is freed once every clone is dropped and the GPU is done with it.
#[derive(Clone)]
pub struct GpuBuffer {
    id: u64,
    pub(super) memory: Arc<BufferMemory>,
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuBuffer")
            .field("id", &self.id)
            .field("bytes", &self.bytes())
            .finish()
    }
}

pub(super) enum BufferMemory {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanBuffer),
    #[cfg(feature = "metal")]
    Metal(MetalBuffer),
}

impl BufferMemory {
    #[cfg(feature = "vulkan")]
    pub(super) fn vulkan(&self) -> Result<&VulkanBuffer, GpuError> {
        match self {
            BufferMemory::Vulkan(memory) => Ok(memory),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(_) => Err(foreign_buffer()),
        }
    }

    #[cfg(feature = "metal")]
    pub(super) fn metal(&self) -> Result<&MetalBuffer, GpuError> {
        match self {
            BufferMemory::Metal(memory) => Ok(memory),
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(_) => Err(foreign_buffer()),
        }
    }
}

/// The error for a buffer made on a client of another API.
#[cfg(all(feature = "vulkan", feature = "metal"))]
fn foreign_buffer() -> GpuError {
    let message = "the buffer belongs to another client".to_string();
    GpuError::Backend(message)
}

/// Allocates `bytes` of undefined contents on `backend`.
pub(super) fn alloc_memory(backend: &Backend, bytes: u64) -> Result<BufferMemory, GpuError> {
    let memory = match backend {
        #[cfg(feature = "vulkan")]
        Backend::Vulkan(vulkan) => {
            let buffer = vulkan.alloc(bytes)?;
            BufferMemory::Vulkan(buffer)
        },
        #[cfg(feature = "metal")]
        Backend::Metal(metal) => {
            let buffer = metal.alloc(bytes)?;
            BufferMemory::Metal(buffer)
        },
    };

    Ok(memory)
}

/// Allocates `bytes` of host-writable buffer memory on `backend`.
pub(super) fn alloc_host_writable_memory(backend: &Backend, bytes: u64) -> Result<BufferMemory, GpuError> {
    let memory = match backend {
        #[cfg(feature = "vulkan")]
        Backend::Vulkan(vulkan) => {
            let buffer = vulkan.alloc_host_writable(bytes)?;
            BufferMemory::Vulkan(buffer)
        },
        #[cfg(feature = "metal")]
        Backend::Metal(metal) => {
            let buffer = metal.alloc_host_writable(bytes)?;
            BufferMemory::Metal(buffer)
        },
    };

    Ok(memory)
}

impl GpuBuffer {
    pub(super) fn new(memory: BufferMemory) -> GpuBuffer {
        let id = NEXT_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
        GpuBuffer {
            id,
            memory: Arc::new(memory),
        }
    }

    pub fn bytes(&self) -> u64 {
        match &*self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.bytes(),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(memory) => memory.bytes(),
        }
    }

    /// The window of `bytes` starting `offset` bytes in, for binding to one kernel slot.
    pub fn range(&self, offset: u64, bytes: u64) -> BufferRange<'_> {
        BufferRange {
            buffer: self,
            offset,
            bytes,
        }
    }

    /// The window covering every byte of the buffer.
    pub fn whole(&self) -> BufferRange<'_> {
        let bytes = self.bytes();
        self.range(0, bytes)
    }

    /// A number unique to this allocation, the same for every clone.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn placement(&self) -> Placement {
        match &*self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.placement(),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(memory) => memory.placement(),
        }
    }

    /// Whether another clone of this buffer is alive.
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.memory) > 1
    }

    /// Whether the host can map the buffer's memory.
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_host_visible(&self) -> bool {
        match &*self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.is_host_visible(),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(memory) => memory.is_host_visible(),
        }
    }
}
