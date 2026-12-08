use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::Pod;

use crate::bench_api::Device;
use crate::gpu::GpuError;
use crate::gpu::vulkan::{VulkanBackend, VulkanBuffer};

/// The next [GpuBuffer::id] to hand out, across every client.
static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

/// Facts about the device a [GpuClient] runs on.
#[derive(Debug, Clone)]
pub struct DeviceProperties {
    /// The name the driver reports, such as `AMD Radeon AI PRO R9700 (RADV GFX1201)`.
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    /// The subgroup width the driver reports.
    pub subgroup_size: u32,
    pub supports_f16: bool,
    /// The most workgroups one dispatch can launch on each axis.
    pub max_workgroups: [u32; 3],
    /// Whether the device has memory that is both device-local and host-visible.
    pub host_mapped_device_memory: bool,
}

/// Options for [GpuClient::open_with].
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    /// Caps the reported budget of every host-visible device-local heap, in bytes.
    ///
    /// Tests use it to force uploads off host-mapped device memory.
    pub heap_budget_override: Option<u64>,
}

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

/// A handle to one GPU, shared by cloning.
///
/// Uploads, copies and reads queue onto the device in call order. Reads wait for every queued write
/// to their buffer before returning.
#[derive(Clone)]
pub struct GpuClient {
    backend: Arc<Backend>,
}

/// The GPU API a client drives.
enum Backend {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanBackend),
}

/// A buffer of device memory, freed once dropped and the GPU is done with it.
pub struct GpuBuffer {
    id: u64,
    memory: BufferMemory,
}

enum BufferMemory {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanBuffer),
}

impl GpuClient {
    /// Opens the device `device` names.
    pub fn open(device: Device) -> Result<GpuClient, GpuError> {
        let options = OpenOptions::default();
        GpuClient::open_with(device, options)
    }

    /// Opens the device `device` names with `options`.
    pub fn open_with(device: Device, options: OpenOptions) -> Result<GpuClient, GpuError> {
        let vulkan = VulkanBackend::open(device, &options)?;
        let backend = Backend::Vulkan(vulkan);

        Ok(GpuClient {
            backend: Arc::new(backend),
        })
    }

    pub fn properties(&self) -> &DeviceProperties {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.properties(),
        }
    }

    /// Copies `data` into a new buffer.
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<GpuBuffer, GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);

        let memory = match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let buffer = vulkan.upload(bytes)?;
                BufferMemory::Vulkan(buffer)
            },
        };

        Ok(GpuBuffer::new(memory))
    }

    /// Allocates a buffer of `bytes`. Its contents are undefined.
    pub fn alloc(&self, bytes: u64) -> Result<GpuBuffer, GpuError> {
        let memory = match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let buffer = vulkan.alloc(bytes)?;
                BufferMemory::Vulkan(buffer)
            },
        };

        Ok(GpuBuffer::new(memory))
    }

    /// Reads `buffer` back as values of `T`.
    pub fn read<T: Pod>(&self, buffer: &GpuBuffer) -> Result<Vec<T>, GpuError> {
        let value_bytes = size_of::<T>() as u64;
        if value_bytes == 0 || !buffer.bytes().is_multiple_of(value_bytes) {
            let message = format!(
                "{} bytes do not split into {value_bytes} byte values",
                buffer.bytes()
            );
            return Err(GpuError::Backend(message));
        }

        self.read_with(buffer, bytemuck::pod_collect_to_vec::<u8, T>)
    }

    /// Runs `reader` over the bytes of `buffer`, once every queued write to it has finished.
    ///
    /// The bytes are read in place from mapped memory. The reader must not wait on other work on
    /// this client, such as a read on another thread.
    pub fn read_with<R>(&self, buffer: &GpuBuffer, reader: impl FnOnce(&[u8]) -> R) -> Result<R, GpuError> {
        match (&*self.backend, &buffer.memory) {
            #[cfg(feature = "vulkan")]
            (Backend::Vulkan(vulkan), BufferMemory::Vulkan(memory)) => vulkan.read_with(memory, reader),
        }
    }

    /// Queues a copy of `source` into `target`. Both must be the same size.
    pub fn copy(&self, source: &GpuBuffer, target: &GpuBuffer) -> Result<(), GpuError> {
        match (&*self.backend, &source.memory, &target.memory) {
            #[cfg(feature = "vulkan")]
            (Backend::Vulkan(vulkan), BufferMemory::Vulkan(source), BufferMemory::Vulkan(target)) => {
                vulkan.copy(source, target)
            },
        }
    }

    /// Submits everything queued and waits for the GPU to finish it.
    pub fn sync(&self) -> Result<(), GpuError> {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.sync(),
        }
    }
}

impl GpuBuffer {
    fn new(memory: BufferMemory) -> GpuBuffer {
        let id = NEXT_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
        GpuBuffer { id, memory }
    }

    pub fn bytes(&self) -> u64 {
        match &self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.bytes(),
        }
    }

    /// A number unique to this allocation.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn placement(&self) -> Placement {
        match &self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.placement(),
        }
    }
}
