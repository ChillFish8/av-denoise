use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpu_allocator::{AllocationError, AllocationSizes, MemoryLocation};

use crate::{GpuError, Placement};

/// Largest device-local heap size at or below which smaller allocator blocks are used.
const LOW_VRAM_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Device memory block size for low-VRAM GPUs.
const LOW_VRAM_DEVICE_BLOCK_BYTES: u64 = 64 * 1024 * 1024;

/// Host memory block size for low-VRAM GPUs.
const LOW_VRAM_HOST_BLOCK_BYTES: u64 = 32 * 1024 * 1024;

/// Minimum host-visible device-local heap size required to treat the device as ReBAR-capable.
const MIN_REBAR_HEAP_BYTES: u64 = 512 * 1024 * 1024;

/// Headroom reserved on the ReBAR heap before placing host-writable buffers in it.
const MIN_HOST_MAPPED_HEADROOM_BYTES: u64 = 64 * 1024 * 1024;

/// How the host uses a new buffer.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[cfg_attr(
    not(any(test, feature = "test-support")),
    expect(dead_code, reason = "used by memory placement tests")
)]
pub enum Intent {
    HostWrite,
    HostRead,
    Device,
}

/// One heap's budget as `VK_EXT_memory_budget` reports it.
#[derive(Debug, Copy, Clone)]
pub struct HeapBudget {
    pub budget: u64,
    pub usage: u64,
}

/// Decides where a buffer goes, checking that host-mapped device memory fits its heap.
pub struct FitCheck {
    heap_sizes: Vec<u64>,
    /// The heap of the first host-visible device-local type, the one host-mapped uploads use.
    host_mapped_heap: Option<usize>,
    /// The heap of the first device-local type.
    device_heap: Option<usize>,
    /// The heap the transfer rings take their host memory from.
    transfer_heap: Option<usize>,
    /// Bytes this client holds in each heap.
    tracked: Vec<u64>,
    /// The latest budget per heap, when the device reports one.
    budgets: Option<Vec<HeapBudget>>,
    budget_override: Option<u64>,
}

impl FitCheck {
    pub fn new(memory: &vk::PhysicalDeviceMemoryProperties, budget_override: Option<u64>) -> FitCheck {
        let heap_sizes: Vec<u64> = memory
            .memory_heaps_as_slice()
            .iter()
            .map(|heap| heap.size)
            .collect();
        let host_mapped = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let host_mapped_heap = first_heap_with(memory, host_mapped);
        let device_heap = first_heap_with(memory, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let host_cached = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let host_coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let cached_heap = first_heap_with(memory, host_cached);
        let transfer_heap = cached_heap.or_else(|| first_heap_with(memory, host_coherent));
        let tracked = vec![0; heap_sizes.len()];

        FitCheck {
            heap_sizes,
            host_mapped_heap,
            device_heap,
            transfer_heap,
            tracked,
            budgets: None,
            budget_override,
        }
    }

    pub fn set_budgets(&mut self, budgets: Vec<HeapBudget>) {
        self.budgets = Some(budgets);
    }

    /// Where a buffer of `bytes` for `intent` goes.
    ///
    /// A host write goes to host-visible device-local memory only when its heap has `bytes` left,
    /// otherwise it is staged into plain device memory.
    pub fn choose(&self, bytes: u64, intent: Intent) -> Placement {
        match intent {
            Intent::Device => Placement::Device,
            Intent::HostRead => Placement::DeviceWithStaging,
            Intent::HostWrite => {
                let Some(heap) = self.host_mapped_heap else {
                    return Placement::DeviceWithStaging;
                };

                if self.remaining(heap) >= bytes {
                    Placement::HostMappedDevice
                } else {
                    Placement::DeviceWithStaging
                }
            },
        }
    }

    /// Chooses placement for a repeatedly host-written buffer of `bytes`.
    ///
    /// Selects [Placement::HostMappedDevice] only on a ReBAR-sized host-visible device-local heap
    /// (`>= 512 MiB`) with at least `64 MiB` of headroom beyond `bytes`, falling back to
    /// [Placement::DeviceWithStaging] otherwise.
    pub fn choose_host_writable(&self, bytes: u64) -> Placement {
        let Some(heap) = self.host_mapped_heap else {
            return Placement::DeviceWithStaging;
        };

        let required = bytes.saturating_add(MIN_HOST_MAPPED_HEADROOM_BYTES);
        if self.heap_sizes[heap] >= MIN_REBAR_HEAP_BYTES && self.remaining(heap) >= required {
            Placement::HostMappedDevice
        } else {
            Placement::DeviceWithStaging
        }
    }

    pub fn track(&mut self, placement: Placement, bytes: u64) {
        let heap = self.heap_of(placement);
        self.track_heap(heap, bytes);
    }

    pub(super) fn track_heap(&mut self, heap: Option<usize>, bytes: u64) {
        if let Some(heap) = heap {
            self.tracked[heap] += bytes;
        }
    }

    pub(super) fn untrack_heap(&mut self, heap: Option<usize>, bytes: u64) {
        if let Some(heap) = heap {
            self.tracked[heap] = self.tracked[heap].saturating_sub(bytes);
        }
    }

    /// Bytes this client holds in `heap`.
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn tracked_in(&self, heap: Option<usize>) -> u64 {
        heap.map_or(0, |heap| self.tracked[heap])
    }

    /// The heap the transfer rings' memory comes from.
    pub(super) fn transfer_heap(&self) -> Option<usize> {
        self.transfer_heap
    }

    /// The heap a buffer with `placement` takes its memory from.
    pub(super) fn heap_of(&self, placement: Placement) -> Option<usize> {
        match placement {
            Placement::HostMappedDevice => self.host_mapped_heap,
            Placement::Device | Placement::DeviceWithStaging => self.device_heap,
        }
    }

    /// Bytes left in `heap`, from the reported budget or else the heap size minus tracked usage.
    fn remaining(&self, heap: usize) -> u64 {
        let reported = self.budgets.as_ref().and_then(|budgets| budgets.get(heap));

        let (limit, used) = match reported {
            Some(reported) => (reported.budget, reported.usage),
            None => (self.heap_sizes[heap], self.tracked[heap]),
        };

        let capped = match self.budget_override {
            Some(cap) => limit.min(cap),
            None => limit,
        };

        capped.saturating_sub(used)
    }
}

fn first_heap_with(
    memory: &vk::PhysicalDeviceMemoryProperties,
    flags: vk::MemoryPropertyFlags,
) -> Option<usize> {
    memory
        .memory_types_as_slice()
        .iter()
        .find(|memory_type| memory_type.property_flags.contains(flags))
        .map(|memory_type| memory_type.heap_index as usize)
}

/// Reads every heap's budget and usage through `VK_EXT_memory_budget`.
pub(super) fn query_budgets(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Vec<HeapBudget> {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut memory2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: the extension is enabled on the device, and the chain outlives the call.
    unsafe { instance.get_physical_device_memory_properties2(physical, &mut memory2) };
    let heap_count = memory2.memory_properties.memory_heap_count as usize;

    (0..heap_count)
        .map(|heap| HeapBudget {
            budget: budget.heap_budget[heap],
            usage: budget.heap_usage[heap],
        })
        .collect()
}

/// A buffer bound to memory from the allocator.
pub(super) struct BufferMemory {
    pub buffer: vk::Buffer,
    pub allocation: Allocation,
    buffer_size: u64,
}

impl BufferMemory {
    /// Creates a storage buffer of at least `bytes` in memory `location` describes.
    ///
    /// Vulkan has no empty buffers, so a zero-byte request gets four bytes. A `dedicated` buffer
    /// gets its own memory object, so it commits exactly its own size rather than a shared block.
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        label: &str,
        bytes: u64,
        location: MemoryLocation,
        dedicated: bool,
    ) -> Result<BufferMemory, GpuError> {
        let size = bytes.max(4);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY: the create info is valid and lives across the call.
        let created = unsafe { device.create_buffer(&create_info, None) };
        let buffer = created.map_err(|error| vulkan_error("create a buffer", bytes, error))?;
        // SAFETY: `buffer` was just created on this device.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };

        let allocation_scheme = if dedicated {
            AllocationScheme::DedicatedBuffer(buffer)
        } else {
            AllocationScheme::GpuAllocatorManaged
        };
        let description = AllocationCreateDesc {
            name: label,
            requirements,
            location,
            linear: true,
            allocation_scheme,
        };
        let allocated = allocator.allocate(&description);
        let allocation = match allocated {
            Ok(allocation) => allocation,
            Err(error) => {
                // SAFETY: the buffer is unused and has no memory bound.
                unsafe { device.destroy_buffer(buffer, None) };
                let allocation_failure = allocation_error(bytes, error);
                return Err(allocation_failure);
            },
        };

        // SAFETY: the memory handle is only bound below, at the allocation's own offset.
        let device_memory = unsafe { allocation.memory() };
        let offset = allocation.offset();

        // SAFETY: the allocation fits the buffer's requirements and is freed only after the
        // buffer is destroyed.
        let bound = unsafe { device.bind_buffer_memory(buffer, device_memory, offset) };
        if let Err(error) = bound {
            // SAFETY: the buffer is unused, and the allocation backs nothing else.
            unsafe { device.destroy_buffer(buffer, None) };
            let freed = allocator.free(allocation);
            if let Err(free_error) = freed {
                tracing::warn!("cannot free buffer memory, {free_error}");
            }

            let bind_failure = vulkan_error("bind buffer memory", bytes, error);
            return Err(bind_failure);
        }

        Ok(BufferMemory {
            buffer,
            allocation,
            buffer_size: size,
        })
    }

    pub fn is_device_local(&self) -> bool {
        let flags = self.allocation.memory_properties();
        flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    pub fn is_host_coherent(&self) -> bool {
        let flags = self.allocation.memory_properties();
        flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn is_host_visible(&self) -> bool {
        let flags = self.allocation.memory_properties();
        flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
    }

    pub fn size(&self) -> u64 {
        self.allocation.size()
    }

    pub fn buffer_size(&self) -> u64 {
        self.buffer_size
    }

    /// The mapped pointer, for memory the host can see.
    pub fn mapped_ptr(&self) -> Option<std::ptr::NonNull<std::ffi::c_void>> {
        self.allocation.mapped_ptr()
    }

    /// The mapped bytes, for memory the host can see.
    pub fn mapped(&self) -> Option<&[u8]> {
        self.allocation.mapped_slice()
    }

    /// The mapped bytes for writing, for memory the host can see.
    pub fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        self.allocation.mapped_slice_mut()
    }

    /// Destroys the buffer and frees its memory.
    ///
    /// The GPU must be done with the buffer.
    pub fn destroy(self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: the caller guarantees the GPU no longer uses the buffer.
        unsafe { device.destroy_buffer(self.buffer, None) };

        let freed = allocator.free(self.allocation);
        if let Err(error) = freed {
            tracing::warn!("cannot free buffer memory, {error}");
        }
    }
}

fn allocation_error(bytes: u64, error: AllocationError) -> GpuError {
    match error {
        AllocationError::OutOfMemory => GpuError::OutOfMemory { bytes },
        other => {
            let message = format!("cannot allocate {bytes} bytes, {other}");
            GpuError::Backend(message)
        },
    }
}

/// Maps a Vulkan result to a [GpuError], keeping out of memory results distinct.
pub(super) fn vulkan_error(action: &str, bytes: u64, error: vk::Result) -> GpuError {
    match error {
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
            GpuError::OutOfMemory { bytes }
        },
        other => {
            let message = format!("cannot {action}, {other}");
            GpuError::Backend(message)
        },
    }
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
pub(super) fn allocation_sizes(memory: &vk::PhysicalDeviceMemoryProperties) -> AllocationSizes {
    if largest_device_heap(memory) <= LOW_VRAM_THRESHOLD_BYTES {
        AllocationSizes::new(LOW_VRAM_DEVICE_BLOCK_BYTES, LOW_VRAM_HOST_BLOCK_BYTES)
    } else {
        AllocationSizes::default()
    }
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
