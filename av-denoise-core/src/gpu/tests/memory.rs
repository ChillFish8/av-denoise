#[cfg(feature = "vulkan")]
use ash::vk;

use super::kernels::{dispatch_copy_words, hashed_words};
#[cfg(feature = "vulkan")]
use crate::gpu::OpenOptions;
#[cfg(feature = "vulkan")]
use crate::gpu::vulkan::{FitCheck, HeapBudget, Intent};
use crate::gpu::{GpuApi, Placement};
use crate::testing::test_gpu_client;
#[cfg(feature = "vulkan")]
use crate::testing::test_gpu_client_with;

#[cfg(feature = "vulkan")]
const MIB: u64 = 1 << 20;

/// One heap of `heap_bytes` with a single host-visible device-local type.
#[cfg(feature = "vulkan")]
fn unified_memory(heap_bytes: u64) -> vk::PhysicalDeviceMemoryProperties {
    let mut memory = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 1,
        memory_heap_count: 1,
        ..Default::default()
    };
    memory.memory_types[0] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 0,
    };
    memory.memory_heaps[0] = vk::MemoryHeap {
        size: heap_bytes,
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };

    memory
}

#[cfg(feature = "vulkan")]
#[test]
fn upload_a_kernel_writes_lands_in_device_only_memory() {
    let client = test_gpu_client();
    let words = hashed_words(4096);
    let zeros = vec![0u32; words.len()];

    let source = client.upload(&words).unwrap();
    let target = client.upload(&zeros).unwrap();
    dispatch_copy_words(&client, &source, &target, 4).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    assert_eq!(target.placement(), Placement::DeviceWithStaging);
    assert!(!target.is_host_visible());
    assert_eq!(read, words);
}

#[cfg(feature = "vulkan")]
#[test]
fn staged_upload_is_visible_to_the_first_dispatch() {
    let client = test_gpu_client();
    let count = (4 * MIB / 4) as usize;
    let words = hashed_words(count);

    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();
    dispatch_copy_words(&client, &source, &target, 64).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    assert!(!source.is_host_visible());
    assert_eq!(read, words);
}

#[cfg(feature = "vulkan")]
#[test]
fn upload_ignores_room_in_host_mapped_device_memory() {
    let client = test_gpu_client();
    if !client.properties().host_mapped_device_memory {
        eprintln!("skipped, the device has no host-visible device-local memory");
        return;
    }

    let words: Vec<u32> = (0..1024).collect();

    let buffer = client.upload(&words).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(buffer.placement(), Placement::DeviceWithStaging);
    assert!(!buffer.is_host_visible());
    assert_eq!(read, words);
}

#[test]
fn read_only_upload_within_budget_uses_host_mapped_device_memory() {
    let client = test_gpu_client();
    if !client.properties().host_mapped_device_memory {
        eprintln!("skipped, the device has no host-visible device-local memory");
        return;
    }

    let words: Vec<u32> = (0..1024).collect();
    let buffer = client.upload_read_only(&words).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(buffer.placement(), Placement::HostMappedDevice);
    assert!(buffer.is_host_visible());
    assert_eq!(read, words);
}

#[test]
fn read_only_upload_feeds_a_dispatch() {
    let client = test_gpu_client();
    let words = hashed_words(4096);

    let source = client.upload_read_only(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();
    dispatch_copy_words(&client, &source, &target, 4).unwrap();
    let read = client.read::<u32>(&target).unwrap();

    assert_eq!(read, words);
}

#[cfg(feature = "vulkan")]
#[test]
fn read_only_upload_larger_than_budget_falls_back_to_staging() {
    let options = OpenOptions {
        heap_budget_override: Some(MIB),
        ..OpenOptions::default()
    };
    let client = test_gpu_client_with(options);
    let words: Vec<u32> = (0..(4 * MIB / 4) as u32).collect();

    let buffer = client.upload_read_only(&words).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(buffer.placement(), Placement::DeviceWithStaging);
    assert!(!buffer.is_host_visible());
    assert_eq!(read, words);
}

#[cfg(feature = "vulkan")]
#[test]
fn staged_uploads_past_the_ring_stay_correct() {
    let client = test_gpu_client();
    let uploads: Vec<Vec<u32>> = (1..=9u32)
        .map(|count| (0..count * 1000).map(|i| i * count).collect())
        .collect();

    let buffers: Vec<_> = uploads
        .iter()
        .map(|words| client.upload(words).unwrap())
        .collect();
    for (words, buffer) in uploads.iter().zip(&buffers) {
        let read = client.read::<u32>(buffer).unwrap();

        assert_eq!(buffer.placement(), Placement::DeviceWithStaging);
        assert_eq!(&read, words);
    }
}

#[test]
fn alloc_reports_requested_size() {
    let client = test_gpu_client();

    let buffer = client.alloc(12_345).unwrap();
    let expected_placement = match client.api() {
        #[cfg(feature = "vulkan")]
        GpuApi::Vulkan => Placement::Device,
        #[cfg(feature = "metal")]
        GpuApi::Metal => Placement::HostMappedDevice,
    };

    assert_eq!(buffer.bytes(), 12_345);
    assert_eq!(buffer.placement(), expected_placement);
}

#[test]
fn buffer_ids_are_unique() {
    let client = test_gpu_client();

    let first = client.alloc(64).unwrap();
    let second = client.alloc(64).unwrap();

    assert_ne!(first.id(), second.id());
}

#[cfg(feature = "vulkan")]
#[test]
fn fit_check_without_budget_extension_counts_tracked_usage() {
    let memory = unified_memory(8 * MIB);
    let mut fit = FitCheck::new(&memory, None);

    let before = fit.choose(4 * MIB, Intent::HostWrite);
    fit.track(Placement::HostMappedDevice, 6 * MIB);
    let after = fit.choose(4 * MIB, Intent::HostWrite);

    assert_eq!(before, Placement::HostMappedDevice);
    assert_eq!(after, Placement::DeviceWithStaging);
}

#[cfg(feature = "vulkan")]
#[test]
fn fit_check_override_caps_the_heap() {
    let memory = unified_memory(8 * MIB);
    let fit = FitCheck::new(&memory, Some(MIB));

    let placement = fit.choose(4 * MIB, Intent::HostWrite);

    assert_eq!(placement, Placement::DeviceWithStaging);
}

#[cfg(feature = "vulkan")]
#[test]
fn fit_check_places_device_and_host_read_intents_off_the_mapping() {
    let memory = unified_memory(8 * MIB);
    let fit = FitCheck::new(&memory, None);

    let device = fit.choose(MIB, Intent::Device);
    let host_read = fit.choose(MIB, Intent::HostRead);

    assert_eq!(device, Placement::Device);
    assert_eq!(host_read, Placement::DeviceWithStaging);
}

#[cfg(feature = "vulkan")]
#[test]
fn fit_check_uses_the_reported_budget_minus_usage() {
    let memory = unified_memory(64 * MIB);
    let mut fit = FitCheck::new(&memory, None);
    let budget = HeapBudget {
        budget: 8 * MIB,
        usage: 6 * MIB,
    };
    fit.set_budgets(vec![budget]);

    let small = fit.choose(MIB, Intent::HostWrite);
    let large = fit.choose(4 * MIB, Intent::HostWrite);

    assert_eq!(small, Placement::HostMappedDevice);
    assert_eq!(large, Placement::DeviceWithStaging);
}

#[cfg(feature = "vulkan")]
#[test]
fn fit_check_override_caps_the_reported_budget() {
    let memory = unified_memory(64 * MIB);
    let mut fit = FitCheck::new(&memory, Some(4 * MIB));
    let budget = HeapBudget {
        budget: 32 * MIB,
        usage: 2 * MIB,
    };
    fit.set_budgets(vec![budget]);

    let fits = fit.choose(2 * MIB, Intent::HostWrite);
    let over = fit.choose(3 * MIB, Intent::HostWrite);

    assert_eq!(fits, Placement::HostMappedDevice);
    assert_eq!(over, Placement::DeviceWithStaging);
}
