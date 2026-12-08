use ash::vk;

use crate::gpu::vulkan::{FitCheck, HeapBudget, Intent};
use crate::gpu::{OpenOptions, Placement};
use crate::testing::{test_gpu_client, test_gpu_client_with};

const MIB: u64 = 1 << 20;

/// One heap of `heap_bytes` with a single host-visible device-local type.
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

#[test]
fn upload_larger_than_budget_falls_back_to_staging() {
    let options = OpenOptions {
        heap_budget_override: Some(MIB),
        ..OpenOptions::default()
    };
    let client = test_gpu_client_with(options);
    let words: Vec<u32> = (0..(4 * MIB / 4) as u32).collect();

    let buffer = client.upload(&words).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(buffer.placement(), Placement::DeviceWithStaging);
    assert_eq!(read, words);
}

#[test]
fn staged_uploads_past_the_ring_stay_correct() {
    let options = OpenOptions {
        heap_budget_override: Some(0),
        ..OpenOptions::default()
    };
    let client = test_gpu_client_with(options);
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
fn upload_within_budget_uses_host_mapped_device_memory() {
    let client = test_gpu_client();
    if !client.properties().host_mapped_device_memory {
        eprintln!("skipped, the device has no host-visible device-local memory");
        return;
    }

    let words: Vec<u32> = (0..1024).collect();
    let buffer = client.upload(&words).unwrap();
    let read = client.read::<u32>(&buffer).unwrap();

    assert_eq!(buffer.placement(), Placement::HostMappedDevice);
    assert_eq!(read, words);
}

#[test]
fn alloc_reports_requested_size() {
    let client = test_gpu_client();

    let buffer = client.alloc(12_345).unwrap();

    assert_eq!(buffer.bytes(), 12_345);
    assert_eq!(buffer.placement(), Placement::Device);
}

#[test]
fn buffer_ids_are_unique() {
    let client = test_gpu_client();

    let first = client.alloc(64).unwrap();
    let second = client.alloc(64).unwrap();

    assert_ne!(first.id(), second.id());
}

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

#[test]
fn fit_check_override_caps_the_heap() {
    let memory = unified_memory(8 * MIB);
    let fit = FitCheck::new(&memory, Some(MIB));

    let placement = fit.choose(4 * MIB, Intent::HostWrite);

    assert_eq!(placement, Placement::DeviceWithStaging);
}

#[test]
fn fit_check_places_device_and_host_read_intents_off_the_mapping() {
    let memory = unified_memory(8 * MIB);
    let fit = FitCheck::new(&memory, None);

    let device = fit.choose(MIB, Intent::Device);
    let host_read = fit.choose(MIB, Intent::HostRead);

    assert_eq!(device, Placement::Device);
    assert_eq!(host_read, Placement::DeviceWithStaging);
}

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
