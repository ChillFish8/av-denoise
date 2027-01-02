use std::str::FromStr;

use crate::vulkan::VulkanBackend;
use crate::vulkan::transfer::{RING_SLOTS, STAGING_SLOTS, Slot};
use crate::{Device, GpuClient, OpenOptions};

fn test_device() -> Device {
    let label = std::env::var("AVD_TEST_DEVICE");
    let Ok(label) = label else {
        return Device::Default;
    };

    let parsed = Device::from_str(&label);
    parsed.unwrap_or_else(|message| panic!("AVD_TEST_DEVICE={label}: {message}"))
}

#[test]
fn prepare_slot_grows_by_buffer_size() {
    let device = test_device();
    let options = OpenOptions::default();
    let backends = VulkanBackend::open(device, &options).expect("open vulkan backend");
    let backend = &backends[0];
    let core = &backend.core;

    let mut slot = Slot::default();
    assert_eq!(slot.capacity(), 0);

    core.prepare_slot(&mut slot, 4).expect("prepare 4-byte slot");
    assert_eq!(slot.capacity(), 4);

    core.prepare_slot(&mut slot, 12).expect("grow slot to 12 bytes");
    assert_eq!(slot.capacity(), 12);

    core.prepare_slot(&mut slot, 16).expect("grow slot to 16 bytes");
    let buffer_16 = slot.buffer();
    assert_eq!(slot.capacity(), 16);

    core.prepare_slot(&mut slot, 8)
        .expect("reuse 16-byte slot for 8 bytes");
    assert_eq!(slot.capacity(), 16);
    assert_eq!(slot.buffer(), buffer_16);

    core.retire_slot(slot);
}

#[test]
fn upload_and_readback_growing_small_buffers() {
    let device = test_device();
    let client = GpuClient::open(device).expect("open gpu client");

    let data_4: [u32; 1] = [0x1122_3344];
    let data_12: [u32; 3] = [0x0102_0304, 0x0506_0708, 0x090a_0b0c];
    let data_16: [u32; 4] = [0x1011_1213, 0x1415_1617, 0x1819_1a1b, 0x1c1d_1e1f];

    let mut buf_4 = None;
    for _ in 0..STAGING_SLOTS {
        let uploaded = client.upload(&data_4).expect("upload 4 bytes");
        buf_4 = Some(uploaded);
    }

    let mut buf_12 = None;
    for _ in 0..STAGING_SLOTS {
        let uploaded = client.upload(&data_12).expect("upload 12 bytes");
        buf_12 = Some(uploaded);
    }

    let mut buf_16 = None;
    for _ in 0..STAGING_SLOTS {
        let uploaded = client.upload(&data_16).expect("upload 16 bytes");
        buf_16 = Some(uploaded);
    }

    let buf_4 = buf_4.expect("4-byte buffer");
    let buf_12 = buf_12.expect("12-byte buffer");
    let buf_16 = buf_16.expect("16-byte buffer");

    let read_4: Vec<u32> = client.read(&buf_4).expect("read 4 bytes");
    assert_eq!(read_4, data_4);

    let read_12: Vec<u32> = client.read(&buf_12).expect("read 12 bytes");
    assert_eq!(read_12, data_12);

    let read_16: Vec<u32> = client.read(&buf_16).expect("read 16 bytes");
    assert_eq!(read_16, data_16);
}

#[test]
fn deferred_readback_is_ready_does_not_flush_and_finish_auto_flushes() {
    let device = test_device();
    let client = GpuClient::open(device).expect("open gpu client");

    let expected: Vec<u32> = (0..1024_u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
    let source = client.upload(&expected).expect("upload source");
    let target = client.alloc(source.bytes()).expect("alloc target");
    client.copy(&source, &target).expect("queue copy");

    let pending = client
        .read_async_batch_deferred(&[target.whole()])
        .expect("queue deferred readback");

    assert!(
        !pending.is_ready().expect("poll is_ready"),
        "is_ready() must return false without flushing an unsubmitted deferred readback"
    );

    let read_words = pending
        .finish_with(|slices| bytemuck::cast_slice::<u8, u32>(slices[0]).to_vec())
        .expect("finish_with must auto-flush without deadlocking");

    assert_eq!(read_words, expected);
}

#[test]
fn readback_pool_holds_sixteen_concurrent_batches() {
    assert_eq!(RING_SLOTS, 16, "readback ring must hold 16 pooled slots");

    let device = test_device();
    let client = GpuClient::open(device).expect("open gpu client");

    let payloads: Vec<Vec<u32>> = (0..12_u32)
        .map(|batch_idx| (0..256_u32).map(|i| (batch_idx << 16) | i).collect())
        .collect();
    let buffers: Vec<_> = payloads
        .iter()
        .map(|words| client.upload(words).expect("upload payload"))
        .collect();

    let pendings: Vec<_> = buffers
        .iter()
        .map(|buffer| {
            client
                .read_async_batch_deferred(&[buffer.whole()])
                .expect("queue deferred readback")
        })
        .collect();

    client.flush().expect("flush batched deferred readbacks");

    for (pending, expected) in pendings.into_iter().zip(&payloads) {
        let actual = pending
            .finish_with(|slices| bytemuck::cast_slice::<u8, u32>(slices[0]).to_vec())
            .expect("finish deferred readback");
        assert_eq!(&actual, expected);
    }
}

#[test]
fn five_uploads_per_frame_across_three_pending_frames_never_waits() {
    let device = test_device();
    let client = GpuClient::open(device).expect("open gpu client");

    let large_bytes = 128 * 1024_usize;
    let small_bytes = 608_usize;
    let frame_count = 3_usize;

    let mut large_expected = Vec::with_capacity(frame_count * 3);
    let mut small_expected = Vec::with_capacity(frame_count * 2);
    let mut large_outputs = Vec::with_capacity(frame_count * 3);
    let mut small_outputs = Vec::with_capacity(frame_count * 2);

    for frame_index in 0..frame_count {
        for plane_index in 0..3_usize {
            let tag = ((frame_index * 3 + plane_index) as u8).wrapping_add(1);
            let payload = vec![tag; large_bytes];
            let target = client.alloc(large_bytes as u64).expect("alloc large target");
            let output = client.alloc(large_bytes as u64).expect("alloc large output");

            client.upload_into(&target, &payload).expect("upload large plane");
            client.copy(&target, &output).expect("copy large plane");

            large_expected.push(payload);
            large_outputs.push(output);
        }

        for table_index in 0..2_usize {
            let tag = ((frame_index * 2 + table_index) as u8).wrapping_add(0x80);
            let payload = vec![tag; small_bytes];
            let target = client.alloc(small_bytes as u64).expect("alloc small target");
            let output = client.alloc(small_bytes as u64).expect("alloc small output");

            let before_small = client.transfer_bytes();
            client.upload_into(&target, &payload).expect("upload small table");
            let after_small = client.transfer_bytes();
            assert_eq!(
                after_small, before_small,
                "small 4-byte-aligned upload must consume 0 staging bytes"
            );

            client.copy(&target, &output).expect("copy small table");

            small_expected.push(payload);
            small_outputs.push(output);
        }

        client.flush().expect("flush frame uploads");
    }

    assert_eq!(
        client.staging_waits(),
        0,
        "five uploads per frame across three pending frames must never stall on staging ring"
    );
    assert!(
        client.transfer_bytes() < 12 * large_bytes as u64,
        "expected only 9 large staging slots allocated, got {} bytes",
        client.transfer_bytes()
    );

    for (output, expected) in large_outputs.iter().zip(&large_expected) {
        let actual: Vec<u8> = client.read(output).expect("read large output");
        assert_eq!(&actual, expected, "large output round-trip mismatch");
    }

    for (output, expected) in small_outputs.iter().zip(&small_expected) {
        let actual: Vec<u8> = client.read(output).expect("read small output");
        assert_eq!(&actual, expected, "small output round-trip mismatch");
    }
}

#[test]
fn five_large_uploads_per_frame_across_four_pending_frames_uses_expanded_ring_without_waiting() {
    let device = test_device();
    let client = GpuClient::open(device).expect("open gpu client");

    let large_bytes = 80 * 1024_usize;
    let frame_count = 4_usize;
    let uploads_per_frame = 5_usize;

    let mut expected_payloads = Vec::with_capacity(frame_count * uploads_per_frame);
    let mut outputs = Vec::with_capacity(frame_count * uploads_per_frame);

    for frame_index in 0..frame_count {
        for upload_index in 0..uploads_per_frame {
            let tag = ((frame_index * uploads_per_frame + upload_index) as u8).wrapping_add(1);
            let payload = vec![tag; large_bytes];
            let target = client.alloc(large_bytes as u64).expect("alloc large target");
            let output = client.alloc(large_bytes as u64).expect("alloc large output");

            client
                .upload_into(&target, &payload)
                .expect("upload large payload");
            client.copy(&target, &output).expect("copy large payload");

            expected_payloads.push(payload);
            outputs.push(output);
        }

        client.flush().expect("flush frame uploads");
    }

    assert_eq!(
        client.staging_waits(),
        0,
        "20 concurrent large uploads must fit inside the expanded 24-slot staging ring without waiting"
    );

    for (output, expected) in outputs.iter().zip(&expected_payloads) {
        let actual: Vec<u8> = client.read(output).expect("read large output");
        assert_eq!(&actual, expected, "expanded-ring round-trip mismatch");
    }
}

#[test]
fn sync_updates_completed_cache_and_reuses_staging_slots_lazily() {
    let device = test_device();
    let client = GpuClient::open(device).expect("open gpu client");

    let large_bytes = 128 * 1024_usize;
    let targets: Vec<_> = (0..3)
        .map(|_| client.alloc(large_bytes as u64).expect("alloc target buffer"))
        .collect();
    let payload = vec![0x42_u8; large_bytes];

    for _ in 0..10 {
        for target in &targets {
            client.upload_into(target, &payload).expect("upload large buffer");
        }

        client.sync().expect("sync frame");
    }

    assert_eq!(
        client.staging_waits(),
        0,
        "completed slots after sync must never trigger a staging wait"
    );
    assert!(
        client.transfer_bytes() < 6 * large_bytes as u64,
        "staging slots must be reused lazily after sync rather than growing to 24 slots, got {} bytes",
        client.transfer_bytes()
    );
}

fn make_rebar_props(host_mapped_heap_size: u64) -> ash::vk::PhysicalDeviceMemoryProperties {
    use ash::vk;

    let mut props = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 2,
        memory_type_count: 2,
        ..Default::default()
    };
    props.memory_heaps[0] = vk::MemoryHeap {
        size: 16 * 1024 * 1024 * 1024,
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };
    props.memory_heaps[1] = vk::MemoryHeap {
        size: host_mapped_heap_size,
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };
    props.memory_types[0] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
        heap_index: 0,
    };
    props.memory_types[1] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 1,
    };
    props
}

#[test]
fn fit_check_choose_host_writable_gates_rebar_size_and_headroom() {
    use crate::Placement;
    use crate::vulkan::FitCheck;

    let bytes = 8 * 1024 * 1024;

    // 256 MiB non-ReBAR BAR heap must fall back to DeviceWithStaging.
    let small_bar = FitCheck::new(&make_rebar_props(256 * 1024 * 1024), None);
    assert_eq!(
        small_bar.choose_host_writable(bytes),
        Placement::DeviceWithStaging,
        "256 MiB BAR heap must not select HostMappedDevice"
    );

    // 16 GiB ReBAR heap with >= bytes + 64 MiB headroom selects HostMappedDevice.
    let rebar = FitCheck::new(&make_rebar_props(16 * 1024 * 1024 * 1024), None);
    assert_eq!(
        rebar.choose_host_writable(bytes),
        Placement::HostMappedDevice,
        "16 GiB ReBAR heap with headroom must select HostMappedDevice"
    );

    // 16 GiB ReBAR heap capped to 64 MiB budget leaves < bytes + 64 MiB headroom -> fallback.
    let capped = FitCheck::new(&make_rebar_props(16 * 1024 * 1024 * 1024), Some(64 * 1024 * 1024));
    assert_eq!(
        capped.choose_host_writable(bytes),
        Placement::DeviceWithStaging,
        "ReBAR heap with <= 64 MiB remaining must fall back to DeviceWithStaging"
    );
}

#[test]
fn alloc_host_writable_uses_host_mapped_device_on_rebar_and_falls_back_under_budget_cap() {
    use crate::Placement;

    let device = test_device();
    let bytes = 128 * 1024_u64;
    let expected_placement = {
        let backends = VulkanBackend::open(device, &OpenOptions::default()).expect("open vulkan backend");
        let mut memory = backends[0].core.memory.lock().expect("lock memory");
        backends[0].core.refresh_budgets(&mut memory);
        memory.fit.choose_host_writable(bytes)
    };

    let default_client = GpuClient::open(device).expect("open default gpu client");
    let payload: Vec<u8> = (0..bytes as usize)
        .map(|i| (i.wrapping_mul(29) & 0xff) as u8)
        .collect();

    let buf_default = default_client
        .alloc_host_writable(bytes)
        .expect("alloc host writable on default client");
    assert_eq!(
        buf_default.placement(),
        expected_placement,
        "default client placement must match FitCheck::choose_host_writable"
    );

    let out_default = default_client.alloc(bytes).expect("alloc default output");
    default_client
        .upload_into(&buf_default, &payload)
        .expect("upload_into host writable default");
    default_client
        .copy(&buf_default, &out_default)
        .expect("copy default");
    let read_default: Vec<u8> = default_client.read(&out_default).expect("read default");
    assert_eq!(read_default, payload, "default host_writable round-trip mismatch");

    let capped_options = OpenOptions {
        heap_budget_override: Some(0),
        ..OpenOptions::default()
    };
    let capped_client = GpuClient::open_with(device, capped_options).expect("open budget-capped gpu client");
    let buf_capped = capped_client
        .alloc_host_writable(bytes)
        .expect("alloc host writable under 0 budget cap");
    assert_eq!(
        buf_capped.placement(),
        Placement::DeviceWithStaging,
        "0-budget override must fall back to DeviceWithStaging"
    );

    let out_capped = capped_client.alloc(bytes).expect("alloc capped output");
    capped_client
        .upload_into(&buf_capped, &payload)
        .expect("upload_into fallback");
    capped_client.copy(&buf_capped, &out_capped).expect("copy capped");
    let read_capped: Vec<u8> = capped_client.read(&out_capped).expect("read capped");
    assert_eq!(read_capped, payload, "fallback host_writable round-trip mismatch");
}
