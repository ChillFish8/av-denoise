use std::str::FromStr;

use crate::vulkan::VulkanBackend;
use crate::vulkan::transfer::{STAGING_SLOTS, Slot};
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
