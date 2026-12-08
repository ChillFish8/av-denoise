use crate::bench_api::Device;
use crate::gpu::client::GpuBuffer;
use crate::gpu::{GpuClient, GpuError};
use crate::testing::{test_device, test_gpu_client};

#[test]
fn test_device_matches_the_cubecl_adapter() {
    let client = test_gpu_client();
    let cubecl_device = test_device();
    let cubecl_client = cubecl_device.client();

    let identity = crate::tune::describe(&cubecl_device, &cubecl_client);

    assert_eq!(client.properties().name, identity.adapter);
}

#[test]
fn cpu_selector_is_a_device_error() {
    let opened = GpuClient::open(Device::Cpu);

    assert!(matches!(opened, Err(GpuError::Device(_))));
}

#[test]
fn missing_discrete_index_is_a_device_error() {
    let opened = GpuClient::open(Device::Discrete(4242));

    assert!(matches!(opened, Err(GpuError::Device(_))));
}

#[test]
fn clones_share_one_device() {
    let client = test_gpu_client();
    let clone = client.clone();
    let words: Vec<u32> = (0..256).collect();

    let buffer = client.upload(&words).unwrap();
    let read = clone.read::<u32>(&buffer).unwrap();

    assert_eq!(read, words);
}

#[test]
fn client_and_buffer_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<GpuClient>();
    assert_send_sync::<GpuBuffer>();
}
