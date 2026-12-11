use std::fs;

use crate::engine::align::StorageAlign;
use crate::gpu::client::GpuBuffer;
use crate::gpu::shader_index::COPY_WORDS;
use crate::gpu::{Device, GpuApi, GpuClient, GpuError, OpenOptions};
use crate::nlmeans::mirror::GpuMirroredBuffer;
use crate::testing::{test_device, test_gpu_client, test_gpu_client_with};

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
    let opened = GpuClient::open(Device::Discrete { index: 4242 });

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

#[test]
fn device_parse_and_display_round_trip() {
    assert_eq!(Device::default(), Device::Default);
    assert_eq!(
        "discrete".parse::<Device>().unwrap(),
        Device::Discrete { index: 0 }
    );
    assert!("unicorn".parse::<Device>().is_err());
    assert!("discrete:abc".parse::<Device>().is_err());
    assert!("default:0".parse::<Device>().is_err());
    assert!("cpu:1".parse::<Device>().is_err());

    let devices = [
        Device::Default,
        Device::Discrete { index: 3 },
        Device::Integrated { index: 1 },
        Device::Virtual { index: 2 },
        Device::Cpu,
    ];
    for device in devices {
        let printed = device.to_string();
        let parsed = printed.parse::<Device>().unwrap();
        assert_eq!(parsed, device, "{printed}");
    }
}

#[test]
fn enumerate_lists_devices_and_selectors_reopen_same_device() {
    let api = GpuApi::default();
    let devices = GpuClient::enumerate(api).unwrap();
    assert!(!devices.is_empty());

    let mut reopened = 0usize;
    for entry in devices {
        let options = OpenOptions {
            api: Some(api),
            disable_pipeline_cache: true,
            ..OpenOptions::default()
        };
        let opened = GpuClient::open_with(entry.selector, options);
        let client = match opened {
            Ok(client) => client,
            Err(GpuError::Device(_)) => continue,
            Err(other) => panic!("unexpected error opening {}: {other}", entry.selector),
        };
        let properties = client.properties();

        assert_eq!(properties.name, entry.name);
        assert_eq!(properties.vendor_id, entry.vendor_id);
        assert_eq!(properties.device_id, entry.device_id);
        reopened += 1;
    }

    assert!(reopened > 0);
}

#[test]
fn disable_pipeline_cache_writes_no_cache_file() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().to_path_buf();

    {
        let options = OpenOptions {
            pipeline_cache_dir: Some(cache_dir),
            disable_pipeline_cache: true,
            ..OpenOptions::default()
        };
        let client = test_gpu_client_with(options);
        client.prebuild(&COPY_WORDS, &[]).unwrap();
    }

    let mut entries = fs::read_dir(dir.path()).unwrap();
    assert!(entries.next().is_none());
}

#[test]
fn has_timestamps_matches_profile_support() {
    let client = test_gpu_client();
    let supported = client.has_timestamps();
    let profiled = client.profile(|_| Ok(()));

    if supported {
        assert!(profiled.is_ok());
    } else {
        #[cfg(feature = "vulkan")]
        if client.api() == GpuApi::Vulkan {
            assert!(matches!(profiled, Err(GpuError::TimestampsUnsupported)));
        }
    }
}

#[test]
fn gpu_error_converts_into_core_error() {
    let error = crate::Error::from(GpuError::TimestampsUnsupported);

    assert!(matches!(error, crate::Error::Gpu(_)));
}

#[test]
fn storage_align_from_gpu_client_matches_device_alignment() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);

    assert_eq!(align.bytes(), client.properties().storage_offset_alignment);
}

#[test]
fn gpu_mirrored_buffer_skips_duplicate_uploads_and_updates_on_change() {
    let client = test_gpu_client();
    let first = [0.5f32, 0.25, 0.125];
    let second = [1.0f32, 2.0, 3.0];
    let first_bytes: &[u8] = bytemuck::cast_slice(&first);
    let second_bytes: &[u8] = bytemuck::cast_slice(&second);

    let mut mirror = GpuMirroredBuffer::new(&client, first_bytes).unwrap();
    let initial_id = mirror.buffer().id();
    assert_eq!(mirror.uploads(), 1);

    mirror.update(&client, first_bytes).unwrap();
    assert_eq!(mirror.uploads(), 1);
    assert_eq!(mirror.buffer().id(), initial_id);

    let unchanged = client.read::<f32>(mirror.buffer()).unwrap();
    assert_eq!(unchanged, first);

    mirror.update(&client, second_bytes).unwrap();
    assert_eq!(mirror.uploads(), 2);
    assert_ne!(mirror.buffer().id(), initial_id);

    let updated = client.read::<f32>(mirror.buffer()).unwrap();
    assert_eq!(updated, second);
}

#[test]
#[should_panic(expected = "keeps its size")]
fn gpu_mirrored_buffer_refuses_size_change() {
    let client = test_gpu_client();
    let three = [0.0f32; 3];
    let four = [0.0f32; 4];
    let three_bytes: &[u8] = bytemuck::cast_slice(&three);
    let four_bytes: &[u8] = bytemuck::cast_slice(&four);
    let mut mirror = GpuMirroredBuffer::new(&client, three_bytes).unwrap();

    let _ = mirror.update(&client, four_bytes);
}
