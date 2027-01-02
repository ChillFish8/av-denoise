use av_gpu_client::test_support::tune::fnv1a_128_hex;

use crate::testing::test_gpu_client;
use crate::tune::{DeviceIdentity, DeviceLimits};

fn r9700_identity() -> DeviceIdentity {
    DeviceIdentity {
        backend: "vulkan".to_string(),
        adapter: "AMD Radeon AI PRO R9700 (RADV GFX1201)".to_string(),
        vendor_id: 0x1002,
        device_id: 0x7551,
        driver: "radv Mesa 25.2.4".to_string(),
        os: "linux".to_string(),
        subgroup_size: 32,
        compute_capability: None,
    }
}

/// A literal, so a change to the hash or its input text fails here instead of silently orphaning
/// every stored result.
#[test]
fn the_identity_hash_is_stable() {
    let identity = r9700_identity();
    let hash = identity.identity_hash();

    assert_eq!(hash, "2d070999c0d3406324fce7429322380b");
}

#[test]
fn fnv1a_128_hex_is_deterministic_and_32_lowercase_hex_chars() {
    let first = fnv1a_128_hex("vulkan|adapter");
    let second = fnv1a_128_hex("vulkan|adapter");
    let other = fnv1a_128_hex("metal|adapter");

    assert_eq!(first, second);
    assert_ne!(first, other);
    assert_eq!(first.len(), 32);
    assert!(
        first
            .chars()
            .all(|character| character.is_ascii_hexdigit() && !character.is_ascii_uppercase())
    );
}

#[test]
fn every_identity_field_changes_the_hash() {
    let base = r9700_identity();
    let base_hash = base.identity_hash();

    let mut other_backend = base.clone();
    other_backend.backend = "metal".to_string();
    let mut other_adapter = base.clone();
    other_adapter.adapter = "Other Adapter".to_string();
    let mut other_vendor = base.clone();
    other_vendor.vendor_id = 0x10de;
    let mut other_device = base.clone();
    other_device.device_id = 0x7550;
    let mut other_driver = base.clone();
    other_driver.driver = "radv Mesa 25.3.0".to_string();
    let mut other_os = base.clone();
    other_os.os = "windows".to_string();
    let mut other_subgroup_size = base.clone();
    other_subgroup_size.subgroup_size = 64;

    for changed in [
        other_backend,
        other_adapter,
        other_vendor,
        other_device,
        other_driver,
        other_os,
        other_subgroup_size,
    ] {
        let changed_hash = changed.identity_hash();
        assert_ne!(changed_hash, base_hash, "{changed:?}");
    }
}

#[test]
fn limits_come_from_the_runtime() {
    let client = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&client);

    assert!(limits.plane_size_min > 0);
    assert!(limits.plane_size_max >= limits.plane_size_min);
    assert!(limits.max_shared_bytes >= 16 * 1024);
    assert!(limits.max_units_per_cube >= 256);
    assert!(limits.max_cube_dim.0 >= 64);
}

#[test]
fn the_f16_search_needs_both_buffer_and_arithmetic_support() {
    let client = test_gpu_client();
    let mut limits = DeviceLimits::from_gpu_client(&client);

    limits.f16_buffer = true;
    limits.f16_arithmetic = false;
    assert!(!limits.supports_f16_search());

    limits.f16_arithmetic = true;
    assert!(limits.supports_f16_search());
}

#[test]
fn the_compute_capability_does_not_change_the_hash() {
    let identity = r9700_identity();
    let mut with_capability = identity.clone();
    with_capability.compute_capability = Some(86);

    let base_hash = identity.identity_hash();
    let capability_hash = with_capability.identity_hash();

    assert_eq!(base_hash, capability_hash);
}
