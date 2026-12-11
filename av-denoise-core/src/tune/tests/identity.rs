use crate::tune::DeviceIdentity;

const EXPECTED_HASH: &str = "3cf27fbd04fd5466972f940cbb830d8e";

#[test]
fn a_known_identity_keeps_its_hash() {
    let identity = DeviceIdentity {
        backend: "vulkan".to_string(),
        adapter: "AMD Radeon RX 7900 XTX (RADV NAVI31)".to_string(),
        vendor_id: 0x1002,
        device_id: 0x744c,
        driver: "radv Mesa 25.2.0".to_string(),
        os: "linux".to_string(),
        compute_capability: None,
    };

    assert_eq!(identity.identity_hash(), EXPECTED_HASH);
}

#[cfg(feature = "vulkan")]
mod vulkan {
    use crate::testing::test_gpu_client;
    use crate::tune::DeviceIdentity;

    #[test]
    fn the_default_vulkan_adapter_has_a_name_and_a_vendor() {
        let client = test_gpu_client();

        let identity = DeviceIdentity::from_gpu_client(&client);

        assert_eq!(identity.backend, "vulkan");
        assert!(!identity.adapter.is_empty());
        assert!(!identity.adapter.starts_with("unknown-"), "{identity:?}");
        assert_ne!(identity.vendor_id, 0);
    }

    #[test]
    fn describing_twice_gives_the_same_identity() {
        let client = test_gpu_client();

        let first = DeviceIdentity::from_gpu_client(&client);
        let second = DeviceIdentity::from_gpu_client(&client);

        assert_eq!(first.identity_hash(), second.identity_hash());
    }
}

#[cfg(feature = "metal")]
mod metal {
    use crate::tune::identity::{metal_identity, product_version};

    #[test]
    fn metal_identity_keys_on_the_name_and_os_version() {
        let first = metal_identity("Apple M2 Max", "15.1");
        let same = metal_identity("Apple M2 Max", "15.1");
        let upgraded = metal_identity("Apple M2 Max", "15.2");

        assert_eq!(first.backend, "metal");
        assert_eq!(first.adapter, "Apple M2 Max");
        assert_eq!(first.identity_hash(), same.identity_hash());
        assert_ne!(first.identity_hash(), upgraded.identity_hash());
    }

    #[test]
    fn product_version_reads_the_system_version_plist() {
        let plist = "<dict>\n\t<key>ProductName</key>\n\t<string>macOS</string>\n\t\
                     <key>ProductVersion</key>\n\t<string>15.1</string>\n</dict>";

        let version = product_version(plist);
        let missing = product_version("<dict></dict>");

        assert_eq!(version.as_deref(), Some("15.1"));
        assert_eq!(missing, None);
    }
}
