use crate::tune::DeviceIdentity;

const EXPECTED_HASH: &str = "94b53a1cf9ee31cfb7e65406a5309cd7";

#[test]
fn a_known_identity_keeps_its_hash() {
    let identity = DeviceIdentity {
        backend: "vulkan".to_string(),
        adapter: "AMD Radeon RX 7900 XTX (RADV NAVI31)".to_string(),
        vendor_id: 0x1002,
        device_id: 0x744c,
        driver: "radv Mesa 25.2.0".to_string(),
        os: "linux".to_string(),
        subgroup_size: 32,
        compute_capability: None,
    };

    assert_eq!(identity.identity_hash(), EXPECTED_HASH);
}

#[test]
fn subgroup_size_changes_the_identity_hash() {
    let wave32 = DeviceIdentity {
        backend: "vulkan".to_string(),
        adapter: "AMD Radeon RX 7900 XTX (RADV NAVI31)".to_string(),
        vendor_id: 0x1002,
        device_id: 0x744c,
        driver: "radv Mesa 25.2.0".to_string(),
        os: "linux".to_string(),
        subgroup_size: 32,
        compute_capability: None,
    };
    let mut wave64 = wave32.clone();
    wave64.subgroup_size = 64;

    assert_ne!(wave32.identity_hash(), wave64.identity_hash());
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
