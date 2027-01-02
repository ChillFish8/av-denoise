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
        assert!(identity.subgroup_size > 0);
    }

    #[test]
    fn describing_twice_gives_the_same_identity() {
        let client = test_gpu_client();

        let first = DeviceIdentity::from_gpu_client(&client);
        let second = DeviceIdentity::from_gpu_client(&client);

        assert_eq!(first.identity_hash(), second.identity_hash());
    }
}
