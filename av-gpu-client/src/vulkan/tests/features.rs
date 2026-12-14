use std::str::FromStr;

use crate::{Device, GpuApi, GpuClient, GpuError, GpuFeatures, OpenOptions};

fn test_device() -> Device {
    let label = std::env::var("AVD_TEST_DEVICE");
    let Ok(label) = label else {
        return Device::Default;
    };

    let parsed = Device::from_str(&label);
    parsed.unwrap_or_else(|message| panic!("AVD_TEST_DEVICE={label}: {message}"))
}

#[test]
fn open_default_enables_optional_f16_and_leaves_coop_matrix_off() {
    let device = test_device();
    let options = OpenOptions {
        api: Some(GpuApi::Vulkan),
        disable_pipeline_cache: true,
        ..OpenOptions::default()
    };
    let client = GpuClient::open_with(device, options).expect("open default vulkan client");
    let properties = client.properties();

    assert_eq!(properties.supports_f16, properties.enabled_features.f16);
    assert!(!properties.enabled_features.int8);
    assert!(!properties.enabled_features.int16);
    assert!(!properties.enabled_features.int64);
    assert!(!properties.enabled_features.float64);
    assert!(!properties.enabled_features.atomic_f32_add);
    assert!(!properties.enabled_features.atomic_f32_shared_add);
    assert!(!properties.enabled_features.cooperative_matrix);
    assert!(properties.cooperative_matrices.is_empty());
}

#[test]
fn required_f16_fails_when_disable_f16_is_set() {
    let device = test_device();
    let required_features = GpuFeatures {
        f16: true,
        ..GpuFeatures::none()
    };
    let options = OpenOptions {
        api: Some(GpuApi::Vulkan),
        disable_pipeline_cache: true,
        disable_f16: true,
        required_features,
        ..OpenOptions::default()
    };

    let opened = GpuClient::open_with(device, options);
    let error = match opened {
        Ok(_) => panic!("required f16 with disable_f16 must fail"),
        Err(error) => error,
    };
    assert!(
        matches!(error, GpuError::MissingFeature { feature: "f16", .. }),
        "expected MissingFeature for f16, got {error:?}"
    );
}

#[test]
fn optional_all_features_succeeds_and_reports_coop_matrices_if_enabled() {
    let device = test_device();
    let options = OpenOptions {
        api: Some(GpuApi::Vulkan),
        disable_pipeline_cache: true,
        optional_features: GpuFeatures::all(),
        ..OpenOptions::default()
    };
    let client = GpuClient::open_with(device, options).expect("open vulkan client with all optional");
    let properties = client.properties();

    assert_eq!(properties.supports_f16, properties.enabled_features.f16);
    if properties.enabled_features.cooperative_matrix {
        assert!(!properties.cooperative_matrices.is_empty());
        let first = properties.cooperative_matrices[0];
        let matched = properties.supports_cooperative_matrix(
            first.m_size,
            first.n_size,
            first.k_size,
            first.a_type,
            first.b_type,
            first.c_type,
            first.result_type,
        );
        assert!(matched);
    } else {
        assert!(properties.cooperative_matrices.is_empty());
    }
}

#[test]
fn app_name_with_nul_or_empty_falls_back_cleanly() {
    let device = test_device();
    let names = [
        Some(String::new()),
        Some("bad\0name".to_string()),
        Some("custom-tool".to_string()),
    ];

    for app_name in names {
        let options = OpenOptions {
            api: Some(GpuApi::Vulkan),
            disable_pipeline_cache: true,
            app_name,
            ..OpenOptions::default()
        };
        let client = GpuClient::open_with(device, options).expect("open vulkan client with app_name");
        assert!(!client.properties().name.is_empty());
    }
}
