use av_denoise_core::GpuApi;

use crate::backend::accelerate::Accelerator;
use crate::backend::device::Device;
use crate::backend::resolve::{BackendError, resolve};
use crate::backend::selected_device;

#[cfg(feature = "vulkan")]
#[test]
fn resolve_accepts_hardware_selectors_on_vulkan() {
    let supported = [
        Device::Default,
        Device::Discrete { index: 1 },
        Device::Integrated { index: 2 },
    ];

    for device in supported {
        let resolved = resolve(Accelerator::Vulkan, device).expect("hardware selector is supported");
        assert_eq!(resolved, GpuApi::Vulkan);
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn resolve_rejects_virtual_and_cpu_on_vulkan() {
    let unsupported = [Device::Virtual { index: 0 }, Device::Cpu];

    for device in unsupported {
        let expected = BackendError::UnsupportedDevice {
            accelerator: Accelerator::Vulkan,
            device,
        };
        let error = resolve(Accelerator::Vulkan, device).expect_err("virtual and cpu are rejected");
        assert_eq!(error, expected);
    }

    let error = selected_device(&[Accelerator::Vulkan], &Device::Cpu).expect_err("cpu selector is rejected");
    let message = error.to_string();
    assert!(
        message.contains("not supported on the Vulkan runtime"),
        "{message}"
    );
}

#[cfg(feature = "metal")]
#[test]
fn resolve_accepts_hardware_selectors_on_metal() {
    let supported = [
        Device::Default,
        Device::Discrete { index: 0 },
        Device::Integrated { index: 0 },
    ];

    for device in supported {
        let resolved = resolve(Accelerator::Metal, device).expect("hardware selector is supported");
        assert_eq!(resolved, GpuApi::Metal);
    }
}

#[cfg(feature = "metal")]
#[test]
fn resolve_rejects_virtual_and_cpu_on_metal() {
    let unsupported = [Device::Virtual { index: 0 }, Device::Cpu];

    for device in unsupported {
        let expected = BackendError::UnsupportedDevice {
            accelerator: Accelerator::Metal,
            device,
        };
        let error = resolve(Accelerator::Metal, device).expect_err("virtual and cpu are rejected");
        assert_eq!(error, expected);
    }

    let error = selected_device(&[Accelerator::Metal], &Device::Cpu).expect_err("cpu selector is rejected");
    let message = error.to_string();
    assert!(
        message.contains("not supported on the Metal runtime"),
        "{message}"
    );
}
