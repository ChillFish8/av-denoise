//! Listing the devices each backend can see

use av_denoise_core::GpuClient;

use super::accelerate::Accelerator;
use super::device::Device;
use super::resolve::resolve;

/// What one backend reports about this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendDevices {
    /// The backend that was asked.
    pub accelerator: Accelerator,
    /// Whether the backend started at all.
    pub available: bool,
    /// The devices the backend can see, in the order it lists them.
    ///
    /// Always empty when `available` is false.
    pub devices: Vec<Device>,
}

/// Asks each backend in `enable` which devices it can see.
pub fn enumerate_devices(enable: &[Accelerator]) -> Vec<BackendDevices> {
    enable
        .iter()
        .map(|&accelerator| query_backend(accelerator))
        .collect()
}

/// Returns the working memory in bytes of the GPU matching `accelerators` and `device`.
///
/// Queries the backends without opening a logical device. Returns `None` when no matching GPU is
/// found or the driver reports zero bytes.
pub fn selected_device_memory_bytes(accelerators: &[Accelerator], device: &Device) -> Option<u64> {
    for &accelerator in accelerators {
        let Ok(api) = resolve(accelerator, *device) else {
            continue;
        };

        let Ok(listed) = GpuClient::enumerate(api) else {
            continue;
        };

        let matched = match *device {
            Device::Default => listed
                .iter()
                .find(|entry| entry.is_discrete)
                .or_else(|| listed.first()),
            selector => listed.iter().find(|entry| entry.selector == selector),
        };

        if let Some(entry) = matched {
            return (entry.device_memory_bytes > 0).then_some(entry.device_memory_bytes);
        }
    }

    None
}

fn query_backend(accelerator: Accelerator) -> BackendDevices {
    let api = accelerator.gpu_api();
    match GpuClient::enumerate(api) {
        Ok(listed) => {
            let devices = listed.into_iter().map(|entry| entry.selector).collect();
            BackendDevices {
                accelerator,
                available: true,
                devices,
            }
        },
        Err(error) => {
            tracing::debug!(%error, "could not enumerate devices on {accelerator}");
            BackendDevices {
                accelerator,
                available: false,
                devices: Vec::new(),
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_backends_lists_nothing() {
        let reported = enumerate_devices(&[]);

        assert!(reported.is_empty());
        assert_eq!(selected_device_memory_bytes(&[], &Device::Default), None);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_reports_selected_device_memory() {
        let bytes = selected_device_memory_bytes(&[Accelerator::Vulkan], &Device::Default);
        assert!(bytes.is_some_and(|size| size > 0), "got {bytes:?}");
        assert_eq!(
            selected_device_memory_bytes(&[Accelerator::Vulkan], &Device::Cpu),
            None,
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_reports_at_least_one_device() {
        let reported = enumerate_devices(&[Accelerator::Vulkan]);
        assert_eq!(reported.len(), 1);

        let vulkan = &reported[0];
        assert_eq!(vulkan.accelerator, Accelerator::Vulkan);
        assert!(vulkan.available, "the vulkan backend did not start");
        assert!(
            !vulkan.devices.is_empty(),
            "the vulkan backend started but listed no devices",
        );

        let mut unique = vulkan.devices.clone();
        unique.dedup();
        assert_eq!(
            unique.len(),
            vulkan.devices.len(),
            "a device was listed more than once: {:?}",
            vulkan.devices,
        );
    }
}
