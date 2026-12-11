//! Listing the devices each backend can see

use av_denoise_core::GpuClient;

use super::accelerate::Accelerator;
use super::device::Device;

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
