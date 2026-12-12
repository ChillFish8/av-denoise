use av_denoise_core::GpuApi;

use super::accelerate::Accelerator;
use super::device::Device;

/// A device selector the backend cannot name.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum BackendError {
    #[error(
        "device {device} is not supported on the {runtime} runtime, use `default`, `discrete[:N]`, or `integrated[:N]`",
        runtime = runtime_name(.accelerator)
    )]
    UnsupportedDevice {
        accelerator: Accelerator,
        device: Device,
    },
}

/// Checks whether `device` is expressible on `accelerator` and returns its GPU API.
pub(crate) fn resolve(accelerator: Accelerator, device: Device) -> Result<GpuApi, BackendError> {
    match device {
        Device::Default | Device::Discrete { .. } | Device::Integrated { .. } => Ok(accelerator.gpu_api()),
        Device::Virtual { .. } | Device::Cpu => Err(BackendError::UnsupportedDevice { accelerator, device }),
    }
}

fn runtime_name(accelerator: &Accelerator) -> &'static str {
    match accelerator {
        #[cfg(any(feature = "vulkan", docsrs))]
        Accelerator::Vulkan => "Vulkan",
        #[cfg(any(feature = "metal", docsrs))]
        Accelerator::Metal => "Metal",
    }
}
