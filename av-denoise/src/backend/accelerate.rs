//! The hardware backends kernels can run on

use av_denoise_core::GpuApi;
use strum_macros::{Display, EnumIter, EnumString, IntoStaticStr};

/// A hardware backend that kernels can run on.
///
/// It names a backend rather than a specific GPU, which is chosen separately with
/// [Device](crate::Device). Only the backends whose crate feature is enabled exist.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, IntoStaticStr, EnumString, EnumIter, Display)]
#[strum(serialize_all = "snake_case")]
pub enum Accelerator {
    #[cfg(any(feature = "vulkan", docsrs))]
    #[cfg_attr(docsrs, doc(cfg(feature = "vulkan")))]
    /// Runs kernels through the Vulkan backend.
    Vulkan,
    #[cfg(any(feature = "metal", docsrs))]
    #[cfg_attr(docsrs, doc(cfg(feature = "metal")))]
    /// Runs kernels through the native Metal backend.
    Metal,
}

impl Accelerator {
    /// Whether every thread working on one device submits into a single shared queue.
    pub fn shares_device_queue(self) -> bool {
        match self {
            #[cfg(any(feature = "vulkan", docsrs))]
            Accelerator::Vulkan => true,
            #[cfg(any(feature = "metal", docsrs))]
            Accelerator::Metal => false,
        }
    }

    pub(crate) fn gpu_api(self) -> GpuApi {
        match self {
            #[cfg(feature = "vulkan")]
            Accelerator::Vulkan => GpuApi::Vulkan,
            #[cfg(feature = "metal")]
            Accelerator::Metal => GpuApi::Metal,
            #[cfg(docsrs)]
            #[expect(
                unreachable_patterns,
                reason = "the arm only keeps the match exhaustive on docs.rs"
            )]
            _ => unreachable!(),
        }
    }

    pub(crate) fn from_gpu_api(api: GpuApi) -> Self {
        match api {
            #[cfg(feature = "vulkan")]
            GpuApi::Vulkan => Accelerator::Vulkan,
            #[cfg(feature = "metal")]
            GpuApi::Metal => Accelerator::Metal,
        }
    }
}

/// Returns every accelerator this build enables, in the order to try them.
///
/// ```no_run
/// use av_denoise::accelerate::get_default_accelerators;
///
/// let preferred = get_default_accelerators();
/// # let _ = preferred;
/// ```
pub fn get_default_accelerators() -> Vec<Accelerator> {
    use strum::IntoEnumIterator;

    let mut accelerators = Vec::new();
    for enabled in Accelerator::iter() {
        accelerators.push(enabled);
    }

    accelerators
}
