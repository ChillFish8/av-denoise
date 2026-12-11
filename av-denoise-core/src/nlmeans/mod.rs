//! Non-local means denoising on the GPU
//!
//! A pixel is averaged with pixels whose surrounding patches look alike, within one frame or across
//! a temporal window. The module provides:
//!
//! - [Nlmeans], the engine
//! - the options and tuning parameters it is built from
//! - motion compensation and prefilters

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gpu;
pub(crate) mod kernels;
pub(crate) mod mirror;
pub(crate) mod params;
pub(crate) mod prefilter;

mod options;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) mod tests;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::gpu::denoiser;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::gpu::denoiser::GpuNlmDenoiser as NlmDenoiser;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::gpu::engine::GpuNlmeans as Nlmeans;
pub(crate) use self::options::resolve_params;
pub use self::options::{
    DenoisingMode,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
};
pub use self::params::HqParams;
pub(crate) use self::params::{ChannelMode, NlmParams, hq_default_strength};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::params::{MAX_PATCH_RADIUS, MAX_SEARCH_RADIUS, MAX_TEMPORAL_RADIUS};
pub use self::prefilter::{DEFAULT_PILOT_STRENGTH_SCALE, PrefilterMode, parse_prefilter};

/// Workgroup X dimension for tile-heavy fused/separable kernels.
pub(crate) const BLOCK_X: u32 = 32;
/// Workgroup Y dimension for tile-heavy fused/separable kernels.
pub(crate) const BLOCK_Y: u32 = 8;
