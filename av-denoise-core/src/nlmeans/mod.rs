//! Non-local means denoising on the GPU
//!
//! A pixel is averaged with pixels whose surrounding patches look alike, within one frame or across
//! a temporal window. The module provides:
//!
//! - [Nlmeans], the engine
//! - the options and tuning parameters it is built from
//! - motion compensation and prefilters

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod bilateral;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod buckets;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod buffers;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod cast;
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(any(test, feature = "bench-api"))]
pub(crate) mod chain;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod denoiser;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod distance;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod engine;
mod options;
pub(crate) mod params;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod pixel;
pub(crate) mod prefilter;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod separable;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod window;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod window_entries;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod zero;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) mod tests;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::buffers::{AccumBuffers, ConfidenceViews, NlmGeometry};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::denoiser::NlmDenoiser;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::engine::Nlmeans;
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
