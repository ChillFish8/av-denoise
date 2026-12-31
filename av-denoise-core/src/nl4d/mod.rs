//! Collaborative denoising across a window of frames
//!
//! Similar 8x8 patches are grouped and filtered together. Each group holds a few patches from the
//! centre frame, each followed through its neighbour frames along its motion vector. Grain differs
//! from frame to frame while texture stays, so a transform along time separates the two.
//!
//! - [Nl4dOptions] and the per-preset defaults it is built from

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod denoiser;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod engine;
#[cfg(any(test, feature = "bench-api"))]
pub(crate) mod harness;
mod options;
pub(crate) mod params;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod post_stage;
pub(crate) mod stabilise;
pub(crate) mod wiener;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
mod tests;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::denoiser::Nl4dDenoiser;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::engine::Nl4d;
pub use self::options::Nl4dOptions;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::options::nl4d_default_lambda_ht;
pub(crate) use self::options::nl4d_pool_ratio;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::options::resolve_params;
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use self::params::MotionSnapshot;
pub(crate) use self::params::Nl4dParams;
pub use self::stabilise::{
    StabilizeSmoothing,
    StabilizeStrength,
    parse_stabilize_smoothing,
    parse_stabilize_strength,
    validate_stabilize_options,
};
pub use self::wiener::{WienerStrength, parse_wiener_strength};
