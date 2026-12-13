#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(test)]
mod arena;
#[cfg(test)]
pub(crate) mod parity;
pub(crate) mod shader_index;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod zero;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(all(test, feature = "vulkan"))]
pub(crate) use av_gpu_client::test_support::vulkan;
pub use av_gpu_client::*;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::zero::zero_words;
