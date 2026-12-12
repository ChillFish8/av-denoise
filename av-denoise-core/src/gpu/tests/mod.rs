#[cfg(any(feature = "vulkan", feature = "metal"))]
mod arena;
#[cfg(feature = "vulkan")]
mod bindings;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod copy_range;
#[cfg(feature = "vulkan")]
mod device;
#[cfg(feature = "vulkan")]
mod dispatch;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod f16;
#[cfg(feature = "vulkan")]
mod helpers;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod kernels;
#[cfg(feature = "vulkan")]
mod lanes;
#[cfg(feature = "vulkan")]
mod memory;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(feature = "vulkan")]
mod parity;
#[cfg(feature = "vulkan")]
mod pipeline_cache;
mod shaders;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod stamps;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod stream;
#[cfg(feature = "vulkan")]
mod subgroup;
#[cfg(feature = "vulkan")]
mod timing;
#[cfg(feature = "vulkan")]
mod transfer;
