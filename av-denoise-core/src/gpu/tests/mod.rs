#[cfg(any(feature = "vulkan", feature = "metal"))]
mod arena;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod bindings;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod copy_range;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod device;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod dispatch;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod f16;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod helpers;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod kernels;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod lanes;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod memory;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_pipeline_cache;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_timestamps;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod parity;
#[cfg(feature = "vulkan")]
mod pipeline_cache;
mod shaders;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod stamps;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod stream;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod subgroup;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod timing;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod transfer;
