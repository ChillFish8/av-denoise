#[cfg(feature = "vulkan")]
mod arena;
#[cfg(feature = "vulkan")]
mod client;
mod error;
#[cfg(feature = "vulkan")]
mod launch;
mod shader_index;
mod shaders;
#[cfg(feature = "vulkan")]
mod timing;
#[cfg(feature = "vulkan")]
mod vulkan;

#[cfg(test)]
mod tests;

#[cfg(feature = "vulkan")]
pub use self::client::{DeviceProperties, GpuBuffer, GpuClient, OpenOptions, Placement};
pub use self::error::GpuError;
#[cfg(feature = "vulkan")]
pub(crate) use self::launch::Launch;
