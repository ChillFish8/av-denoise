#[cfg(feature = "vulkan")]
mod client;
mod error;
mod shader_index;
mod shaders;
#[cfg(feature = "vulkan")]
mod vulkan;

#[cfg(test)]
mod tests;

#[cfg(feature = "vulkan")]
pub use self::client::{DeviceProperties, GpuClient, OpenOptions, Placement};
pub use self::error::GpuError;
