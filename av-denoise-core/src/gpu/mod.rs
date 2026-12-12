#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(test)]
mod arena;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod client;
mod device;
mod error;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod launch;
#[cfg(feature = "metal")]
mod metal;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod mirror;
#[cfg(test)]
pub(crate) mod parity;
pub(crate) mod shader_index;
mod shaders;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod timing;
#[cfg(feature = "vulkan")]
mod vulkan;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(feature = "vulkan")]
pub use self::client::SubgroupSizes;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::client::{
    DeviceProperties,
    GpuApi,
    GpuBuffer,
    GpuClient,
    OpenOptions,
    PendingBatchRead,
    PendingRead,
    Placement,
};
pub use self::device::{Device, EnumeratedDevice};
pub use self::error::GpuError;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::launch::{BoundRange, CopyRegion, IndirectLaunch, Launch, check_channels};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::launch::{BufferRange, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::mirror::MirroredBuffer;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::shaders::KernelEntry;
#[cfg(all(test, feature = "vulkan"))]
pub(crate) use self::shaders::spirv_words;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::timing::PendingSpan;
