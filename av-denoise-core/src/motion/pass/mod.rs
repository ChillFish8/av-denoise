pub(crate) mod constants;
pub(crate) mod grid;
pub(crate) mod params;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod plane;
pub(crate) mod ring;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
use self::ring::RingLayout;
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
use crate::gpu::GpuBuffer;

/// The buffers of a motion pass ring and where each centre slot and lag sits in them.
#[cfg(all(any(test, feature = "bench-api"), any(feature = "vulkan", feature = "metal")))]
pub(crate) struct PassRingBuffers<'a> {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    pub vectors: &'a GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    pub offsets: &'a GpuBuffer,
    /// Each fine block's forward-backward confidence.
    pub confidence: &'a GpuBuffer,
    /// The pair stats of each centre slot and lag.
    pub stats: &'a GpuBuffer,
    /// Where each centre slot and lag sits in the buffers.
    pub layout: &'a RingLayout,
}
