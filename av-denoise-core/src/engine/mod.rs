pub(crate) mod align;
mod frame;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod io;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod passthrough;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod planar;
mod plane;
mod spec;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod timing;

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::time::Duration;

pub use self::frame::{ChromaLayout, ChromaSiting, Geometry};
pub(crate) use self::plane::PassGeometry;
pub use self::plane::{DevicePlane, SampleFormat};
pub use self::spec::EngineSpec;
pub(crate) use self::spec::PassSpec;
use crate::error::Error;
use crate::gpu::GpuBuffer;
use crate::grain::{GrainChunks, IndexedGrainChunks};

/// Largest 1D grid a dispatch may ask for, set by the WebGPU and Vulkan limits.
pub(crate) const MAX_GRID_1D: u32 = 65535;

/// Block size for the 1D copy and zero kernels.
pub(crate) const BLOCK_1D: u32 = 256;

/// A buffer's name and its element count, `None` when the count overflows `u64`.
pub(crate) type BufferSize = (&'static str, Option<u64>);

/// How many frames before and after a target frame are needed to denoise it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowSpan {
    pub behind: usize,
    pub ahead: usize,
    pub edges: EdgePadding,
}

/// How a window is filled where it runs past a clip's ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgePadding {
    /// The boundary frame is repeated, so every window has the same length.
    Repeat,
    /// The window stops at the clip's ends and the engine runs off-centre passes there.
    Shifted,
}

impl WindowSpan {
    /// The full window length, target frame included.
    pub fn frame_count(&self) -> usize {
        self.behind + 1 + self.ahead
    }
}

/// Device time one engine has spent since it was built.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineTiming {
    /// Device time summed over the sampled frames.
    pub device_time: Duration,
    /// How many frames had their device time sampled.
    pub device_samples: u64,
}

/// The device time of each pass of an [Engine], `None` for a plane group it does not clean.
///
/// A chroma only run counts the luma motion that guides it under chroma.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PassTimings {
    pub luma: Option<EngineTiming>,
    pub chroma: Option<EngineTiming>,
}

/// Uploads a frame's planes when an [Engine] asks for them.
pub trait PlaneSource {
    /// Uploads the planes at indices `planes`, luma first, and returns their buffers in order.
    fn upload(&mut self, planes: Range<usize>) -> Result<Vec<GpuBuffer>, Error>;
}

/// A stateful denoiser that reads and writes every plane of a frame on the GPU.
///
/// Push frames in order with [Engine::push]. It returns how many frames are ready, and every ready frame
/// must be written out with [Engine::emit_into] before the next push. At the end of a stream call
/// [Engine::finish] and emit the frames it reports. The next push then starts a new stream.
///
/// Every call takes all of a frame's planes, luma first, as [Geometry] lays them out. A plane group the
/// engine does not clean is written out as it came in, word for word.
///
/// Any GPU error leaves the engine refusing calls with [Error::NeedsReset] until [Engine::reset].
pub trait Engine: Send {
    /// Ingests one frame and returns how many frames are ready to emit.
    fn push(&mut self, planes: &[DevicePlane<'_>]) -> Result<usize, Error>;

    /// [Engine::push] with the frame's planes taken from `source` one plane group at a time.
    ///
    /// The luma pass is recorded before the chroma planes are asked for, so the device can start on
    /// luma while they upload. Passes that pool colour cells need every plane first, so their
    /// frames ask for chroma before the luma pass.
    fn push_from(&mut self, source: &mut dyn PlaneSource) -> Result<usize, Error>;

    /// Ingests one frame as context only, producing no output from this call.
    ///
    /// A stream that starts with this picks up mid-clip instead of at a scene start. Context frames
    /// still fill the window, so a later push or [Engine::finish] may emit them, and `finish` alone
    /// reports at most [Engine::max_held_frames] of them. It returns [Error::ContextAfterPush] once the
    /// stream has had a real push.
    fn push_context(&mut self, planes: &[DevicePlane<'_>]) -> Result<(), Error>;

    /// Writes the oldest ready frame into `planes`.
    fn emit_into(&mut self, planes: &[DevicePlane<'_>]) -> Result<(), Error>;

    /// Advances the oldest ready frame (running grain measurement) without writing output planes.
    fn emit_discard(&mut self) -> Result<(), Error>;

    /// Ends the stream and returns how many tail frames are ready to emit.
    fn finish(&mut self) -> Result<usize, Error>;

    /// Abandons the current stream, keeping every allocation.
    fn reset(&mut self);

    fn window_span(&self) -> WindowSpan;

    /// The most frames the engine holds before it emits one.
    fn max_held_frames(&self) -> usize;

    /// Reads back the film grain each plane group measured since the last call, in frame order.
    fn drain_grain_chunks(&mut self) -> Result<GrainChunks, Error>;

    /// Reads back each plane group's film grain chunks tagged with their first stream frame, in
    /// frame order.
    fn drain_indexed_grain_chunks(&mut self) -> Result<IndexedGrainChunks, Error>;

    /// Drops any pending GPU grain chunks without reading them back.
    fn discard_grain_chunks(&mut self);

    /// Device time each pass has spent so far.
    ///
    /// Device time is only gathered after [Engine::sample_device_time] turns it on.
    fn timing(&mut self) -> PassTimings;

    /// Samples the device time of one frame in every `every`, or of none at 0.
    fn sample_device_time(&mut self, every: u32);
}
