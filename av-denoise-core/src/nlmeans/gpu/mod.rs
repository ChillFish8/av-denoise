pub(crate) mod bilateral;
pub(crate) mod buckets;
pub(crate) mod cast;
pub(crate) mod chain;
pub(crate) mod denoiser;
pub(crate) mod distance;
pub(crate) mod engine;
pub(crate) mod pixel;
pub(crate) mod separable;
pub(crate) mod window;
mod window_entries;
pub(crate) mod zero;

use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_NOISE_OFFSET, DERIVED_PILOT_H2_INV_NORM};

const _: () = assert!(
    DERIVED_H2_INV_NORM == 3,
    "the nlmeans kernels read h2 from derived word 3"
);
const _: () = assert!(
    DERIVED_PILOT_H2_INV_NORM == 4,
    "the nlmeans kernels read the pilot's h2 from derived word 4"
);
const _: () = assert!(
    DERIVED_NOISE_OFFSET == 5,
    "the nlmeans kernels read the noise offset from derived word 5"
);

/// The size of one frame the nlmeans kernels read and write.
#[derive(Debug, Clone, Copy)]
pub struct NlmGeometry {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The interleaved channels per pixel, 1 for luma or 2 for chroma.
    pub channels: u32,
}

impl NlmGeometry {
    /// The pixels in one frame.
    pub fn pixels(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// The `f32` words in one frame, one per channel of every pixel.
    pub fn frame_words(&self) -> u64 {
        self.pixels() * self.channels as u64
    }
}

/// The running sums a window or accumulate kernel adds each neighbour's weighted pixel into.
#[derive(Clone)]
pub struct AccumBuffers {
    /// The weighted pixel sum, one word per channel of every pixel.
    pub accum: GpuBuffer,
    /// The sum of the weights, one word per pixel.
    pub weight_sum: GpuBuffer,
    /// The largest weight seen, one word per pixel.
    pub max_weight: GpuBuffer,
}

impl AccumBuffers {
    /// Allocates device-only sums for one frame of `geometry`. Their contents are undefined.
    pub fn alloc(client: &GpuClient, geometry: NlmGeometry) -> Result<AccumBuffers, GpuError> {
        let frame_bytes = geometry.frame_words() * WORD_BYTES;
        let pixel_bytes = geometry.pixels() * WORD_BYTES;

        let accum = client.alloc(frame_bytes)?;
        let weight_sum = client.alloc(pixel_bytes)?;
        let max_weight = client.alloc(pixel_bytes)?;

        Ok(AccumBuffers {
            accum,
            weight_sum,
            max_weight,
        })
    }
}

/// The motion confidence of a forward and backward neighbour, as two views of one buffer.
///
/// Each view holds one confidence word per motion block, `blocks_x` by `blocks_y` blocks each
/// `step` pixels apart.
#[derive(Clone, Copy)]
pub struct ConfidenceViews<'a> {
    /// The forward neighbour's confidence.
    pub forward: BufferRange<'a>,
    /// The backward neighbour's confidence.
    pub backward: BufferRange<'a>,
    /// The pixels between neighbouring motion blocks.
    pub step: u32,
    /// The motion blocks across the frame.
    pub blocks_x: u32,
    /// The motion blocks down the frame.
    pub blocks_y: u32,
}
