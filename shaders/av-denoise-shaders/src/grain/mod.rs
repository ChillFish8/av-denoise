pub mod measure;
pub mod persistence;
pub mod removed;
pub mod seed_score;
pub mod spatial_measure;

use crate::helpers::read_unchecked;

/// The side of one measured cell, in pixels.
const CELL: u32 = 8;

/// Threads in one cell's workgroup, one per pixel.
const CELL_THREADS: u32 = CELL * CELL;

/// Halving rounds that reduce [CELL_THREADS] values to one.
const CELL_ROUNDS: u32 = CELL_THREADS.ilog2();

/// Threads in one workgroup that reduces a lane over every cell or block.
const REDUCE_THREADS: u32 = 128;

/// The largest denoised range a cell may span and still count as flat.
const FLAT_RANGE: f32 = 5.0 / 255.0;

/// The lowest denoised mean of a cell inside the luma band.
const LUMA_LOW: f32 = 20.0 / 255.0;

/// The highest denoised mean of a cell inside the luma band.
const LUMA_HIGH: f32 = 235.0 / 255.0;

/// The lowest source sample that is not near clipping.
const CLIP_LOW: f32 = 4.0 / 255.0;

/// The highest source sample that is not near clipping.
const CLIP_HIGH: f32 = 251.0 / 255.0;

/// How one channel of a frame ring is laid out.
#[derive(Copy, Clone)]
struct PlaneLayout {
    /// The frame width in pixels.
    width: u32,
    /// The frame height in pixels.
    height: u32,
    /// Interleaved samples per pixel.
    channels: u32,
    /// The channel read from each pixel.
    channel: u32,
}

impl PlaneLayout {
    /// The sample at pixel `(x, y)` of ring slot `slot`.
    #[inline(always)]
    fn sample(&self, input: &[f32], x: u32, y: u32, slot: u32) -> f32 {
        let pixel = (slot * self.height + y) * self.width + x;
        let index = pixel * self.channels + self.channel;

        read_unchecked(input, index)
    }
}

/// Whether a cell's denoised `mean` sits inside the luma band, always true when `luma_band` is 0.
#[inline(always)]
fn in_band(mean: f32, luma_band: u32) -> bool {
    let mut inside = true;
    if luma_band != 0 {
        let above_low = mean > LUMA_LOW;
        let below_high = mean < LUMA_HIGH;
        inside = above_low & below_high;
    }

    inside
}
