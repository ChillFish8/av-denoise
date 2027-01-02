pub mod measure;
pub mod persistence;
pub mod removed;
pub mod seed_score;
pub mod spatial_measure;

use crate::helpers::{read_unchecked, unroll};

/// Number of geometric std buckets in the grain strength histograms.
pub(super) const STD_BUCKETS: u32 = 64;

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

/// Maximum allowed absolute per-pixel linear slope of the fitted 2D plane on `out_t`.
const MAX_CLEAN_SLOPE: f32 = 1.0 / 255.0;

/// Orthogonal coordinate sum of squares over an `8x8` cell (`8 * sum((k - 3.5)^2)`).
const PLANE_COORD_SS_8: f32 = 336.0;

/// Pixel count of the `25x15` shift footprint in `grain_measure`.
const MEASURE_PLANE_AREA: f32 = 375.0;

/// Orthogonal horizontal coordinate sum of squares over the `25x15` footprint.
const MEASURE_PLANE_SS_U: f32 = 19_500.0;

/// Orthogonal vertical coordinate sum of squares over the `25x15` footprint.
const MEASURE_PLANE_SS_V: f32 = 7_000.0;

/// Maximum allowed detrended `out_t` std relative to `sigma_hint` in `grain_measure`.
const MEASURE_CLEAN_STD_MULT: f32 = 0.65;

/// Maximum allowed detrended `out_t` range relative to `sigma_hint` in `grain_measure`.
const MEASURE_CLEAN_RANGE_MULT: f32 = 4.5;

/// Maximum allowed row/column-mean range relative to `sigma_hint` in `grain_measure`.
const MEASURE_LINE_RANGE_MULT: f32 = 1.40;

/// Maximum allowed detrended `out_t` std relative to `sigma_hint` in spatial/persistence shaders.
const SPATIAL_CLEAN_STD_MULT: f32 = 1.35;

/// Maximum allowed sum of unremoved and removed stds relative to `sigma_hint`.
const SPATIAL_SUM_STD_MULT: f32 = 1.55;

/// Maximum allowed `4x4` sub-block mean range relative to `sigma_hint` in `grain_spatial_measure`.
const SPATIAL_SUBBLOCK_RANGE_MULT: f32 = 3.2;

/// Maximum allowed detrended `out_t` range relative to `sigma_hint` in `grain_spatial_measure`.
const SPATIAL_CLEAN_RANGE_MULT: f32 = 7.0;

/// Maximum allowed detrended `out_t` range relative to `sigma_hint` in `grain_project`.
const PERSIST_CLEAN_RANGE_MULT: f32 = 5.5;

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

/// The highest bucket whose lower edge is at or below `grain_std`, using a 6-step binary search.
#[inline(always)]
pub(super) fn bucket_for(grain_std: f32, edges: &[f32]) -> u32 {
    let mut low = 0_u32;
    let mut high = STD_BUCKETS;

    unroll!(STEP in 0..6 => {
        let _ = STEP;
        let mid = (low + high) >> 1;
        let edge = read_unchecked(edges, mid);
        let above = grain_std >= edge;
        low = if above { mid } else { low };
        high = if above { high } else { mid };
    });

    let _ = high;
    low.min(STD_BUCKETS - 1)
}
