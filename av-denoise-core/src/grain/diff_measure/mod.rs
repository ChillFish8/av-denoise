mod measure;
mod stats;

use anyhow::bail;

pub use self::measure::DiffScratch;
use self::measure::{
    ClipBounds,
    measure_diff_frame_inner,
    measure_diff_frame_with_scratch_inner,
    read_u16_le,
};
use self::stats::finalize_plane;
use super::consts::{CHROMA_PLANES, CURVE_KNOTS, LAG_COUNT, MIN_AR_PIXELS};

// Every 8x8 cell has 64 pixels and a 12-bit residual is bounded by [-4095, 4095], so any
// per-cell lag product sum fits comfortably in `i32` before flushing into `i64` strip totals.
const _: () = assert!(64i64 * 4095 * 4095 <= i32::MAX as i64);

pub(super) const MIN_BIN_PIXELS: u64 = 8;
pub(super) const MIN_KNOT_PIXELS: u64 = 512;
pub(super) const MIN_KNOT_FRAC: f64 = 0.01;
pub(super) const WLS_SMOOTH_PRIOR: f64 = 1.0;
pub(super) const WLS_FLAT_RIDGE: f64 = 1e-3;
pub(super) const DIFF_SMOOTH_RANGE_8BIT: i32 = 48;
pub(super) const LUMA_BAND_LOW_8BIT: i32 = 20;
pub(super) const LUMA_BAND_HIGH_8BIT: i32 = 235;
pub(super) const MAX_STRIP_THREADS: usize = 8;
pub(super) const MIN_PARALLEL_CELL_ROWS: usize = 16;

/// Sample bit depth supported by the direct-diff measurer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffBitDepth {
    /// 8-bit unsigned samples (`u8`).
    Eight,
    /// 10-bit unsigned samples packed in little-endian `u16`.
    Ten,
    /// 12-bit unsigned samples packed in little-endian `u16`.
    Twelve,
}

impl DiffBitDepth {
    /// Sample bit depth (8, 10, or 12).
    pub const fn bits(self) -> u32 {
        match self {
            Self::Eight => 8,
            Self::Ten => 10,
            Self::Twelve => 12,
        }
    }

    /// Right-shift from native integer codes down to 8-bit codes (`0`, `2`, or `4`).
    pub const fn shift_to_8(self) -> u32 {
        self.bits() - 8
    }

    /// Storage size of one sample in bytes (`1` for 8-bit, `2` for 10/12-bit).
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Eight => 1,
            Self::Ten | Self::Twelve => 2,
        }
    }

    /// Maximum legal code value (`255.0`, `1023.0`, or `4095.0`).
    pub const fn max_value(self) -> f64 {
        ((1u32 << self.bits()) - 1) as f64
    }
}

/// Geometry and range metadata for a decoded frame pair compared by [measure_diff_frame].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiffFrameFormat {
    /// Luma plane width in pixels.
    pub width: u32,
    /// Luma plane height in pixels.
    pub height: u32,
    /// Sample bit depth.
    pub depth: DiffBitDepth,
    /// `true` for full range `0..=(2^B - 1)`, `false` for studio/restricted range.
    pub full_range: bool,
    /// Whether to measure 4:2:0 Cb and Cr planes alongside luma.
    pub measure_chroma: bool,
}

impl DiffFrameFormat {
    /// 4:2:0 chroma plane dimensions `(ceil(width / 2), ceil(height / 2))`.
    pub const fn chroma_dims(self) -> (u32, u32) {
        (self.width.div_ceil(2), self.height.div_ceil(2))
    }

    /// Expected byte length of the luma plane slice.
    pub const fn luma_byte_len(self) -> usize {
        self.width as usize * self.height as usize * self.depth.bytes_per_sample()
    }

    /// Expected byte length of each 4:2:0 chroma plane slice.
    pub const fn chroma_byte_len(self) -> usize {
        let (cw, ch) = self.chroma_dims();
        cw as usize * ch as usize * self.depth.bytes_per_sample()
    }
}

/// Borrowed planar view of one decoded frame.
#[derive(Debug, Clone, Copy)]
pub struct DiffFrameView<'a> {
    /// Tightly packed luma samples (`u8` for 8-bit, little-endian `u16` for 10/12-bit).
    pub y: &'a [u8],
    /// Optional tightly packed `(Cb, Cr)` 4:2:0 planes. Required when `measure_chroma` is `true`.
    pub chroma: Option<(&'a [u8], &'a [u8])>,
}

/// Base-only adaptive clip safety margins (in 8-bit code units) derived from commanded sigmas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffClipMargins {
    /// Lower luma boundary exclusion margin above legal minimum.
    pub luma_low_8bit: f64,
    /// Upper luma boundary exclusion margin below legal maximum.
    pub luma_high_8bit: f64,
    /// Chroma boundary exclusion margin inside both legal chroma limits.
    pub chroma_8bit: f64,
}

impl Default for DiffClipMargins {
    fn default() -> Self {
        Self {
            luma_low_8bit: 2.0,
            luma_high_8bit: 2.0,
            chroma_8bit: 2.0,
        }
    }
}

impl DiffClipMargins {
    /// Computes base-only `2.5 sigma` safety margins strictly from the unit's commanded curves.
    pub fn from_commanded(
        cmd_luma: &[f64; CURVE_KNOTS],
        cmd_chroma: Option<&[[f64; CURVE_KNOTS]; CHROMA_PLANES]>,
    ) -> Self {
        let low_sigma = cmd_luma[0].max(0.5 * cmd_luma[1]);
        let high_sigma = cmd_luma[CURVE_KNOTS - 1].max(0.5 * cmd_luma[CURVE_KNOTS - 2]);
        let luma_low_8bit = (2.5 * low_sigma * 255.0).clamp(2.0, 20.0);
        let luma_high_8bit = (2.5 * high_sigma * 255.0).clamp(2.0, 20.0);

        let chroma_peak = cmd_chroma
            .map(|planes| {
                planes
                    .iter()
                    .flat_map(|curve| curve.iter().copied())
                    .fold(0.0f64, f64::max)
            })
            .unwrap_or(0.0);
        let chroma_8bit = (2.5 * chroma_peak * 255.0).clamp(2.0, 20.0);

        Self {
            luma_low_8bit,
            luma_high_8bit,
            chroma_8bit,
        }
    }
}

/// Finalized direct-diff measurement for a single plane over a window of frames.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffPlaneMeasurement {
    /// Pooled scalar FGS standard deviation across all unclipped bins, in `0.0..=1.0` units.
    pub frame_sigma: f64,
    /// 5-knot piecewise-linear FGS sigma curve at `[0, 64, 128, 192, 255]`, in `0.0..=1.0` units.
    pub sigma_curve: [f64; CURVE_KNOTS],
    /// Whether each knot had sufficient unclipped WLS hat support.
    pub populated: [bool; CURVE_KNOTS],
    /// Unbiased per-pixel 46-lag spatial autocovariance `C_fgs`, in squared `0.0..=1.0` units.
    pub autocov: [f64; LAG_COUNT],
    /// Number of interior pixels contributing to `autocov`.
    pub autocov_pixels: f64,
}

/// Finalized direct-diff measurement for one refinement target unit.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffUnitMeasurement {
    /// Target unit index in `ClosedLoopFitter`.
    pub unit_id: usize,
    /// Luma plane FGS measurement.
    pub luma: DiffPlaneMeasurement,
    /// Optional `[Cb, Cr]` FGS measurements when `measure_chroma` was enabled.
    pub chroma: Option<[DiffPlaneMeasurement; CHROMA_PLANES]>,
    /// Unclipped luma pixel histogram across 8-bit luma bins `0..=255`.
    pub luma_histogram: [u64; 256],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct VarianceBin {
    pub(super) count: u64,
    pub(super) sum: i64,
    pub(super) sum_sq: i64,
}

impl VarianceBin {
    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.sum_sq += other.sum_sq;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AutocovAccum {
    pub(super) lag_sum: [i64; LAG_COUNT],
    pub(super) sum_center: i64,
    pub(super) sum_neighbor: [i64; LAG_COUNT],
    pub(super) pixels: u64,
}

impl Default for AutocovAccum {
    fn default() -> Self {
        Self {
            lag_sum: [0; LAG_COUNT],
            sum_center: 0,
            sum_neighbor: [0; LAG_COUNT],
            pixels: 0,
        }
    }
}

impl AutocovAccum {
    fn merge(&mut self, other: &Self) {
        for (dst, &src) in self.lag_sum.iter_mut().zip(&other.lag_sum) {
            *dst += src;
        }
        self.sum_center += other.sum_center;
        for (dst, &src) in self.sum_neighbor.iter_mut().zip(&other.sum_neighbor) {
            *dst += src;
        }
        self.pixels += other.pixels;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PlaneStats {
    pub(super) bins: [VarianceBin; 256],
    pub(super) smooth: AutocovAccum,
    nonsmooth: AutocovAccum,
}

impl Default for PlaneStats {
    fn default() -> Self {
        Self {
            bins: [VarianceBin::default(); 256],
            smooth: AutocovAccum::default(),
            nonsmooth: AutocovAccum::default(),
        }
    }
}

impl PlaneStats {
    fn merge(&mut self, other: &Self) {
        for (dst, src) in self.bins.iter_mut().zip(&other.bins) {
            dst.merge(src);
        }
        self.smooth.merge(&other.smooth);
        self.nonsmooth.merge(&other.nonsmooth);
    }
}

/// Exact integer direct-diff statistics accumulated for one or more frames.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiffFrameStats {
    pub(super) luma: PlaneStats,
    cb: PlaneStats,
    cr: PlaneStats,
}

impl DiffFrameStats {
    /// Merges another frame or strip's exact integer statistics into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.luma.merge(&other.luma);
        self.cb.merge(&other.cb);
        self.cr.merge(&other.cr);
    }

    /// Returns the accumulated smooth-cell pixel counts for `[luma, cb, cr]`.
    pub fn smooth_pixels(&self) -> [u64; 3] {
        [
            self.luma.smooth.pixels,
            self.cb.smooth.pixels,
            self.cr.smooth.pixels,
        ]
    }
}

/// Streaming per-window accumulator for direct-diff FGS measurement.
pub struct DiffWindowAccumulator {
    unit_id: usize,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
    stats: DiffFrameStats,
}

impl DiffWindowAccumulator {
    /// Minimum smooth-cell pixels required per plane before skipping nonsmooth fallback cells.
    pub const fn min_ar_pixels() -> u64 {
        MIN_AR_PIXELS as u64
    }

    /// Creates an empty accumulator for `unit_id`.
    pub fn new(unit_id: usize, format: DiffFrameFormat, margins: DiffClipMargins) -> Self {
        Self {
            unit_id,
            format,
            margins,
            stats: DiffFrameStats::default(),
        }
    }

    /// Measures one `(base, fgs)` frame pair and merges its statistics into the window.
    pub fn push_frame(
        &mut self,
        base: &DiffFrameView<'_>,
        fgs: &DiffFrameView<'_>,
    ) -> Result<(), anyhow::Error> {
        let need_nonsmooth = [
            (self.stats.luma.smooth.pixels as f64) < MIN_AR_PIXELS,
            (self.stats.cb.smooth.pixels as f64) < MIN_AR_PIXELS,
            (self.stats.cr.smooth.pixels as f64) < MIN_AR_PIXELS,
        ];
        let frame_stats =
            measure_diff_frame_inner(base, fgs, self.format, self.margins, None, need_nonsmooth)?;
        self.stats.merge(&frame_stats);
        Ok(())
    }

    /// Merges pre-computed [DiffFrameStats] into this window accumulator.
    pub fn push_stats(&mut self, stats: &DiffFrameStats) {
        self.stats.merge(stats);
    }

    /// Finalizes the accumulated window statistics into a [DiffUnitMeasurement].
    pub fn finish(self) -> DiffUnitMeasurement {
        let max_val = self.format.depth.max_value();
        let luma = finalize_plane(&self.stats.luma, max_val);
        let chroma = self.format.measure_chroma.then(|| {
            [
                finalize_plane(&self.stats.cb, max_val),
                finalize_plane(&self.stats.cr, max_val),
            ]
        });
        let mut luma_histogram = [0u64; 256];
        for (dst, bin) in luma_histogram.iter_mut().zip(&self.stats.luma.bins) {
            *dst = bin.count;
        }

        DiffUnitMeasurement {
            unit_id: self.unit_id,
            luma,
            chroma,
            luma_histogram,
        }
    }
}

/// Measures exact integer direct-diff statistics for one `(base, fgs)` frame pair across CPU strips.
pub fn measure_diff_frame(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
) -> Result<DiffFrameStats, anyhow::Error> {
    measure_diff_frame_inner(base, fgs, format, margins, None, [true; 3])
}

/// Measures exact integer direct-diff statistics for one `(base, fgs)` frame pair on the calling
/// thread, reusing `scratch` summary buffers without allocating per frame.
pub fn measure_diff_frame_with_scratch(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
    need_nonsmooth: [bool; 3],
    scratch: &mut DiffScratch,
) -> Result<DiffFrameStats, anyhow::Error> {
    measure_diff_frame_with_scratch_inner(base, fgs, format, margins, need_nonsmooth, scratch)
}

#[cfg(test)]
pub(crate) fn measure_diff_frame_with_strips(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
    strips: usize,
) -> Result<DiffFrameStats, anyhow::Error> {
    measure_diff_frame_inner(base, fgs, format, margins, Some(strips.max(1)), [true; 3])
}

/// Computes lag-1 temporal Pearson correlation of luma residuals `r_{t-1}` and `r_t` over
/// mutually unclipped base pixels.
///
/// Returns `Ok(None)` when fewer than 2 valid pixels exist or either residual has zero variance.
pub fn measure_temporal_lag1_corr(
    base_prev: &DiffFrameView<'_>,
    fgs_prev: &DiffFrameView<'_>,
    base_curr: &DiffFrameView<'_>,
    fgs_curr: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
) -> Result<Option<f64>, anyhow::Error> {
    let expected = format.luma_byte_len();
    if base_prev.y.len() != expected
        || fgs_prev.y.len() != expected
        || base_curr.y.len() != expected
        || fgs_curr.y.len() != expected
    {
        bail!(
            "luma plane length mismatch: expected {expected} bytes for {}x{} {:?}",
            format.width,
            format.height,
            format.depth
        );
    }

    let bounds = ClipBounds::new(format, margins);
    let pixels = format.width as usize * format.height as usize;

    let mut count = 0u64;
    let mut sum_a = 0i64;
    let mut sum_b = 0i64;
    let mut sum_aa = 0i64;
    let mut sum_bb = 0i64;
    let mut sum_ab = 0i64;

    match format.depth {
        DiffBitDepth::Eight => {
            for i in 0..pixels {
                let bp = i32::from(base_prev.y[i]);
                let bc = i32::from(base_curr.y[i]);
                if bp >= bounds.luma_lo
                    && bp <= bounds.luma_hi
                    && bc >= bounds.luma_lo
                    && bc <= bounds.luma_hi
                {
                    let diff_prev = i64::from(i32::from(fgs_prev.y[i]) - bp);
                    let diff_curr = i64::from(i32::from(fgs_curr.y[i]) - bc);
                    count += 1;
                    sum_a += diff_prev;
                    sum_b += diff_curr;
                    sum_aa += diff_prev * diff_prev;
                    sum_bb += diff_curr * diff_curr;
                    sum_ab += diff_prev * diff_curr;
                }
            }
        },
        DiffBitDepth::Ten | DiffBitDepth::Twelve => {
            for i in 0..pixels {
                let bp = read_u16_le(base_prev.y, i);
                let bc = read_u16_le(base_curr.y, i);
                if bp >= bounds.luma_lo
                    && bp <= bounds.luma_hi
                    && bc >= bounds.luma_lo
                    && bc <= bounds.luma_hi
                {
                    let diff_prev = i64::from(read_u16_le(fgs_prev.y, i) - bp);
                    let diff_curr = i64::from(read_u16_le(fgs_curr.y, i) - bc);
                    count += 1;
                    sum_a += diff_prev;
                    sum_b += diff_curr;
                    sum_aa += diff_prev * diff_prev;
                    sum_bb += diff_curr * diff_curr;
                    sum_ab += diff_prev * diff_curr;
                }
            }
        },
    }

    if count < 2 {
        return Ok(None);
    }

    let n = count as f64;
    let var_a = (sum_aa as f64) - (sum_a as f64).powi(2) / n;
    let var_b = (sum_bb as f64) - (sum_b as f64).powi(2) / n;
    if var_a <= 0.0 || var_b <= 0.0 {
        return Ok(None);
    }

    let cov = (sum_ab as f64) - (sum_a as f64) * (sum_b as f64) / n;
    let corr = cov / (var_a * var_b).sqrt();
    Ok(corr.is_finite().then_some(corr.clamp(-1.0, 1.0)))
}
