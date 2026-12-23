use std::thread;

use anyhow::bail;

use super::consts::{CELL, CHROMA_PLANES, CURVE_KNOTS, CURVE_LUMA_KNOTS, LAG_COUNT, LAGS, MIN_AR_PIXELS};

// Every 8x8 cell has 64 pixels and a 12-bit residual is bounded by [-4095, 4095], so any
// per-cell lag product sum fits comfortably in `i32` before flushing into `i64` strip totals.
const _: () = assert!(64i64 * 4095 * 4095 <= i32::MAX as i64);

const MIN_BIN_PIXELS: u64 = 8;
const MIN_KNOT_PIXELS: u64 = 512;
const MIN_KNOT_FRAC: f64 = 0.01;
const WLS_SMOOTH_PRIOR: f64 = 1.0;
const WLS_FLAT_RIDGE: f64 = 1e-3;
const DIFF_SMOOTH_RANGE_8BIT: i32 = 48;
const LUMA_BAND_LOW_8BIT: i32 = 20;
const LUMA_BAND_HIGH_8BIT: i32 = 235;
const MAX_STRIP_THREADS: usize = 8;
const MIN_PARALLEL_CELL_ROWS: usize = 16;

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
    /// `true` for full range `[0, 2^B - 1]`, `false` for studio/restricted range.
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
    /// Optional tightly packed `(Cb, Cr)` 4:2:0 planes; required when `measure_chroma` is `true`.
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
    /// Pooled scalar FGS standard deviation across all unclipped bins, in `[0, 1]` units.
    pub frame_sigma: f64,
    /// 5-knot piecewise-linear FGS sigma curve at `[0, 64, 128, 192, 255]`, in `[0, 1]` units.
    pub sigma_curve: [f64; CURVE_KNOTS],
    /// Whether each knot had sufficient unclipped WLS hat support.
    pub populated: [bool; CURVE_KNOTS],
    /// Unbiased per-pixel 46-lag spatial autocovariance `C_fgs`, in `[0, 1]^2` units.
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
struct VarianceBin {
    count: u64,
    sum: i64,
    sum_sq: i64,
}

impl VarianceBin {
    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.sum_sq += other.sum_sq;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AutocovAccum {
    lag_sum: [i64; LAG_COUNT],
    sum_center: i64,
    sum_neighbor: [i64; LAG_COUNT],
    pixels: u64,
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
struct PlaneStats {
    bins: [VarianceBin; 256],
    smooth: AutocovAccum,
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
    luma: PlaneStats,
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
}

/// Streaming per-window accumulator for direct-diff FGS measurement.
pub struct DiffWindowAccumulator {
    unit_id: usize,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
    stats: DiffFrameStats,
}

impl DiffWindowAccumulator {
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
                    let a = i64::from(i32::from(fgs_prev.y[i]) - bp);
                    let b = i64::from(i32::from(fgs_curr.y[i]) - bc);
                    count += 1;
                    sum_a += a;
                    sum_b += b;
                    sum_aa += a * a;
                    sum_bb += b * b;
                    sum_ab += a * b;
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
                    let a = i64::from(read_u16_le(fgs_prev.y, i) - bp);
                    let b = i64::from(read_u16_le(fgs_curr.y, i) - bc);
                    count += 1;
                    sum_a += a;
                    sum_b += b;
                    sum_aa += a * a;
                    sum_bb += b * b;
                    sum_ab += a * b;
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

#[derive(Debug, Clone, Copy)]
struct ClipBounds {
    luma_lo: i32,
    luma_hi: i32,
    chroma_lo: i32,
    chroma_hi: i32,
    smooth_range: i32,
    luma_band_sum_lo: i32,
    luma_band_sum_hi: i32,
    shift_to_8: u32,
}

impl ClipBounds {
    fn new(format: DiffFrameFormat, margins: DiffClipMargins) -> Self {
        let shift = format.depth.shift_to_8();
        let scale = f64::from(1u32 << shift);
        let (legal_y_lo, legal_y_hi, legal_c_lo, legal_c_hi) = if format.full_range {
            let max_code = (1i32 << format.depth.bits()) - 1;
            (0, max_code, 0, max_code)
        } else {
            (16 << shift, 235 << shift, 16 << shift, 240 << shift)
        };

        let margin_y_lo = (margins.luma_low_8bit * scale).round() as i32;
        let margin_y_hi = (margins.luma_high_8bit * scale).round() as i32;
        let margin_c = (margins.chroma_8bit * scale).round() as i32;

        Self {
            luma_lo: legal_y_lo + margin_y_lo,
            luma_hi: legal_y_hi - margin_y_hi,
            chroma_lo: legal_c_lo + margin_c,
            chroma_hi: legal_c_hi - margin_c,
            smooth_range: DIFF_SMOOTH_RANGE_8BIT << shift,
            luma_band_sum_lo: (LUMA_BAND_LOW_8BIT << shift) * 64,
            luma_band_sum_hi: (LUMA_BAND_HIGH_8BIT << shift) * 64,
            shift_to_8: shift,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CellSummary {
    min: i32,
    max: i32,
    sum: i32,
}

#[inline]
fn read_u16_le(bytes: &[u8], index: usize) -> i32 {
    let offset = index * 2;
    i32::from(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

trait SampleReader: Copy + Sync {
    fn read(bytes: &[u8], index: usize) -> i32;
}

#[derive(Clone, Copy)]
struct ReaderU8;

impl SampleReader for ReaderU8 {
    #[inline]
    fn read(bytes: &[u8], index: usize) -> i32 {
        i32::from(bytes[index])
    }
}

#[derive(Clone, Copy)]
struct ReaderU16Le;

impl SampleReader for ReaderU16Le {
    #[inline]
    fn read(bytes: &[u8], index: usize) -> i32 {
        read_u16_le(bytes, index)
    }
}

fn validate_views(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
) -> Result<(), anyhow::Error> {
    let y_len = format.luma_byte_len();
    if base.y.len() != y_len || fgs.y.len() != y_len {
        bail!(
            "luma plane byte length mismatch: base={} fgs={} expected={y_len}",
            base.y.len(),
            fgs.y.len()
        );
    }

    if format.measure_chroma {
        let c_len = format.chroma_byte_len();
        let Some((b_cb, b_cr)) = base.chroma else {
            bail!("base chroma planes missing when measure_chroma is enabled");
        };
        let Some((f_cb, f_cr)) = fgs.chroma else {
            bail!("fgs chroma planes missing when measure_chroma is enabled");
        };
        if b_cb.len() != c_len || b_cr.len() != c_len || f_cb.len() != c_len || f_cr.len() != c_len {
            bail!(
                "chroma plane byte length mismatch: expected {c_len} bytes per plane for {:?}x{:?}",
                format.chroma_dims().0,
                format.chroma_dims().1
            );
        }
    }

    Ok(())
}

fn measure_diff_frame_inner(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
    strips_override: Option<usize>,
    need_nonsmooth: [bool; 3],
) -> Result<DiffFrameStats, anyhow::Error> {
    validate_views(base, fgs, format)?;

    if format.width == 0 || format.height == 0 {
        return Ok(DiffFrameStats::default());
    }

    let bounds = ClipBounds::new(format, margins);
    match format.depth {
        DiffBitDepth::Eight => {
            measure_frame_typed::<ReaderU8>(base, fgs, format, bounds, strips_override, need_nonsmooth)
        },
        DiffBitDepth::Ten | DiffBitDepth::Twelve => {
            measure_frame_typed::<ReaderU16Le>(base, fgs, format, bounds, strips_override, need_nonsmooth)
        },
    }
}

fn measure_frame_typed<R: SampleReader>(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    bounds: ClipBounds,
    strips_override: Option<usize>,
    need_nonsmooth: [bool; 3],
) -> Result<DiffFrameStats, anyhow::Error> {
    let macro_rows = (format.height as usize).div_ceil(16);
    let luma_cells_y = (format.height / CELL) as usize;

    let num_strips = match strips_override {
        Some(n) => n.min(macro_rows).max(1),
        None if luma_cells_y < MIN_PARALLEL_CELL_ROWS => 1,
        None => thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(MAX_STRIP_THREADS)
            .min(macro_rows)
            .max(1),
    };

    if num_strips <= 1 {
        return Ok(process_strip::<R>(
            base,
            fgs,
            format,
            bounds,
            0,
            macro_rows,
            need_nonsmooth,
        ));
    }

    let strip_results = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_strips);
        for strip_idx in 0..num_strips {
            let start = strip_idx * macro_rows / num_strips;
            let end = (strip_idx + 1) * macro_rows / num_strips;
            handles
                .push(scope.spawn(move || {
                    process_strip::<R>(base, fgs, format, bounds, start, end, need_nonsmooth)
                }));
        }

        let mut out = Vec::with_capacity(num_strips);
        for handle in handles {
            out.push(handle.join().expect("diff strip worker panicked"));
        }
        out
    });

    let mut total = DiffFrameStats::default();
    for strip in &strip_results {
        total.merge(strip);
    }
    Ok(total)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal strip worker keeps immutable frame/bounds/range arguments explicit"
)]
fn process_strip<R: SampleReader>(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    bounds: ClipBounds,
    macro_start: usize,
    macro_end: usize,
    need_nonsmooth: [bool; 3],
) -> DiffFrameStats {
    let mut stats = DiffFrameStats::default();
    if macro_start >= macro_end {
        return stats;
    }

    let w = format.width as usize;
    let h = format.height as usize;
    let y_row_start = macro_start * 16;
    let y_row_end = (macro_end * 16).min(h);

    // 1. Luma 256-bin variance histogram over this strip's luma rows.
    for y in y_row_start..y_row_end {
        let row_off = y * w;
        for x in 0..w {
            let idx = row_off + x;
            let b = R::read(base.y, idx);
            if b >= bounds.luma_lo && b <= bounds.luma_hi {
                let d = i64::from(R::read(fgs.y, idx) - b);
                let y_bin = ((b >> bounds.shift_to_8) as usize).min(255);
                let bin = &mut stats.luma.bins[y_bin];
                bin.count += 1;
                bin.sum += d;
                bin.sum_sq += d * d;
            }
        }
    }

    // 2. Chroma 256-bin variance histograms indexed by AV1 §7.18.3.5 horizontal 2-pixel avg_luma.
    let (cw_u32, ch_u32) = format.chroma_dims();
    let cw = cw_u32 as usize;
    let ch = ch_u32 as usize;
    if format.measure_chroma {
        let (b_cb, b_cr) = base.chroma.expect("validated chroma present");
        let (f_cb, f_cr) = fgs.chroma.expect("validated chroma present");
        let c_row_start = macro_start * 8;
        let c_row_end = (macro_end * 8).min(ch);

        for cy in c_row_start..c_row_end {
            let ly = (2 * cy).min(h - 1);
            let ly_off = ly * w;
            let c_off = cy * cw;
            for cx in 0..cw {
                let lx0 = (2 * cx).min(w - 1);
                let lx1 = (2 * cx + 1).min(w - 1);
                let avg_luma = (R::read(base.y, ly_off + lx0) + R::read(base.y, ly_off + lx1) + 1) >> 1;
                let y_bin = ((avg_luma >> bounds.shift_to_8) as usize).min(255);
                let c_idx = c_off + cx;

                let bc_b = R::read(b_cb, c_idx);
                if bc_b >= bounds.chroma_lo && bc_b <= bounds.chroma_hi {
                    let d = i64::from(R::read(f_cb, c_idx) - bc_b);
                    let bin = &mut stats.cb.bins[y_bin];
                    bin.count += 1;
                    bin.sum += d;
                    bin.sum_sq += d * d;
                }

                let bc_r = R::read(b_cr, c_idx);
                if bc_r >= bounds.chroma_lo && bc_r <= bounds.chroma_hi {
                    let d = i64::from(R::read(f_cr, c_idx) - bc_r);
                    let bin = &mut stats.cr.bins[y_bin];
                    bin.count += 1;
                    bin.sum += d;
                    bin.sum_sq += d * d;
                }
            }
        }
    }

    // 3. Precompute thread-local luma 8x8 cell summaries covering this strip + 1 neighbor cell row
    //    (which also covers `ly in 2*cy..=2*cy+2` for every chroma cell row in this strip).
    let luma_cells_x = w / CELL as usize;
    let luma_cells_y = h / CELL as usize;
    let luma_cy_start = (2 * macro_start).min(luma_cells_y);
    let luma_cy_end = (2 * macro_end).min(luma_cells_y);
    let luma_summary_end = (2 * macro_end + 1).min(luma_cells_y);

    let luma_summaries = if luma_cells_x > 0 && luma_cy_start < luma_summary_end {
        build_cell_summaries::<R>(base.y, w, luma_cells_x, luma_cy_start, luma_summary_end)
    } else {
        Vec::new()
    };

    // 4. Luma interior 8x8 cell autocovariance.
    if luma_cells_x >= 3 && luma_cells_y >= 2 {
        let interior_end = luma_cy_end.min(luma_cells_y - 1);
        for cy in luma_cy_start..interior_end {
            let local_cy = cy - luma_cy_start;
            for cx in 1..luma_cells_x - 1 {
                let (halo_min, halo_max) = halo_min_max(&luma_summaries, luma_cells_x, cx, local_cy);
                let cell_sum = luma_summaries[local_cy * luma_cells_x + cx].sum;
                if halo_min < bounds.luma_lo
                    || halo_max > bounds.luma_hi
                    || cell_sum < bounds.luma_band_sum_lo
                    || cell_sum > bounds.luma_band_sum_hi
                {
                    continue;
                }

                let is_smooth = halo_max - halo_min <= bounds.smooth_range;
                if !is_smooth && !need_nonsmooth[0] {
                    continue;
                }

                let target = if is_smooth {
                    &mut stats.luma.smooth
                } else {
                    &mut stats.luma.nonsmooth
                };
                accumulate_cell_autocov::<R>(base.y, fgs.y, w, cx, cy, target);
            }
        }
    }

    // 5. Chroma interior 8x8 cell autocovariance (Cb and Cr independently).
    if format.measure_chroma {
        let chroma_cells_x = cw / CELL as usize;
        let chroma_cells_y = ch / CELL as usize;
        if chroma_cells_x >= 3 && chroma_cells_y >= 2 {
            let c_cy_start = macro_start.min(chroma_cells_y);
            let c_cy_end = macro_end.min(chroma_cells_y);
            let c_summary_end = (macro_end + 1).min(chroma_cells_y);
            let interior_end = c_cy_end.min(chroma_cells_y - 1);

            if c_cy_start < interior_end {
                let (b_cb, b_cr) = base.chroma.expect("validated chroma present");
                let (f_cb, f_cr) = fgs.chroma.expect("validated chroma present");
                let cb_summaries =
                    build_cell_summaries::<R>(b_cb, cw, chroma_cells_x, c_cy_start, c_summary_end);
                let cr_summaries =
                    build_cell_summaries::<R>(b_cr, cw, chroma_cells_x, c_cy_start, c_summary_end);

                for cy in c_cy_start..interior_end {
                    let local_cy = cy - c_cy_start;
                    for cx in 1..chroma_cells_x - 1 {
                        let luma_smooth = if !luma_summaries.is_empty() {
                            chroma_luma_halo_range(
                                &luma_summaries,
                                luma_cells_x,
                                luma_cy_start,
                                luma_summary_end,
                                cx,
                                cy,
                            ) <= bounds.smooth_range
                        } else {
                            false
                        };

                        let (cb_min, cb_max) = halo_min_max(&cb_summaries, chroma_cells_x, cx, local_cy);
                        if cb_min >= bounds.chroma_lo && cb_max <= bounds.chroma_hi {
                            if luma_smooth {
                                accumulate_cell_autocov::<R>(b_cb, f_cb, cw, cx, cy, &mut stats.cb.smooth);
                            } else if need_nonsmooth[1] {
                                accumulate_cell_autocov::<R>(b_cb, f_cb, cw, cx, cy, &mut stats.cb.nonsmooth);
                            }
                        }

                        let (cr_min, cr_max) = halo_min_max(&cr_summaries, chroma_cells_x, cx, local_cy);
                        if cr_min >= bounds.chroma_lo && cr_max <= bounds.chroma_hi {
                            if luma_smooth {
                                accumulate_cell_autocov::<R>(b_cr, f_cr, cw, cx, cy, &mut stats.cr.smooth);
                            } else if need_nonsmooth[2] {
                                accumulate_cell_autocov::<R>(b_cr, f_cr, cw, cx, cy, &mut stats.cr.nonsmooth);
                            }
                        }
                    }
                }
            }
        }
    }

    stats
}

fn build_cell_summaries<R: SampleReader>(
    plane: &[u8],
    width: usize,
    cells_x: usize,
    cy_start: usize,
    cy_end: usize,
) -> Vec<CellSummary> {
    let rows = cy_end - cy_start;
    let mut summaries = Vec::with_capacity(rows * cells_x);
    for cy in cy_start..cy_end {
        let base_y = cy * CELL as usize;
        for cx in 0..cells_x {
            let base_x = cx * CELL as usize;
            let mut min_v = i32::MAX;
            let mut max_v = i32::MIN;
            let mut sum_v = 0i32;
            for dy in 0..CELL as usize {
                let row_off = (base_y + dy) * width + base_x;
                for dx in 0..CELL as usize {
                    let v = R::read(plane, row_off + dx);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                    sum_v += v;
                }
            }
            summaries.push(CellSummary {
                min: min_v,
                max: max_v,
                sum: sum_v,
            });
        }
    }
    summaries
}

#[inline]
fn halo_min_max(summaries: &[CellSummary], cells_x: usize, cx: usize, local_cy: usize) -> (i32, i32) {
    let mut min_v = i32::MAX;
    let mut max_v = i32::MIN;
    for dy in 0..=1 {
        let row_off = (local_cy + dy) * cells_x;
        for dx in [cx - 1, cx, cx + 1] {
            let s = summaries[row_off + dx];
            min_v = min_v.min(s.min);
            max_v = max_v.max(s.max);
        }
    }
    (min_v, max_v)
}

#[inline]
fn chroma_luma_halo_range(
    luma_summaries: &[CellSummary],
    luma_cells_x: usize,
    luma_cy_start: usize,
    luma_summary_end: usize,
    chroma_cx: usize,
    chroma_cy: usize,
) -> i32 {
    let lx_lo = (2 * chroma_cx).saturating_sub(2);
    let lx_hi = (2 * chroma_cx + 3).min(luma_cells_x - 1);
    let ly_lo = (2 * chroma_cy).max(luma_cy_start);
    let ly_hi = (2 * chroma_cy + 2).min(luma_summary_end - 1);

    let mut min_v = i32::MAX;
    let mut max_v = i32::MIN;
    for ly in ly_lo..=ly_hi {
        let row_off = (ly - luma_cy_start) * luma_cells_x;
        for lx in lx_lo..=lx_hi {
            let s = luma_summaries[row_off + lx];
            min_v = min_v.min(s.min);
            max_v = max_v.max(s.max);
        }
    }
    max_v - min_v
}

#[inline]
fn accumulate_cell_autocov<R: SampleReader>(
    base: &[u8],
    fgs: &[u8],
    width: usize,
    cx: usize,
    cy: usize,
    accum: &mut AutocovAccum,
) {
    // Materialize the 20x11 residual tile covering `(cx*8 - 6 .. cx*8 + 14, cy*8 .. cy*8 + 11)`
    // in L1 cache, then sum each lag across the 8x8 cell in i32 and flush into i64.
    let origin_x = cx * CELL as usize - 6;
    let origin_y = cy * CELL as usize;
    let mut tile = [[0i16; 20]; 11];

    for (ty, tile_row) in tile.iter_mut().enumerate() {
        let row_off = (origin_y + ty) * width + origin_x;
        for (tx, dst) in tile_row.iter_mut().enumerate() {
            let idx = row_off + tx;
            *dst = (R::read(fgs, idx) - R::read(base, idx)) as i16;
        }
    }

    let mut cell_center = 0i32;
    for tile_row in tile.iter().take(8) {
        for &val in &tile_row[6..14] {
            cell_center += i32::from(val);
        }
    }
    accum.sum_center += i64::from(cell_center);

    for (lag_idx, &(dy, dx)) in LAGS.iter().enumerate() {
        let ny_base = dy as usize;
        let nx_base = (6 + dx) as usize;
        let mut cell_prod = 0i32;
        let mut cell_nbr = 0i32;

        for y in 0..8 {
            let center_row = &tile[y][6..14];
            let nbr_row = &tile[y + ny_base][nx_base..nx_base + 8];
            for x in 0..8 {
                let c = i32::from(center_row[x]);
                let n = i32::from(nbr_row[x]);
                cell_prod += c * n;
                cell_nbr += n;
            }
        }

        accum.lag_sum[lag_idx] += i64::from(cell_prod);
        accum.sum_neighbor[lag_idx] += i64::from(cell_nbr);
    }

    accum.pixels += 64;
}

fn luma_hat(y: u8, knot: usize) -> f64 {
    let y_f = f64::from(y);
    let x_k = f64::from(CURVE_LUMA_KNOTS[knot]);

    if y_f == x_k {
        return 1.0;
    }

    if y_f < x_k {
        if knot == 0 {
            return 0.0;
        }
        let x_prev = f64::from(CURVE_LUMA_KNOTS[knot - 1]);
        if y_f <= x_prev {
            0.0
        } else {
            (y_f - x_prev) / (x_k - x_prev)
        }
    } else {
        if knot + 1 == CURVE_KNOTS {
            return 0.0;
        }
        let x_next = f64::from(CURVE_LUMA_KNOTS[knot + 1]);
        if y_f >= x_next {
            0.0
        } else {
            (x_next - y_f) / (x_next - x_k)
        }
    }
}

fn solve_5x5(
    mut a: [[f64; CURVE_KNOTS]; CURVE_KNOTS],
    mut b: [f64; CURVE_KNOTS],
) -> Option<[f64; CURVE_KNOTS]> {
    for col in 0..CURVE_KNOTS {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, row_vals) in a.iter().enumerate().skip(col + 1) {
            let cand = row_vals[col].abs();
            if cand > best {
                best = cand;
                pivot = row;
            }
        }
        if !best.is_finite() || best < 1e-18 {
            return None;
        }

        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }

        let diag = a[col][col];
        for row in col + 1..CURVE_KNOTS {
            let factor = a[row][col] / diag;
            for k in col..CURVE_KNOTS {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; CURVE_KNOTS];
    for row in (0..CURVE_KNOTS).rev() {
        let mut rhs = b[row];
        for k in row + 1..CURVE_KNOTS {
            rhs -= a[row][k] * x[k];
        }
        let val = rhs / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }

    Some(x)
}

fn finalize_plane(stats: &PlaneStats, max_val: f64) -> DiffPlaneMeasurement {
    let inv_max_sq = 1.0 / (max_val * max_val);

    // 1. Pooled scalar sigma across all bins with count >= 2.
    let mut pooled_ss = 0.0f64;
    let mut pooled_dof = 0.0f64;
    for bin in &stats.bins {
        if bin.count >= 2 {
            let n = bin.count as f64;
            let ss = (bin.sum_sq as f64 - (bin.sum as f64).powi(2) / n).max(0.0);
            pooled_ss += ss;
            pooled_dof += n - 1.0;
        }
    }
    let frame_sigma = if pooled_dof > 0.0 {
        ((pooled_ss / pooled_dof) * inv_max_sq).max(0.0).sqrt()
    } else {
        0.0
    };

    // 2. 5-knot piecewise-linear WLS fit over bins with count >= MIN_BIN_PIXELS.
    let mut normal = [[0.0f64; CURVE_KNOTS]; CURVE_KNOTS];
    let mut rhs = [0.0f64; CURVE_KNOTS];
    let mut hat_weight = [0.0f64; CURVE_KNOTS];
    let mut core_count = [0u64; CURVE_KNOTS];
    let mut total_binned = 0u64;

    for (y_idx, bin) in stats.bins.iter().enumerate() {
        if bin.count < MIN_BIN_PIXELS {
            continue;
        }
        let n = bin.count as f64;
        total_binned += bin.count;

        let var_y = ((bin.sum_sq as f64 - (bin.sum as f64).powi(2) / n).max(0.0) / (n - 1.0)) * inv_max_sq;
        let c4 = 1.0 - 1.0 / (4.0 * (n - 1.0));
        let sigma_y = var_y.sqrt() / c4;

        let y_u8 = y_idx as u8;
        let mut phi = [0.0f64; CURVE_KNOTS];
        for (k, slot) in phi.iter_mut().enumerate() {
            let w = luma_hat(y_u8, k);
            *slot = w;
            hat_weight[k] += n * w;
            if w >= 0.25 {
                core_count[k] += bin.count;
            }
        }

        for j in 0..CURVE_KNOTS {
            if phi[j] == 0.0 {
                continue;
            }
            rhs[j] += n * phi[j] * sigma_y;
            for k in 0..CURVE_KNOTS {
                if phi[k] != 0.0 {
                    normal[j][k] += n * phi[j] * phi[k];
                }
            }
        }
    }

    // Minimal fixed rank-deficiency regularization: first-difference smoothness + weak flat anchor.
    for k in 0..CURVE_KNOTS - 1 {
        normal[k][k] += WLS_SMOOTH_PRIOR;
        normal[k + 1][k + 1] += WLS_SMOOTH_PRIOR;
        normal[k][k + 1] -= WLS_SMOOTH_PRIOR;
        normal[k + 1][k] -= WLS_SMOOTH_PRIOR;
    }
    for k in 0..CURVE_KNOTS {
        normal[k][k] += WLS_FLAT_RIDGE;
        rhs[k] += WLS_FLAT_RIDGE * frame_sigma;
    }

    let mut sigma_curve = solve_5x5(normal, rhs).unwrap_or([frame_sigma; CURVE_KNOTS]);
    for val in &mut sigma_curve {
        *val = val.max(0.0);
    }

    let mut populated = [false; CURVE_KNOTS];
    if total_binned > 0 {
        let total_f = total_binned as f64;
        for k in 0..CURVE_KNOTS {
            populated[k] = core_count[k] >= MIN_KNOT_PIXELS
                && (hat_weight[k] / total_f) >= MIN_KNOT_FRAC
                && sigma_curve[k].is_finite();
        }
    }

    // 3. Unbiased 46-lag autocovariance with automatic nonsmooth fallback.
    let chosen = if (stats.smooth.pixels as f64) >= MIN_AR_PIXELS {
        stats.smooth
    } else {
        let mut combined = stats.smooth;
        combined.merge(&stats.nonsmooth);
        combined
    };

    let autocov_pixels = chosen.pixels as f64;
    let mut autocov = [0.0f64; LAG_COUNT];
    if autocov_pixels >= MIN_AR_PIXELS {
        let mean_center = chosen.sum_center as f64 / autocov_pixels;
        for lag in 0..LAG_COUNT {
            let mean_nbr = chosen.sum_neighbor[lag] as f64 / autocov_pixels;
            let raw = chosen.lag_sum[lag] as f64 / autocov_pixels;
            autocov[lag] = (raw - mean_center * mean_nbr) * inv_max_sq;
        }
    }

    DiffPlaneMeasurement {
        frame_sigma,
        sigma_curve,
        populated,
        autocov,
        autocov_pixels,
    }
}
