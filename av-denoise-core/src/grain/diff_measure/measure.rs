use std::thread;

use anyhow::bail;

use super::{
    AutocovAccum,
    DIFF_SMOOTH_RANGE_8BIT,
    DiffBitDepth,
    DiffClipMargins,
    DiffFrameFormat,
    DiffFrameStats,
    DiffFrameView,
    LUMA_BAND_HIGH_8BIT,
    LUMA_BAND_LOW_8BIT,
    MAX_STRIP_THREADS,
    MIN_PARALLEL_CELL_ROWS,
};
use crate::grain::consts::{CELL, LAGS};

#[derive(Debug, Clone, Copy)]
pub(super) struct ClipBounds {
    pub(super) luma_lo: i32,
    pub(super) luma_hi: i32,
    pub(super) chroma_lo: i32,
    pub(super) chroma_hi: i32,
    pub(super) smooth_range: i32,
    pub(super) luma_band_sum_lo: i32,
    pub(super) luma_band_sum_hi: i32,
    pub(super) shift_to_8: u32,
}

impl ClipBounds {
    pub(super) fn new(format: DiffFrameFormat, margins: DiffClipMargins) -> Self {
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

/// Reusable per-worker scratch buffers for allocation-free direct-diff frame measurement.
#[derive(Debug, Default)]
pub struct DiffScratch {
    luma_summaries: Vec<CellSummary>,
    cb_summaries: Vec<CellSummary>,
    cr_summaries: Vec<CellSummary>,
}

#[inline]
pub(super) fn read_u16_le(bytes: &[u8], index: usize) -> i32 {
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

pub(super) fn validate_views(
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

pub(super) fn measure_diff_frame_with_scratch_inner(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    margins: DiffClipMargins,
    need_nonsmooth: [bool; 3],
    scratch: &mut DiffScratch,
) -> Result<DiffFrameStats, anyhow::Error> {
    validate_views(base, fgs, format)?;

    if format.width == 0 || format.height == 0 {
        return Ok(DiffFrameStats::default());
    }

    let bounds = ClipBounds::new(format, margins);
    let macro_rows = (format.height as usize).div_ceil(16);
    let stats = match format.depth {
        DiffBitDepth::Eight => process_strip_with_scratch::<ReaderU8>(
            base,
            fgs,
            format,
            bounds,
            0,
            macro_rows,
            need_nonsmooth,
            scratch,
        ),
        DiffBitDepth::Ten | DiffBitDepth::Twelve => process_strip_with_scratch::<ReaderU16Le>(
            base,
            fgs,
            format,
            bounds,
            0,
            macro_rows,
            need_nonsmooth,
            scratch,
        ),
    };

    Ok(stats)
}

pub(super) fn measure_diff_frame_inner(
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

fn process_strip<R: SampleReader>(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    bounds: ClipBounds,
    macro_start: usize,
    macro_end: usize,
    need_nonsmooth: [bool; 3],
) -> DiffFrameStats {
    let mut scratch = DiffScratch::default();
    process_strip_with_scratch::<R>(
        base,
        fgs,
        format,
        bounds,
        macro_start,
        macro_end,
        need_nonsmooth,
        &mut scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal strip worker reusing caller-owned summary scratch buffers"
)]
fn process_strip_with_scratch<R: SampleReader>(
    base: &DiffFrameView<'_>,
    fgs: &DiffFrameView<'_>,
    format: DiffFrameFormat,
    bounds: ClipBounds,
    macro_start: usize,
    macro_end: usize,
    need_nonsmooth: [bool; 3],
    scratch: &mut DiffScratch,
) -> DiffFrameStats {
    let mut stats = DiffFrameStats::default();
    if macro_start >= macro_end {
        return stats;
    }

    let w = format.width as usize;
    let h = format.height as usize;
    let y_row_start = macro_start * 16;
    let y_row_end = (macro_end * 16).min(h);

    // Luma 256-bin variance histogram over this strip's luma rows.
    for y in y_row_start..y_row_end {
        let row_off = y * w;
        for x in 0..w {
            let idx = row_off + x;
            let base_sample = R::read(base.y, idx);
            if base_sample >= bounds.luma_lo && base_sample <= bounds.luma_hi {
                let diff = i64::from(R::read(fgs.y, idx) - base_sample);
                let y_bin = ((base_sample >> bounds.shift_to_8) as usize).min(255);
                let bin = &mut stats.luma.bins[y_bin];
                bin.count += 1;
                bin.sum += diff;
                bin.sum_sq += diff * diff;
            }
        }
    }

    // Chroma 256-bin variance histograms indexed by AV1 §7.18.3.5 horizontal 2-pixel avg_luma.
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

    // Precompute thread-local luma 8x8 cell summaries covering this strip + 1 neighbor cell row
    //    (which also covers `ly in 2*cy..=2*cy+2` for every chroma cell row in this strip).
    let luma_cells_x = w / CELL as usize;
    let luma_cells_y = h / CELL as usize;
    let luma_cy_start = (2 * macro_start).min(luma_cells_y);
    let luma_cy_end = (2 * macro_end).min(luma_cells_y);
    let luma_summary_end = (2 * macro_end + 1).min(luma_cells_y);

    if luma_cells_x > 0 && luma_cy_start < luma_summary_end {
        build_cell_summaries_into::<R>(
            base.y,
            w,
            luma_cells_x,
            luma_cy_start,
            luma_summary_end,
            &mut scratch.luma_summaries,
        );
    } else {
        scratch.luma_summaries.clear();
    }
    let luma_summaries = &scratch.luma_summaries;

    // Luma interior 8x8 cell autocovariance.
    if luma_cells_x >= 3 && luma_cells_y >= 2 {
        let interior_end = luma_cy_end.min(luma_cells_y - 1);
        for cy in luma_cy_start..interior_end {
            let local_cy = cy - luma_cy_start;
            for cx in 1..luma_cells_x - 1 {
                let (halo_min, halo_max) = halo_min_max(luma_summaries, luma_cells_x, cx, local_cy);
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

    // Chroma interior 8x8 cell autocovariance (Cb and Cr independently).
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
                build_cell_summaries_into::<R>(
                    b_cb,
                    cw,
                    chroma_cells_x,
                    c_cy_start,
                    c_summary_end,
                    &mut scratch.cb_summaries,
                );
                build_cell_summaries_into::<R>(
                    b_cr,
                    cw,
                    chroma_cells_x,
                    c_cy_start,
                    c_summary_end,
                    &mut scratch.cr_summaries,
                );
                let cb_summaries = &scratch.cb_summaries;
                let cr_summaries = &scratch.cr_summaries;

                for cy in c_cy_start..interior_end {
                    let local_cy = cy - c_cy_start;
                    for cx in 1..chroma_cells_x - 1 {
                        let luma_smooth = if !luma_summaries.is_empty() {
                            chroma_luma_halo_range(
                                luma_summaries,
                                luma_cells_x,
                                luma_cy_start,
                                luma_summary_end,
                                cx,
                                cy,
                            ) <= bounds.smooth_range
                        } else {
                            false
                        };

                        let (cb_min, cb_max) = halo_min_max(cb_summaries, chroma_cells_x, cx, local_cy);
                        if cb_min >= bounds.chroma_lo && cb_max <= bounds.chroma_hi {
                            if luma_smooth {
                                accumulate_cell_autocov::<R>(b_cb, f_cb, cw, cx, cy, &mut stats.cb.smooth);
                            } else if need_nonsmooth[1] {
                                accumulate_cell_autocov::<R>(b_cb, f_cb, cw, cx, cy, &mut stats.cb.nonsmooth);
                            }
                        }

                        let (cr_min, cr_max) = halo_min_max(cr_summaries, chroma_cells_x, cx, local_cy);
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

fn build_cell_summaries_into<R: SampleReader>(
    plane: &[u8],
    width: usize,
    cells_x: usize,
    cy_start: usize,
    cy_end: usize,
    out: &mut Vec<CellSummary>,
) {
    let rows = cy_end - cy_start;
    let needed = rows * cells_x;
    out.clear();
    if out.capacity() < needed {
        out.reserve(needed - out.len());
    }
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
            out.push(CellSummary {
                min: min_v,
                max: max_v,
                sum: sum_v,
            });
        }
    }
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
