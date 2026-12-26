mod plan;
mod strength;

use std::collections::HashMap;
use std::ops::Range;

use self::plan::{
    borrow,
    frozen_group_seed,
    frozen_group_textures,
    piece_plan,
    pieces_of,
    seeded_entry,
    segment_chroma,
};
#[cfg(test)]
pub(crate) use self::strength::curve_median;
pub(crate) use self::strength::{
    apply_persistence_recovery,
    apply_removed_ceiling_chroma,
    apply_removed_ceiling_luma,
    chunk_luma_sigmas_with_calm,
    segment_lag1_persistence,
    segment_luma_strength_with_p1,
    slice_median,
    weighted_curve_median,
    weighted_median,
};
use super::chroma::{ChromaParts, ChromaScaling, ChromaTexture};
use super::chunk::{GrainChunk, RemovedSums, TableSums};
use super::consts::{
    AR_COEFFS,
    BUCKETS_PER_GROUP,
    CHROMA_PLANES,
    CURVE_KNOTS,
    DARK_SHADOW_MAX_ANCHOR,
    DARK_SHADOW_MAX_GROUP_HIGH_MULT,
    DARK_SHADOW_MIN_GROUP_STD,
    DARK_SHADOW_PEAK_RATIO,
    DARK_SHADOW_SNR_MAX_BITS,
    DRIFT,
    FADE_EXIT_SIGMA,
    FRAME_RECORD_LEN,
    LAG_COUNT,
    LAGS,
    LOW_CALM_SPATIAL_TOL,
    MIN_AR_PIXELS,
    MIN_LOW_CALM_SPLIT_SPATIAL_PIXELS,
    MIN_SPLIT_CALM,
    PERSIST_RECOVER_MAX_P1,
    SPATIAL_CONTAM_AR1_EXCESS,
    SPATIAL_CONTAM_AR1_MAX_RHO1,
    SPATIAL_CONTAM_PEAK_MIN,
    SPATIAL_CONTAM_PEAK_MULT,
    SPATIAL_CONTAM_PEAK_TEMP_MAX_RHO1,
    SPATIAL_CONTAM_RATIO,
    STRENGTH_GROUPS,
};
use super::fit::{
    bucket_edges,
    unbiased_autocov,
    unbiased_spatial_autocov_16,
    undo_mean_removal,
    undo_plane_removal_16,
    yule_walker_ridge,
};
use super::guard::{MAX_SPECTRUM_PEAK_RATIO, ReconciledAr, check_ar_spectrum, solve_safe_luma_ar};
use super::modes::GrainRun;
#[cfg(test)]
use super::repeat::CpuSeedScorer;
use super::repeat::{ChromaTemplateCache, SeedScorer, SeedScores};
use super::seeds::{FGSE_SEEDS, SeedSigmas};
use super::table::FitOptions;
use super::template::ChromaPlane;

/// The grain chunks of one scene, in frame order.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneGrain {
    /// The output index of the scene's first frame.
    pub first_frame: u64,
    /// The luma grain chunks in frame order.
    pub chunks: Vec<GrainChunk>,
    /// The chroma planes' grain chunks in frame order, empty when chroma is not measured.
    pub chroma_chunks: Vec<GrainChunk>,
}

/// A run of chunks in one scene with steady grain.
pub(crate) struct Segment {
    pub first_frame: u64,
    pub last_frame: u64,
    /// The indices of the scene's chunks the segment covers.
    pub chunks: Range<usize>,
    /// The temporal table statistics of every chunk in the segment, summed.
    pub table: TableSums,
    /// The `16x16` spatial AR table statistics of every chunk in the segment, summed.
    pub spatial_table: TableSums,
    /// The smooth-cell removed-grain bin sums of every chunk in the segment, summed.
    pub removed: RemovedSums,
    /// Positive luma frame sigmas collected from the segment's chunks.
    pub sigmas: Vec<f64>,
    /// Calm weights aligned with `sigmas`.
    pub calm_weights: Vec<f64>,
    /// Per-frame 5-knot luma curves collected from the segment's chunks.
    pub curves: Vec<[f64; CURVE_KNOTS]>,
    /// Calm weights aligned with `curves`.
    pub curve_calm_weights: Vec<f64>,
}

/// One table entry's parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedEntry {
    pub first_frame: u64,
    pub last_frame: u64,
    /// The seed the decoder draws every plane's grain template from.
    pub seed: u16,
    pub ar_coeffs: [i32; AR_COEFFS],
    pub ar_shift: u32,
    pub grain_scale_shift: u32,
    pub scaling_shift: u32,
    pub points: Vec<(u8, u8)>,
    /// The Cb and then the Cr plane, `None` when the entry has no chroma grain.
    pub chroma: Option<[PlaneEntry; CHROMA_PLANES]>,
}

/// One chroma plane's table values.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneEntry {
    pub ar_coeffs: [i32; AR_COEFFS],
    pub points: Vec<(u8, u8)>,
}

/// A segment's fitted texture.
#[derive(Debug, Clone, Copy)]
pub(super) struct Texture {
    /// The solved weights the table's weights are rounded from.
    table_weights: [f64; AR_COEFFS],
}

/// The texture band's lower edge, as a multiple of the median frame sigma.
pub(crate) const BAND_LOW: f64 = 0.5;
/// The texture band's upper edge, as a multiple of the median frame sigma.
pub(crate) const BAND_HIGH: f64 = 2.0;
/// The largest share of the floor taken out of a texture's zero lag.
pub(crate) const MAX_FLOOR_TAKEN: f64 = 0.95;

const LANE_LAG_01: usize = 1;
const LANE_LAG_10: usize = 13;
const _: () = assert!(LAGS[LANE_LAG_01].0 == 0 && LAGS[LANE_LAG_01].1 == 1);
const _: () = assert!(LAGS[LANE_LAG_10].0 == 1 && LAGS[LANE_LAG_10].1 == 0);

/// A segment's own measurements, either of which may be missing.
pub(super) struct Parts {
    pub(super) first_frame: u64,
    pub(super) last_frame: u64,
    pub(super) scene: usize,
    /// The segment's summed luma temporal table statistics.
    pub(super) table: TableSums,
    /// The segment's summed luma `16x16` spatial AR table statistics.
    pub(super) spatial_table: TableSums,
    /// The segment's median lag-1 luma persistence.
    pub(super) lag1_persistence: Option<f64>,
    /// Per-knot calm-weighted median luma curve (capped by removed grain), `None` when the segment
    /// has no positive sigma readings.
    pub(super) strength: Option<[f64; CURVE_KNOTS]>,
    pub(super) texture: Option<Texture>,
    /// The Cb and then the Cr plane's own measurements, all missing when chroma is off.
    pub(super) chroma: [ChromaParts; CHROMA_PLANES],
}

/// A frozen `(run_id, scene)` group's textures, pooled over every segment of that scene in the run.
///
/// A plane is `None` only when neither the scene, the enclosing run, nor any donor has a texture
/// for it. `reconciled` holds the single shared `(ar_coeffs, ar_shift, grain_scale_shift)`
/// reconciled against the elementwise max target curve across all segments of that scene in the
/// run.
pub(super) struct RunTexture {
    pub(super) luma: Option<Texture>,
    /// The Cb and then the Cr plane's pooled texture.
    pub(super) chroma: [Option<ChromaTexture>; CHROMA_PLANES],
    /// Reconciled AR weights and `grain_scale_shift` shared by every segment in this frozen scene.
    reconciled: Option<ReconciledAr>,
}

/// Run-wide pooled textures used only as fallback when a scene inside a frozen run lacks pixels.
pub(super) struct RunPooledTextures {
    pub(super) luma: Option<Texture>,
    pub(super) chroma: [Option<ChromaTexture>; CHROMA_PLANES],
}

/// The frames of one part that lie in one run.
pub(super) struct Piece {
    pub(super) first_frame: u64,
    pub(super) last_frame: u64,
    /// The position of the frozen run the piece lies in, `None` for fresh frames.
    pub(super) frozen_run: Option<usize>,
}

/// One part's table values that hold for every seed.
pub(crate) struct EntryPlan {
    ar_coeffs: [i32; AR_COEFFS],
    pub(super) ar_shift: u32,
    pub(super) grain_scale_shift: u32,
    /// True when luma has no measured strength target (chroma-only entry).
    luma_absent: bool,
    /// Luma's whole-field strength targets, as `(luma, sigma)` with sigma in normalised units.
    targets: Vec<(u8, f64)>,
    /// The Cb and then the Cr plane, each `None` when that plane has no chroma grain.
    chroma: [Option<ChromaScaling>; CHROMA_PLANES],
}

/// Splits a scene into segments, closing one when a calm chunk's grain drifts past [DRIFT] or
/// when a low-calm chunk's drift is symmetrically corroborated by smooth-cell `SPAT(16x16)` and
/// either sustained into the next chunk or exiting a dark fade-in.
pub(crate) fn segment_scene(scene: &SceneGrain) -> Vec<Segment> {
    let edges = bucket_edges();
    let mut segments: Vec<Segment> = Vec::new();
    let mut next_frame = scene.first_frame;

    for (index, chunk) in scene.chunks.iter().enumerate() {
        let chunk_first = next_frame;
        let chunk_last = chunk_first + chunk.frames as u64 - 1;
        next_frame = chunk_last + 1;

        let table = chunk.summed_table();
        let spatial_table = chunk.summed_spatial_table();
        let removed = chunk.summed_removed();
        let chunk_calm = chunk.frame_calm_weights();
        let chunk_mean_calm = if chunk_calm.is_empty() {
            1.0
        } else {
            chunk_calm.iter().sum::<f64>() / chunk_calm.len() as f64
        };
        let (sigmas, calm_weights, curves, curve_calm_weights) = chunk_luma_sigmas_with_calm(chunk);
        let starts_new = match segments.last() {
            None => true,
            Some(open) => {
                let has_drifted = drifted(&open.sigmas, &open.calm_weights, &sigmas, &calm_weights);
                has_drifted
                    && (chunk_mean_calm >= MIN_SPLIT_CALM
                        || can_split_low_calm(
                            open,
                            scene,
                            index,
                            &sigmas,
                            &calm_weights,
                            &spatial_table,
                            &edges,
                        ))
            },
        };

        if starts_new {
            segments.push(Segment {
                first_frame: chunk_first,
                last_frame: chunk_last,
                chunks: index..index + 1,
                table,
                spatial_table,
                removed,
                sigmas,
                calm_weights,
                curves,
                curve_calm_weights,
            });
            continue;
        }

        let open = segments.last_mut().expect("a segment is open");
        open.last_frame = chunk_last;
        open.chunks.end = index + 1;
        open.table.add(&table);
        open.spatial_table.add(&spatial_table);
        open.removed.add(&removed);
        open.sigmas.extend(sigmas);
        open.calm_weights.extend(calm_weights);
        open.curves.extend(curves);
        open.curve_calm_weights.extend(curve_calm_weights);
    }

    segments
}

fn can_split_low_calm(
    open: &Segment,
    scene: &SceneGrain,
    index: usize,
    sigmas: &[f64],
    calm_weights: &[f64],
    spatial_table: &TableSums,
    edges: &[f32],
) -> bool {
    let (Some(open_med), Some(chunk_med)) = (
        weighted_median(&open.sigmas, &open.calm_weights),
        weighted_median(sigmas, calm_weights),
    ) else {
        return false;
    };

    let Some(spatial_anchor) = anchor_std_of_min(spatial_table, edges, MIN_LOW_CALM_SPLIT_SPATIAL_PIXELS)
    else {
        return false;
    };

    let upward = chunk_med > open_med;
    let corroborated = if upward {
        chunk_med <= LOW_CALM_SPATIAL_TOL * spatial_anchor && spatial_anchor > DRIFT * open_med
    } else {
        spatial_anchor <= LOW_CALM_SPATIAL_TOL * chunk_med && spatial_anchor < open_med / DRIFT
    };

    if !corroborated {
        return false;
    }

    if open_med < FADE_EXIT_SIGMA {
        return true;
    }

    let Some(next_chunk) = scene.chunks.get(index + 1) else {
        return false;
    };
    let (next_sigmas, next_weights, _, _) = chunk_luma_sigmas_with_calm(next_chunk);
    let Some(next_med) = weighted_median(&next_sigmas, &next_weights) else {
        return false;
    };

    if upward {
        next_med > DRIFT * open_med
    } else {
        next_med < open_med / DRIFT
    }
}

fn drifted(open_sigmas: &[f64], open_weights: &[f64], chunk_sigmas: &[f64], chunk_weights: &[f64]) -> bool {
    let open_median = weighted_median(open_sigmas, open_weights);
    let chunk_median = weighted_median(chunk_sigmas, chunk_weights);
    let (Some(open_median), Some(chunk_median)) = (open_median, chunk_median) else {
        return false;
    };

    let ratio = chunk_median / open_median;
    !(1.0 / DRIFT..=DRIFT).contains(&ratio)
}

fn unbiased_autocov_peak_ratio(cov: &[f64; LAG_COUNT]) -> Option<f64> {
    let mut rec = [0.0_f64; LAG_COUNT + 1];
    rec[..LAG_COUNT].copy_from_slice(cov);
    rec[LAG_COUNT] = 1.0;

    let weights = yule_walker_ridge(&rec, 0.0).or_else(|| yule_walker_ridge(&rec, 1e-3))?;
    let report = check_ar_spectrum(&weights);
    (report.min_denom > 0.0 && report.peak_ratio.is_finite()).then_some(report.peak_ratio)
}

/// Returns whether `spatial` (`SPAT(16x16)`) should be preferred over `temporal` (`TEMP(8x8)`).
///
/// Compares `TEMP(8x8)` and `SPAT(16x16)` strictly on matched pixel-weighted [pooled_record].
/// Prefers `SPAT(16x16)` whenever it meets [MIN_AR_PIXELS] unless `TEMP(8x8)` also meets
/// [MIN_AR_PIXELS] and indicates artwork or shading contamination in `SPAT(16x16)` via scalar
/// variance inflation or non-AR(1) DC-pole spectral excess on low-correlation `TEMP`.
pub(crate) fn prefer_spatial_ar(
    temporal: &TableSums,
    spatial: &TableSums,
    lag1_persistence: Option<f64>,
    edges: &[f32],
) -> bool {
    let Some(spatial_anchor) = anchor_std_of(spatial, edges) else {
        return false;
    };
    let Some(temporal_anchor) = anchor_std_of(temporal, edges) else {
        return true;
    };

    let p1 = lag1_persistence
        .filter(|value| value.is_finite())
        .unwrap_or(0.0)
        .clamp(0.0, PERSIST_RECOVER_MAX_P1);
    let debiased_temporal = temporal_anchor / (1.0 - p1).sqrt();
    if spatial_anchor > SPATIAL_CONTAM_RATIO * debiased_temporal {
        return false;
    }

    let Some(spat_rec) = pooled_record(spatial, edges) else {
        return false;
    };
    let Some(temp_rec) = pooled_record(temporal, edges) else {
        return true;
    };

    let Some(spat_cov) = unbiased_spatial_autocov_16(&spat_rec) else {
        return false;
    };
    let Some(temp_cov) = unbiased_autocov(&temp_rec) else {
        return true;
    };

    let rho1_temp = 0.5 * (temp_cov[LANE_LAG_01] + temp_cov[LANE_LAG_10]) / temp_cov[0];
    let rho1_spat = 0.5 * (spat_cov[LANE_LAG_01] + spat_cov[LANE_LAG_10]) / spat_cov[0];
    if !rho1_temp.is_finite() || !rho1_spat.is_finite() {
        return rho1_spat.is_finite();
    }

    if rho1_temp < SPATIAL_CONTAM_PEAK_TEMP_MAX_RHO1
        && let Some(peak_temp) = unbiased_autocov_peak_ratio(&temp_cov)
    {
        let rho1_pos = rho1_spat.clamp(0.0, SPATIAL_CONTAM_AR1_MAX_RHO1);
        let ar1_1d_ratio = (1.0 + rho1_pos) / (1.0 - rho1_pos);
        let expected_ar1_peak = ar1_1d_ratio * ar1_1d_ratio;

        match unbiased_autocov_peak_ratio(&spat_cov) {
            Some(peak_spat)
                if peak_spat > SPATIAL_CONTAM_PEAK_MULT * peak_temp
                    && (peak_spat > MAX_SPECTRUM_PEAK_RATIO
                        || (peak_spat > SPATIAL_CONTAM_PEAK_MIN
                            && peak_spat > SPATIAL_CONTAM_AR1_EXCESS * expected_ar1_peak)) =>
            {
                return false;
            },
            None => return false,
            _ => {},
        }
    }

    true
}

/// Returns whether `spatial` should be preferred over `temporal` on a fresh segment.
pub(crate) fn fresh_prefer_spatial(
    temporal: &TableSums,
    spatial: &TableSums,
    lag1_persistence: Option<f64>,
    edges: &[f32],
) -> bool {
    prefer_spatial_ar(temporal, spatial, lag1_persistence, edges)
}

/// Returns the segment's midtone/highlight peak sigma (`max(k1, k2, k3)`) when `bit_depth <= 8`,
/// enabling SNR-weighted AR pooling on dark-shadow-dominated 8-bit scenes.
pub(crate) fn luma_ar_snr_hint(strength: Option<&[f64; CURVE_KNOTS]>, bit_depth: Option<u32>) -> Option<f64> {
    if !bit_depth.is_some_and(|bits| bits <= DARK_SHADOW_SNR_MAX_BITS) {
        return None;
    }

    let curve = strength?;
    let peak = curve[1].max(curve[2]).max(curve[3]);
    (peak.is_finite() && peak > DARK_SHADOW_MIN_GROUP_STD).then_some(peak)
}

/// Solves luma AR weights for a fresh segment, preferring `SPAT(16x16)` when uncontaminated.
pub(crate) fn solve_luma_weights_for_fresh(
    temporal: &TableSums,
    spatial: &TableSums,
    lag1_persistence: Option<f64>,
    edges: &[f32],
    fine_noise: f64,
    snr_hint: Option<f64>,
) -> Option<[f64; AR_COEFFS]> {
    let prefer_spatial = prefer_spatial_ar(temporal, spatial, lag1_persistence, edges);
    solve_luma_weights_with_source(temporal, spatial, prefer_spatial, edges, fine_noise, snr_hint)
}

/// Solves luma AR weights from either `spatial` (`16x16` plane-detrended) or `temporal` (`8x8`
/// mean-removed) autocovariance tables, preferring `spatial` when `prefer_spatial` is true and
/// falling back to the other source on `None`.
pub(crate) fn solve_luma_weights_with_source(
    temporal: &TableSums,
    spatial: &TableSums,
    prefer_spatial: bool,
    edges: &[f32],
    fine_noise: f64,
    snr_hint: Option<f64>,
) -> Option<[f64; AR_COEFFS]> {
    let solve_spatial = || {
        let record = pooled_record_for_ar(spatial, edges, snr_hint)?;
        let corrected = undo_plane_removal_16(&record);
        solve_safe_luma_ar(&corrected, fine_noise)
    };
    let solve_temporal = || {
        let record = pooled_record_for_ar(temporal, edges, snr_hint)?;
        let corrected = undo_mean_removal(&record);
        solve_safe_luma_ar(&corrected, fine_noise)
    };

    if prefer_spatial {
        solve_spatial().or_else(solve_temporal)
    } else {
        solve_temporal().or_else(solve_spatial)
    }
}

/// Dual-source wrapper returning a [Texture] for `segment/plan.rs`.
pub(super) fn solve_texture_with_source(
    temporal: &TableSums,
    spatial: &TableSums,
    prefer_spatial: bool,
    edges: &[f32],
    fine_noise: f64,
    snr_hint: Option<f64>,
) -> Option<Texture> {
    let table_weights =
        solve_luma_weights_with_source(temporal, spatial, prefer_spatial, edges, fine_noise, snr_hint)?;
    Some(Texture { table_weights })
}

/// Pixel-weighted median std interpolated in log-std directly from `stats`'s group pixel counts.
///
/// Returns `None` when total accepted pixels are below [MIN_AR_PIXELS].
pub(crate) fn anchor_std_of(stats: &TableSums, edges: &[f32]) -> Option<f64> {
    anchor_std_of_min(stats, edges, MIN_AR_PIXELS)
}

/// Pixel-weighted median std interpolated in log-std directly from `stats`'s group pixel counts,
/// returning `None` when total accepted pixels are below `min_pixels`.
pub(crate) fn anchor_std_of_min(stats: &TableSums, edges: &[f32], min_pixels: f64) -> Option<f64> {
    let total: f64 = stats
        .pixels
        .iter()
        .copied()
        .filter(|pixels| pixels.is_finite() && *pixels > 0.0)
        .sum();
    if total < min_pixels {
        return None;
    }

    let half = 0.5 * total;
    let mut cumulative = 0.0;
    for group in 0..STRENGTH_GROUPS {
        let pixels = stats.pixels[group];
        if !pixels.is_finite() || pixels <= 0.0 {
            continue;
        }

        let prev = cumulative;
        cumulative += pixels;
        if cumulative >= half {
            let frac = ((half - prev) / pixels).clamp(0.0, 1.0);
            let lo = f64::from(edges[group * BUCKETS_PER_GROUP]);
            let hi = f64::from(edges[(group + 1) * BUCKETS_PER_GROUP]);
            if lo > 0.0 && hi > lo {
                return Some(lo * (hi / lo).powf(frac));
            }

            return Some(lo + (hi - lo) * frac);
        }
    }

    None
}

/// The summed lag record of the strength groups near the accepted cells' own median std.
///
/// A group joins when its std range overlaps the band between [BAND_LOW] and [BAND_HIGH] times the
/// histogram anchor from [anchor_std_of], so blocks far from the typical grain strength never shape
/// the texture. `None` when the pooled groups cover fewer than [MIN_AR_PIXELS] pixels.
pub(crate) fn pooled_record(stats: &TableSums, edges: &[f32]) -> Option<Vec<f64>> {
    let anchor = anchor_std_of(stats, edges)?;
    if !anchor.is_finite() || anchor <= 0.0 {
        return None;
    }

    pooled_record_around_anchor(stats, edges, BAND_LOW * anchor, BAND_HIGH * anchor)
}

/// Sums autocovariance groups for AR fitting, applying linear-SNR-weighted (`pixels * group_mid`)
/// higher-SNR pooling when `snr_hint` indicates an 8-bit dark-shadow-dominated scene whose
/// pixel-weighted anchor is quantization-diluted relative to its midtone/highlight grain.
///
/// Falls back cleanly to standard [pooled_record] whenever the scene is not diluted or the
/// higher-SNR band contains fewer than [MIN_AR_PIXELS] pixels.
pub(crate) fn pooled_record_for_ar(
    stats: &TableSums,
    edges: &[f32],
    snr_hint: Option<f64>,
) -> Option<Vec<f64>> {
    let pixel_anchor = anchor_std_of(stats, edges)?;
    if !pixel_anchor.is_finite() || pixel_anchor <= 0.0 {
        return None;
    }

    if let Some(curve_peak) = snr_hint
        && curve_peak.is_finite()
        && pixel_anchor < DARK_SHADOW_MAX_ANCHOR
        && curve_peak >= DARK_SHADOW_PEAK_RATIO * pixel_anchor
        && let Some(snr_record) = pooled_record_high_snr(stats, edges, pixel_anchor, curve_peak)
    {
        return Some(snr_record);
    }

    pooled_record_around_anchor(stats, edges, BAND_LOW * pixel_anchor, BAND_HIGH * pixel_anchor)
}

fn pooled_record_high_snr(
    stats: &TableSums,
    edges: &[f32],
    pixel_anchor: f64,
    curve_peak: f64,
) -> Option<Vec<f64>> {
    let shadow_floor = DARK_SHADOW_MIN_GROUP_STD.max(pixel_anchor);
    if curve_peak < shadow_floor {
        return None;
    }

    let max_group_high = DARK_SHADOW_MAX_GROUP_HIGH_MULT * curve_peak;
    let mut total_weight = 0.0_f64;
    let mut eligible_pixels = 0.0_f64;
    let mut group_weights = [0.0_f64; STRENGTH_GROUPS];

    for group in 0..STRENGTH_GROUPS {
        let group_low = f64::from(edges[group * BUCKETS_PER_GROUP]);
        let group_high = f64::from(edges[(group + 1) * BUCKETS_PER_GROUP]);
        if group_low < shadow_floor || group_high > max_group_high {
            continue;
        }
        let pixels = stats.pixels[group];
        let lag0 = stats.group_autocov(group)[0];
        if !pixels.is_finite() || pixels <= 0.0 || !lag0.is_finite() || lag0 <= 0.0 {
            continue;
        }
        let group_mid = (group_low * group_high).sqrt();
        let weight = pixels * group_mid;
        group_weights[group] = weight;
        total_weight += weight;
        eligible_pixels += pixels;
    }

    if eligible_pixels < MIN_AR_PIXELS || total_weight <= 0.0 {
        return None;
    }

    let half = 0.5 * total_weight;
    let mut cumulative = 0.0_f64;
    let mut snr_anchor = None;
    for group in 0..STRENGTH_GROUPS {
        let weight = group_weights[group];
        if weight <= 0.0 {
            continue;
        }
        let prev = cumulative;
        cumulative += weight;
        if cumulative >= half {
            let frac = ((half - prev) / weight).clamp(0.0, 1.0);
            let lo = f64::from(edges[group * BUCKETS_PER_GROUP]);
            let hi = f64::from(edges[(group + 1) * BUCKETS_PER_GROUP]);
            let interp = if lo > 0.0 && hi > lo {
                lo * (hi / lo).powf(frac)
            } else {
                lo + (hi - lo) * frac
            };
            snr_anchor = Some(interp.clamp(shadow_floor, curve_peak));
            break;
        }
    }

    let anchor = snr_anchor?;
    let band_low = BAND_LOW * anchor;
    let band_high = BAND_HIGH * anchor;

    let mut record = vec![0.0_f64; LAG_COUNT + 1];
    for group in 0..STRENGTH_GROUPS {
        if group_weights[group] <= 0.0 {
            continue;
        }
        let group_low = f64::from(edges[group * BUCKETS_PER_GROUP]);
        let group_high = f64::from(edges[(group + 1) * BUCKETS_PER_GROUP]);
        if group_high < band_low || group_low > band_high {
            continue;
        }

        for (sum, &extra) in record.iter_mut().zip(stats.group_autocov(group)) {
            *sum += extra;
        }
        record[LAG_COUNT] += stats.pixels[group];
    }

    if record[LAG_COUNT] < MIN_AR_PIXELS {
        return None;
    }

    Some(record)
}

fn pooled_record_around_anchor(
    stats: &TableSums,
    edges: &[f32],
    band_low: f64,
    band_high: f64,
) -> Option<Vec<f64>> {
    let mut record = vec![0.0f64; LAG_COUNT + 1];

    for group in 0..STRENGTH_GROUPS {
        let group_low = f64::from(edges[group * BUCKETS_PER_GROUP]);
        let group_high = f64::from(edges[(group + 1) * BUCKETS_PER_GROUP]);
        if group_high < band_low || group_low > band_high {
            continue;
        }
        let pixels = stats.pixels[group];
        if !pixels.is_finite() || pixels <= 0.0 {
            continue;
        }

        for (sum, &extra) in record.iter_mut().zip(stats.group_autocov(group)) {
            *sum += extra;
        }

        record[LAG_COUNT] += pixels;
    }

    if record[LAG_COUNT] < MIN_AR_PIXELS {
        return None;
    }

    Some(record)
}

/// Takes `fine_noise` times the floor's share of the zero lag off a corrected record.
pub(crate) fn take_out_fine_noise(corrected: &mut [f64], floor: f64, fine_noise: f64) {
    // At most [MAX_FLOOR_TAKEN] of the floor comes out, so the reduced system stays well conditioned.
    let share = fine_noise.min(MAX_FLOOR_TAKEN) * floor;
    corrected[0] -= share * corrected[0];
}

/// Fits every scene's segments, borrowing missing strength or texture, and drops what has no donor.
///
/// Each segment is cut at the edges of `runs`, which cover every frame of every scene's chunks. A
/// fresh frame gets its own entry and a vetted seed. A frozen run holds one seed and one texture
/// per plane, with one entry per segment.
#[cfg(test)]
pub(crate) fn fit_scenes(
    scenes: &[&SceneGrain],
    options: &FitOptions,
    runs: &[GrainRun],
) -> Vec<FittedEntry> {
    let mut sigmas = SeedSigmas::new();
    let mut scorer = CpuSeedScorer;

    fit_scenes_with_scorer(scenes, options, runs, &mut sigmas, &mut scorer)
        .expect("CPU seed scoring is infallible")
}

/// Fits as [fit_scenes] does, reading each seed's template strength through `sigmas`.
#[cfg(test)]
pub(crate) fn fit_scenes_with(
    scenes: &[&SceneGrain],
    options: &FitOptions,
    runs: &[GrainRun],
    sigmas: &mut SeedSigmas,
) -> Vec<FittedEntry> {
    let mut scorer = CpuSeedScorer;

    fit_scenes_with_scorer(scenes, options, runs, sigmas, &mut scorer)
        .expect("CPU seed scoring is infallible")
}

/// Fits every scene's segments using `scorer` for 512x512 FFT seed vetting and `sigmas` for
/// template-std caching.
pub(crate) fn fit_scenes_with_scorer(
    scenes: &[&SceneGrain],
    options: &FitOptions,
    runs: &[GrainRun],
    sigmas: &mut SeedSigmas,
    scorer: &mut dyn SeedScorer,
) -> Result<Vec<FittedEntry>, anyhow::Error> {
    let edges = bucket_edges();
    let parts = parts_of(scenes, options, &edges);
    let frozen_textures = frozen_group_textures(&parts, runs, options, &edges);

    let mut scores = SeedScores::new();
    let mut chroma_cache = ChromaTemplateCache::new();
    let mut frozen_seeds: HashMap<(usize, usize), u16> = HashMap::new();
    let mut taken = Vec::new();
    let mut last_frozen_seed = None;
    let mut entries = Vec::new();
    for index in 0..parts.len() {
        let strength = borrow(&parts, index, |part| part.strength);
        let has_chroma_target = options.chroma
            && (borrow(&parts, index, |part| part.chroma[0].target).is_some()
                || borrow(&parts, index, |part| part.chroma[1].target).is_some());
        if strength.is_none() && !has_chroma_target {
            continue;
        }

        let part = &parts[index];
        let pieces = pieces_of(part.first_frame, part.last_frame, runs);
        for piece in pieces {
            let group_key = piece.frozen_run.map(|run| (run, part.scene));
            let run_texture = group_key.and_then(|key| frozen_textures.get(&key));
            let plan = piece_plan(&parts, index, strength.as_ref(), run_texture, options);
            let Some(plan) = plan else {
                continue;
            };

            let chroma_mask = plan_chroma_pass_mask(&plan, &mut chroma_cache);
            let chroma_slice = chroma_mask.as_ref().map(|mask| mask.as_slice());
            match group_key {
                Some(key) => {
                    let seed = frozen_group_seed(
                        &mut frozen_seeds,
                        key,
                        &plan,
                        &mut taken,
                        &mut last_frozen_seed,
                        chroma_slice,
                        &mut scores,
                        scorer,
                    )?;
                    let entry = seeded_entry(&plan, piece.first_frame, piece.last_frame, seed, sigmas);
                    entries.push(entry);
                },
                None => {
                    let pool = scores.vetted_fresh_pool(
                        &plan.ar_coeffs,
                        plan.ar_shift,
                        plan.grain_scale_shift,
                        chroma_slice,
                        scorer,
                    )?;
                    for frame in piece.first_frame..=piece.last_frame {
                        let seed = pool[(frame as usize) % pool.len()];
                        let entry = seeded_entry(&plan, frame, frame, seed, sigmas);
                        entries.push(entry);
                    }
                },
            }
        }
    }

    Ok(entries)
}

fn plan_chroma_pass_mask(
    plan: &EntryPlan,
    chroma_cache: &mut ChromaTemplateCache,
) -> Option<[bool; FGSE_SEEDS.len()]> {
    let planes = [ChromaPlane::Cb, ChromaPlane::Cr];
    let mut combined: Option<[bool; FGSE_SEEDS.len()]> = None;

    for (slot, plane) in planes.iter().enumerate() {
        let Some(scaling) = plan.chroma[slot].as_ref() else {
            continue;
        };
        let mask = *chroma_cache.pass_mask(scaling.coeffs(), plan.ar_shift, plan.grain_scale_shift, *plane);
        combined = Some(match combined {
            Some(mut current) => {
                for (dst, src) in current.iter_mut().zip(mask.iter()) {
                    *dst = *dst && *src;
                }

                current
            },
            None => mask,
        });
    }

    combined
}

/// Every scene's segments with their own measurements, in frame order.
fn parts_of(scenes: &[&SceneGrain], options: &FitOptions, edges: &[f32]) -> Vec<Parts> {
    let mut parts = Vec::new();
    for (scene_index, scene) in scenes.iter().enumerate() {
        for segment in segment_scene(scene) {
            let p1 = segment_lag1_persistence(&scene.chunks[segment.chunks.clone()], FRAME_RECORD_LEN, 0);
            let strength = segment_luma_strength_with_p1(&segment, p1, edges);
            let snr_hint = luma_ar_snr_hint(strength.as_ref(), options.bit_depth);
            let texture = solve_luma_weights_for_fresh(
                &segment.table,
                &segment.spatial_table,
                p1,
                edges,
                options.fine_noise,
                snr_hint,
            )
            .map(|table_weights| Texture { table_weights });
            let chroma = if options.chroma {
                segment_chroma(scene, &segment, edges)
            } else {
                Default::default()
            };

            parts.push(Parts {
                first_frame: segment.first_frame,
                last_frame: segment.last_frame,
                scene: scene_index,
                table: segment.table,
                spatial_table: segment.spatial_table,
                lag1_persistence: p1,
                strength,
                texture,
                chroma,
            });
        }
    }

    parts
}
