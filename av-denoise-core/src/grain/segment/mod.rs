mod plan;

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
use super::chroma::{ChromaParts, ChromaScaling, ChromaTexture};
use super::chunk::{GrainChunk, RemovedSums, TableSums};
use super::consts::{
    AR_COEFFS,
    BUCKETS_PER_GROUP,
    CHROMA_PLANES,
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
    DRIFT,
    LAG_COUNT,
    LUMA_SIGMA_LEN,
    MIN_AR_PIXELS,
    MIN_FRAME_CALM_WEIGHT,
    MIN_REMOVED_BIN_PIXELS,
    MIN_REMOVED_KNOT_PIXELS,
    MIN_SPLIT_CALM,
    REMOVED_BINS,
    REMOVED_CEILING_KAPPA,
    STRENGTH_GROUPS,
};
use super::curve_guard::guard_leveraged_curve;
use super::fit::{bucket_edges, undo_mean_removal, undo_plane_removal_16};
use super::guard::{ReconciledAr, solve_safe_luma_ar};
use super::modes::GrainRun;
#[cfg(test)]
use super::repeat::CpuSeedScorer;
use super::repeat::{ChromaTemplateCache, SeedScorer, SeedScores};
use super::seeds::{FGSE_SEEDS, SeedSigmas};
use super::table::FitOptions;
use super::template::{ChromaPlane, median_of};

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

/// A segment's own measurements, either of which may be missing.
pub(super) struct Parts {
    pub(super) first_frame: u64,
    pub(super) last_frame: u64,
    pub(super) scene: usize,
    /// The segment's summed luma temporal table statistics.
    pub(super) table: TableSums,
    /// The segment's summed luma `16x16` spatial AR table statistics.
    pub(super) spatial_table: TableSums,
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

/// Extracts positive luma frame sigmas, 5-knot curves, and aligned calm weights from one luma
/// chunk.
pub(crate) fn chunk_luma_sigmas_with_calm(
    chunk: &GrainChunk,
) -> (Vec<f64>, Vec<f64>, Vec<[f64; CURVE_KNOTS]>, Vec<f64>) {
    let mut sigmas = Vec::new();
    let mut sigma_weights = Vec::new();
    let mut curves = Vec::new();
    let mut curve_weights = Vec::new();
    let calm = chunk.frame_calm_weights();
    let (frames, _) = chunk.frame_sigma.as_chunks::<LUMA_SIGMA_LEN>();
    for (frame_index, frame) in frames.iter().enumerate() {
        let weight = calm.get(frame_index).copied().unwrap_or(1.0);
        let sigma = f64::from(frame[0]);
        let mut curve = [0.0_f64; CURVE_KNOTS];
        for (slot, &value) in curve.iter_mut().zip(&frame[1..]) {
            *slot = f64::from(value);
        }

        let sigma_positive = sigma.is_finite() && sigma > 0.0;
        let curve_positive =
            curve.iter().all(|value| value.is_finite()) && curve.iter().any(|&value| value > 0.0);
        if sigma_positive {
            sigmas.push(sigma);
            sigma_weights.push(weight);
        }

        if sigma_positive || curve_positive {
            curves.push(curve);
            curve_weights.push(weight);
        }
    }

    (sigmas, sigma_weights, curves, curve_weights)
}

/// Weighted median of `values` using per-entry `weights` clamped to `MIN_FRAME_CALM_WEIGHT..=1.0`.
pub(crate) fn weighted_median(values: &[f64], weights: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let raw_weight = weights.get(index).copied().unwrap_or(1.0);
            let weight = if raw_weight.is_finite() {
                raw_weight.clamp(MIN_FRAME_CALM_WEIGHT, 1.0)
            } else {
                1.0
            };
            (value, weight)
        })
        .collect();
    pairs.sort_by(|left, right| left.0.total_cmp(&right.0));

    let total_weight: f64 = pairs.iter().map(|&(_, weight)| weight).sum();
    let half = 0.5 * total_weight;
    let tie_eps = 1.0e-12 * total_weight;
    let mut cumulative = 0.0;
    for (index, &(value, weight)) in pairs.iter().enumerate() {
        cumulative += weight;
        if (cumulative - half).abs() <= tie_eps {
            if let Some(&(next_value, _)) = pairs.get(index + 1) {
                return Some(0.5 * (value + next_value));
            }
            return Some(value);
        }
        if cumulative > half {
            return Some(value);
        }
    }

    pairs.last().map(|&(value, _)| value)
}

/// Per-knot calm-weighted median of `curves`, followed by [guard_leveraged_curve] as a harmless
/// safeguard for legacy `.avds` v2.0 files.
pub(crate) fn weighted_curve_median(
    curves: &[[f64; CURVE_KNOTS]],
    curve_weights: &[f64],
    sigmas: &[f64],
    sigma_weights: &[f64],
) -> Option<[f64; CURVE_KNOTS]> {
    if curves.is_empty() {
        return None;
    }

    let mut result = [0.0_f64; CURVE_KNOTS];
    let mut scratch = Vec::with_capacity(curves.len());
    for (knot, slot) in result.iter_mut().enumerate() {
        scratch.clear();
        for curve in curves {
            scratch.push(curve[knot]);
        }
        *slot = weighted_median(&scratch, curve_weights)?;
    }

    let frame_sigma = weighted_median(sigmas, sigma_weights);
    Some(guard_leveraged_curve(result, frame_sigma))
}

/// Tent weight in `0.0..=1.0` of 8-bit luma `luma_code` at knot `knot` of [CURVE_LUMA_KNOTS].
fn knot_weight(luma_code: f64, knot: usize) -> f64 {
    let center = f64::from(CURVE_LUMA_KNOTS[knot]);
    if luma_code <= center {
        if knot == 0 {
            return 1.0;
        }
        let left = f64::from(CURVE_LUMA_KNOTS[knot - 1]);
        ((luma_code - left) / (center - left)).clamp(0.0, 1.0)
    } else {
        if knot + 1 >= CURVE_KNOTS {
            return 1.0;
        }
        let right = f64::from(CURVE_LUMA_KNOTS[knot + 1]);
        ((right - luma_code) / (right - center)).clamp(0.0, 1.0)
    }
}

/// Caps each luma curve knot by `REMOVED_CEILING_KAPPA` times the smooth-cell removed-grain std
/// whenever supporting luma bins meet the pixel floors.
pub(crate) fn apply_removed_ceiling_luma(
    mut curve: [f64; CURVE_KNOTS],
    removed: &RemovedSums,
) -> [f64; CURVE_KNOTS] {
    for (knot, slot) in curve.iter_mut().enumerate() {
        let mut total_count = 0.0;
        let mut weighted_var = 0.0;
        for bin in 0..REMOVED_BINS {
            let luma_center = (bin as f64 + 0.5) * 255.0 / REMOVED_BINS as f64;
            if knot_weight(luma_center, knot) < 0.25 {
                continue;
            }
            let count = removed.count[bin];
            if !count.is_finite() || count < MIN_REMOVED_BIN_PIXELS {
                continue;
            }
            let sum = removed.sum[bin];
            let sum_sq = removed.sum_sq[bin];
            let variance = ((sum_sq - sum * sum / count).max(0.0)) / (count - 1.0);
            if variance.is_finite() {
                total_count += count;
                weighted_var += count * variance;
            }
        }

        if total_count >= MIN_REMOVED_KNOT_PIXELS {
            let ceiling = REMOVED_CEILING_KAPPA * (weighted_var / total_count).sqrt();
            if ceiling.is_finite() && ceiling > 0.0 {
                *slot = slot.min(ceiling);
            }
        }
    }

    curve
}

/// Caps all five chroma curve knots by `REMOVED_CEILING_KAPPA` times the pooled bin-0 smooth-cell
/// removed-grain std whenever bin 0 meets [MIN_REMOVED_KNOT_PIXELS].
pub(crate) fn apply_removed_ceiling_chroma(
    mut curve: [f64; CURVE_KNOTS],
    removed: &RemovedSums,
) -> [f64; CURVE_KNOTS] {
    let count = removed.count[0];
    if count.is_finite() && count >= MIN_REMOVED_KNOT_PIXELS {
        let sum = removed.sum[0];
        let sum_sq = removed.sum_sq[0];
        let variance = ((sum_sq - sum * sum / count).max(0.0)) / (count - 1.0);
        let ceiling = REMOVED_CEILING_KAPPA * variance.sqrt();
        if ceiling.is_finite() && ceiling > 0.0 {
            for slot in &mut curve {
                *slot = slot.min(ceiling);
            }
        }
    }

    curve
}

/// Median of a slice of values, `None` when empty.
pub(crate) fn slice_median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let mut copy = values.to_vec();
    let median = median_of(&mut copy);
    Some(median)
}

/// Per-knot median of a list of 5-knot curves, `None` when empty.
#[cfg(test)]
pub(crate) fn curve_median(curves: &[[f64; CURVE_KNOTS]]) -> Option<[f64; CURVE_KNOTS]> {
    if curves.is_empty() {
        return None;
    }

    let mut result = [0.0_f64; CURVE_KNOTS];
    let mut scratch = Vec::with_capacity(curves.len());
    for (knot, slot) in result.iter_mut().enumerate() {
        scratch.clear();
        for curve in curves {
            scratch.push(curve[knot]);
        }

        *slot = median_of(&mut scratch);
    }

    Some(result)
}

/// Splits a scene into segments, closing one when a calm chunk's grain drifts past [DRIFT].
pub(crate) fn segment_scene(scene: &SceneGrain) -> Vec<Segment> {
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
                chunk_mean_calm >= MIN_SPLIT_CALM
                    && drifted(&open.sigmas, &open.calm_weights, &sigmas, &calm_weights)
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

fn drifted(open_sigmas: &[f64], open_weights: &[f64], chunk_sigmas: &[f64], chunk_weights: &[f64]) -> bool {
    let open_median = weighted_median(open_sigmas, open_weights);
    let chunk_median = weighted_median(chunk_sigmas, chunk_weights);
    let (Some(open_median), Some(chunk_median)) = (open_median, chunk_median) else {
        return false;
    };

    let ratio = chunk_median / open_median;
    !(1.0 / DRIFT..=DRIFT).contains(&ratio)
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
) -> Option<[f64; AR_COEFFS]> {
    let solve_spatial = || {
        let record = pooled_record(spatial, edges)?;
        let corrected = undo_plane_removal_16(&record);
        solve_safe_luma_ar(&corrected, fine_noise)
    };
    let solve_temporal = || {
        let record = pooled_record(temporal, edges)?;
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
) -> Option<Texture> {
    let table_weights = solve_luma_weights_with_source(temporal, spatial, prefer_spatial, edges, fine_noise)?;
    Some(Texture { table_weights })
}

/// Pixel-weighted median std interpolated in log-std directly from `stats`'s group pixel counts.
///
/// Returns `None` when total accepted pixels are below [MIN_AR_PIXELS].
pub(crate) fn anchor_std_of(stats: &TableSums, edges: &[f32]) -> Option<f64> {
    let total: f64 = stats
        .pixels
        .iter()
        .copied()
        .filter(|pixels| pixels.is_finite() && *pixels > 0.0)
        .sum();
    if total < MIN_AR_PIXELS {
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

    let band_low = BAND_LOW * anchor;
    let band_high = BAND_HIGH * anchor;
    let mut record = vec![0.0f64; LAG_COUNT + 1];

    for group in 0..STRENGTH_GROUPS {
        let group_low = edges[group * BUCKETS_PER_GROUP] as f64;
        let group_high = edges[(group + 1) * BUCKETS_PER_GROUP] as f64;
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
            let strength = weighted_curve_median(
                &segment.curves,
                &segment.curve_calm_weights,
                &segment.sigmas,
                &segment.calm_weights,
            )
            .map(|curve| apply_removed_ceiling_luma(curve, &segment.removed));
            let texture = solve_texture_with_source(
                &segment.table,
                &segment.spatial_table,
                false,
                edges,
                options.fine_noise,
            );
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
                strength,
                texture,
                chroma,
            });
        }
    }

    parts
}
