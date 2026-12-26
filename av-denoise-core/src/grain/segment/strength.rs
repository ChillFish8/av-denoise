use super::{Segment, pooled_record, prefer_spatial_ar};
use crate::grain::chunk::{GrainChunk, RemovedSums, TableSums};
use crate::grain::consts::{
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
    LUMA_SIGMA_LEN,
    MAX_PERSIST_BOOST,
    MIN_FRAME_CALM_WEIGHT,
    MIN_FRAME_CELLS,
    MIN_PERSIST_RECOVER_SIGMA,
    MIN_REMOVED_BIN_PIXELS,
    MIN_REMOVED_KNOT_PIXELS,
    MIN_REMOVED_KNOT_WEIGHT,
    PERSIST_RECOVER_FULL_P1,
    PERSIST_RECOVER_MAX_P1,
    PERSIST_RECOVER_MIN_P1,
    REMOVED_BINS,
    REMOVED_CEILING_KAPPA,
};
use crate::grain::curve_guard::guard_leveraged_curve;
use crate::grain::fit::unbiased_spatial_variance_16;
use crate::grain::report::{joined_records, pooled_sums};
use crate::grain::template::median_of;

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

/// Caps each luma curve knot by [REMOVED_CEILING_KAPPA] times the smooth-cell removed-grain std
/// pooled with count-independent `knot_weight^2` weights over bins with
/// `knot_weight >= MIN_REMOVED_KNOT_WEIGHT`.
pub(crate) fn apply_removed_ceiling_luma(
    mut curve: [f64; CURVE_KNOTS],
    removed: &RemovedSums,
) -> [f64; CURVE_KNOTS] {
    for (knot, slot) in curve.iter_mut().enumerate() {
        let mut total_count = 0.0;
        let mut weight_sum = 0.0;
        let mut weighted_var = 0.0;
        for bin in 0..REMOVED_BINS {
            let luma_center = (bin as f64 + 0.5) * 255.0 / REMOVED_BINS as f64;
            let weight = knot_weight(luma_center, knot);
            if weight < MIN_REMOVED_KNOT_WEIGHT {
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
                let bin_weight = weight * weight;
                total_count += count;
                weight_sum += bin_weight;
                weighted_var += bin_weight * variance;
            }
        }

        if total_count >= MIN_REMOVED_KNOT_PIXELS && weight_sum > 0.0 {
            let ceiling = REMOVED_CEILING_KAPPA * (weighted_var / weight_sum).sqrt();
            if ceiling.is_finite() && ceiling > 0.0 {
                *slot = slot.min(ceiling);
            }
        }
    }

    curve
}

/// Caps all five chroma curve knots by [REMOVED_CEILING_KAPPA] times the pooled bin-0 smooth-cell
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

/// Median readable lag-1 persistence across `chunks`, pooling behind and ahead frame pairs.
pub(crate) fn segment_lag1_persistence(
    chunks: &[GrainChunk],
    record_len: usize,
    part_offset: usize,
) -> Option<f64> {
    if chunks.is_empty() || record_len == 0 {
        return None;
    }

    let records = joined_records(chunks, record_len);
    let frame_count = records.len() / record_len;
    let mut values = Vec::new();
    for frame_index in 0..frame_count {
        let [cells, auto_sum, cross_sum] = pooled_sums(&records, record_len, frame_index, part_offset, 1);
        if cells >= MIN_FRAME_CELLS && auto_sum > 0.0 && auto_sum.is_finite() && cross_sum.is_finite() {
            let share = (cross_sum.max(0.0) / auto_sum).clamp(0.0, 1.0);
            values.push(share);
        }
    }

    slice_median(&values)
}

fn eval_curve_at_luma(curve: &[f64; CURVE_KNOTS], luma_code: f64) -> f64 {
    for idx in 0..(CURVE_KNOTS - 1) {
        let x0 = f64::from(CURVE_LUMA_KNOTS[idx]);
        let x1 = f64::from(CURVE_LUMA_KNOTS[idx + 1]);
        if luma_code <= x1 {
            let frac = ((luma_code - x0) / (x1 - x0)).clamp(0.0, 1.0);
            return curve[idx] + frac * (curve[idx + 1] - curve[idx]);
        }
    }

    curve[CURVE_KNOTS - 1]
}

/// Pixel-weighted RMS of `curve` over the segment's smooth-cell luma bin counts, `None` when total
/// smooth pixels are below [MIN_REMOVED_KNOT_PIXELS].
fn expected_luma_rms(curve: &[f64; CURVE_KNOTS], removed: &RemovedSums) -> Option<f64> {
    let mut total_count = 0.0;
    let mut weighted_sq = 0.0;
    for bin in 0..REMOVED_BINS {
        let count = removed.count[bin];
        if !count.is_finite() || count <= 0.0 {
            continue;
        }
        let luma_center = (bin as f64 + 0.5) * 255.0 / REMOVED_BINS as f64;
        let sigma = eval_curve_at_luma(curve, luma_center);
        if sigma.is_finite() && sigma >= 0.0 {
            total_count += count;
            weighted_sq += count * sigma * sigma;
        }
    }

    if total_count >= MIN_REMOVED_KNOT_PIXELS {
        Some((weighted_sq / total_count).sqrt())
    } else {
        None
    }
}

/// Recovers temporally cancelled target strength on persistent grain segments using the minimum of
/// smooth-cell `SPAT(16x16)` std (relative to `ref_sigma`) and the theoretical `1 / sqrt(1 - p1)`
/// bound.
pub(crate) fn apply_persistence_recovery(
    curve: [f64; CURVE_KNOTS],
    ref_sigma: f64,
    temporal_table: &TableSums,
    spatial_table: &TableSums,
    lag1_persistence: Option<f64>,
    edges: &[f32],
) -> [f64; CURVE_KNOTS] {
    let Some(p1) = lag1_persistence else {
        return curve;
    };

    if !p1.is_finite()
        || p1 < PERSIST_RECOVER_MIN_P1
        || !ref_sigma.is_finite()
        || ref_sigma < MIN_PERSIST_RECOVER_SIGMA
    {
        return curve;
    }

    if !prefer_spatial_ar(temporal_table, spatial_table, lag1_persistence, edges) {
        return curve;
    }

    let Some(record) = pooled_record(spatial_table, edges) else {
        return curve;
    };
    let Some(spatial_var) = unbiased_spatial_variance_16(&record) else {
        return curve;
    };
    let sigma_spat = spatial_var.sqrt();
    if !sigma_spat.is_finite() || sigma_spat <= ref_sigma {
        return curve;
    }

    let ramp =
        ((p1 - PERSIST_RECOVER_MIN_P1) / (PERSIST_RECOVER_FULL_P1 - PERSIST_RECOVER_MIN_P1)).clamp(0.0, 1.0);
    let theoretical_boost = (1.0 / (1.0 - p1.min(PERSIST_RECOVER_MAX_P1)).sqrt()).min(MAX_PERSIST_BOOST);
    let max_allowed = 1.0 + ramp * (theoretical_boost - 1.0);
    let boost = (sigma_spat / ref_sigma).clamp(1.0, max_allowed);

    curve.map(|value| value * boost)
}

/// Computes a segment's final luma strength curve (calm-weighted median, removed-grain ceiling,
/// and dual-sensor persistence recovery).
pub(crate) fn segment_luma_strength_with_p1(
    segment: &Segment,
    lag1_persistence: Option<f64>,
    edges: &[f32],
) -> Option<[f64; CURVE_KNOTS]> {
    let curve = weighted_curve_median(
        &segment.curves,
        &segment.curve_calm_weights,
        &segment.sigmas,
        &segment.calm_weights,
    )?;
    let capped = apply_removed_ceiling_luma(curve, &segment.removed);
    let base_sigma = weighted_median(&segment.sigmas, &segment.calm_weights)
        .unwrap_or_else(|| slice_median(&capped).unwrap_or(0.0));
    let ref_sigma = expected_luma_rms(&capped, &segment.removed)
        .unwrap_or(base_sigma)
        .max(base_sigma);

    Some(apply_persistence_recovery(
        capped,
        ref_sigma,
        &segment.table,
        &segment.spatial_table,
        lag1_persistence,
        edges,
    ))
}
