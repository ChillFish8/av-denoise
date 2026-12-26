use super::chunk::{GrainChunk, RemovedSums, TableSums};
use super::consts::{
    AR_COEFFS,
    CHROMA_PLANES,
    CHROMA_RECORD_LEN,
    CHROMA_SIGMA_LEN,
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
    LAG_RECORD_LEN,
};
#[cfg(test)]
use super::fit::quantise_at;
use super::fit::{scaling_peak, scaling_points_at, undo_mean_removal, undo_plane_removal_16};
use super::guard::solve_safe_chroma_ar;
use super::seeds::SeedSigmas;
use super::segment::{
    PlaneEntry,
    apply_persistence_recovery,
    apply_removed_ceiling_chroma,
    fresh_prefer_spatial,
    pooled_record,
    segment_lag1_persistence,
    slice_median,
    weighted_curve_median,
    weighted_median,
};
use super::template::{ChromaPlane, TemplatePlane};

/// A chroma plane's fitted texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChromaTexture {
    /// The solved AR weights, before rounding to AV1 integers.
    pub weights: [f64; AR_COEFFS],
}

/// A segment's own measurements of one chroma plane, either of which may be missing.
#[derive(Debug, Clone, Default)]
pub(crate) struct ChromaParts {
    /// The plane's summed temporal table statistics.
    pub table: TableSums,
    /// The plane's summed `16x16` spatial AR table statistics.
    pub spatial_table: TableSums,
    /// The plane's median lag-1 persistence.
    pub lag1_persistence: Option<f64>,
    pub texture: Option<ChromaTexture>,
    /// The plane's per-knot calm-weighted median 5-knot curve (capped by removed grain), in
    /// normalised units.
    pub target: Option<[f64; CURVE_KNOTS]>,
}

/// One chroma plane's texture and strength target for a table entry.
#[derive(Debug, Clone)]
pub(crate) struct ChromaFit {
    pub texture: ChromaTexture,
    /// The plane's 5-knot sigma curve, in normalised units.
    pub target: [f64; CURVE_KNOTS],
}

/// A chroma plane's weights and whole-field strength targets at an entry's AR shift.
pub(crate) struct ChromaScaling {
    plane: ChromaPlane,
    coeffs: [i32; AR_COEFFS],
    ar_shift: u32,
    grain_scale_shift: u32,
    /// The whole-field grain std at each luma knot, in normalised units.
    targets: Vec<(u8, f64)>,
}

/// Each chroma plane's own measurements over `chunks`, Cb then Cr, with uniform calm weights.
#[cfg(test)]
pub(crate) fn chroma_parts(chunks: &[GrainChunk], edges: &[f32]) -> [ChromaParts; CHROMA_PLANES] {
    chroma_parts_with_calm(chunks, &[], edges)
}

/// Each chroma plane's own measurements over `chunks`, Cb then Cr, weighted by `luma_chunks`'s
/// per-frame calm weights when present.
pub(crate) fn chroma_parts_with_calm(
    chunks: &[GrainChunk],
    luma_chunks: &[GrainChunk],
    edges: &[f32],
) -> [ChromaParts; CHROMA_PLANES] {
    let cb = plane_parts(chunks, luma_chunks, ChromaPlane::Cb, edges);
    let cr = plane_parts(chunks, luma_chunks, ChromaPlane::Cr, edges);

    [cb, cr]
}

/// One plane's texture and 5-knot target over `chunks`.
fn plane_parts(
    chunks: &[GrainChunk],
    luma_chunks: &[GrainChunk],
    plane: ChromaPlane,
    edges: &[f32],
) -> ChromaParts {
    let plane_index = plane.index();
    let curve_start = CHROMA_PLANES + plane_index * CURVE_KNOTS;

    let mut stats = TableSums::zeroed();
    let mut spatial_stats = TableSums::zeroed();
    let mut removed = RemovedSums::zeroed();
    let mut sigmas = Vec::new();
    let mut sigma_weights = Vec::new();
    let mut curves = Vec::new();
    let mut curve_weights = Vec::new();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        stats.add(&chunk.summed_chroma_table(plane_index));
        spatial_stats.add(&chunk.summed_chroma_spatial_table(plane_index));
        removed.add(&chunk.summed_chroma_removed(plane_index));

        let calm = luma_chunks
            .get(chunk_idx)
            .map(GrainChunk::frame_calm_weights)
            .unwrap_or_default();
        let (frames, _) = chunk.frame_sigma.as_chunks::<CHROMA_SIGMA_LEN>();
        for (frame_idx, frame) in frames.iter().enumerate() {
            let weight = calm.get(frame_idx).copied().unwrap_or(1.0);
            let sigma = f64::from(frame[plane_index]);
            let mut curve = [0.0_f64; CURVE_KNOTS];
            let knot_slice = &frame[curve_start..curve_start + CURVE_KNOTS];
            for (slot, &value) in curve.iter_mut().zip(knot_slice) {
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
    }

    let p1 = segment_lag1_persistence(chunks, CHROMA_RECORD_LEN, plane_index * LAG_RECORD_LEN);
    let prefer_spatial = fresh_prefer_spatial(&stats, &spatial_stats, p1, edges);
    let texture = chroma_texture_with_source(&stats, &spatial_stats, prefer_spatial, edges);
    let target = weighted_curve_median(&curves, &curve_weights, &sigmas, &sigma_weights).map(|curve| {
        let capped = apply_removed_ceiling_chroma(curve, &removed);
        let base_sigma =
            weighted_median(&sigmas, &sigma_weights).unwrap_or_else(|| slice_median(&capped).unwrap_or(0.0));
        apply_persistence_recovery(capped, base_sigma, &stats, &spatial_stats, p1, edges)
    });

    ChromaParts {
        table: stats,
        spatial_table: spatial_stats,
        lag1_persistence: p1,
        texture,
        target,
    }
}

/// The plane's weights rounded at `ar_shift` and its 5-knot targets, times `dial`.
#[cfg(test)]
pub(crate) fn chroma_scaling(
    fit: &ChromaFit,
    plane: ChromaPlane,
    ar_shift: u32,
    grain_scale_shift: u32,
    dial: f64,
) -> ChromaScaling {
    let coeffs = quantise_at(&fit.texture.weights, ar_shift);
    chroma_scaling_with_coeffs(coeffs, plane, ar_shift, grain_scale_shift, &fit.target, dial)
}

/// Builds a [ChromaScaling] from already-reconciled quantized AR weights and a 5-knot target curve.
pub(crate) fn chroma_scaling_with_coeffs(
    coeffs: [i32; AR_COEFFS],
    plane: ChromaPlane,
    ar_shift: u32,
    grain_scale_shift: u32,
    target: &[f64; CURVE_KNOTS],
    dial: f64,
) -> ChromaScaling {
    let targets = CURVE_LUMA_KNOTS
        .iter()
        .zip(target.iter())
        .map(|(&luma, &sigma)| (luma, sigma * dial))
        .collect();

    ChromaScaling {
        plane,
        coeffs,
        ar_shift,
        grain_scale_shift,
        targets,
    }
}

impl ChromaScaling {
    /// The chroma plane's quantized AR coefficients.
    pub(crate) fn coeffs(&self) -> &[i32; AR_COEFFS] {
        &self.coeffs
    }

    /// The template std, in 8-bit units, of the plane's weights drawn from `seed`.
    pub(crate) fn seed_sigma(&self, seed: u16, sigmas: &mut SeedSigmas) -> f64 {
        let template_plane = TemplatePlane::Chroma(self.plane);

        sigmas.sigma(
            &self.coeffs,
            self.ar_shift,
            self.grain_scale_shift,
            template_plane,
            seed,
        )
    }

    /// The largest scaling value the plane needs before the scaling shift, for a template std of
    /// `sigma_template`.
    pub(crate) fn peak(&self, sigma_template: f64) -> f64 {
        scaling_peak(&self.targets, sigma_template)
    }

    /// The plane's table values at `scaling_shift`, for a template std of `sigma_template`.
    pub(crate) fn entry_at(&self, sigma_template: f64, scaling_shift: u32) -> PlaneEntry {
        let points = scaling_points_at(&self.targets, sigma_template, scaling_shift);

        PlaneEntry {
            ar_coeffs: self.coeffs,
            points,
        }
    }
}

/// Solves chroma AR weights from either `spatial` (`16x16` plane-detrended) or `temporal` (`8x8`
/// mean-removed) autocovariance tables, preferring `spatial` when `prefer_spatial` is true and
/// falling back to the other source on `None`.
pub(crate) fn chroma_texture_with_source(
    temporal: &TableSums,
    spatial: &TableSums,
    prefer_spatial: bool,
    edges: &[f32],
) -> Option<ChromaTexture> {
    let solve_spatial = || {
        let record = pooled_record(spatial, edges)?;
        let corrected = undo_plane_removal_16(&record);
        let weights = solve_safe_chroma_ar(&corrected)?;
        Some(ChromaTexture { weights })
    };
    let solve_temporal = || {
        let record = pooled_record(temporal, edges)?;
        let corrected = undo_mean_removal(&record);
        let weights = solve_safe_chroma_ar(&corrected)?;
        Some(ChromaTexture { weights })
    };

    if prefer_spatial {
        solve_spatial().or_else(solve_temporal)
    } else {
        solve_temporal().or_else(solve_spatial)
    }
}

/// Solves chroma AR weights from temporal `stats` alone (for unit tests).
#[cfg(test)]
pub(crate) fn chroma_texture_of(stats: &TableSums, edges: &[f32]) -> Option<ChromaTexture> {
    chroma_texture_with_source(stats, &TableSums::zeroed(), false, edges)
}
