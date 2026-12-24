use super::chunk::{GrainChunk, TableSums};
use super::consts::{AR_COEFFS, CHROMA_PLANES, CHROMA_SIGMA_LEN, CURVE_KNOTS, CURVE_LUMA_KNOTS};
use super::curve_guard::guarded_curve_median;
#[cfg(test)]
use super::fit::quantise_at;
use super::fit::{scaling_peak, scaling_points_at, undo_mean_removal};
use super::guard::solve_safe_chroma_ar;
use super::seeds::SeedSigmas;
use super::segment::{PlaneEntry, pooled_record, slice_median};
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
    /// The plane's summed table statistics.
    pub table: TableSums,
    /// Positive frame sigmas collected for this chroma plane.
    pub sigmas: Vec<f64>,
    pub texture: Option<ChromaTexture>,
    /// The plane's per-knot median 5-knot curve, in normalised units.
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

/// Each chroma plane's own measurements over `chunks`, Cb then Cr.
pub(crate) fn chroma_parts(chunks: &[GrainChunk], edges: &[f32]) -> [ChromaParts; CHROMA_PLANES] {
    let cb = plane_parts(chunks, ChromaPlane::Cb, edges);
    let cr = plane_parts(chunks, ChromaPlane::Cr, edges);

    [cb, cr]
}

/// One plane's texture and 5-knot target over `chunks`.
fn plane_parts(chunks: &[GrainChunk], plane: ChromaPlane, edges: &[f32]) -> ChromaParts {
    let plane_index = plane.index();
    let curve_start = CHROMA_PLANES + plane_index * CURVE_KNOTS;

    let mut stats = TableSums::zeroed();
    let mut sigmas = Vec::new();
    let mut curves = Vec::new();
    for chunk in chunks {
        let sums = chunk.summed_chroma_table(plane_index);
        stats.add(&sums);

        let (frames, _) = chunk.frame_sigma.as_chunks::<CHROMA_SIGMA_LEN>();
        for frame in frames {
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
            }

            if sigma_positive || curve_positive {
                curves.push(curve);
            }
        }
    }

    let median = slice_median(&sigmas);
    let texture = median.and_then(|value| chroma_texture_of(&stats, value, edges));
    let target = guarded_curve_median(&curves, &sigmas);

    ChromaParts {
        table: stats,
        sigmas,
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

/// The texture solved from the strength groups near `median`, as luma's is.
///
/// The pooled record has its cell-mean bias undone before the solve.
pub(crate) fn chroma_texture_of(stats: &TableSums, median: f64, edges: &[f32]) -> Option<ChromaTexture> {
    let record = pooled_record(stats, median, edges)?;
    let corrected = undo_mean_removal(&record);
    let weights = solve_safe_chroma_ar(&corrected)?;

    Some(ChromaTexture { weights })
}
