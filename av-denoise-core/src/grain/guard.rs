use std::f64::consts::PI;
use std::sync::OnceLock;

use super::consts::{AR_COEFFS, AR_OFFSETS, CHROMA_PLANES};
use super::fit::{
    SPECTRUM_STEPS,
    ar_denominators_into,
    finest_ar_shift,
    floor_fraction,
    quantise_at,
    scaling_peak,
    yule_walker_ridge,
};
use super::seeds::FGSE_SEEDS;
use super::segment::take_out_fine_noise;
use super::template::{ChromaPlane, TemplatePlane, chroma_template, luma_template, median_of};

/// Minimum allowed `|1 - H(omega)|^2` across the 64x64 frequency grid (max power gain <= 40x).
pub(crate) const MIN_AR_DENOM: f64 = 0.025;
/// Maximum allowed `max(S(omega)) / mean(S(omega))` resonance peak ratio.
pub(crate) const MAX_SPECTRUM_PEAK_RATIO: f64 = 15.5;
/// Minimum target sigma (`0.01` 8-bit codes) for a chroma plane to participate in AR/shift
/// reconciliation rather than being treated as zero-strength.
const MIN_ACTIVE_CHROMA_SIGMA: f64 = 0.01 / 255.0;
/// Maximum allowed L1 norm of the 24 causal lag-3 AR weights.
pub(crate) const MAX_AR_L1: f64 = 2.5;
/// Maximum allowed directional angular wedge power ratio `max(E_j) / median(E_j)`.
pub(crate) const MAX_ANISOTROPY_RATIO: f64 = 8.0;

/// Maximum allowed fraction of interior template samples saturated at `|x| >= 127`.
pub(crate) const MAX_TEMPLATE_CLIP_FRAC: f64 = 0.01;
/// Maximum allowed interior template standard deviation in 8-bit units.
const MAX_TEMPLATE_SIGMA: f64 = 56.0;
/// Maximum allowed AR-normalized 8x8 patch-mean z-score for luma templates.
const MAX_CLUMP_MEAN_Z_LUMA: f64 = 3.8;
/// Maximum allowed AR-normalized 8x8 patch-mean z-score for 4:2:0 chroma templates.
const MAX_CLUMP_MEAN_Z_CHROMA: f64 = 3.6;
/// Maximum allowed 8x8 patch std ratio `sigma_p / sigma_template` for luma templates.
const MAX_CLUMP_STD_RATIO_LUMA: f64 = 1.85;
/// Maximum allowed 8x8 patch std ratio `sigma_p / sigma_template` for chroma templates.
const MAX_CLUMP_STD_RATIO_CHROMA: f64 = 2.00;

/// Number of deterministic probe seeds from [FGSE_SEEDS] used to choose `grain_scale_shift`.
const PROBE_SEEDS: usize = 8;
/// Minimum probe seeds passing all enabled planes to accept a `grain_scale_shift` (`>= 50%`).
const MIN_PROBE_PASSES: usize = PROBE_SEEDS / 2;
/// Binary search iterations for radial AR damping `gamma` in `0.0..=1.0`.
const DAMPING_ITERATIONS: usize = 12;
/// Maximum halvings of `fine_noise` share before falling back to measured weights.
const FINE_NOISE_BACKOFF_HALVINGS: usize = 4;
/// Diagonal ridge schedule tried when unregularized Yule-Walker is singular or unstable.
const RIDGE_SCHEDULE: [f64; 3] = [1e-4, 1e-3, 1e-2];
/// Number of Hermitian-folded angular wedges between 0 and pi.
const ANISOTROPY_WEDGES: usize = 8;
/// Side length of overlapping clump-detection patches.
const CLUMP_PATCH_SIZE: usize = 8;
/// Stride of overlapping clump-detection patches.
const CLUMP_PATCH_STRIDE: usize = 4;

/// Number of AV1 random block offsets per axis (`0..16`).
const AV1_MARGINAL_OFFSETS: usize = 16;
/// Active luma template coordinate span (`2 * 15 + 32`).
const LUMA_MARGINAL_SPAN: usize = 62;
/// Rendered luma block period in pixels.
const LUMA_MARGINAL_BLOCK: usize = 32;
/// Exact sum of AV1 occupancy weights across the luma span (`16 * 32`).
const LUMA_MARGINAL_WEIGHT_SUM: usize = 512;
/// Active 4:2:0 chroma template coordinate span (`15 + 16`).
const CHROMA_MARGINAL_SPAN: usize = 31;
/// Rendered 4:2:0 chroma block period in samples.
const CHROMA_MARGINAL_BLOCK: usize = 16;
/// Exact sum of AV1 occupancy weights across the chroma span (`16 * 16`).
const CHROMA_MARGINAL_WEIGHT_SUM: usize = 256;

const fn build_marginal_weights<const SPAN: usize>(offsets: usize, step: usize, block: usize) -> [u8; SPAN] {
    let mut weights = [0u8; SPAN];
    let mut offset_idx = 0usize;
    while offset_idx < offsets {
        let mut phase = 0usize;
        while phase < block {
            weights[step * offset_idx + phase] += 1;
            phase += 1;
        }
        offset_idx += 1;
    }

    weights
}

const fn marginal_weight_sum(weights: &[u8]) -> usize {
    let mut total = 0usize;
    let mut idx = 0usize;
    while idx < weights.len() {
        total += weights[idx] as usize;
        idx += 1;
    }

    total
}

const LUMA_MARGINAL_WEIGHTS: [u8; LUMA_MARGINAL_SPAN] =
    build_marginal_weights(AV1_MARGINAL_OFFSETS, 2, LUMA_MARGINAL_BLOCK);
const CHROMA_MARGINAL_WEIGHTS: [u8; CHROMA_MARGINAL_SPAN] =
    build_marginal_weights(AV1_MARGINAL_OFFSETS, 1, CHROMA_MARGINAL_BLOCK);

const _: () = assert!(marginal_weight_sum(&LUMA_MARGINAL_WEIGHTS) == LUMA_MARGINAL_WEIGHT_SUM);
const _: () = assert!(marginal_weight_sum(&CHROMA_MARGINAL_WEIGHTS) == CHROMA_MARGINAL_WEIGHT_SUM);

/// Results of spectral stability, resonance, L1, and directional anisotropy checks on AR weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ArGuardReport {
    pub passed: bool,
    pub min_denom: f64,
    pub peak_ratio: f64,
    pub l1_norm: f64,
    pub anisotropy: f64,
}

/// Results of saturation, std range, AR-normalized 8x8 clump, and 1D marginal banding checks on
/// a rendered template.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TemplateGuardReport {
    pub passed: bool,
    pub clip_frac: f64,
    pub sigma: f64,
    pub max_clump_mean_z: f64,
    pub max_clump_std_ratio: f64,
    pub clump_excess: f64,
    pub marginal_banding: f64,
}

/// Quantized AR weights, shared `ar_shift`, and `grain_scale_shift` reconciled across all enabled
/// planes so every plane passes both spectral and template-probe guards.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReconciledAr {
    pub ar_shift: u32,
    pub grain_scale_shift: u32,
    pub luma_coeffs: [i32; AR_COEFFS],
    pub luma_weights: [f64; AR_COEFFS],
    pub chroma: [Option<([i32; AR_COEFFS], [f64; AR_COEFFS])>; CHROMA_PLANES],
}

/// Precomputed squared magnitude `|W_{8x8}(omega)|^2` of the 8x8 box-average DFT on the 64x64 grid.
fn box_8x8_dft_power() -> &'static [f64] {
    static WEIGHTS: OnceLock<Vec<f64>> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        let mut w1d = [0.0f64; SPECTRUM_STEPS];
        w1d[0] = 1.0;
        for (k, slot) in w1d.iter_mut().enumerate().skip(1) {
            let num = (PI * CLUMP_PATCH_SIZE as f64 * k as f64 / SPECTRUM_STEPS as f64).sin();
            let den = CLUMP_PATCH_SIZE as f64 * (PI * k as f64 / SPECTRUM_STEPS as f64).sin();
            let ratio = num / den;
            *slot = ratio * ratio;
        }

        let mut grid = Vec::with_capacity(SPECTRUM_STEPS * SPECTRUM_STEPS);
        for row in 0..SPECTRUM_STEPS {
            for col in 0..SPECTRUM_STEPS {
                grid.push(w1d[row] * w1d[col]);
            }
        }

        grid
    })
}

/// Evaluates spectral pole stability, peak-to-mean resonance, L1 norm, and directional anisotropy.
pub(crate) fn check_ar_spectrum(coeffs: &[f64; AR_COEFFS]) -> ArGuardReport {
    let l1_norm: f64 = coeffs.iter().map(|coeff| coeff.abs()).sum();
    if !l1_norm.is_finite() {
        return ArGuardReport {
            passed: false,
            min_denom: 0.0,
            peak_ratio: f64::INFINITY,
            l1_norm,
            anisotropy: f64::INFINITY,
        };
    }

    let mut denoms = [0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];
    ar_denominators_into(coeffs, &mut denoms);
    let mut min_denom = f64::INFINITY;
    for &d in &denoms {
        if !d.is_finite() || d <= 0.0 {
            return ArGuardReport {
                passed: false,
                min_denom: 0.0,
                peak_ratio: f64::INFINITY,
                l1_norm,
                anisotropy: f64::INFINITY,
            };
        }

        if d < min_denom {
            min_denom = d;
        }
    }

    let mut sum = 0.0;
    let mut max_power = 0.0f64;
    let mut wedge_sum = [0.0f64; ANISOTROPY_WEDGES];
    let mut wedge_count = [0usize; ANISOTROPY_WEDGES];
    let half = (SPECTRUM_STEPS / 2) as i32;
    let wedge_width = PI / ANISOTROPY_WEDGES as f64;

    for row in 0..SPECTRUM_STEPS {
        let wy = if (row as i32) <= half {
            row as f64
        } else {
            row as f64 - SPECTRUM_STEPS as f64
        };

        for col in 0..SPECTRUM_STEPS {
            let power = 1.0 / denoms[row * SPECTRUM_STEPS + col];
            sum += power;
            if power > max_power {
                max_power = power;
            }

            if row == 0 && col == 0 {
                continue;
            }
            let wx = if (col as i32) <= half {
                col as f64
            } else {
                col as f64 - SPECTRUM_STEPS as f64
            };
            let theta = wy.atan2(wx);
            let folded = if theta < 0.0 {
                theta + PI
            } else if theta >= PI {
                0.0
            } else {
                theta
            };
            let wedge = ((folded / wedge_width).floor() as usize).min(ANISOTROPY_WEDGES - 1);
            wedge_sum[wedge] += power;
            wedge_count[wedge] += 1;
        }
    }

    let mean = sum / (SPECTRUM_STEPS * SPECTRUM_STEPS) as f64;
    let peak_ratio = max_power / mean;

    let mut wedge_means = [0.0f64; ANISOTROPY_WEDGES];
    let mut max_wedge = 0.0f64;
    for j in 0..ANISOTROPY_WEDGES {
        let wedge_mean = if wedge_count[j] > 0 {
            wedge_sum[j] / wedge_count[j] as f64
        } else {
            0.0
        };
        wedge_means[j] = wedge_mean;
        if wedge_mean > max_wedge {
            max_wedge = wedge_mean;
        }
    }
    let median_wedge = median_of(&mut wedge_means);
    let anisotropy = if median_wedge > 0.0 {
        max_wedge / median_wedge
    } else {
        f64::INFINITY
    };

    let passed = min_denom.is_finite()
        && peak_ratio.is_finite()
        && anisotropy.is_finite()
        && min_denom >= MIN_AR_DENOM
        && peak_ratio <= MAX_SPECTRUM_PEAK_RATIO
        && l1_norm <= MAX_AR_L1
        && anisotropy <= MAX_ANISOTROPY_RATIO;

    ArGuardReport {
        passed,
        min_denom,
        peak_ratio,
        l1_norm,
        anisotropy,
    }
}

fn population_std_slice(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values
        .iter()
        .map(|&value| {
            let diff = value - mean;
            diff * diff
        })
        .sum::<f64>()
        / count;

    variance.sqrt()
}

fn marginal_banding_for_span<const SPAN: usize, const BLOCK: usize>(
    template: &[i32],
    cols: usize,
    start: usize,
    step: usize,
    weights: &[u8; SPAN],
    weight_sum: usize,
    sigma: f64,
) -> f64 {
    let mut row_avg = [0.0f64; SPAN];
    let mut col_avg = [0.0f64; SPAN];
    let inv_weight_sum = 1.0 / weight_sum as f64;

    for row_offset in 0..SPAN {
        let row_weight = f64::from(weights[row_offset]);
        let row_slice = &template[(start + row_offset) * cols + start..][..SPAN];
        let mut weighted_row_sum = 0.0f64;
        for col_offset in 0..SPAN {
            let sample = f64::from(row_slice[col_offset]);
            weighted_row_sum += f64::from(weights[col_offset]) * sample;
            col_avg[col_offset] += row_weight * sample;
        }
        row_avg[row_offset] = weighted_row_sum * inv_weight_sum;
    }

    for slot in &mut col_avg {
        *slot *= inv_weight_sum;
    }

    let inv_offsets = 1.0 / AV1_MARGINAL_OFFSETS as f64;
    let mut profile_y = [0.0f64; BLOCK];
    let mut profile_x = [0.0f64; BLOCK];
    for phase in 0..BLOCK {
        let mut sum_y = 0.0f64;
        let mut sum_x = 0.0f64;
        for offset_idx in 0..AV1_MARGINAL_OFFSETS {
            let coord = step * offset_idx + phase;
            sum_y += row_avg[coord];
            sum_x += col_avg[coord];
        }
        profile_y[phase] = sum_y * inv_offsets;
        profile_x[phase] = sum_x * inv_offsets;
    }

    let max_profile_std = population_std_slice(&profile_y).max(population_std_slice(&profile_x));

    max_profile_std / sigma
}

fn template_marginal_banding(template: &[i32], plane: TemplatePlane, sigma: f64) -> f64 {
    if !sigma.is_finite() || sigma <= 1e-6 {
        return f64::INFINITY;
    }

    match plane {
        TemplatePlane::Luma => marginal_banding_for_span::<LUMA_MARGINAL_SPAN, LUMA_MARGINAL_BLOCK>(
            template,
            82,
            9,
            2,
            &LUMA_MARGINAL_WEIGHTS,
            LUMA_MARGINAL_WEIGHT_SUM,
            sigma,
        ),
        TemplatePlane::Chroma(_) => marginal_banding_for_span::<CHROMA_MARGINAL_SPAN, CHROMA_MARGINAL_BLOCK>(
            template,
            44,
            6,
            1,
            &CHROMA_MARGINAL_WEIGHTS,
            CHROMA_MARGINAL_WEIGHT_SUM,
            sigma,
        ),
    }
}

/// Precomputes the AR-normalized 8x8 patch-mean variance factor shared across all seeds for a
/// fixed set of quantized AR weights.
pub(crate) fn precompute_clump_var_factor(coeffs_f64: &[f64; AR_COEFFS]) -> f64 {
    let mut denoms = [0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];
    ar_denominators_into(coeffs_f64, &mut denoms);

    let mut spec_sum = 0.0f64;
    for denom in &mut denoms {
        let power = 1.0 / *denom;
        *denom = power;
        spec_sum += power;
    }

    let len = denoms.len() as f64;
    let spec_mean = spec_sum / len;
    if !spec_mean.is_finite() || spec_mean <= 0.0 {
        return 1.0 / (CLUMP_PATCH_SIZE * CLUMP_PATCH_SIZE) as f64;
    }

    let w_power = box_8x8_dft_power();
    let weighted_sum: f64 = denoms
        .iter()
        .zip(w_power.iter())
        .map(|(&power, &weight)| (power / spec_mean) * weight)
        .sum();
    weighted_sum / len
}

/// Evaluates clipping rate, interior std bounds, and AR-normalized 8x8 localized clump metrics on
/// an 8-bit rendered grain template.
#[cfg(test)]
pub(crate) fn check_template_guard(
    template: &[i32],
    plane: TemplatePlane,
    coeffs_f64: &[f64; AR_COEFFS],
    grain_scale_shift: u32,
) -> TemplateGuardReport {
    let var_factor = precompute_clump_var_factor(coeffs_f64);
    check_template_guard_with_var_factor(template, plane, var_factor, grain_scale_shift)
}

/// Evaluates clipping rate, interior std bounds, and AR-normalized 8x8 localized clump metrics on
/// an 8-bit rendered grain template using a precomputed `var_factor` from
/// [precompute_clump_var_factor].
pub(crate) fn check_template_guard_with_var_factor(
    template: &[i32],
    plane: TemplatePlane,
    var_factor: f64,
    grain_scale_shift: u32,
) -> TemplateGuardReport {
    let (cols, start, size, mean_z_limit, std_ratio_limit) = match plane {
        TemplatePlane::Luma => (
            82usize,
            9usize,
            64usize,
            MAX_CLUMP_MEAN_Z_LUMA,
            MAX_CLUMP_STD_RATIO_LUMA,
        ),
        TemplatePlane::Chroma(_) => (
            44usize,
            6usize,
            32usize,
            MAX_CLUMP_MEAN_Z_CHROMA,
            MAX_CLUMP_STD_RATIO_CHROMA,
        ),
    };

    let total_samples = (size * size) as f64;
    let mut sum = 0.0f64;
    let mut clipped = 0usize;
    for y in start..start + size {
        let row = &template[y * cols + start..y * cols + start + size];
        for &x in row {
            sum += x as f64;
            if x.abs() >= 127 {
                clipped += 1;
            }
        }
    }
    let mean_interior = sum / total_samples;
    let mut sq_sum = 0.0f64;
    for y in start..start + size {
        let row = &template[y * cols + start..y * cols + start + size];
        for &sample in row {
            let diff = sample as f64 - mean_interior;
            sq_sum += diff * diff;
        }
    }
    let sigma = (sq_sum / total_samples).sqrt();
    let clip_frac = clipped as f64 / total_samples;
    let sigma_mu_exp = (sigma * var_factor.max(0.0).sqrt()).max(1e-3);

    let patch_samples = (CLUMP_PATCH_SIZE * CLUMP_PATCH_SIZE) as f64;
    let mut max_clump_mean_z = 0.0f64;
    let mut max_clump_std_ratio = 0.0f64;
    let mut py = 0usize;
    while py + CLUMP_PATCH_SIZE <= size {
        let mut px = 0usize;
        while px + CLUMP_PATCH_SIZE <= size {
            let mut p_sum = 0.0f64;
            for dy in 0..CLUMP_PATCH_SIZE {
                let row = &template[(start + py + dy) * cols + (start + px)..];
                for &x in &row[..CLUMP_PATCH_SIZE] {
                    p_sum += x as f64;
                }
            }
            let p_mean = p_sum / patch_samples;
            let mut p_sq = 0.0f64;
            for dy in 0..CLUMP_PATCH_SIZE {
                let row = &template[(start + py + dy) * cols + (start + px)..];
                for &sample in &row[..CLUMP_PATCH_SIZE] {
                    let diff = sample as f64 - p_mean;
                    p_sq += diff * diff;
                }
            }
            let p_std = (p_sq / patch_samples).sqrt();
            let mean_z = (p_mean - mean_interior).abs() / sigma_mu_exp;
            let std_ratio = if sigma > 1e-6 {
                p_std / sigma
            } else {
                f64::INFINITY
            };

            if mean_z > max_clump_mean_z {
                max_clump_mean_z = mean_z;
            }

            if std_ratio > max_clump_std_ratio {
                max_clump_std_ratio = std_ratio;
            }
            px += CLUMP_PATCH_STRIDE;
        }
        py += CLUMP_PATCH_STRIDE;
    }

    let marginal_banding = template_marginal_banding(template, plane, sigma);
    let min_sigma = (12.0 / (1u32 << grain_scale_shift) as f64).max(3.0);
    let clump_excess =
        (max_clump_mean_z - mean_z_limit).max(0.0) + (max_clump_std_ratio - std_ratio_limit).max(0.0);
    let passed = clip_frac <= MAX_TEMPLATE_CLIP_FRAC
        && sigma.is_finite()
        && (min_sigma..=MAX_TEMPLATE_SIGMA).contains(&sigma)
        && max_clump_mean_z <= mean_z_limit
        && max_clump_std_ratio <= std_ratio_limit;

    TemplateGuardReport {
        passed,
        clip_frac,
        sigma,
        max_clump_mean_z,
        max_clump_std_ratio,
        clump_excess,
        marginal_banding,
    }
}

/// Applies radial exponential damping `a_k' = a_k * gamma^{sqrt(dy^2 + dx^2)}` to AR weights.
pub(crate) fn damp_ar(coeffs: &[f64; AR_COEFFS], gamma: f64) -> [f64; AR_COEFFS] {
    let mut out = [0.0f64; AR_COEFFS];
    for (index, (&(dy, dx), &coeff)) in AR_OFFSETS.iter().zip(coeffs.iter()).enumerate() {
        let radius = ((dy * dy + dx * dx) as f64).sqrt();
        out[index] = coeff * gamma.powf(radius);
    }

    out
}

/// Solves a single-plane Yule-Walker system with ridge fallback and radial damping if needed so
/// the returned weights always pass [check_ar_spectrum].
fn solve_with_ridge_and_damp(corrected: &[f64]) -> Option<[f64; AR_COEFFS]> {
    let mut first_valid: Option<[f64; AR_COEFFS]> = None;
    for ridge in [0.0].into_iter().chain(RIDGE_SCHEDULE) {
        if let Some(weights) = yule_walker_ridge(corrected, ridge) {
            if check_ar_spectrum(&weights).passed {
                return Some(weights);
            }

            if first_valid.is_none() {
                first_valid = Some(weights);
            }
        }
    }

    let candidate = first_valid?;
    Some(damp_until_spectrum_safe(&candidate))
}

fn damp_until_spectrum_safe(weights: &[f64; AR_COEFFS]) -> [f64; AR_COEFFS] {
    if check_ar_spectrum(weights).passed {
        return *weights;
    }
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut best = [0.0f64; AR_COEFFS];
    for _ in 0..DAMPING_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        let damped = damp_ar(weights, mid);
        if check_ar_spectrum(&damped).passed {
            best = damped;
            lo = mid;
        } else {
            hi = mid;
        }
    }

    best
}

/// Solves safeguarded luma AR weights from a bias-corrected autocovariance record, backing off
/// `fine_noise` up to 4 halvings if floor removal destabilizes the AR filter.
pub(crate) fn solve_safe_luma_ar(corrected: &[f64], fine_noise: f64) -> Option<[f64; AR_COEFFS]> {
    let measured = solve_with_ridge_and_damp(corrected)?;
    if fine_noise <= 0.0 {
        return Some(measured);
    }

    let floor = floor_fraction(&measured);
    let mut share = fine_noise;
    for _ in 0..=FINE_NOISE_BACKOFF_HALVINGS {
        let mut reduced = corrected.to_vec();
        take_out_fine_noise(&mut reduced, floor, share);
        for ridge in [0.0].into_iter().chain(RIDGE_SCHEDULE) {
            if let Some(solved) = yule_walker_ridge(&reduced, ridge)
                && check_ar_spectrum(&solved).passed
            {
                return Some(solved);
            }
        }
        share *= 0.5;
    }

    Some(measured)
}

/// Solves safeguarded chroma AR weights from a bias-corrected autocovariance record.
pub(crate) fn solve_safe_chroma_ar(corrected: &[f64]) -> Option<[f64; AR_COEFFS]> {
    solve_with_ridge_and_damp(corrected)
}

fn quantized_to_f64(coeffs: &[i32; AR_COEFFS], ar_shift: u32) -> [f64; AR_COEFFS] {
    let scale = (1u32 << ar_shift) as f64;
    coeffs.map(|coeff| coeff as f64 / scale)
}

/// Per-plane chroma AR weights and target curves passed into [reconcile_ar_and_shift].
pub(crate) type ChromaReconcileInput<'a> = [Option<(&'a [f64; AR_COEFFS], &'a [(u8, f64)])>; CHROMA_PLANES];

fn chroma_target_is_active(targets: &[(u8, f64)]) -> bool {
    targets
        .iter()
        .any(|&(_, sigma)| sigma.is_finite() && sigma >= MIN_ACTIVE_CHROMA_SIGMA)
}

/// Evaluates whether `(luma_w, chroma_w)` at radial damping `gamma` passes both post-quantization
/// spectral guards and the 8-seed probe template guard for some `grain_scale_shift in 0..=3`.
fn try_reconcile_at_gamma(
    luma_weights: &[f64; AR_COEFFS],
    luma_targets: &[(u8, f64)],
    chroma: ChromaReconcileInput<'_>,
    gamma: f64,
) -> Option<ReconciledAr> {
    let luma_w = if gamma >= 1.0 {
        *luma_weights
    } else {
        damp_ar(luma_weights, gamma)
    };
    let chroma_w: [Option<[f64; AR_COEFFS]>; CHROMA_PLANES] = chroma.map(|plane| {
        plane.and_then(|(weights, targets)| {
            if !chroma_target_is_active(targets) {
                return None;
            }

            if gamma >= 1.0 {
                Some(*weights)
            } else {
                Some(damp_ar(weights, gamma))
            }
        })
    });

    let mut ar_shift = finest_ar_shift(&luma_w);
    for weights in chroma_w.iter().flatten() {
        ar_shift = ar_shift.min(finest_ar_shift(weights));
    }

    let luma_coeffs = quantise_at(&luma_w, ar_shift);
    let luma_q_f64 = quantized_to_f64(&luma_coeffs, ar_shift);
    if !check_ar_spectrum(&luma_q_f64).passed {
        return None;
    }

    type QuantizedPlane = ([i32; AR_COEFFS], [f64; AR_COEFFS], [f64; AR_COEFFS]);
    let mut chroma_q: [Option<QuantizedPlane>; CHROMA_PLANES] = [None; CHROMA_PLANES];
    for (slot, maybe_w) in chroma_w.iter().enumerate() {
        if let Some(weights) = maybe_w {
            let coeffs = quantise_at(weights, ar_shift);
            let quantized = quantized_to_f64(&coeffs, ar_shift);
            if !check_ar_spectrum(&quantized).passed {
                return None;
            }
            chroma_q[slot] = Some((coeffs, *weights, quantized));
        }
    }

    let luma_var_factor = precompute_clump_var_factor(&luma_q_f64);
    let chroma_var_factors =
        chroma_q.map(|opt| opt.map(|(_, _, quantized)| precompute_clump_var_factor(&quantized)));

    let planes = [ChromaPlane::Cb, ChromaPlane::Cr];
    for grain_scale_shift in 0..=3u32 {
        let mut passes = 0usize;
        let mut luma_sigmas = [0.0f64; PROBE_SEEDS];
        let mut chroma_sigmas = [[0.0f64; PROBE_SEEDS]; CHROMA_PLANES];

        for (i, &seed) in FGSE_SEEDS[..PROBE_SEEDS].iter().enumerate() {
            let luma_t = luma_template(&luma_coeffs, ar_shift, grain_scale_shift, seed);
            let luma_rep = check_template_guard_with_var_factor(
                &luma_t,
                TemplatePlane::Luma,
                luma_var_factor,
                grain_scale_shift,
            );
            luma_sigmas[i] = luma_rep.sigma;
            let mut all_ok = luma_rep.passed;

            for (slot, plane) in planes.iter().enumerate() {
                if let (Some((coeffs, _, _)), Some(var_factor)) = (&chroma_q[slot], chroma_var_factors[slot])
                {
                    let template = chroma_template(coeffs, ar_shift, grain_scale_shift, seed, *plane);
                    let rep = check_template_guard_with_var_factor(
                        &template,
                        TemplatePlane::Chroma(*plane),
                        var_factor,
                        grain_scale_shift,
                    );
                    chroma_sigmas[slot][i] = rep.sigma;
                    all_ok = all_ok && rep.passed;
                }
            }

            if all_ok {
                passes += 1;
            }
        }

        if passes < MIN_PROBE_PASSES {
            continue;
        }

        // Verify AV1 scaling headroom at shift 8 (`peak * 256.0 <= 255.0`), unless `grain_scale_shift == 0`.
        if grain_scale_shift > 0 {
            let luma_med = median_of(&mut luma_sigmas);
            if scaling_peak(luma_targets, luma_med) * 256.0 > 255.0 {
                continue;
            }
            let mut chroma_headroom_ok = true;
            for (slot, maybe_input) in chroma.iter().enumerate() {
                if chroma_q[slot].is_some()
                    && let Some((_, targets)) = maybe_input
                {
                    let med = median_of(&mut chroma_sigmas[slot]);
                    if scaling_peak(targets, med) * 256.0 > 255.0 {
                        chroma_headroom_ok = false;
                        break;
                    }
                }
            }

            if !chroma_headroom_ok {
                continue;
            }
        }

        let chroma_out = std::array::from_fn(|slot| match chroma_q[slot] {
            Some((coeffs, weights, _)) => Some((coeffs, weights)),
            None => chroma[slot].map(|_| ([0; AR_COEFFS], [0.0; AR_COEFFS])),
        });
        return Some(ReconciledAr {
            ar_shift,
            grain_scale_shift,
            luma_coeffs,
            luma_weights: luma_w,
            chroma: chroma_out,
        });
    }

    None
}

/// Reconciles AR weights, shared `ar_shift`, and `grain_scale_shift` across all enabled planes.
///
/// Prefers zero radial damping (`gamma = 1.0`) and the smallest `grain_scale_shift in 0..=3`
/// that passes post-quantization spectral and 8-seed probe template guards while preserving AV1
/// scaling headroom. Falls back to binary-searching radial damping `gamma` in `0.0..=1.0`.
pub(crate) fn reconcile_ar_and_shift(
    luma_weights: &[f64; AR_COEFFS],
    luma_targets: &[(u8, f64)],
    chroma: ChromaReconcileInput<'_>,
) -> ReconciledAr {
    if let Some(reconciled) = try_reconcile_at_gamma(luma_weights, luma_targets, chroma, 1.0) {
        return reconciled;
    }

    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut best = try_reconcile_at_gamma(luma_weights, luma_targets, chroma, 0.0).unwrap_or_else(|| {
        let zero_i32 = [0i32; AR_COEFFS];
        let zero_f64 = [0.0f64; AR_COEFFS];
        ReconciledAr {
            ar_shift: 9,
            grain_scale_shift: 0,
            luma_coeffs: zero_i32,
            luma_weights: zero_f64,
            chroma: chroma.map(|plane| plane.map(|_| (zero_i32, zero_f64))),
        }
    });

    for _ in 0..DAMPING_ITERATIONS {
        let mid = 0.5 * (lo + hi);
        if let Some(reconciled) = try_reconcile_at_gamma(luma_weights, luma_targets, chroma, mid) {
            best = reconciled;
            lo = mid;
        } else {
            hi = mid;
        }
    }

    best
}
