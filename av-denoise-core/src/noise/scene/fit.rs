use super::calibrate::{
    CALM_BASELINE_MIN,
    CALM_CLAMP_RATIO,
    CalibrationSnapshot,
    GAMMA_TOL,
    SPATIAL_ENERGY_FLOOR,
    r_coarse_from_quantiles,
    softmin_log,
    spatial_dof,
    spatial_energy,
    spatial_hint_from_quantiles,
    spatial_plausible_from_quantiles,
    temporal_dc_boost,
};
#[cfg(any(test, feature = "bench-api"))]
use super::calibrate::{cold_start_alpha, estimate_r_coarse, frame_calm_weight};
use super::constants::LUMA_PARAMS;
use super::fit_chroma::{CHROMA_BINS, ChromaBinAccum, fit_chroma_stage};
use super::fit_math::{
    BIC_TUKEY_CUTOFF,
    IrlsMode,
    MAX_IRLS_POINTS,
    chi2_quantile_factor,
    effective_temporal_dof,
    f32_total_key,
    median_u32_in_place,
    quantile_u32_in_place,
    robust_rss,
    sat_hat_pair,
    solve_irls_ridge,
    weighted_median,
};

/// Uniform luma bins spanning `0..=255` for lower-envelope noise estimation.
pub(crate) const LUMA_BINS: usize = 24;

const _: () = assert!(LUMA_BINS <= MAX_IRLS_POINTS);

/// Minimum cells required for a luma or chroma bin to enter the fit.
pub(crate) const MIN_BIN_CELLS: usize = 64;

/// Lower-envelope quantile used to reject positive texture and motion leak.
pub(crate) const LOWER_ENVELOPE_Q: f64 = 0.15;

/// Minimum populated luma bins required to fit a 3-parameter curve instead of a flat sigma.
const MIN_POPULATED_LUMA_BINS: usize = 3;

/// Minimum normalized luma span across populated bins required for a 3-parameter curve.
const MIN_LUMA_SPAN: f64 = 0.15;

/// Maximum standard deviation ratio a colour curve may predict above the scene's flat sigma.
const MAX_CURVE_SIGMA_RATIO: f64 = 3.0;

/// Absolute ceiling on predicted grain standard deviation, in 8-bit codes.
pub(crate) const MAX_SIGMA_CODES: f32 = 48.0;

/// The AV1 luma knots, in 8-bit codes, at which the 3-parameter luma curve is sampled for export.
pub(super) const LUMA_KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

/// The largest 8-bit luma code.
pub(super) const CODE_RANGE: f32 = 255.0;

/// The smallest variance whose log is taken.
pub(super) const LEVEL_FLOOR: f64 = 1.0e-6;

/// Minimum effective sample count used in BIC model selection.
pub(super) const MIN_COUNT: f64 = 10.0;

/// Added to weighted residual mean square before its log in BIC.
const RSS_FLOOR: f64 = 1.0e-3;

/// Ridge strength on the linear and arch luma terms relative to average bin weight.
const LUMA_SLOPE_RIDGE: f64 = 0.002;

/// Maximum downward log-sigma distance below the weighted median before a luma bin is screened.
const LUMA_DOWNWARD_POLE_MARGIN: f64 = 1.50;

/// Maximum upward log-sigma distance above the weighted median before a luma bin is screened.
const LUMA_UPWARD_POLE_MARGIN: f64 = 1.80;

/// Maximum normalized luma distance beyond the populated bin range `min_y..=max_y` over which
/// the 3-parameter luma curve is extrapolated when sampling export knots (`~32` 8-bit codes).
const MAX_LUMA_EXTRAP_REACH: f64 = 0.125;

/// Maximum downward log-sigma drop permitted when extrapolating an export knot outside the
/// populated luma bin range `min_y..=max_y` (`exp(-0.80) = 0.45x`).
const MAX_EDGE_EXTRAP_DROP: f64 = 0.80;

/// The Cb and Cr code of a neutral grey.
const CHROMA_CENTRE: f32 = 128.0;

/// The Cb and Cr distance from grey that reads as full saturation.
pub(super) const CHROMA_RANGE: f32 = 112.0;

/// One cell's grain reading and colour, in 8-bit codes or codes squared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellSample {
    /// The spatial-MAD temporal grain variance, NaN when the cell has too few looks.
    pub level: f32,
    /// Mean orthonormal `8x8` DCT mid-band (`u + v` in `2..=5`) energy, in 8-bit codes squared.
    pub spatial_mid: f32,
    /// Mean orthonormal `8x8` DCT fine-band (`u + v` in `6..=12`) energy, in 8-bit codes squared.
    pub spatial_fine: f32,
    /// The median member speed, in pixels per frame.
    pub motion: f32,
    /// Mean forward-backward confidence across present uncut members, `-1.0` when none.
    pub conf_mean: f32,
    /// The mean of the temporal mean.
    pub luma: f32,
    /// The darkest pixel of the temporal mean.
    pub luma_min: f32,
    /// The brightest pixel of the temporal mean.
    pub luma_max: f32,
    /// The independent members of the stack, the centre included.
    pub looks: f32,
    /// The Cb and Cr distance from grey over 112, at most 1.
    pub saturation: f32,
    /// The saturation times the cosine of the hue angle.
    pub hue_cos: f32,
    /// The saturation times the sine of the hue angle.
    pub hue_sin: f32,
}

impl CellSample {
    /// Sets the colour terms from a mean Cb and Cr in 8-bit codes.
    pub(crate) fn set_chroma(&mut self, cb: f32, cr: f32) {
        let blue = cb - CHROMA_CENTRE;
        let red = cr - CHROMA_CENTRE;
        let distance = (blue * blue + red * red).sqrt();
        let saturation = (distance / CHROMA_RANGE).clamp(0.0, 1.0);

        self.saturation = saturation;
        if distance > 0.0 {
            let scale = saturation / distance;
            self.hue_cos = blue * scale;
            self.hue_sin = red * scale;
        } else {
            self.hue_cos = 0.0;
            self.hue_sin = 0.0;
        }
    }
}

/// The colour groups a scene fit keeps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ColourGroups {
    /// Three-parameter physical luma curve instead of one constant.
    pub luma: bool,
    /// Piecewise-linear saturation hats at knots 0.5 and 1.0.
    pub saturation: bool,
    /// The saturation-weighted hue cosine and sine.
    pub hue: bool,
}

/// A scene's grain standard deviation as a function of colour.
///
/// The standard deviation is `exp(eta)`, with `eta` linear in the kept groups' design columns. A
/// flat fit holds one standard deviation for every colour.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneFit {
    pub(crate) groups: ColourGroups,
    /// The weight of each design column in `eta = log(sigma)`.
    pub(crate) beta: Vec<f32>,
    /// The standard deviation in 8-bit codes of a flat fit.
    pub(crate) flat_sigma: Option<f32>,
    /// Upper bound on predicted standard deviation in 8-bit codes, or `None` when uncapped.
    pub(crate) max_sigma: Option<f32>,
    /// Marginal luma-only grain standard deviations at [LUMA_KNOTS] in 8-bit codes, capped by
    /// `max_sigma`, for `.avds` curve export. `None` falls back to `predict_sigma(luma, 0, 0, 0)`.
    pub(crate) luma_curve_sigmas_codes: Option<[f32; 5]>,
}

impl SceneFit {
    /// A fit with `groups` and design column weights `beta` in log-sigma units.
    #[cfg(test)]
    pub(crate) fn with_groups(groups: ColourGroups, beta: Vec<f32>) -> Self {
        Self {
            groups,
            beta,
            flat_sigma: None,
            max_sigma: None,
            luma_curve_sigmas_codes: None,
        }
    }

    /// A flat fit predicting `sigma` (in 8-bit codes) for every colour.
    pub(crate) fn flat(sigma: f32) -> Self {
        Self {
            groups: ColourGroups::default(),
            beta: Vec::new(),
            flat_sigma: Some(sigma),
            max_sigma: None,
            luma_curve_sigmas_codes: None,
        }
    }

    /// Marginal luma-only grain standard deviations at [LUMA_KNOTS], normalised so 1 is 255 codes.
    pub(crate) fn luma_curve_sigmas(&self) -> [f32; 5] {
        if let Some(sigmas) = self.luma_curve_sigmas_codes {
            return sigmas.map(|sigma| sigma.max(0.0) / CODE_RANGE);
        }

        LUMA_KNOTS.map(|luma| self.predict_sigma(luma as f32, 0.0, 0.0, 0.0).max(0.0) / CODE_RANGE)
    }

    /// The grain standard deviation of a cell of this colour, in 8-bit codes.
    pub fn predict_sigma(&self, luma: f32, saturation: f32, hue_cos: f32, hue_sin: f32) -> f32 {
        if let Some(sigma) = self.flat_sigma {
            return sigma;
        }

        let luma_norm = (f64::from(luma) / f64::from(CODE_RANGE)).clamp(0.0, 1.0);
        let (mut eta, mut column) = if self.groups.luma {
            let c0 = f64::from(self.beta[0]);
            let c1 = f64::from(self.beta[1]);
            let c2 = f64::from(self.beta[2]);
            let luma_eta = c0 + c1 * luma_norm + c2 * luma_norm * (1.0 - luma_norm);
            (luma_eta, LUMA_PARAMS as usize)
        } else {
            (f64::from(self.beta[0]), 1)
        };

        if self.groups.saturation {
            let (mid, high) = sat_hat_pair(f64::from(saturation));
            eta += mid * f64::from(self.beta[column]) + high * f64::from(self.beta[column + 1]);
            column += 2;
        }

        if self.groups.hue {
            eta += f64::from(hue_cos) * f64::from(self.beta[column])
                + f64::from(hue_sin) * f64::from(self.beta[column + 1]);
        }

        let mut sigma = eta.exp() as f32;
        if let Some(cap) = self.max_sigma {
            sigma = sigma.min(cap);
        }

        sigma
    }

    /// The grain variance of a cell of this colour, in 8-bit codes squared.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn predict(&self, luma: f32, saturation: f32, hue_cos: f32, hue_sin: f32) -> f32 {
        let sigma = self.predict_sigma(luma, saturation, hue_cos, hue_sin);
        sigma * sigma
    }
}

/// Summary of one populated luma bin.
#[derive(Clone, Copy)]
struct LumaBinPoint {
    luma_norm: f64,
    eta: f64,
    weight: f64,
}

/// Temporal variance ceiling (8-bit codes squared) treated as confirmed zero, absorbing `f32`
/// `group_variance` rounding on clean panning stacks.
pub(super) const CONFIRMED_ZERO_LEVEL: f64 = 1.0e-8;

/// Accumulator for one uniform luma bin.
#[derive(Default)]
struct LumaBinAccum {
    level_keys: Vec<u32>,
    pos_level_keys: Vec<u32>,
    pos_looks_keys: Vec<u32>,
    spatial_keys: Vec<u32>,
    luma_sum: f64,
    luma_count: usize,
}

impl LumaBinAccum {
    fn clear(&mut self) {
        self.level_keys.clear();
        self.pos_level_keys.clear();
        self.pos_looks_keys.clear();
        self.spatial_keys.clear();
        self.luma_sum = 0.0;
        self.luma_count = 0;
    }
}

/// Reusable scratch buffers for [fit_scene_with_hint], retaining vector capacity across fits.
pub struct SceneFitScratch {
    bins: [LumaBinAccum; LUMA_BINS],
    chroma_bins: [ChromaBinAccum; CHROMA_BINS],
    all_usable_levels: Vec<u32>,
    all_pos_levels: Vec<u32>,
    all_pos_looks: Vec<u32>,
    all_usable_spatial: Vec<u32>,
    all_finite_levels: Vec<u32>,
    coarse_mid_keys: Vec<u32>,
    coarse_fine_keys: Vec<u32>,
    subfloor_mid_keys: Vec<u32>,
    subfloor_fine_keys: Vec<u32>,
    plausible_mid_keys: Vec<u32>,
    plausible_fine_keys: Vec<u32>,
}

impl SceneFitScratch {
    pub fn new() -> Self {
        Self {
            bins: std::array::from_fn(|_| LumaBinAccum::default()),
            chroma_bins: std::array::from_fn(|_| ChromaBinAccum::default()),
            all_usable_levels: Vec::new(),
            all_pos_levels: Vec::new(),
            all_pos_looks: Vec::new(),
            all_usable_spatial: Vec::new(),
            all_finite_levels: Vec::new(),
            coarse_mid_keys: Vec::new(),
            coarse_fine_keys: Vec::new(),
            subfloor_mid_keys: Vec::new(),
            subfloor_fine_keys: Vec::new(),
            plausible_mid_keys: Vec::new(),
            plausible_fine_keys: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for bin in &mut self.bins {
            bin.clear();
        }

        self.all_usable_levels.clear();
        self.all_pos_levels.clear();
        self.all_pos_looks.clear();
        self.all_usable_spatial.clear();
        self.all_finite_levels.clear();
        self.coarse_mid_keys.clear();
        self.coarse_fine_keys.clear();
        self.subfloor_mid_keys.clear();
        self.subfloor_fine_keys.clear();
        self.plausible_mid_keys.clear();
        self.plausible_fine_keys.clear();
    }
}

impl Default for SceneFitScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Fits a scene's grain standard deviation to the cells of its window using analytical cold-start
/// calibration.
#[cfg(any(test, feature = "bench-api"))]
pub fn fit_scene(samples: &[CellSample], limits: (f32, f32)) -> SceneFit {
    let r_coarse = estimate_r_coarse(samples, limits);
    let cal = CalibrationSnapshot {
        alpha_spatial: cold_start_alpha(r_coarse),
        scene_calm_sigma: None,
    };
    let calm_weight = frame_calm_weight(samples, limits);

    fit_scene_calibrated(samples, limits, cal, calm_weight)
}

/// Fits a scene's grain standard deviation and spatial hint while reusing `scratch` across calls.
#[cfg(any(test, feature = "bench-api"))]
pub fn fit_scene_reused(
    samples: &[CellSample],
    limits: (f32, f32),
    scratch: &mut SceneFitScratch,
) -> (SceneFit, f32) {
    let cal = CalibrationSnapshot {
        alpha_spatial: 1.0,
        scene_calm_sigma: None,
    };

    fit_scene_with_hint(samples, limits, cal, 0.85, scratch)
}

/// Computes a bin or frame temporal sigma, returning `Some(0.0)` when the median temporal level
/// confirms zero noise, and evaluating `Q_0.15` over strictly positive cells otherwise.
fn bin_temporal_sigma(
    all_levels: &mut [u32],
    pos_levels: &mut [u32],
    pos_looks: &mut [u32],
    r_coarse: f64,
    floor: f64,
) -> Option<f64> {
    if all_levels.len() < MIN_BIN_CELLS {
        return None;
    }

    if quantile_u32_in_place(all_levels, 0.50) <= CONFIRMED_ZERO_LEVEL {
        return Some(0.0);
    }

    if pos_levels.len() < MIN_BIN_CELLS {
        return None;
    }

    let quantile = quantile_u32_in_place(pos_levels, LOWER_ENVELOPE_Q);
    let median_looks = median_u32_in_place(pos_looks);
    let dof = effective_temporal_dof(f64::from(median_looks), r_coarse);
    let factor = chi2_quantile_factor(dof, LOWER_ENVELOPE_Q);

    Some((quantile / factor).max(floor).sqrt())
}

/// Combines optional temporal and spatial bin sigmas via dual-domain [softmin_log].
pub(super) fn combine_bin_sigmas(
    temporal: Option<f64>,
    spatial: Option<f64>,
    alpha_spatial: f64,
) -> Option<f64> {
    if matches!(temporal, Some(sigma_t) if sigma_t <= 0.0) {
        return Some(0.0);
    }

    match (temporal, spatial) {
        (Some(sigma_t), Some(sigma_s)) => Some(softmin_log(sigma_t, GAMMA_TOL * alpha_spatial * sigma_s)),
        (Some(sigma_t), None) => Some(sigma_t),
        (None, Some(sigma_s)) => Some(alpha_spatial * sigma_s),
        (None, None) => None,
    }
}

/// Computes the intra-scene calm clamp scale factor between 0 and 1 when a degraded frame jumps
/// above `CALM_CLAMP_RATIO * baseline`.
fn calm_clamp_scale(sigma_raw: f64, calm_weight: f32, baseline: Option<f64>) -> f64 {
    if calm_weight >= CALM_BASELINE_MIN || sigma_raw <= 0.0 || !sigma_raw.is_finite() {
        return 1.0;
    }

    let Some(base) = baseline else {
        return 1.0;
    };

    let limit = CALM_CLAMP_RATIO * base;
    if sigma_raw <= limit {
        return 1.0;
    }

    let blend = (f64::from(CALM_BASELINE_MIN) - f64::from(calm_weight)) / f64::from(CALM_BASELINE_MIN);
    let target = (1.0 - blend) * sigma_raw + blend * limit;

    (target / sigma_raw).clamp(0.0, 1.0)
}

/// Fits a scene's grain standard deviation using lower-envelope luma-binned quantiles,
/// dual-domain calibrated spatial `softmin` guarding, and the intra-scene calm baseline clamp.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn fit_scene_calibrated(
    samples: &[CellSample],
    limits: (f32, f32),
    cal: CalibrationSnapshot,
    calm_weight: f32,
) -> SceneFit {
    let mut scratch = SceneFitScratch::new();
    fit_scene_core(samples, limits, cal, calm_weight, &mut scratch, false).0
}

/// Fits a scene's grain standard deviation and computes its spatial grain sigma hint in a single
/// pass over `samples`, reusing allocated buffers in `scratch`.
pub(super) fn fit_scene_with_hint(
    samples: &[CellSample],
    limits: (f32, f32),
    cal: CalibrationSnapshot,
    calm_weight: f32,
    scratch: &mut SceneFitScratch,
) -> (SceneFit, f32) {
    fit_scene_core(samples, limits, cal, calm_weight, scratch, true)
}

/// Computes `(r_coarse, plausible, q_plausible_mid, q_plausible_fine)` from the partitioned
/// `coarse_*_keys` and `subfloor_*_keys` without duplicating selection on the common path where
/// `subfloor_*_keys` is empty.
fn resolve_spatial_quantiles(scratch: &mut SceneFitScratch, need_plausible: bool) -> (f64, bool, f64, f64) {
    let has_subfloor = !scratch.subfloor_fine_keys.is_empty();
    let (plausible, q_plausible_mid, q_plausible_fine) = if !need_plausible {
        (false, 0.0, 0.0)
    } else if has_subfloor {
        // Copy coarse keys before `quantile_u32_in_place` compacts `coarse_*_keys` in place.
        scratch
            .plausible_mid_keys
            .extend_from_slice(&scratch.coarse_mid_keys);
        scratch
            .plausible_mid_keys
            .extend_from_slice(&scratch.subfloor_mid_keys);
        scratch
            .plausible_fine_keys
            .extend_from_slice(&scratch.coarse_fine_keys);
        scratch
            .plausible_fine_keys
            .extend_from_slice(&scratch.subfloor_fine_keys);
        let q_mid = quantile_u32_in_place(&mut scratch.plausible_mid_keys, LOWER_ENVELOPE_Q);
        let q_fine = quantile_u32_in_place(&mut scratch.plausible_fine_keys, LOWER_ENVELOPE_Q);
        (spatial_plausible_from_quantiles(q_mid, q_fine), q_mid, q_fine)
    } else if scratch.coarse_fine_keys.is_empty() {
        (false, 0.0, 0.0)
    } else {
        let q_mid = quantile_u32_in_place(&mut scratch.coarse_mid_keys, LOWER_ENVELOPE_Q);
        let q_fine = quantile_u32_in_place(&mut scratch.coarse_fine_keys, LOWER_ENVELOPE_Q);
        let r_coarse = if scratch.coarse_mid_keys.len() < MIN_BIN_CELLS {
            1.0
        } else {
            r_coarse_from_quantiles(q_mid, q_fine)
        };
        return (
            r_coarse,
            spatial_plausible_from_quantiles(q_mid, q_fine),
            q_mid,
            q_fine,
        );
    };

    let r_coarse = if scratch.coarse_mid_keys.len() < MIN_BIN_CELLS {
        1.0
    } else {
        let q_coarse_mid = quantile_u32_in_place(&mut scratch.coarse_mid_keys, LOWER_ENVELOPE_Q);
        let q_coarse_fine = quantile_u32_in_place(&mut scratch.coarse_fine_keys, LOWER_ENVELOPE_Q);
        r_coarse_from_quantiles(q_coarse_mid, q_coarse_fine)
    };

    (r_coarse, plausible, q_plausible_mid, q_plausible_fine)
}

fn fit_scene_core(
    samples: &[CellSample],
    limits: (f32, f32),
    cal: CalibrationSnapshot,
    calm_weight: f32,
    scratch: &mut SceneFitScratch,
    compute_hint: bool,
) -> (SceneFit, f32) {
    scratch.clear();
    let (low, high) = limits;
    let mut any_finite = false;
    let mut any_unclipped_finite = false;
    let mut usable_temporal = 0usize;

    for sample in samples {
        let level_finite = sample.level.is_finite();
        any_finite |= level_finite;

        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        if sample.spatial_mid.is_finite()
            && sample.spatial_fine.is_finite()
            && sample.spatial_mid >= 0.0
            && sample.spatial_fine >= 0.0
        {
            let mid_key = f32_total_key(sample.spatial_mid);
            let fine_key = f32_total_key(sample.spatial_fine);
            if f64::from(sample.spatial_mid) > SPATIAL_ENERGY_FLOOR
                && f64::from(sample.spatial_fine) > SPATIAL_ENERGY_FLOOR
            {
                scratch.coarse_mid_keys.push(mid_key);
                scratch.coarse_fine_keys.push(fine_key);
            } else {
                scratch.subfloor_mid_keys.push(mid_key);
                scratch.subfloor_fine_keys.push(fine_key);
            }
        }

        let sp_energy = spatial_energy(sample);
        let has_spatial = sp_energy > SPATIAL_ENERGY_FLOOR;
        if level_finite || has_spatial {
            any_unclipped_finite = true;
        }

        let has_temporal = level_finite && sample.level >= 0.0;
        if !has_temporal && !has_spatial {
            continue;
        }

        let bin_idx = luma_bin_index(sample.luma);
        scratch.bins[bin_idx].luma_sum += f64::from(sample.luma);
        scratch.bins[bin_idx].luma_count += 1;

        if has_temporal {
            usable_temporal += 1;
            let level_key = f32_total_key(sample.level);
            scratch.bins[bin_idx].level_keys.push(level_key);
            if f64::from(sample.level) > CONFIRMED_ZERO_LEVEL {
                let looks_key = f32_total_key(sample.looks);
                scratch.bins[bin_idx].pos_level_keys.push(level_key);
                scratch.bins[bin_idx].pos_looks_keys.push(looks_key);
            }
        }

        if has_spatial {
            let sp_key = f32_total_key(sp_energy as f32);
            scratch.bins[bin_idx].spatial_keys.push(sp_key);
            scratch.all_usable_spatial.push(sp_key);
        }
    }

    let need_plausible = compute_hint || (usable_temporal == 0 && cal.scene_calm_sigma.is_none());
    let (r_coarse, plausible, q_plausible_mid, q_plausible_fine) =
        resolve_spatial_quantiles(scratch, need_plausible);

    let (spatial_hint, cached_q_sp) = if compute_hint && plausible && !scratch.all_usable_spatial.is_empty() {
        let q_sp = quantile_u32_in_place(&mut scratch.all_usable_spatial, LOWER_ENVELOPE_Q);
        let hint = spatial_hint_from_quantiles(q_plausible_mid, q_plausible_fine, q_sp, r_coarse);
        (hint, Some(q_sp))
    } else {
        (0.0, None)
    };

    let sp_factor = chi2_quantile_factor(spatial_dof(r_coarse), LOWER_ENVELOPE_Q);
    let usable_spatial = scratch.all_usable_spatial.len();
    if usable_temporal == 0 && usable_spatial == 0 {
        if !any_finite || any_unclipped_finite {
            return (SceneFit::flat(0.0), spatial_hint);
        }

        for sample in samples {
            if sample.level.is_finite() {
                scratch.all_finite_levels.push(f32_total_key(sample.level));
            }
        }
        let median_level = quantile_u32_in_place(&mut scratch.all_finite_levels, 0.5);
        let sigma = (median_level.max(0.0).sqrt() as f32).min(MAX_SIGMA_CODES);
        return (SceneFit::flat(sigma), spatial_hint);
    }

    if usable_temporal == 0 && cal.scene_calm_sigma.is_none() && !plausible {
        return (SceneFit::flat(0.0), spatial_hint);
    }

    if usable_temporal < MIN_BIN_CELLS && usable_spatial < MIN_BIN_CELLS {
        let sigma_raw = if usable_temporal > 0 {
            for bin in &scratch.bins {
                scratch.all_usable_levels.extend_from_slice(&bin.level_keys);
            }
            let med = quantile_u32_in_place(&mut scratch.all_usable_levels, 0.5);
            if med <= CONFIRMED_ZERO_LEVEL {
                0.0
            } else {
                med.max(0.0).sqrt()
            }
        } else {
            cal.alpha_spatial
                * quantile_u32_in_place(&mut scratch.all_usable_spatial, 0.5)
                    .max(0.0)
                    .sqrt()
        };
        let scale = calm_clamp_scale(sigma_raw, calm_weight, cal.scene_calm_sigma);
        let sigma = ((sigma_raw * scale) as f32).min(MAX_SIGMA_CODES);
        return (SceneFit::flat(sigma), spatial_hint);
    }

    let mut raw_points: Vec<(f64, f64, usize)> = Vec::with_capacity(LUMA_BINS);
    for bin in &mut scratch.bins {
        let t_count = bin.level_keys.len();
        let s_count = bin.spatial_keys.len();
        let sigma_s = if s_count >= MIN_BIN_CELLS {
            let quantile = quantile_u32_in_place(&mut bin.spatial_keys, LOWER_ENVELOPE_Q);
            Some((quantile / sp_factor).max(LEVEL_FLOOR).sqrt())
        } else {
            None
        };
        let sigma_t_raw = bin_temporal_sigma(
            &mut bin.level_keys,
            &mut bin.pos_level_keys,
            &mut bin.pos_looks_keys,
            r_coarse,
            LEVEL_FLOOR,
        );
        let sigma_t = sigma_t_raw.map(|raw| {
            if raw > 0.0 {
                raw * temporal_dc_boost(r_coarse, raw, sigma_s)
            } else {
                0.0
            }
        });

        let Some(sigma) = combine_bin_sigmas(sigma_t, sigma_s, cal.alpha_spatial) else {
            continue;
        };

        let mean_luma = bin.luma_sum / bin.luma_count.max(1) as f64;
        let luma_norm = (mean_luma / f64::from(CODE_RANGE)).clamp(0.0, 1.0);
        let count = t_count.max(s_count);

        raw_points.push((luma_norm, sigma, count));
    }

    let total_bin_cells: usize = raw_points.iter().map(|(_, _, count)| *count).sum();
    let zero_bin_cells: usize = raw_points
        .iter()
        .filter(|(_, sigma, _)| *sigma <= 0.0)
        .map(|(_, _, count)| *count)
        .sum();
    if !raw_points.is_empty() && zero_bin_cells * 2 >= total_bin_cells {
        return (SceneFit::flat(0.0), spatial_hint);
    }

    let points: Vec<LumaBinPoint> = raw_points
        .into_iter()
        .filter(|(_, sigma, _)| *sigma > 0.0)
        .map(|(luma_norm, sigma, count)| LumaBinPoint {
            luma_norm,
            eta: sigma.ln(),
            weight: (count as f64).sqrt(),
        })
        .collect();

    let luma_span = if points.len() >= 2 {
        let min_y = points
            .iter()
            .map(|point| point.luma_norm)
            .fold(f64::INFINITY, f64::min);
        let max_y = points
            .iter()
            .map(|point| point.luma_norm)
            .fold(f64::NEG_INFINITY, f64::max);
        max_y - min_y
    } else {
        0.0
    };

    if points.len() < MIN_POPULATED_LUMA_BINS || luma_span < MIN_LUMA_SPAN {
        let sigma_s = if usable_spatial >= MIN_BIN_CELLS {
            let quantile = cached_q_sp
                .unwrap_or_else(|| quantile_u32_in_place(&mut scratch.all_usable_spatial, LOWER_ENVELOPE_Q));
            Some((quantile / sp_factor).max(0.0).sqrt())
        } else {
            None
        };
        if usable_temporal >= MIN_BIN_CELLS {
            for sample in samples {
                let inside = sample.luma_min > low && sample.luma_max < high;
                if inside && sample.level.is_finite() && sample.level >= 0.0 {
                    let level_key = f32_total_key(sample.level);
                    scratch.all_usable_levels.push(level_key);
                    if f64::from(sample.level) > CONFIRMED_ZERO_LEVEL {
                        scratch.all_pos_levels.push(level_key);
                        scratch.all_pos_looks.push(f32_total_key(sample.looks));
                    }
                }
            }
        }
        let sigma_t_raw = bin_temporal_sigma(
            &mut scratch.all_usable_levels,
            &mut scratch.all_pos_levels,
            &mut scratch.all_pos_looks,
            r_coarse,
            0.0,
        );
        let sigma_t = sigma_t_raw.map(|raw| {
            if raw > 0.0 {
                raw * temporal_dc_boost(r_coarse, raw, sigma_s)
            } else {
                0.0
            }
        });
        let sigma_raw = combine_bin_sigmas(sigma_t, sigma_s, cal.alpha_spatial).unwrap_or(0.0);
        let scale = calm_clamp_scale(sigma_raw, calm_weight, cal.scene_calm_sigma);
        let sigma = ((sigma_raw * scale) as f32).min(MAX_SIGMA_CODES);
        return (SceneFit::flat(sigma), spatial_hint);
    }

    let (luma_on, luma_beta, flat_eta, min_y, max_y) = fit_luma_curve(&points);
    let flat_sigma = flat_eta.exp();
    let clamp_scale = calm_clamp_scale(flat_sigma, calm_weight, cal.scene_calm_sigma);
    let clamp_shift = if clamp_scale < 1.0 { clamp_scale.ln() } else { 0.0 };
    let effective_flat_sigma = flat_sigma * clamp_scale;
    let max_sigma = (effective_flat_sigma * MAX_CURVE_SIGMA_RATIO).min(f64::from(MAX_SIGMA_CODES)) as f32;

    let eval_luma_eta_raw = |luma_norm: f64| -> f64 {
        if luma_on {
            luma_beta[0] + luma_beta[1] * luma_norm + luma_beta[2] * luma_norm * (1.0 - luma_norm)
        } else {
            luma_beta[0]
        }
    };

    let eval_export_luma_eta = |luma_norm: f64| -> (f64, bool) {
        let raw = eval_luma_eta_raw(luma_norm);
        if !luma_on {
            return (raw, false);
        }

        let clamped_y = luma_norm.clamp(
            (min_y - MAX_LUMA_EXTRAP_REACH).max(0.0),
            (max_y + MAX_LUMA_EXTRAP_REACH).min(1.0),
        );
        let mut guarded = eval_luma_eta_raw(clamped_y);
        if luma_norm < min_y {
            guarded = guarded.max(eval_luma_eta_raw(min_y) - MAX_EDGE_EXTRAP_DROP);
        } else if luma_norm > max_y {
            guarded = guarded.max(eval_luma_eta_raw(max_y) - MAX_EDGE_EXTRAP_DROP);
        }

        let changed = (guarded - raw).abs() > 1.0e-12;
        (guarded, changed)
    };

    let chroma_fit = if usable_temporal >= MIN_BIN_CELLS || usable_spatial >= MIN_BIN_CELLS {
        fit_chroma_stage(
            samples,
            limits,
            eval_luma_eta_raw,
            r_coarse,
            sp_factor,
            cal.alpha_spatial,
            &mut scratch.chroma_bins,
        )
    } else {
        None
    };

    let (sat_on, hue_on, dc0, chroma_weights, marginal_scale) = match chroma_fit {
        Some(fitted) => fitted,
        None => (false, false, 0.0, Vec::new(), 1.0),
    };

    let mut beta = Vec::with_capacity(LUMA_PARAMS as usize + 4);
    if luma_on {
        beta.push((luma_beta[0] + clamp_shift + dc0) as f32);
        beta.push(luma_beta[1] as f32);
        beta.push(luma_beta[2] as f32);
    } else {
        beta.push((luma_beta[0] + clamp_shift + dc0) as f32);
    }
    beta.extend(chroma_weights.into_iter().map(|weight| weight as f32));

    let groups = ColourGroups {
        luma: luma_on,
        saturation: sat_on,
        hue: hue_on,
    };

    let mut edge_clamped = false;
    let export_etas = LUMA_KNOTS.map(|knot| {
        let luma_norm = knot / f64::from(CODE_RANGE);
        let (eta, changed) = eval_export_luma_eta(luma_norm);
        edge_clamped |= changed;
        eta
    });

    let luma_curve_sigmas_codes = if sat_on || hue_on || edge_clamped {
        let curve = export_etas.map(|eta| {
            let sigma = ((eta + clamp_shift).exp() * marginal_scale) as f32;
            sigma.min(max_sigma)
        });
        Some(curve)
    } else {
        None
    };

    let fit = SceneFit {
        groups,
        beta,
        flat_sigma: None,
        max_sigma: Some(max_sigma),
        luma_curve_sigmas_codes,
    };

    (fit, spatial_hint)
}

pub(super) fn luma_bin_index(luma: f32) -> usize {
    let normalized = (luma / CODE_RANGE).clamp(0.0, 1.0);
    let scaled = (normalized * LUMA_BINS as f32).floor() as usize;

    scaled.min(LUMA_BINS - 1)
}

pub(super) fn bic_score(rss: f64, params: usize, n_eff: f64) -> f64 {
    n_eff * (rss + RSS_FLOOR).ln() + (params as f64) * n_eff.ln()
}

/// Fits flat (`[1]`) and 3-parameter (`[1, y, y*(1-y)]`) luma models with pole screening and
/// Huber-to-Tukey IRLS, selecting by shared-cutoff robust BIC.
fn fit_luma_curve(points: &[LumaBinPoint]) -> (bool, [f64; 3], f64, f64, f64) {
    let mut median_pairs = [(0.0_f64, 0.0_f64); MAX_IRLS_POINTS];
    for (slot, point) in median_pairs.iter_mut().zip(points.iter()) {
        *slot = (point.eta, point.weight);
    }
    let flat_eta = weighted_median(&mut median_pairs[..points.len()]);

    let low_cut = flat_eta - LUMA_DOWNWARD_POLE_MARGIN;
    let high_cut = flat_eta + LUMA_UPWARD_POLE_MARGIN;
    let mut kept = [LumaBinPoint {
        luma_norm: 0.0,
        eta: 0.0,
        weight: 0.0,
    }; MAX_IRLS_POINTS];
    let mut kept_len = 0usize;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &point in points {
        if point.eta >= low_cut && point.eta <= high_cut {
            kept[kept_len] = point;
            kept_len += 1;
            min_y = min_y.min(point.luma_norm);
            max_y = max_y.max(point.luma_norm);
        }
    }

    let kept_luma_span = if kept_len >= 2 { max_y - min_y } else { 0.0 };
    if kept_len < MIN_POPULATED_LUMA_BINS || kept_luma_span < MIN_LUMA_SPAN {
        return (false, [flat_eta, 0.0, 0.0], flat_eta, 0.0, 1.0);
    }

    let mut basis_1 = [[1.0_f64]; MAX_IRLS_POINTS];
    let mut basis_3 = [[0.0_f64; 3]; MAX_IRLS_POINTS];
    let mut etas = [0.0_f64; MAX_IRLS_POINTS];
    let mut weights = [0.0_f64; MAX_IRLS_POINTS];
    let mut weight_sum = 0.0;
    for i in 0..kept_len {
        let point = kept[i];
        let luma_norm = point.luma_norm;
        basis_1[i] = [1.0];
        basis_3[i] = [1.0, luma_norm, luma_norm * (1.0 - luma_norm)];
        etas[i] = point.eta;
        weights[i] = point.weight;
        weight_sum += point.weight;
    }

    let flat_m = solve_irls_ridge(
        &basis_1[..kept_len],
        &etas[..kept_len],
        &weights[..kept_len],
        [0.0],
        [flat_eta],
        IrlsMode::Symmetric,
    )
    .map_or(flat_eta, |sol| sol[0]);

    let ridge_slope = LUMA_SLOPE_RIDGE * weight_sum / kept_len as f64;
    let solved = solve_irls_ridge(
        &basis_3[..kept_len],
        &etas[..kept_len],
        &weights[..kept_len],
        [0.0, ridge_slope, ridge_slope],
        [flat_m, 0.0, 0.0],
        IrlsMode::DownwardProtected,
    );
    let Some(beta_3) = solved else {
        return (false, [flat_m, 0.0, 0.0], flat_m, min_y, max_y);
    };

    let rss_flat = robust_rss(
        &basis_1[..kept_len],
        &etas[..kept_len],
        &weights[..kept_len],
        weight_sum,
        [flat_m],
        BIC_TUKEY_CUTOFF,
    );
    let rss_3 = robust_rss(
        &basis_3[..kept_len],
        &etas[..kept_len],
        &weights[..kept_len],
        weight_sum,
        beta_3,
        BIC_TUKEY_CUTOFF,
    );
    let n_eff = (kept_len as f64).max(MIN_COUNT);

    let use_luma = bic_score(rss_3, 3, n_eff) < bic_score(rss_flat, 1, n_eff);
    if use_luma {
        (true, beta_3, flat_m, min_y, max_y)
    } else {
        (false, [flat_m, 0.0, 0.0], flat_m, min_y, max_y)
    }
}
