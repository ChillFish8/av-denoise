use super::calibrate::{
    CALM_BASELINE_MIN,
    CALM_CLAMP_RATIO,
    CalibrationSnapshot,
    GAMMA_TOL,
    SPATIAL_ENERGY_FLOOR,
    estimate_r_coarse,
    softmin_log,
    spatial_dof,
    spatial_energy,
    spatial_grain_plausible,
    temporal_dc_boost,
};
#[cfg(any(test, feature = "bench-api"))]
use super::calibrate::{cold_start_alpha, frame_calm_weight};
use super::constants::LUMA_PARAMS;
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
    solve_dense_ridge,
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
const LEVEL_FLOOR: f64 = 1.0e-6;

/// Minimum effective sample count used in BIC model selection.
const MIN_COUNT: f64 = 10.0;

/// Added to weighted residual mean square before its log in BIC.
const RSS_FLOOR: f64 = 1.0e-3;

/// Ridge strength on the linear and arch luma terms relative to average bin weight.
const LUMA_SLOPE_RIDGE: f64 = 0.002;

/// Maximum downward log-sigma distance below the weighted median before a luma bin is screened.
const LUMA_DOWNWARD_POLE_MARGIN: f64 = 1.50;

/// Maximum upward log-sigma distance above the weighted median before a luma bin is screened.
const LUMA_UPWARD_POLE_MARGIN: f64 = 1.80;

/// Ridge strength on chroma terms relative to average chroma bin weight.
const CHROMA_TERM_RIDGE: f64 = 0.02;

/// The Cb and Cr code of a neutral grey.
const CHROMA_CENTRE: f32 = 128.0;

/// The Cb and Cr distance from grey that reads as full saturation.
pub(super) const CHROMA_RANGE: f32 = 112.0;

/// Saturation below which a cell enters the neutral chroma bin.
const CHROMA_NEUTRAL_CUTOFF: f32 = 0.05;

/// Saturation threshold for chroma covariate balance.
const CHROMA_BALANCE_SAT: f64 = 0.18;

/// Upper edges of the saturation bands above [CHROMA_NEUTRAL_CUTOFF].
const CHROMA_SAT_EDGES: [f32; 5] = [0.15, 0.25, 0.45, 0.70, 1.01];

/// Number of saturation bands above [CHROMA_NEUTRAL_CUTOFF].
const CHROMA_SAT_BANDS: usize = CHROMA_SAT_EDGES.len();

/// Number of hue quadrants.
const CHROMA_HUE_QUADRANTS: usize = 4;

/// Total chroma bins: 1 neutral bin plus `5 x 4` saturated bins.
const CHROMA_BINS: usize = 1 + CHROMA_SAT_BANDS * CHROMA_HUE_QUADRANTS;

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

/// Summary of one populated chroma bin.
struct ChromaBinPoint {
    sat: f64,
    hue_cos: f64,
    hue_sin: f64,
    residual_eta: f64,
    weight: f64,
    count: usize,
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

/// Accumulator for one chroma bin.
#[derive(Default)]
struct ChromaBinAccum {
    norm_level_keys: Vec<u32>,
    looks_keys: Vec<u32>,
    norm_spatial_keys: Vec<u32>,
    sat_sum: f64,
    cos_sum: f64,
    sin_sum: f64,
    cell_count: usize,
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
fn combine_bin_sigmas(temporal: Option<f64>, spatial: Option<f64>, alpha_spatial: f64) -> Option<f64> {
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

/// Computes the intra-scene calm clamp scale factor in `(0, 1]` when a degraded frame jumps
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
pub(crate) fn fit_scene_calibrated(
    samples: &[CellSample],
    limits: (f32, f32),
    cal: CalibrationSnapshot,
    calm_weight: f32,
) -> SceneFit {
    let (low, high) = limits;
    let r_coarse = estimate_r_coarse(samples, limits);
    let sp_factor = chi2_quantile_factor(spatial_dof(r_coarse), LOWER_ENVELOPE_Q);

    let mut bins: [LumaBinAccum; LUMA_BINS] = std::array::from_fn(|_| LumaBinAccum::default());
    let mut all_usable_levels: Vec<u32> = Vec::new();
    let mut all_pos_levels: Vec<u32> = Vec::new();
    let mut all_pos_looks: Vec<u32> = Vec::new();
    let mut all_usable_spatial: Vec<u32> = Vec::new();
    let mut all_finite_levels: Vec<u32> = Vec::new();
    let mut any_unclipped_finite = false;

    for sample in samples {
        let level_finite = sample.level.is_finite();
        if level_finite {
            all_finite_levels.push(f32_total_key(sample.level));
        }

        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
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
        bins[bin_idx].luma_sum += f64::from(sample.luma);
        bins[bin_idx].luma_count += 1;

        if has_temporal {
            let level_key = f32_total_key(sample.level);
            bins[bin_idx].level_keys.push(level_key);
            all_usable_levels.push(level_key);
            if f64::from(sample.level) > CONFIRMED_ZERO_LEVEL {
                let looks_key = f32_total_key(sample.looks);
                bins[bin_idx].pos_level_keys.push(level_key);
                bins[bin_idx].pos_looks_keys.push(looks_key);
                all_pos_levels.push(level_key);
                all_pos_looks.push(looks_key);
            }
        }

        if has_spatial {
            let sp_key = f32_total_key(sp_energy as f32);
            bins[bin_idx].spatial_keys.push(sp_key);
            all_usable_spatial.push(sp_key);
        }
    }

    let usable_temporal = all_usable_levels.len();
    let usable_spatial = all_usable_spatial.len();
    if usable_temporal == 0 && usable_spatial == 0 {
        if all_finite_levels.is_empty() || any_unclipped_finite {
            return SceneFit::flat(0.0);
        }

        let median_level = quantile_u32_in_place(&mut all_finite_levels, 0.5);
        let sigma = (median_level.max(0.0).sqrt() as f32).min(MAX_SIGMA_CODES);
        return SceneFit::flat(sigma);
    }

    if usable_temporal == 0 && cal.scene_calm_sigma.is_none() && !spatial_grain_plausible(samples, limits) {
        return SceneFit::flat(0.0);
    }

    if usable_temporal < MIN_BIN_CELLS && usable_spatial < MIN_BIN_CELLS {
        let sigma_raw = if usable_temporal > 0 {
            let med = quantile_u32_in_place(&mut all_usable_levels, 0.5);
            if med <= CONFIRMED_ZERO_LEVEL {
                0.0
            } else {
                med.max(0.0).sqrt()
            }
        } else {
            cal.alpha_spatial
                * quantile_u32_in_place(&mut all_usable_spatial, 0.5)
                    .max(0.0)
                    .sqrt()
        };
        let scale = calm_clamp_scale(sigma_raw, calm_weight, cal.scene_calm_sigma);
        let sigma = ((sigma_raw * scale) as f32).min(MAX_SIGMA_CODES);
        return SceneFit::flat(sigma);
    }

    let mut raw_points: Vec<(f64, f64, usize)> = Vec::with_capacity(LUMA_BINS);
    for bin in &mut bins {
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
        return SceneFit::flat(0.0);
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
            let quantile = quantile_u32_in_place(&mut all_usable_spatial, LOWER_ENVELOPE_Q);
            Some((quantile / sp_factor).max(0.0).sqrt())
        } else {
            None
        };
        let sigma_t_raw = bin_temporal_sigma(
            &mut all_usable_levels,
            &mut all_pos_levels,
            &mut all_pos_looks,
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
        return SceneFit::flat(sigma);
    }

    let (luma_on, luma_beta, flat_eta) = fit_luma_curve(&points);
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

    let chroma_fit = if usable_temporal >= MIN_BIN_CELLS || usable_spatial >= MIN_BIN_CELLS {
        fit_chroma_stage(
            samples,
            limits,
            eval_luma_eta_raw,
            r_coarse,
            sp_factor,
            cal.alpha_spatial,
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

    let luma_curve_sigmas_codes = if sat_on || hue_on {
        let curve = LUMA_KNOTS.map(|knot| {
            let luma_norm = knot / f64::from(CODE_RANGE);
            let sigma = ((eval_luma_eta_raw(luma_norm) + clamp_shift).exp() * marginal_scale) as f32;
            sigma.min(max_sigma)
        });
        Some(curve)
    } else {
        None
    };

    SceneFit {
        groups,
        beta,
        flat_sigma: None,
        max_sigma: Some(max_sigma),
        luma_curve_sigmas_codes,
    }
}

pub(super) fn luma_bin_index(luma: f32) -> usize {
    let normalized = (luma / CODE_RANGE).clamp(0.0, 1.0);
    let scaled = (normalized * LUMA_BINS as f32).floor() as usize;

    scaled.min(LUMA_BINS - 1)
}

fn bic_score(rss: f64, params: usize, n_eff: f64) -> f64 {
    n_eff * (rss + RSS_FLOOR).ln() + (params as f64) * n_eff.ln()
}

/// Fits flat (`[1]`) and 3-parameter (`[1, y, y*(1-y)]`) luma models with pole screening and
/// Huber-to-Tukey IRLS, selecting by shared-cutoff robust BIC.
fn fit_luma_curve(points: &[LumaBinPoint]) -> (bool, [f64; 3], f64) {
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
        return (false, [flat_eta, 0.0, 0.0], flat_eta);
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
        return (false, [flat_m, 0.0, 0.0], flat_m);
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
        (true, beta_3, flat_m)
    } else {
        (false, [flat_m, 0.0, 0.0], flat_m)
    }
}

fn chroma_bin_index(sample: &CellSample) -> usize {
    if sample.saturation < CHROMA_NEUTRAL_CUTOFF {
        return 0;
    }

    let sat_band = CHROMA_SAT_EDGES
        .iter()
        .position(|&edge| sample.saturation < edge)
        .unwrap_or(CHROMA_SAT_BANDS - 1);
    let quadrant = match (sample.hue_cos >= 0.0, sample.hue_sin >= 0.0) {
        (true, true) => 0,
        (false, true) => 1,
        (false, false) => 2,
        (true, false) => 3,
    };

    1 + sat_band * CHROMA_HUE_QUADRANTS + quadrant
}

/// Fits optional BIC-selected saturation and hue residuals relative to the unclamped luma curve,
/// guarding each chroma bin with the dual-domain `softmin` against temporal spikes.
///
/// Returns `(sat_on, hue_on, dc0, chroma_weights, marginal_scale)` when chroma terms improve BIC.
fn fit_chroma_stage(
    samples: &[CellSample],
    limits: (f32, f32),
    eval_luma_eta_raw: impl Fn(f64) -> f64,
    r_coarse: f64,
    sp_factor: f64,
    alpha_spatial: f64,
) -> Option<(bool, bool, f64, Vec<f64>, f64)> {
    let (low, high) = limits;
    let mut bins: [ChromaBinAccum; CHROMA_BINS] = std::array::from_fn(|_| ChromaBinAccum::default());

    for sample in samples {
        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        let has_temporal = sample.level.is_finite() && f64::from(sample.level) > CONFIRMED_ZERO_LEVEL;
        let sp_energy = spatial_energy(sample);
        let has_spatial = sp_energy > SPATIAL_ENERGY_FLOOR;
        if !has_temporal && !has_spatial {
            continue;
        }

        let luma_norm = (f64::from(sample.luma) / f64::from(CODE_RANGE)).clamp(0.0, 1.0);
        let sigma_luma = eval_luma_eta_raw(luma_norm).exp();
        let inv_luma_var = 1.0 / (sigma_luma * sigma_luma);
        if !inv_luma_var.is_finite() || inv_luma_var <= 0.0 {
            continue;
        }

        let bin_idx = chroma_bin_index(sample);
        let mut added = false;
        if has_temporal {
            let norm_level = (f64::from(sample.level) * inv_luma_var) as f32;
            if norm_level.is_finite() && norm_level > 0.0 {
                bins[bin_idx].norm_level_keys.push(f32_total_key(norm_level));
                bins[bin_idx].looks_keys.push(f32_total_key(sample.looks));
                added = true;
            }
        }
        if has_spatial {
            let norm_spatial = (sp_energy * inv_luma_var) as f32;
            if norm_spatial.is_finite() && norm_spatial > 0.0 {
                bins[bin_idx].norm_spatial_keys.push(f32_total_key(norm_spatial));
                added = true;
            }
        }

        if added {
            bins[bin_idx].sat_sum += f64::from(sample.saturation);
            bins[bin_idx].cos_sum += f64::from(sample.hue_cos);
            bins[bin_idx].sin_sum += f64::from(sample.hue_sin);
            bins[bin_idx].cell_count += 1;
        }
    }

    let mut points: Vec<ChromaBinPoint> = Vec::with_capacity(CHROMA_BINS);
    let mut high_sat_bins = 0usize;
    for bin in &mut bins {
        let t_count = bin.norm_level_keys.len();
        let s_count = bin.norm_spatial_keys.len();
        let sigma_s_res = if s_count >= MIN_BIN_CELLS {
            let quantile = quantile_u32_in_place(&mut bin.norm_spatial_keys, LOWER_ENVELOPE_Q);
            Some((quantile / sp_factor).max(LEVEL_FLOOR).sqrt())
        } else {
            None
        };
        let sigma_t_res_raw = if t_count >= MIN_BIN_CELLS {
            let quantile = quantile_u32_in_place(&mut bin.norm_level_keys, LOWER_ENVELOPE_Q);
            let median_looks = median_u32_in_place(&mut bin.looks_keys);
            let dof = effective_temporal_dof(f64::from(median_looks), r_coarse);
            let factor = chi2_quantile_factor(dof, LOWER_ENVELOPE_Q);
            Some((quantile / factor).max(LEVEL_FLOOR).sqrt())
        } else {
            None
        };
        let sigma_t_res = sigma_t_res_raw.map(|raw| raw * temporal_dc_boost(r_coarse, raw, sigma_s_res));

        let Some(sigma_res) = combine_bin_sigmas(sigma_t_res, sigma_s_res, alpha_spatial) else {
            continue;
        };

        let residual_eta = sigma_res.max(LEVEL_FLOOR.sqrt()).ln();
        let inv_count = 1.0 / bin.cell_count.max(1) as f64;
        let sat = bin.sat_sum * inv_count;
        let hue_cos = bin.cos_sum * inv_count;
        let hue_sin = bin.sin_sum * inv_count;
        if sat >= CHROMA_BALANCE_SAT {
            high_sat_bins += 1;
        }

        let count = t_count.max(s_count);
        points.push(ChromaBinPoint {
            sat,
            hue_cos,
            hue_sin,
            residual_eta,
            weight: (count as f64).sqrt(),
            count,
        });
    }

    if points.len() < 2 || high_sat_bins < 2 {
        return None;
    }

    let weight_sum: f64 = points.iter().map(|point| point.weight).sum();
    let ridge_chroma = CHROMA_TERM_RIDGE * weight_sum / points.len() as f64;
    let chroma_n_eff = (points.len() as f64).max(MIN_COUNT);

    let mut best_bic = f64::INFINITY;
    let mut best: Option<(bool, bool, f64, Vec<f64>)> = None;

    for (sat_on, hue_on) in [(false, false), (true, false), (false, true), (true, true)] {
        let (dc0, weights, rss) = match (sat_on, hue_on) {
            (false, false) => {
                let dc0 = points
                    .iter()
                    .map(|point| point.weight * point.residual_eta)
                    .sum::<f64>()
                    / weight_sum;
                let rss = points
                    .iter()
                    .map(|point| {
                        let diff = point.residual_eta - dc0;
                        point.weight * diff * diff
                    })
                    .sum::<f64>()
                    / weight_sum;
                (dc0, Vec::new(), rss)
            },
            (true, false) => {
                let Some((sol, rss)) = solve_chroma_subset::<3>(&points, weight_sum, ridge_chroma, |point| {
                    let (mid, high) = sat_hat_pair(point.sat);
                    [1.0, mid, high]
                }) else {
                    continue;
                };
                (sol[0], vec![sol[1], sol[2]], rss)
            },
            (false, true) => {
                let Some((sol, rss)) = solve_chroma_subset::<3>(&points, weight_sum, ridge_chroma, |point| {
                    [1.0, point.hue_cos, point.hue_sin]
                }) else {
                    continue;
                };
                (sol[0], vec![sol[1], sol[2]], rss)
            },
            (true, true) => {
                let Some((sol, rss)) = solve_chroma_subset::<5>(&points, weight_sum, ridge_chroma, |point| {
                    let (mid, high) = sat_hat_pair(point.sat);
                    [1.0, mid, high, point.hue_cos, point.hue_sin]
                }) else {
                    continue;
                };
                (sol[0], vec![sol[1], sol[2], sol[3], sol[4]], rss)
            },
        };

        let params = 1 + weights.len();
        let score = bic_score(rss, params, chroma_n_eff);
        if score < best_bic {
            best_bic = score;
            best = Some((sat_on, hue_on, dc0, weights));
        }
    }

    let (sat_on, hue_on, dc0, weights) = best?;
    if !sat_on && !hue_on {
        return None;
    }

    let mut total_cells = 0usize;
    let mut weighted_scale = 0.0f64;
    for point in &points {
        let mut offset = dc0;
        let mut col = 0;
        if sat_on {
            let (mid, high) = sat_hat_pair(point.sat);
            offset += mid * weights[col] + high * weights[col + 1];
            col += 2;
        }
        if hue_on {
            offset += point.hue_cos * weights[col] + point.hue_sin * weights[col + 1];
        }
        weighted_scale += point.count as f64 * offset.exp();
        total_cells += point.count;
    }
    let marginal_scale = if total_cells > 0 {
        weighted_scale / total_cells as f64
    } else {
        1.0
    };

    Some((sat_on, hue_on, dc0, weights, marginal_scale))
}

fn solve_chroma_subset<const N: usize>(
    points: &[ChromaBinPoint],
    weight_sum: f64,
    ridge_chroma: f64,
    basis_of: impl Fn(&ChromaBinPoint) -> [f64; N],
) -> Option<([f64; N], f64)> {
    let mut gram = [[0.0f64; N]; N];
    let mut rhs = [0.0f64; N];
    for point in points {
        let basis = basis_of(point);
        for row in 0..N {
            rhs[row] += point.weight * basis[row] * point.residual_eta;
            for col in 0..N {
                gram[row][col] += point.weight * basis[row] * basis[col];
            }
        }
    }

    let mut ridge = [ridge_chroma; N];
    ridge[0] = 0.0;
    let solution = solve_dense_ridge(gram, rhs, ridge)?;

    let mut rss = 0.0;
    for point in points {
        let basis = basis_of(point);
        let mut pred = 0.0;
        for col in 0..N {
            pred += basis[col] * solution[col];
        }
        let diff = point.residual_eta - pred;
        rss += point.weight * diff * diff;
    }

    Some((solution, rss / weight_sum))
}
