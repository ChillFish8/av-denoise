use super::constants::LUMA_PARAMS;
use super::fit_math::{
    chi2_quantile_factor,
    effective_temporal_dof,
    f32_total_key,
    median_u32_in_place,
    quantile_u32_in_place,
    sat_hat_pair,
    solve_dense_ridge,
};

/// Uniform luma bins spanning `0..=255` for lower-envelope noise estimation.
pub(crate) const LUMA_BINS: usize = 24;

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

/// Total chroma bins: 1 neutral bin plus `4 x 4` saturated bins.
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

/// Accumulator for one uniform luma bin.
#[derive(Default)]
struct LumaBinAccum {
    level_keys: Vec<u32>,
    looks_keys: Vec<u32>,
    luma_sum: f64,
}

/// Accumulator for one chroma bin.
#[derive(Default)]
struct ChromaBinAccum {
    norm_level_keys: Vec<u32>,
    looks_keys: Vec<u32>,
    sat_sum: f64,
    cos_sum: f64,
    sin_sum: f64,
}

/// Fits a scene's grain standard deviation to the cells of its window using lower-envelope
/// luma-binned quantiles and a 3-parameter physical luma curve with optional BIC chroma terms.
pub fn fit_scene(samples: &[CellSample], limits: (f32, f32)) -> SceneFit {
    let (low, high) = limits;
    let mut bins: [LumaBinAccum; LUMA_BINS] = std::array::from_fn(|_| LumaBinAccum::default());
    let mut all_usable_levels: Vec<u32> = Vec::new();
    let mut all_usable_looks: Vec<u32> = Vec::new();
    let mut all_finite_levels: Vec<u32> = Vec::new();
    let mut any_unclipped_finite = false;

    for sample in samples {
        if !sample.level.is_finite() {
            continue;
        }

        all_finite_levels.push(f32_total_key(sample.level));
        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        any_unclipped_finite = true;
        if sample.level <= 0.0 {
            continue;
        }

        let bin_idx = luma_bin_index(sample.luma);
        let level_key = f32_total_key(sample.level);
        let looks_key = f32_total_key(sample.looks);
        bins[bin_idx].level_keys.push(level_key);
        bins[bin_idx].looks_keys.push(looks_key);
        bins[bin_idx].luma_sum += f64::from(sample.luma);

        all_usable_levels.push(level_key);
        all_usable_looks.push(looks_key);
    }

    if all_finite_levels.is_empty() {
        return SceneFit::flat(0.0);
    }

    let usable_count = all_usable_levels.len();
    if usable_count == 0 {
        if any_unclipped_finite {
            return SceneFit::flat(0.0);
        }

        let median_level = quantile_u32_in_place(&mut all_finite_levels, 0.5);
        let sigma = (median_level.max(0.0).sqrt() as f32).min(MAX_SIGMA_CODES);
        return SceneFit::flat(sigma);
    }

    if usable_count < MIN_BIN_CELLS {
        let median_level = quantile_u32_in_place(&mut all_usable_levels, 0.5);
        let sigma = (median_level.max(0.0).sqrt() as f32).min(MAX_SIGMA_CODES);
        return SceneFit::flat(sigma);
    }

    let mut points: Vec<LumaBinPoint> = Vec::with_capacity(LUMA_BINS);
    for bin in &mut bins {
        let count = bin.level_keys.len();
        if count < MIN_BIN_CELLS {
            continue;
        }

        let quantile = quantile_u32_in_place(&mut bin.level_keys, LOWER_ENVELOPE_Q);
        let median_looks = median_u32_in_place(&mut bin.looks_keys);
        let dof = effective_temporal_dof(f64::from(median_looks), 1.0);
        let factor = chi2_quantile_factor(dof, LOWER_ENVELOPE_Q);
        let sigma = (quantile / factor).max(LEVEL_FLOOR).sqrt();
        let mean_luma = bin.luma_sum / count as f64;
        let luma_norm = (mean_luma / f64::from(CODE_RANGE)).clamp(0.0, 1.0);

        points.push(LumaBinPoint {
            luma_norm,
            eta: sigma.ln(),
            weight: (count as f64).sqrt(),
        });
    }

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
        let quantile = quantile_u32_in_place(&mut all_usable_levels, LOWER_ENVELOPE_Q);
        let median_looks = median_u32_in_place(&mut all_usable_looks);
        let dof = effective_temporal_dof(f64::from(median_looks), 1.0);
        let factor = chi2_quantile_factor(dof, LOWER_ENVELOPE_Q);
        let sigma = ((quantile / factor).max(0.0).sqrt() as f32).min(MAX_SIGMA_CODES);
        return SceneFit::flat(sigma);
    }

    let luma_n_eff = (points.len() as f64).max(MIN_COUNT);
    let (luma_on, luma_beta, flat_eta) = fit_luma_curve(&points, luma_n_eff);
    let flat_sigma = flat_eta.exp();
    let max_sigma = (flat_sigma * MAX_CURVE_SIGMA_RATIO).min(f64::from(MAX_SIGMA_CODES)) as f32;

    let eval_luma_eta = |luma_norm: f64| -> f64 {
        if luma_on {
            luma_beta[0] + luma_beta[1] * luma_norm + luma_beta[2] * luma_norm * (1.0 - luma_norm)
        } else {
            luma_beta[0]
        }
    };

    let chroma_fit = fit_chroma_stage(samples, limits, eval_luma_eta);
    let (sat_on, hue_on, dc0, chroma_weights, marginal_scale) = match chroma_fit {
        Some(fitted) => fitted,
        None => (false, false, 0.0, Vec::new(), 1.0),
    };

    let mut beta = Vec::with_capacity(LUMA_PARAMS as usize + 4);
    if luma_on {
        beta.push((luma_beta[0] + dc0) as f32);
        beta.push(luma_beta[1] as f32);
        beta.push(luma_beta[2] as f32);
    } else {
        beta.push((luma_beta[0] + dc0) as f32);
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
            let sigma = (eval_luma_eta(luma_norm).exp() * marginal_scale) as f32;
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

fn luma_bin_index(luma: f32) -> usize {
    let normalized = (luma / CODE_RANGE).clamp(0.0, 1.0);
    let scaled = (normalized * LUMA_BINS as f32).floor() as usize;

    scaled.min(LUMA_BINS - 1)
}

fn bic_score(rss: f64, params: usize, n_eff: f64) -> f64 {
    n_eff * (rss + RSS_FLOOR).ln() + (params as f64) * n_eff.ln()
}

/// Fits flat (`[1]`) and 3-parameter (`[1, y, y*(1-y)]`) luma models and selects by BIC.
fn fit_luma_curve(points: &[LumaBinPoint], n_eff: f64) -> (bool, [f64; 3], f64) {
    let mut weight_sum = 0.0;
    let mut weighted_eta = 0.0;
    for point in points {
        weight_sum += point.weight;
        weighted_eta += point.weight * point.eta;
    }

    let flat_eta = weighted_eta / weight_sum;
    let mut rss_flat = 0.0;
    for point in points {
        let diff = point.eta - flat_eta;
        rss_flat += point.weight * diff * diff;
    }
    rss_flat /= weight_sum;

    let mut gram = [[0.0f64; 3]; 3];
    let mut rhs = [0.0f64; 3];
    for point in points {
        let y = point.luma_norm;
        let basis = [1.0, y, y * (1.0 - y)];
        for row in 0..3 {
            rhs[row] += point.weight * basis[row] * point.eta;
            for col in 0..3 {
                gram[row][col] += point.weight * basis[row] * basis[col];
            }
        }
    }

    let ridge_slope = LUMA_SLOPE_RIDGE * weight_sum / points.len() as f64;
    let solved = solve_dense_ridge(gram, rhs, [0.0, ridge_slope, ridge_slope]);
    let Some(beta_3) = solved else {
        return (false, [flat_eta, 0.0, 0.0], flat_eta);
    };

    let mut rss_3 = 0.0;
    for point in points {
        let y = point.luma_norm;
        let pred = beta_3[0] + beta_3[1] * y + beta_3[2] * y * (1.0 - y);
        let diff = point.eta - pred;
        rss_3 += point.weight * diff * diff;
    }
    rss_3 /= weight_sum;

    let use_luma = bic_score(rss_3, 3, n_eff) < bic_score(rss_flat, 1, n_eff);
    if use_luma {
        (true, beta_3, flat_eta)
    } else {
        (false, [flat_eta, 0.0, 0.0], flat_eta)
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

/// Fits optional BIC-selected saturation and hue residuals relative to the luma curve.
///
/// Returns `(sat_on, hue_on, dc0, chroma_weights, marginal_scale)` when chroma terms improve BIC.
fn fit_chroma_stage(
    samples: &[CellSample],
    limits: (f32, f32),
    eval_luma_eta: impl Fn(f64) -> f64,
) -> Option<(bool, bool, f64, Vec<f64>, f64)> {
    let (low, high) = limits;
    let mut bins: [ChromaBinAccum; CHROMA_BINS] = std::array::from_fn(|_| ChromaBinAccum::default());

    for sample in samples {
        if !sample.level.is_finite() || sample.level <= 0.0 {
            continue;
        }

        let inside = sample.luma_min > low && sample.luma_max < high;
        if !inside {
            continue;
        }

        let luma_norm = (f64::from(sample.luma) / f64::from(CODE_RANGE)).clamp(0.0, 1.0);
        let sigma_luma = eval_luma_eta(luma_norm).exp();
        let norm_level = (f64::from(sample.level) / (sigma_luma * sigma_luma)) as f32;
        if !norm_level.is_finite() || norm_level <= 0.0 {
            continue;
        }

        let bin_idx = chroma_bin_index(sample);
        bins[bin_idx].norm_level_keys.push(f32_total_key(norm_level));
        bins[bin_idx].looks_keys.push(f32_total_key(sample.looks));
        bins[bin_idx].sat_sum += f64::from(sample.saturation);
        bins[bin_idx].cos_sum += f64::from(sample.hue_cos);
        bins[bin_idx].sin_sum += f64::from(sample.hue_sin);
    }

    let mut points: Vec<ChromaBinPoint> = Vec::with_capacity(CHROMA_BINS);
    let mut high_sat_bins = 0usize;
    for bin in &mut bins {
        let count = bin.norm_level_keys.len();
        if count < MIN_BIN_CELLS {
            continue;
        }

        let quantile = quantile_u32_in_place(&mut bin.norm_level_keys, LOWER_ENVELOPE_Q);
        let median_looks = median_u32_in_place(&mut bin.looks_keys);
        let dof = effective_temporal_dof(f64::from(median_looks), 1.0);
        let factor = chi2_quantile_factor(dof, LOWER_ENVELOPE_Q);
        let residual_eta = 0.5 * (quantile / factor).max(LEVEL_FLOOR).ln();
        let inv_count = 1.0 / count as f64;
        let sat = bin.sat_sum * inv_count;
        let hue_cos = bin.cos_sum * inv_count;
        let hue_sin = bin.sin_sum * inv_count;
        if sat >= CHROMA_BALANCE_SAT {
            high_sat_bins += 1;
        }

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
