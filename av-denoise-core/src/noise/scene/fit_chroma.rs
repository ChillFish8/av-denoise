use super::calibrate::{SPATIAL_ENERGY_FLOOR, spatial_energy, temporal_dc_boost};
use super::fit::{
    CODE_RANGE,
    CONFIRMED_ZERO_LEVEL,
    CellSample,
    LEVEL_FLOOR,
    LOWER_ENVELOPE_Q,
    MIN_BIN_CELLS,
    MIN_COUNT,
    bic_score,
    combine_bin_sigmas,
};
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

/// Ridge strength on chroma terms relative to average chroma bin weight.
const CHROMA_TERM_RIDGE: f64 = 0.02;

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
pub(super) const CHROMA_BINS: usize = 1 + CHROMA_SAT_BANDS * CHROMA_HUE_QUADRANTS;

const _: () = assert!(CHROMA_BINS <= MAX_IRLS_POINTS);

/// Maximum downward log-sigma distance below median residual before a chroma bin is screened.
const CHROMA_DOWNWARD_POLE_MARGIN: f64 = 1.50;

/// Maximum upward log-sigma distance above median residual before a chroma bin is screened.
const CHROMA_UPWARD_POLE_MARGIN: f64 = 2.40;

/// Minimum retained chroma bins required for 3-parameter (`sat` or `hue`) models.
const MIN_CHROMA_BINS_3: usize = 4;

/// Minimum retained chroma bins required for the 5-parameter `(sat, hue)` model.
const MIN_CHROMA_BINS_5: usize = 7;

/// Summary of one populated chroma bin.
#[derive(Clone, Copy)]
struct ChromaBinPoint {
    sat: f64,
    hue_cos: f64,
    hue_sin: f64,
    residual_eta: f64,
    weight: f64,
    count: usize,
}

/// Accumulator for one chroma bin.
#[derive(Default)]
pub(super) struct ChromaBinAccum {
    norm_level_keys: Vec<u32>,
    looks_keys: Vec<u32>,
    norm_spatial_keys: Vec<u32>,
    sat_sum: f64,
    cos_sum: f64,
    sin_sum: f64,
    cell_count: usize,
}

impl ChromaBinAccum {
    pub(super) fn clear(&mut self) {
        self.norm_level_keys.clear();
        self.looks_keys.clear();
        self.norm_spatial_keys.clear();
        self.sat_sum = 0.0;
        self.cos_sum = 0.0;
        self.sin_sum = 0.0;
        self.cell_count = 0;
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
/// guarding each chroma bin with the dual-domain `softmin`, pole screening, and Huber-to-Tukey IRLS.
///
/// Returns `(sat_on, hue_on, dc0, chroma_weights, marginal_scale)` when chroma terms improve BIC.
pub(super) fn fit_chroma_stage(
    samples: &[CellSample],
    limits: (f32, f32),
    eval_luma_eta_raw: impl Fn(f64) -> f64,
    r_coarse: f64,
    sp_factor: f64,
    alpha_spatial: f64,
    bins: &mut [ChromaBinAccum; CHROMA_BINS],
) -> Option<(bool, bool, f64, Vec<f64>, f64)> {
    let (low, high) = limits;
    for bin in bins.iter_mut() {
        bin.clear();
    }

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
    for bin in bins.iter_mut() {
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

    if points.len() < MIN_CHROMA_BINS_3 {
        return None;
    }

    let mut median_pairs = [(0.0_f64, 0.0_f64); MAX_IRLS_POINTS];
    for (slot, point) in median_pairs.iter_mut().zip(points.iter()) {
        *slot = (point.residual_eta, point.weight);
    }
    let med_res_eta = weighted_median(&mut median_pairs[..points.len()]);

    let low_cut = med_res_eta - CHROMA_DOWNWARD_POLE_MARGIN;
    let high_cut = med_res_eta + CHROMA_UPWARD_POLE_MARGIN;
    let kept: Vec<ChromaBinPoint> = points
        .into_iter()
        .filter(|point| point.residual_eta >= low_cut && point.residual_eta <= high_cut)
        .collect();

    let high_sat_bins = kept
        .iter()
        .filter(|point| point.sat >= CHROMA_BALANCE_SAT)
        .count();
    if kept.len() < MIN_CHROMA_BINS_3 || high_sat_bins < 2 {
        return None;
    }

    let kept_len = kept.len();
    let mut targets = [0.0_f64; MAX_IRLS_POINTS];
    let mut weights = [0.0_f64; MAX_IRLS_POINTS];
    let mut basis_1 = [[1.0_f64]; MAX_IRLS_POINTS];
    let mut weight_sum = 0.0;
    for i in 0..kept_len {
        let point = kept[i];
        targets[i] = point.residual_eta;
        weights[i] = point.weight;
        basis_1[i] = [1.0];
        median_pairs[i] = (point.residual_eta, point.weight);
        weight_sum += point.weight;
    }

    let kept_med = weighted_median(&mut median_pairs[..kept_len]);
    let ridge_chroma = CHROMA_TERM_RIDGE * weight_sum / kept_len as f64;
    let chroma_n_eff = (kept_len as f64).max(MIN_COUNT);

    let dc0_flat = solve_irls_ridge(
        &basis_1[..kept_len],
        &targets[..kept_len],
        &weights[..kept_len],
        [0.0],
        [kept_med],
        IrlsMode::Symmetric,
    )
    .map_or(kept_med, |sol| sol[0]);
    let rss_flat = robust_rss(
        &basis_1[..kept_len],
        &targets[..kept_len],
        &weights[..kept_len],
        weight_sum,
        [dc0_flat],
        BIC_TUKEY_CUTOFF,
    );

    let mut best_bic = bic_score(rss_flat, 1, chroma_n_eff);
    let mut best: (bool, bool, f64, Vec<f64>) = (false, false, dc0_flat, Vec::new());

    let sat_fit = solve_chroma_subset::<3>(
        &kept,
        &targets[..kept_len],
        &weights[..kept_len],
        weight_sum,
        ridge_chroma,
        [dc0_flat, 0.0, 0.0],
        IrlsMode::DownwardProtected,
        |point| {
            let (mid, high) = sat_hat_pair(point.sat);
            [1.0, mid, high]
        },
    );
    if let Some((sol, rss)) = sat_fit {
        let score = bic_score(rss, 3, chroma_n_eff);
        if score < best_bic {
            best_bic = score;
            best = (true, false, sol[0], vec![sol[1], sol[2]]);
        }
    }

    let hue_fit = solve_chroma_subset::<3>(
        &kept,
        &targets[..kept_len],
        &weights[..kept_len],
        weight_sum,
        ridge_chroma,
        [dc0_flat, 0.0, 0.0],
        IrlsMode::DownwardProtected,
        |point| [1.0, point.hue_cos, point.hue_sin],
    );
    if let Some((sol, rss)) = hue_fit {
        let score = bic_score(rss, 3, chroma_n_eff);
        if score < best_bic {
            best_bic = score;
            best = (false, true, sol[0], vec![sol[1], sol[2]]);
        }
    }

    if kept_len >= MIN_CHROMA_BINS_5
        && let Some((sat_sol, _)) = sat_fit
    {
        let both_fit = solve_chroma_subset::<5>(
            &kept,
            &targets[..kept_len],
            &weights[..kept_len],
            weight_sum,
            ridge_chroma,
            [sat_sol[0], sat_sol[1], sat_sol[2], 0.0, 0.0],
            IrlsMode::WarmTukeyOnly,
            |point| {
                let (mid, high) = sat_hat_pair(point.sat);
                [1.0, mid, high, point.hue_cos, point.hue_sin]
            },
        );
        if let Some((sol, rss)) = both_fit {
            let score = bic_score(rss, 5, chroma_n_eff);
            if score < best_bic {
                best = (true, true, sol[0], vec![sol[1], sol[2], sol[3], sol[4]]);
            }
        }
    }

    let (sat_on, hue_on, dc0, chroma_weights) = best;
    if !sat_on && !hue_on {
        return None;
    }

    let mut total_cells = 0usize;
    let mut weighted_scale = 0.0_f64;
    for point in &kept {
        let mut offset = dc0;
        let mut col = 0;
        if sat_on {
            let (mid, high) = sat_hat_pair(point.sat);
            offset += mid * chroma_weights[col] + high * chroma_weights[col + 1];
            col += 2;
        }

        if hue_on {
            offset += point.hue_cos * chroma_weights[col] + point.hue_sin * chroma_weights[col + 1];
        }
        weighted_scale += point.count as f64 * offset.exp();
        total_cells += point.count;
    }
    let marginal_scale = if total_cells > 0 {
        weighted_scale / total_cells as f64
    } else {
        1.0
    };

    Some((sat_on, hue_on, dc0, chroma_weights, marginal_scale))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper bundling chroma IRLS inputs"
)]
fn solve_chroma_subset<const N: usize>(
    points: &[ChromaBinPoint],
    targets: &[f64],
    weights: &[f64],
    weight_sum: f64,
    ridge_chroma: f64,
    init: [f64; N],
    mode: IrlsMode,
    basis_of: impl Fn(&ChromaBinPoint) -> [f64; N],
) -> Option<([f64; N], f64)> {
    let len = points.len();
    let mut basis = [[0.0_f64; N]; MAX_IRLS_POINTS];
    for i in 0..len {
        basis[i] = basis_of(&points[i]);
    }

    let mut ridge = [ridge_chroma; N];
    ridge[0] = 0.0;
    let solution = solve_irls_ridge(&basis[..len], targets, weights, ridge, init, mode)?;
    let rss = robust_rss(
        &basis[..len],
        targets,
        weights,
        weight_sum,
        solution,
        BIC_TUKEY_CUTOFF,
    );

    Some((solution, rss))
}
