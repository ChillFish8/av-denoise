use super::gram::accumulate_gram_impl;
#[cfg(target_arch = "x86_64")]
use super::has_avx2_fma;
use super::{ACCUM_BLOCK, hsum8_f64};
use crate::noise::scene::fit::{
    CALM_SCALE_FLOOR,
    CORRECTED_FLOOR,
    GroupScratch,
    HUBER,
    LAG_GROWTH_DEADZONE,
    LEAK_FEATURES,
    LEAK_IRLS_ROUNDS,
    LEVEL_FLOOR,
    LUMA_PRIOR_ROWS,
    LUMA_REFINE_ROUNDS,
    MAD_SCALE,
    PRIOR_CELLS,
    PRIOR_LUMA_FRACTION,
    RIDGE,
    SPREAD_FLOOR,
    STACK_FRAMES,
    SceneCells,
};
use crate::noise::scene::fit_math::{
    f32_total_key,
    fast_exp_f32,
    fast_ln_f32,
    quantile_u32_in_place,
    weighted_median_keys,
};
use crate::noise::scene::nnls::{MAX_EQUATION_COLUMNS, NormalEquations};

/// Scalar quantile summaries shared across scene preparation.
#[derive(Clone, Copy)]
pub(in crate::noise::scene) struct PrepStats {
    pub(in crate::noise::scene) grad_per_unit: f32,
    pub(in crate::noise::scene) detail_per_unit: f32,
    pub(in crate::noise::scene) lag_ratio: f32,
    pub(in crate::noise::scene) level: f32,
    pub(in crate::noise::scene) start_median: f64,
}

/// Finishes leak features, calm weights, robust leak `gamma_0`, and frozen targets.
pub(in crate::noise::scene) fn finalize_prep(
    cells: &mut SceneCells,
    stats: PrepStats,
    scores: &mut Vec<f32>,
    keys: &mut Vec<u32>,
    pairs: &mut Vec<(u32, f32)>,
    scratch: &mut GroupScratch,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe { finalize_prep_avx2(cells, stats, scores, keys, pairs, scratch) };
        return;
    }

    finalize_prep_impl(cells, stats, scores, keys, pairs, scratch);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn finalize_prep_avx2(
    cells: &mut SceneCells,
    stats: PrepStats,
    scores: &mut Vec<f32>,
    keys: &mut Vec<u32>,
    pairs: &mut Vec<(u32, f32)>,
    scratch: &mut GroupScratch,
) {
    finalize_prep_impl(cells, stats, scores, keys, pairs, scratch);
}

#[inline(always)]
fn finalize_prep_impl(
    cells: &mut SceneCells,
    stats: PrepStats,
    scores: &mut Vec<f32>,
    keys: &mut Vec<u32>,
    pairs: &mut Vec<(u32, f32)>,
    scratch: &mut GroupScratch,
) {
    let PrepStats {
        grad_per_unit,
        detail_per_unit,
        lag_ratio,
        level,
        start_median,
    } = stats;
    let len = cells.values.len();
    let usable = cells.usable;
    scratch.prepare(len, usable);

    cells.leak0.resize(len, 0.0);
    cells.leak1.resize(len, 0.0);
    cells.leak2.resize(len, 0.0);
    cells.leak3.resize(len, 0.0);

    let baseline_grain_mean = level * (1.0 / STACK_FRAMES as f32);
    let lag_threshold = LAG_GROWTH_DEADZONE * lag_ratio;
    for i in 0..len {
        let grain_mean = cells.grain_in_mean[i].min(baseline_grain_mean);
        let gradient = (cells.gradients[i] - grad_per_unit * grain_mean).max(0.0);
        let detail = (cells.details[i] - detail_per_unit * grain_mean).max(0.0);
        let excess = cells.lag2[i] - lag_threshold * cells.lag1[i];
        let lag_growth = if excess.is_finite() { excess.max(0.0) } else { 0.0 };

        cells.leak0[i] = gradient;
        cells.leak1[i] = detail;
        cells.leak2[i] = gradient * cells.motion_capped[i];
        cells.leak3[i] = lag_growth;
    }

    let inv_level = 1.0 / level;
    scores.resize(usable, 0.0);
    keys.clear();
    keys.reserve(usable.saturating_sub(keys.capacity()));

    for (i, score_slot) in scores.iter_mut().enumerate().take(usable) {
        let speed = cells.speeds[i];
        let score = speed * speed;
        *score_slot = score;
        if score.is_finite() {
            keys.push(f32_total_key(score));
        }
    }

    let typical = quantile_u32_in_place(keys, 0.5);
    let halving = (2.0 * typical).max(1.0);
    let inv_halving = (1.0 / halving) as f32;

    cells.calm.resize(usable, 0.0);
    keys.resize(usable, 0);
    for (i, score_slot) in scores.iter_mut().enumerate().take(usable) {
        let relative = *score_slot * inv_halving;
        let motion_sq = relative * relative;
        let motion_calm = 1.0 / (1.0 + motion_sq * motion_sq);
        let drift_ratio = cells.leak3[i] * inv_level;
        let drift_calm = 1.0 / (1.0 + drift_ratio * drift_ratio);
        let base_calm = motion_calm * drift_calm;
        *score_slot = base_calm;
        cells.calm[i] = base_calm;
    }

    // Stage 1: Huber-weighted robust leak fit against the flat starting baseline.
    let inv_start_median = 1.0 / start_median;
    let start_f32 = start_median as f32;
    let inv_start_f32 = inv_start_median as f32;
    scratch.weights[..usable].fill(1.0);
    let mut gamma = [0.0; LEAK_FEATURES];

    for round in 0..LEAK_IRLS_ROUNDS {
        gamma =
            fit_leak_weighted_impl::<true>(cells, &[], &[], &scratch.weights, start_median, inv_start_median);
        if round + 1 < LEAK_IRLS_ROUNDS {
            update_leak_huber_weights::<true>(cells, gamma, start_f32, inv_start_f32, keys, scratch);
        }
    }

    // Stage 2: Estimate unfloored corrected flat level and fit luma baseline.
    let min_level = LEVEL_FLOOR as f32;
    let g0 = gamma[0] as f32;
    let g1 = gamma[1] as f32;
    let g2 = gamma[2] as f32;
    let g3 = gamma[3] as f32;

    let mut total_stage1_weight = 0.0f64;
    let mut over_subtracted_weight = 0.0f64;
    for (i, key_slot) in keys.iter_mut().enumerate().take(usable) {
        let leak = cells.leak0[i] * g0 + cells.leak1[i] * g1 + cells.leak2[i] * g2 + cells.leak3[i] * g3;
        let residual = cells.values[i] - leak;
        let corrected = residual.max(min_level);
        *key_slot = f32_total_key(corrected);

        let share = leak * inv_start_f32;
        let weight = cells.calm[i] / (1.0 + share * share);
        scratch.solve_weights[i] = weight;
        total_stage1_weight += f64::from(weight);
        if residual <= min_level {
            over_subtracted_weight += f64::from(weight);
        }
    }

    let raw_stage1_flat =
        weighted_median_keys(&keys[..usable], &scratch.solve_weights[..usable], pairs).max(LEVEL_FLOOR);
    // When Stage 1 gamma over-subtracts a large share of calm cells down to `LEVEL_FLOOR`,
    // fall back to the still-weighted scene `level` so neither `floor_stage1` nor
    // `inv_stage1_f32` collapses.
    let stage1_collapsed =
        raw_stage1_flat <= 10.0 * LEVEL_FLOOR || over_subtracted_weight >= 0.25 * total_stage1_weight;
    let stage1_flat = if stage1_collapsed {
        f64::from(level).max(LEVEL_FLOOR)
    } else {
        raw_stage1_flat
    };
    let floor_stage1 = (CORRECTED_FLOOR * stage1_flat) as f32;
    let inv_stage1_f32 = (1.0 / stage1_flat) as f32;
    let calm_scale = (stage1_flat as f32).min(level).max(CALM_SCALE_FLOOR);
    let inv_calm_scale = 1.0 / calm_scale;

    for (i, key_slot) in keys.iter_mut().enumerate().take(usable) {
        let texture_leak = cells.leak0[i] * g0 + cells.leak1[i] * g1 + cells.leak2[i] * g2;
        let leak = texture_leak + cells.leak3[i] * g3;
        let corrected = (cells.values[i] - leak).max(floor_stage1);
        scratch.targets[i] = fast_ln_f32(corrected);
        *key_slot = f32_total_key(corrected);

        let texture_ratio = texture_leak * inv_calm_scale;
        let flatness = 1.0 / (1.0 + texture_ratio * texture_ratio);
        let calm = scores[i] * flatness;
        cells.calm[i] = calm;

        let share = leak * inv_stage1_f32;
        scratch.solve_weights[i] = calm / (1.0 + share * share);
    }

    let stage1_flat =
        weighted_median_keys(&keys[..usable], &scratch.solve_weights[..usable], pairs).max(LEVEL_FLOOR);
    let stage1_flat_eta = stage1_flat.ln();
    let stage1_prior_luma = PRIOR_CELLS.max(PRIOR_LUMA_FRACTION * usable as f64);
    fit_luma_baseline_impl(cells, stage1_flat_eta, stage1_prior_luma, keys, scratch);

    for _ in 0..LUMA_REFINE_ROUNDS {
        update_leak_huber_weights::<false>(cells, gamma, 0.0, 1.0, keys, scratch);
        gamma = fit_leak_weighted_impl::<false>(
            cells,
            &scratch.grain,
            &scratch.inv_grain,
            &scratch.weights,
            0.0,
            1.0,
        );
    }

    // Freeze gamma and precompute shared leak-corrected targets and base weights.
    cells.gamma_0 = gamma;

    let mut targets_0 = std::mem::take(&mut cells.targets_0);
    let mut solve_weights_0 = std::mem::take(&mut cells.solve_weights_0);
    targets_0.resize(usable, 0.0);
    solve_weights_0.resize(usable, 0.0);

    let fg0 = gamma[0] as f32;
    let fg1 = gamma[1] as f32;
    let fg2 = gamma[2] as f32;
    let fg3 = gamma[3] as f32;
    let floor_scale = CORRECTED_FLOOR as f32;
    let mut total_base_weight = 0.0f64;

    for i in 0..usable {
        let texture_leak = cells.leak0[i] * fg0 + cells.leak1[i] * fg1 + cells.leak2[i] * fg2;
        let leak = texture_leak + cells.leak3[i] * fg3;
        let luma_grain = scratch.grain[i];
        let corrected = (cells.values[i] - leak).max(floor_scale * luma_grain);
        targets_0[i] = fast_ln_f32(corrected);
        keys[i] = f32_total_key(corrected);

        let texture_ratio = texture_leak * inv_calm_scale;
        let flatness = 1.0 / (1.0 + texture_ratio * texture_ratio);
        let calm = scores[i] * flatness;
        cells.calm[i] = calm;

        let inv_grain = if stage1_collapsed {
            scratch.inv_grain[i].min(inv_stage1_f32)
        } else {
            scratch.inv_grain[i]
        };
        let share = leak * inv_grain;
        let weight = calm / (1.0 + share * share);
        solve_weights_0[i] = weight;
        total_base_weight += f64::from(weight);
    }

    let corrected_flat_level = weighted_median_keys(&keys[..usable], &solve_weights_0[..usable], pairs);
    let flat_eta = corrected_flat_level.ln();
    let flat_eta_f32 = flat_eta as f32;

    for i in 0..usable {
        let residual = (targets_0[i] - flat_eta_f32).abs();
        keys[i] = f32_total_key(residual);
    }
    let base_spread = MAD_SCALE * quantile_u32_in_place(&mut keys[..usable], 0.5) + SPREAD_FLOOR;

    cells.corrected_flat_level = corrected_flat_level;
    cells.flat_eta = flat_eta;
    cells.total_base_weight = total_base_weight;
    cells.base_spread = base_spread;
    cells.targets_0 = targets_0;
    cells.solve_weights_0 = solve_weights_0;
}

#[inline(always)]
fn update_leak_huber_weights<const CONST_GRAIN: bool>(
    cells: &SceneCells,
    gamma: [f64; LEAK_FEATURES],
    const_grain: f32,
    const_inv_grain: f32,
    keys: &mut [u32],
    scratch: &mut GroupScratch,
) {
    let usable = cells.usable;
    let g0 = gamma[0] as f32;
    let g1 = gamma[1] as f32;
    let g2 = gamma[2] as f32;
    let g3 = gamma[3] as f32;
    let grain = &scratch.grain[..usable];
    let inv_grain = &scratch.inv_grain[..usable];
    let devs = &mut scratch.deviations[..usable];

    for i in 0..usable {
        let leak = cells.leak0[i] * g0 + cells.leak1[i] * g1 + cells.leak2[i] * g2 + cells.leak3[i] * g3;
        let base = if CONST_GRAIN { const_grain } else { grain[i] };
        let inv_base = if CONST_GRAIN {
            const_inv_grain
        } else {
            inv_grain[i]
        };
        let residual = ((cells.values[i] - base - leak) * inv_base).abs();
        devs[i] = residual;
        keys[i] = f32_total_key(residual);
    }

    let spread = MAD_SCALE * quantile_u32_in_place(&mut keys[..usable], 0.5) + SPREAD_FLOOR;
    let inv_threshold = (1.0 / (HUBER * spread)) as f32;
    let weights = &mut scratch.weights[..usable];
    for i in 0..usable {
        weights[i] = 1.0 / (devs[i] * inv_threshold).max(1.0);
    }
}

#[inline(always)]
fn fit_luma_baseline_impl(
    cells: &SceneCells,
    flat_eta: f64,
    prior_luma: f64,
    keys: &mut [u32],
    scratch: &mut GroupScratch,
) {
    let usable = cells.usable;
    let mut beta = [0.0; MAX_EQUATION_COLUMNS];

    for iter in 0..2 {
        let mut equations = NormalEquations::new(5);
        accumulate_gram_impl::<true, false, false>(
            cells,
            &scratch.targets,
            &scratch.solve_weights,
            &mut equations,
        );

        for (row, reads_flat) in LUMA_PRIOR_ROWS {
            let target = if reads_flat { flat_eta } else { 0.0 };
            equations.add_row(&row, target, prior_luma);
        }

        equations.solve_ridge_into(RIDGE, &mut beta);

        let beta_f32 = [
            beta[0] as f32,
            beta[1] as f32,
            beta[2] as f32,
            beta[3] as f32,
            beta[4] as f32,
        ];

        for seg in 0..4 {
            let start = cells.seg_offsets[seg];
            let end = cells.seg_offsets[seg + 1];
            let b0 = beta_f32[seg];
            let b1 = beta_f32[seg + 1];
            for (i, key_slot) in keys.iter_mut().enumerate().take(end).skip(start) {
                let eta = cells.luma_w0[i] * b0 + cells.luma_w1[i] * b1;
                if iter == 0 {
                    let dev = (scratch.targets[i] - eta).abs();
                    scratch.deviations[i] = dev;
                    *key_slot = f32_total_key(dev);
                } else {
                    let cell_grain = fast_exp_f32(eta);
                    scratch.grain[i] = cell_grain;
                    scratch.inv_grain[i] = 1.0 / cell_grain;
                }
            }
        }

        if iter == 0 {
            let spread = MAD_SCALE * quantile_u32_in_place(&mut keys[..usable], 0.5) + SPREAD_FLOOR;
            let inv_threshold = (1.0 / (HUBER * spread)) as f32;
            for i in 0..usable {
                let huber = 1.0 / (scratch.deviations[i] * inv_threshold).max(1.0);
                scratch.solve_weights[i] *= huber;
            }
        }
    }
}

#[inline(always)]
fn fit_leak_weighted_impl<const CONST_GRAIN: bool>(
    cells: &SceneCells,
    grain: &[f32],
    inv_grain: &[f32],
    weights: &[f32],
    const_grain: f64,
    const_inv_grain: f64,
) -> [f64; LEAK_FEATURES] {
    let usable = cells.usable;
    let grain_f32 = const_grain as f32;
    let values = &cells.values[..usable];
    let leak0 = &cells.leak0[..usable];
    let leak1 = &cells.leak1[..usable];
    let leak2 = &cells.leak2[..usable];
    let leak3 = &cells.leak3[..usable];
    let weights = &weights[..usable];

    let mut upper = [0.0f64; 10];
    let mut cross = [0.0f64; 4];

    let mut offset = 0;
    while offset + ACCUM_BLOCK <= usable {
        let mut g = [[0.0f32; 8]; 10];
        let mut c = [[0.0f32; 8]; 4];

        let end = offset + ACCUM_BLOCK;
        let v_blk = &values[offset..end];
        let l0_blk = &leak0[offset..end];
        let l1_blk = &leak1[offset..end];
        let l2_blk = &leak2[offset..end];
        let l3_blk = &leak3[offset..end];
        let w_blk = &weights[offset..end];
        let gr_blk = if CONST_GRAIN { v_blk } else { &grain[offset..end] };
        let ig_blk = if CONST_GRAIN {
            v_blk
        } else {
            &inv_grain[offset..end]
        };

        for chunk in 0..(ACCUM_BLOCK / 8) {
            let base = chunk * 8;
            for lane in 0..8 {
                let idx = base + lane;
                let (r0, r1, r2, r3, excess) = if CONST_GRAIN {
                    (
                        l0_blk[idx],
                        l1_blk[idx],
                        l2_blk[idx],
                        l3_blk[idx],
                        v_blk[idx] - grain_f32,
                    )
                } else {
                    let scale = ig_blk[idx];
                    (
                        l0_blk[idx] * scale,
                        l1_blk[idx] * scale,
                        l2_blk[idx] * scale,
                        l3_blk[idx] * scale,
                        (v_blk[idx] - gr_blk[idx]) * scale,
                    )
                };

                let weight = w_blk[idx];
                let wr0 = weight * r0;
                let wr1 = weight * r1;
                let wr2 = weight * r2;
                let wr3 = weight * r3;

                c[0][lane] += wr0 * excess;
                c[1][lane] += wr1 * excess;
                c[2][lane] += wr2 * excess;
                c[3][lane] += wr3 * excess;

                g[0][lane] += wr0 * r0;
                g[1][lane] += wr0 * r1;
                g[2][lane] += wr0 * r2;
                g[3][lane] += wr0 * r3;
                g[4][lane] += wr1 * r1;
                g[5][lane] += wr1 * r2;
                g[6][lane] += wr1 * r3;
                g[7][lane] += wr2 * r2;
                g[8][lane] += wr2 * r3;
                g[9][lane] += wr3 * r3;
            }
        }

        for k in 0..10 {
            upper[k] += hsum8_f64(g[k]);
        }
        for k in 0..4 {
            cross[k] += hsum8_f64(c[k]);
        }
        offset = end;
    }

    for idx in offset..usable {
        let (r0, r1, r2, r3, excess) = if CONST_GRAIN {
            (
                f64::from(leak0[idx]),
                f64::from(leak1[idx]),
                f64::from(leak2[idx]),
                f64::from(leak3[idx]),
                f64::from(values[idx]) - const_grain,
            )
        } else {
            let scale = f64::from(inv_grain[idx]);
            (
                f64::from(leak0[idx]) * scale,
                f64::from(leak1[idx]) * scale,
                f64::from(leak2[idx]) * scale,
                f64::from(leak3[idx]) * scale,
                (f64::from(values[idx]) - f64::from(grain[idx])) * scale,
            )
        };

        let weight = f64::from(weights[idx]);
        let wr0 = weight * r0;
        let wr1 = weight * r1;
        let wr2 = weight * r2;
        let wr3 = weight * r3;

        cross[0] += wr0 * excess;
        cross[1] += wr1 * excess;
        cross[2] += wr2 * excess;
        cross[3] += wr3 * excess;

        upper[0] += wr0 * r0;
        upper[1] += wr0 * r1;
        upper[2] += wr0 * r2;
        upper[3] += wr0 * r3;
        upper[4] += wr1 * r1;
        upper[5] += wr1 * r2;
        upper[6] += wr1 * r3;
        upper[7] += wr2 * r2;
        upper[8] += wr2 * r3;
        upper[9] += wr3 * r3;
    }

    if CONST_GRAIN {
        let scale_sq = const_inv_grain * const_inv_grain;
        for value in &mut upper {
            *value *= scale_sq;
        }
        for value in &mut cross {
            *value *= scale_sq;
        }
    }

    let equations = NormalEquations::from_upper_4(upper, cross);
    let mut solution = [0.0; MAX_EQUATION_COLUMNS];
    equations.solve_nonnegative_into(&mut solution);

    [solution[0], solution[1], solution[2], solution[3]]
}
