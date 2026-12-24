use super::fit::{
    CALM_SCALE_FLOOR,
    CORRECTED_FLOOR,
    GroupFit,
    GroupScratch,
    HUBER,
    ITERATIONS,
    LAG_GROWTH_DEADZONE,
    LEAK_FEATURES,
    LEAK_IRLS_ROUNDS,
    LEVEL_FLOOR,
    LUMA_PRIOR_ROWS,
    LUMA_REFINE_ROUNDS,
    MAD_SCALE,
    PRIOR_CELLS,
    PRIOR_LUMA_FRACTION,
    PriorRow,
    RIDGE,
    SPREAD_FLOOR,
    STACK_FRAMES,
    SceneCells,
};
use super::fit_math::{
    f32_total_key,
    fast_exp_f32,
    fast_ln_f32,
    quantile_u32_in_place,
    sat_hat_pair,
    sat_hat_pair_f32,
    weighted_median_keys,
};
use super::nnls::{MAX_EQUATION_COLUMNS, NormalEquations};

/// Block size for 8-wide `f32` SIMD accumulation before flushing into `f64` totals.
const ACCUM_BLOCK: usize = 256;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[inline(always)]
fn hsum8_f64(lanes: [f32; 8]) -> f64 {
    let a = (f64::from(lanes[0]) + f64::from(lanes[1])) + (f64::from(lanes[2]) + f64::from(lanes[3]));
    let b = (f64::from(lanes[4]) + f64::from(lanes[5])) + (f64::from(lanes[6]) + f64::from(lanes[7]));
    a + b
}

/// Scalar quantile summaries shared across scene preparation.
#[derive(Clone, Copy)]
pub(super) struct PrepStats {
    pub(super) grad_per_unit: f32,
    pub(super) detail_per_unit: f32,
    pub(super) lag_ratio: f32,
    pub(super) level: f32,
    pub(super) start_median: f64,
}

/// Finishes leak features, calm weights, robust leak `gamma_0`, and frozen targets.
pub(super) fn finalize_prep(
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

        let b = [
            beta[0] as f32,
            beta[1] as f32,
            beta[2] as f32,
            beta[3] as f32,
            beta[4] as f32,
        ];

        for seg in 0..4 {
            let start = cells.seg_offsets[seg];
            let end = cells.seg_offsets[seg + 1];
            let b0 = b[seg];
            let b1 = b[seg + 1];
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

/// Runs the Huber-weighted colour curve fit for one colour group subset over frozen targets.
pub(super) fn run_fit_groups<const LUMA: bool, const SAT: bool, const HUE: bool>(
    cells: &SceneCells,
    columns: usize,
    prior: &[PriorRow],
    scratch: &mut GroupScratch,
) -> GroupFit {
    scratch.prepare(cells.values.len(), cells.usable);

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        return unsafe { run_fit_groups_avx2::<LUMA, SAT, HUE>(cells, columns, prior, scratch) };
    }

    run_fit_groups_impl::<LUMA, SAT, HUE>(cells, columns, prior, scratch)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn run_fit_groups_avx2<const LUMA: bool, const SAT: bool, const HUE: bool>(
    cells: &SceneCells,
    columns: usize,
    prior: &[PriorRow],
    scratch: &mut GroupScratch,
) -> GroupFit {
    run_fit_groups_impl::<LUMA, SAT, HUE>(cells, columns, prior, scratch)
}

#[inline(always)]
fn run_fit_groups_impl<const LUMA: bool, const SAT: bool, const HUE: bool>(
    cells: &SceneCells,
    columns: usize,
    prior: &[PriorRow],
    scratch: &mut GroupScratch,
) -> GroupFit {
    let usable = cells.usable;
    let gamma = cells.gamma_0;
    let mut beta = [0.0; MAX_EQUATION_COLUMNS];

    for iter in 0..ITERATIONS {
        let mut equations = NormalEquations::new(columns);

        if iter == 0 {
            accumulate_gram_impl::<LUMA, SAT, HUE>(
                cells,
                &cells.targets_0,
                &cells.solve_weights_0,
                &mut equations,
            );
        } else {
            let base_weights = &cells.solve_weights_0[..usable];
            let huber_weights = &scratch.weights[..usable];
            let solve_weights = &mut scratch.solve_weights[..usable];
            for i in 0..usable {
                solve_weights[i] = base_weights[i] * huber_weights[i];
            }

            accumulate_gram_impl::<LUMA, SAT, HUE>(
                cells,
                &cells.targets_0,
                &scratch.solve_weights,
                &mut equations,
            );
        }

        for pseudo in prior {
            let target = if pseudo.reads_flat { cells.flat_eta } else { 0.0 };
            equations.add_row(&pseudo.row[..columns], target, pseudo.weight);
        }

        equations.solve_ridge_into(RIDGE, &mut beta);

        if iter + 1 == ITERATIONS {
            eval_eta_impl::<LUMA, SAT, HUE, true>(cells, &beta, scratch);
        } else {
            eval_eta_impl::<LUMA, SAT, HUE, false>(cells, &beta, scratch);
            let spread =
                MAD_SCALE * quantile_u32_in_place(&mut scratch.median_buf[..usable], 0.5) + SPREAD_FLOOR;
            let inv_threshold = (1.0 / (HUBER * spread)) as f32;

            let devs = &scratch.deviations[..usable];
            let weights = &mut scratch.weights[..usable];
            for i in 0..usable {
                weights[i] = 1.0 / (devs[i] * inv_threshold).max(1.0);
            }
        }
    }

    let rss = compute_rss_impl(cells, scratch);

    GroupFit {
        beta,
        columns,
        gamma,
        rss,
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

#[inline(always)]
fn accumulate_gram_impl<const LUMA: bool, const SAT: bool, const HUE: bool>(
    cells: &SceneCells,
    targets: &[f32],
    solve_weights: &[f32],
    equations: &mut NormalEquations,
) {
    let usable = cells.usable;
    let targets = &targets[..usable];
    let solve_weights = &solve_weights[..usable];
    let luma_w0 = &cells.luma_w0[..usable];
    let luma_w1 = &cells.luma_w1[..usable];
    let sat_arr = &cells.sat[..usable];
    let hue_cos_arr = &cells.hue_cos[..usable];
    let hue_sin_arr = &cells.hue_sin[..usable];

    let sat_col = if LUMA { 5 } else { 1 };
    let hue_col = sat_col + if SAT { 2 } else { 0 };

    if LUMA {
        let mut luma_diag = [0.0f64; 5];
        let mut luma_off = [0.0f64; 4];
        let mut luma_rhs = [0.0f64; 5];
        let mut luma_chroma = [[0.0f64; 4]; 5];

        for seg in 0..4 {
            let mut offset = cells.seg_offsets[seg];
            let end = cells.seg_offsets[seg + 1];

            while offset + ACCUM_BLOCK <= end {
                let mut d0 = [0.0f32; 8];
                let mut off = [0.0f32; 8];
                let mut d1 = [0.0f32; 8];
                let mut r0 = [0.0f32; 8];
                let mut r1 = [0.0f32; 8];
                let mut c0_s0 = [0.0f32; 8];
                let mut c0_s1 = [0.0f32; 8];
                let mut c1_s0 = [0.0f32; 8];
                let mut c1_s1 = [0.0f32; 8];
                let mut c0_h0 = [0.0f32; 8];
                let mut c0_h1 = [0.0f32; 8];
                let mut c1_h0 = [0.0f32; 8];
                let mut c1_h1 = [0.0f32; 8];

                let blk_end = offset + ACCUM_BLOCK;
                let w_blk = &solve_weights[offset..blk_end];
                let t_blk = &targets[offset..blk_end];
                let w0_blk = &luma_w0[offset..blk_end];
                let w1_blk = &luma_w1[offset..blk_end];
                let s_blk = &sat_arr[offset..blk_end];
                let hc_blk = &hue_cos_arr[offset..blk_end];
                let hs_blk = &hue_sin_arr[offset..blk_end];

                for chunk in 0..(ACCUM_BLOCK / 8) {
                    let base = chunk * 8;
                    for lane in 0..8 {
                        let idx = base + lane;
                        let weight = w_blk[idx];
                        let target = t_blk[idx];
                        let w0 = w0_blk[idx];
                        let w1 = w1_blk[idx];
                        let ww0 = weight * w0;
                        let ww1 = weight * w1;

                        d0[lane] += ww0 * w0;
                        off[lane] += ww0 * w1;
                        d1[lane] += ww1 * w1;
                        r0[lane] += ww0 * target;
                        r1[lane] += ww1 * target;

                        if SAT {
                            let (sat_mid, sat_high) = sat_hat_pair_f32(s_blk[idx]);
                            c0_s0[lane] += ww0 * sat_mid;
                            c0_s1[lane] += ww0 * sat_high;
                            c1_s0[lane] += ww1 * sat_mid;
                            c1_s1[lane] += ww1 * sat_high;
                        }

                        if HUE {
                            let hc = hc_blk[idx];
                            let hs = hs_blk[idx];
                            c0_h0[lane] += ww0 * hc;
                            c0_h1[lane] += ww0 * hs;
                            c1_h0[lane] += ww1 * hc;
                            c1_h1[lane] += ww1 * hs;
                        }
                    }
                }

                luma_diag[seg] += hsum8_f64(d0);
                luma_off[seg] += hsum8_f64(off);
                luma_diag[seg + 1] += hsum8_f64(d1);
                luma_rhs[seg] += hsum8_f64(r0);
                luma_rhs[seg + 1] += hsum8_f64(r1);

                if SAT {
                    luma_chroma[seg][0] += hsum8_f64(c0_s0);
                    luma_chroma[seg][1] += hsum8_f64(c0_s1);
                    luma_chroma[seg + 1][0] += hsum8_f64(c1_s0);
                    luma_chroma[seg + 1][1] += hsum8_f64(c1_s1);
                }

                if HUE {
                    luma_chroma[seg][2] += hsum8_f64(c0_h0);
                    luma_chroma[seg][3] += hsum8_f64(c0_h1);
                    luma_chroma[seg + 1][2] += hsum8_f64(c1_h0);
                    luma_chroma[seg + 1][3] += hsum8_f64(c1_h1);
                }
                offset = blk_end;
            }

            for idx in offset..end {
                let weight = f64::from(solve_weights[idx]);
                let target = f64::from(targets[idx]);
                let w0 = f64::from(luma_w0[idx]);
                let w1 = f64::from(luma_w1[idx]);
                let ww0 = weight * w0;
                let ww1 = weight * w1;

                luma_diag[seg] += ww0 * w0;
                luma_off[seg] += ww0 * w1;
                luma_diag[seg + 1] += ww1 * w1;
                luma_rhs[seg] += ww0 * target;
                luma_rhs[seg + 1] += ww1 * target;

                if SAT {
                    let (sat_mid, sat_high) = sat_hat_pair(f64::from(sat_arr[idx]));
                    luma_chroma[seg][0] += ww0 * sat_mid;
                    luma_chroma[seg][1] += ww0 * sat_high;
                    luma_chroma[seg + 1][0] += ww1 * sat_mid;
                    luma_chroma[seg + 1][1] += ww1 * sat_high;
                }

                if HUE {
                    let hc = f64::from(hue_cos_arr[idx]);
                    let hs = f64::from(hue_sin_arr[idx]);
                    luma_chroma[seg][2] += ww0 * hc;
                    luma_chroma[seg][3] += ww0 * hs;
                    luma_chroma[seg + 1][2] += ww1 * hc;
                    luma_chroma[seg + 1][3] += ww1 * hs;
                }
            }
        }

        for row in 0..5 {
            equations.set_upper(row, row, luma_diag[row]);
            equations.set_cross(row, luma_rhs[row]);
            if row < 4 {
                equations.set_upper(row, row + 1, luma_off[row]);
            }
            if SAT {
                equations.set_upper(row, sat_col, luma_chroma[row][0]);
                equations.set_upper(row, sat_col + 1, luma_chroma[row][1]);
            }
            if HUE {
                equations.set_upper(row, hue_col, luma_chroma[row][2]);
                equations.set_upper(row, hue_col + 1, luma_chroma[row][3]);
            }
        }
    } else {
        let mut const_acc = [0.0f64; 6];
        let mut offset = 0;

        while offset + ACCUM_BLOCK <= usable {
            let mut b0 = [0.0f32; 8];
            let mut b1 = [0.0f32; 8];
            let mut b2 = [0.0f32; 8];
            let mut b3 = [0.0f32; 8];
            let mut b4 = [0.0f32; 8];
            let mut b5 = [0.0f32; 8];
            let blk_end = offset + ACCUM_BLOCK;
            let w_blk = &solve_weights[offset..blk_end];
            let t_blk = &targets[offset..blk_end];
            let s_blk = &sat_arr[offset..blk_end];
            let hc_blk = &hue_cos_arr[offset..blk_end];
            let hs_blk = &hue_sin_arr[offset..blk_end];

            for chunk in 0..(ACCUM_BLOCK / 8) {
                let base = chunk * 8;
                for lane in 0..8 {
                    let idx = base + lane;
                    let weight = w_blk[idx];
                    b0[lane] += weight;
                    b1[lane] += weight * t_blk[idx];
                    if SAT {
                        let (sat_mid, sat_high) = sat_hat_pair_f32(s_blk[idx]);
                        b2[lane] += weight * sat_mid;
                        b3[lane] += weight * sat_high;
                    }
                    if HUE {
                        b4[lane] += weight * hc_blk[idx];
                        b5[lane] += weight * hs_blk[idx];
                    }
                }
            }

            const_acc[0] += hsum8_f64(b0);
            const_acc[1] += hsum8_f64(b1);
            if SAT {
                const_acc[2] += hsum8_f64(b2);
                const_acc[3] += hsum8_f64(b3);
            }
            if HUE {
                const_acc[4] += hsum8_f64(b4);
                const_acc[5] += hsum8_f64(b5);
            }
            offset = blk_end;
        }

        for idx in offset..usable {
            let weight = f64::from(solve_weights[idx]);
            const_acc[0] += weight;
            const_acc[1] += weight * f64::from(targets[idx]);
            if SAT {
                let (sat_mid, sat_high) = sat_hat_pair(f64::from(sat_arr[idx]));
                const_acc[2] += weight * sat_mid;
                const_acc[3] += weight * sat_high;
            }
            if HUE {
                const_acc[4] += weight * f64::from(hue_cos_arr[idx]);
                const_acc[5] += weight * f64::from(hue_sin_arr[idx]);
            }
        }

        equations.set_upper(0, 0, const_acc[0]);
        equations.set_cross(0, const_acc[1]);
        if SAT {
            equations.set_upper(0, sat_col, const_acc[2]);
            equations.set_upper(0, sat_col + 1, const_acc[3]);
        }
        if HUE {
            equations.set_upper(0, hue_col, const_acc[4]);
            equations.set_upper(0, hue_col + 1, const_acc[5]);
        }
    }

    if !SAT && !HUE {
        return;
    }

    accumulate_chroma_block::<SAT, HUE>(
        usable,
        solve_weights,
        targets,
        sat_arr,
        hue_cos_arr,
        hue_sin_arr,
        sat_col,
        hue_col,
        equations,
    );
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "disjoint SoA slices for vectorized chroma Gram accumulation"
)]
fn accumulate_chroma_block<const SAT: bool, const HUE: bool>(
    usable: usize,
    solve_weights: &[f32],
    targets: &[f32],
    sat_arr: &[f32],
    hue_cos_arr: &[f32],
    hue_sin_arr: &[f32],
    sat_col: usize,
    hue_col: usize,
    equations: &mut NormalEquations,
) {
    let mut totals = [0.0f64; 14];
    let mut offset = 0;

    while offset + ACCUM_BLOCK <= usable {
        let mut blk = [[0.0f32; 8]; 14];
        let blk_end = offset + ACCUM_BLOCK;
        let w_blk = &solve_weights[offset..blk_end];
        let t_blk = &targets[offset..blk_end];
        let s_blk = &sat_arr[offset..blk_end];
        let hc_blk = &hue_cos_arr[offset..blk_end];
        let hs_blk = &hue_sin_arr[offset..blk_end];

        for chunk in 0..(ACCUM_BLOCK / 8) {
            let base = chunk * 8;
            let w_chunk = &w_blk[base..base + 8];
            let t_chunk = &t_blk[base..base + 8];
            let s_chunk = &s_blk[base..base + 8];
            let hc_chunk = &hc_blk[base..base + 8];
            let hs_chunk = &hs_blk[base..base + 8];
            for (lane, (&weight, &target)) in w_chunk.iter().zip(t_chunk).enumerate() {
                let hc = if HUE { hc_chunk[lane] } else { 0.0 };
                let hs = if HUE { hs_chunk[lane] } else { 0.0 };

                if SAT {
                    let (sat_mid, sat_high) = sat_hat_pair_f32(s_chunk[lane]);
                    let ws0 = weight * sat_mid;
                    let ws1 = weight * sat_high;
                    blk[0][lane] += ws0 * sat_mid;
                    blk[1][lane] += ws0 * sat_high;
                    blk[2][lane] += ws1 * sat_high;
                    blk[3][lane] += ws0 * target;
                    blk[4][lane] += ws1 * target;
                    if HUE {
                        blk[10][lane] += ws0 * hc;
                        blk[11][lane] += ws0 * hs;
                        blk[12][lane] += ws1 * hc;
                        blk[13][lane] += ws1 * hs;
                    }
                }

                if HUE {
                    let wh0 = weight * hc;
                    let wh1 = weight * hs;
                    blk[5][lane] += wh0 * hc;
                    blk[6][lane] += wh0 * hs;
                    blk[7][lane] += wh1 * hs;
                    blk[8][lane] += wh0 * target;
                    blk[9][lane] += wh1 * target;
                }
            }
        }

        if SAT {
            for k in 0..5 {
                totals[k] += hsum8_f64(blk[k]);
            }
            if HUE {
                for k in 10..14 {
                    totals[k] += hsum8_f64(blk[k]);
                }
            }
        }
        if HUE {
            for k in 5..10 {
                totals[k] += hsum8_f64(blk[k]);
            }
        }
        offset = blk_end;
    }

    for idx in offset..usable {
        let weight = f64::from(solve_weights[idx]);
        let target = f64::from(targets[idx]);
        let hc = if HUE { f64::from(hue_cos_arr[idx]) } else { 0.0 };
        let hs = if HUE { f64::from(hue_sin_arr[idx]) } else { 0.0 };

        if SAT {
            let (sat_mid, sat_high) = sat_hat_pair(f64::from(sat_arr[idx]));
            let ws0 = weight * sat_mid;
            let ws1 = weight * sat_high;
            totals[0] += ws0 * sat_mid;
            totals[1] += ws0 * sat_high;
            totals[2] += ws1 * sat_high;
            totals[3] += ws0 * target;
            totals[4] += ws1 * target;
            if HUE {
                totals[10] += ws0 * hc;
                totals[11] += ws0 * hs;
                totals[12] += ws1 * hc;
                totals[13] += ws1 * hs;
            }
        }

        if HUE {
            let wh0 = weight * hc;
            let wh1 = weight * hs;
            totals[5] += wh0 * hc;
            totals[6] += wh0 * hs;
            totals[7] += wh1 * hs;
            totals[8] += wh0 * target;
            totals[9] += wh1 * target;
        }
    }

    if SAT {
        equations.set_upper(sat_col, sat_col, totals[0]);
        equations.set_upper(sat_col, sat_col + 1, totals[1]);
        equations.set_upper(sat_col + 1, sat_col + 1, totals[2]);
        equations.set_cross(sat_col, totals[3]);
        equations.set_cross(sat_col + 1, totals[4]);
        if HUE {
            equations.set_upper(sat_col, hue_col, totals[10]);
            equations.set_upper(sat_col, hue_col + 1, totals[11]);
            equations.set_upper(sat_col + 1, hue_col, totals[12]);
            equations.set_upper(sat_col + 1, hue_col + 1, totals[13]);
        }
    }

    if HUE {
        equations.set_upper(hue_col, hue_col, totals[5]);
        equations.set_upper(hue_col, hue_col + 1, totals[6]);
        equations.set_upper(hue_col + 1, hue_col + 1, totals[7]);
        equations.set_cross(hue_col, totals[8]);
        equations.set_cross(hue_col + 1, totals[9]);
    }
}

#[inline(always)]
fn eval_eta_impl<const LUMA: bool, const SAT: bool, const HUE: bool, const SAVE_ETA: bool>(
    cells: &SceneCells,
    beta: &[f64; MAX_EQUATION_COLUMNS],
    scratch: &mut GroupScratch,
) {
    let usable = cells.usable;
    let targets = &cells.targets_0[..usable];
    let eta_out = &mut scratch.eta[..usable];
    let dev_out = &mut scratch.deviations[..usable];
    let med_out = &mut scratch.median_buf[..usable];

    if !LUMA && !SAT && !HUE {
        let constant_eta = beta[0] as f32;
        if SAVE_ETA {
            eta_out.fill(constant_eta);
            return;
        }

        for i in 0..usable {
            let dev = (targets[i] - constant_eta).abs();
            dev_out[i] = dev;
            med_out[i] = f32_total_key(dev);
        }
        return;
    }

    let b = beta.map(|value| value as f32);
    let sat_col = if LUMA { 5 } else { 1 };
    let hue_col = sat_col + if SAT { 2 } else { 0 };
    let b_s0 = if SAT { b[sat_col] } else { 0.0 };
    let b_s1 = if SAT { b[sat_col + 1] } else { 0.0 };
    let b_h0 = if HUE { b[hue_col] } else { 0.0 };
    let b_h1 = if HUE { b[hue_col + 1] } else { 0.0 };

    if LUMA {
        for seg in 0..4 {
            let start = cells.seg_offsets[seg];
            let end = cells.seg_offsets[seg + 1];
            let count = end - start;
            let b0 = b[seg];
            let b1 = b[seg + 1];

            let w0_s = &cells.luma_w0[start..end];
            let w1_s = &cells.luma_w1[start..end];
            let sat_s = &cells.sat[start..end];
            let hc_s = &cells.hue_cos[start..end];
            let hs_s = &cells.hue_sin[start..end];
            let tgt_s = &targets[start..end];
            let eta_s = &mut eta_out[start..end];
            let dev_s = &mut dev_out[start..end];
            let med_s = &mut med_out[start..end];

            for i in 0..count {
                let mut fitted = w0_s[i] * b0 + w1_s[i] * b1;
                if SAT {
                    let (sat_mid, sat_high) = sat_hat_pair_f32(sat_s[i]);
                    fitted += sat_mid * b_s0 + sat_high * b_s1;
                }
                if HUE {
                    fitted += hc_s[i] * b_h0 + hs_s[i] * b_h1;
                }

                if SAVE_ETA {
                    eta_s[i] = fitted;
                } else {
                    let dev = (tgt_s[i] - fitted).abs();
                    dev_s[i] = dev;
                    med_s[i] = f32_total_key(dev);
                }
            }
        }
    } else {
        let b0 = b[0];
        let sat_s = &cells.sat[..usable];
        let hc_s = &cells.hue_cos[..usable];
        let hs_s = &cells.hue_sin[..usable];

        for i in 0..usable {
            let mut fitted = b0;
            if SAT {
                let (sat_mid, sat_high) = sat_hat_pair_f32(sat_s[i]);
                fitted += sat_mid * b_s0 + sat_high * b_s1;
            }
            if HUE {
                fitted += hc_s[i] * b_h0 + hs_s[i] * b_h1;
            }

            if SAVE_ETA {
                eta_out[i] = fitted;
            } else {
                let dev = (targets[i] - fitted).abs();
                dev_out[i] = dev;
                med_out[i] = f32_total_key(dev);
            }
        }
    }
}

#[inline(always)]
fn compute_rss_impl(cells: &SceneCells, scratch: &GroupScratch) -> f64 {
    let usable = cells.usable;
    let targets = &cells.targets_0[..usable];
    let solve_weights = &cells.solve_weights_0[..usable];
    let eta = &scratch.eta[..usable];
    let delta_f64 = HUBER * cells.base_spread;
    let delta = delta_f64 as f32;

    let mut weighted_sum = 0.0f64;
    let mut weight_total = 0.0f64;
    let mut offset = 0;

    while offset + ACCUM_BLOCK <= usable {
        let mut b_sum = [0.0f32; 8];
        let mut b_tot = [0.0f32; 8];
        let blk_end = offset + ACCUM_BLOCK;
        let t_blk = &targets[offset..blk_end];
        let w_blk = &solve_weights[offset..blk_end];
        let e_blk = &eta[offset..blk_end];

        for chunk in 0..(ACCUM_BLOCK / 8) {
            let base = chunk * 8;
            for lane in 0..8 {
                let idx = base + lane;
                let weight = w_blk[idx];
                let abs_r = (t_blk[idx] - e_blk[idx]).abs();
                let loss = if abs_r <= delta {
                    abs_r * abs_r
                } else {
                    delta * (2.0 * abs_r - delta)
                };

                b_sum[lane] += weight * loss;
                b_tot[lane] += weight;
            }
        }

        weighted_sum += hsum8_f64(b_sum);
        weight_total += hsum8_f64(b_tot);
        offset = blk_end;
    }

    for idx in offset..usable {
        let weight = f64::from(solve_weights[idx]);
        let abs_r = (f64::from(targets[idx]) - f64::from(eta[idx])).abs();
        let loss = if abs_r <= delta_f64 {
            abs_r * abs_r
        } else {
            delta_f64 * (2.0 * abs_r - delta_f64)
        };

        weighted_sum += weight * loss;
        weight_total += weight;
    }

    weighted_sum / weight_total.max(f64::MIN_POSITIVE)
}
