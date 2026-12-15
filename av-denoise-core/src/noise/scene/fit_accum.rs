use super::fit::{
    CORRECTED_FLOOR,
    GroupFit,
    HUBER,
    ITERATIONS,
    LEAK_FEATURES,
    MAD_SCALE,
    PriorRow,
    RIDGE,
    SPREAD_FLOOR,
    SceneCells,
};
use super::fit_math::{
    f32_total_key,
    fast_exp_f32,
    fast_ln_f32,
    quantile_u32_in_place,
    weighted_median_keys,
};
use super::nnls::{MAX_EQUATION_COLUMNS, NormalEquations};

/// Block size for 8-wide `f32` SIMD accumulation before flushing into `f64` totals.
const ACCUM_BLOCK: usize = 256;

/// Reusable per-worker scratch buffers for fitting one colour group subset.
#[derive(Default)]
pub(super) struct GroupScratch {
    pub(super) eta: Vec<f32>,
    pub(super) grain: Vec<f32>,
    pub(super) inv_grain: Vec<f32>,
    pub(super) targets: Vec<f32>,
    pub(super) solve_weights: Vec<f32>,
    pub(super) weights: Vec<f32>,
    pub(super) deviations: Vec<f32>,
    pub(super) median_buf: Vec<u32>,
    pub(super) pairs: Vec<(u32, f32)>,
}

impl GroupScratch {
    pub(super) fn prepare(&mut self, len: usize, usable: usize) {
        self.eta.resize(usable, 0.0);
        self.grain.resize(len, 0.0);
        self.inv_grain.resize(usable, 0.0);
        self.targets.resize(len, 0.0);
        self.solve_weights.resize(usable, 0.0);
        self.weights.resize(usable, 0.0);
        self.deviations.resize(usable, 0.0);
        self.median_buf.resize(len, 0);
    }
}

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

/// Finishes leak features, calm weights, `flat_eta`, and iteration-0 targets inside AVX2+FMA.
#[expect(
    clippy::too_many_arguments,
    reason = "disjoint SoA slices for vectorized scene preparation"
)]
pub(super) fn finalize_prep(
    cells: &mut SceneCells,
    grad_per_unit: f32,
    detail_per_unit: f32,
    growth_median: f32,
    level: f32,
    start_median: f64,
    scores: &mut Vec<f32>,
    keys: &mut Vec<u32>,
    pairs: &mut Vec<(u32, f32)>,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe {
            finalize_prep_avx2(
                cells,
                grad_per_unit,
                detail_per_unit,
                growth_median,
                level,
                start_median,
                scores,
                keys,
                pairs,
            );
        }
        return;
    }

    finalize_prep_impl(
        cells,
        grad_per_unit,
        detail_per_unit,
        growth_median,
        level,
        start_median,
        scores,
        keys,
        pairs,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(
    clippy::too_many_arguments,
    reason = "disjoint SoA slices for vectorized scene preparation"
)]
fn finalize_prep_avx2(
    cells: &mut SceneCells,
    grad_per_unit: f32,
    detail_per_unit: f32,
    growth_median: f32,
    level: f32,
    start_median: f64,
    scores: &mut Vec<f32>,
    keys: &mut Vec<u32>,
    pairs: &mut Vec<(u32, f32)>,
) {
    finalize_prep_impl(
        cells,
        grad_per_unit,
        detail_per_unit,
        growth_median,
        level,
        start_median,
        scores,
        keys,
        pairs,
    );
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "disjoint SoA slices for vectorized scene preparation"
)]
fn finalize_prep_impl(
    cells: &mut SceneCells,
    grad_per_unit: f32,
    detail_per_unit: f32,
    growth_median: f32,
    level: f32,
    start_median: f64,
    scores: &mut Vec<f32>,
    keys: &mut Vec<u32>,
    pairs: &mut Vec<(u32, f32)>,
) {
    let len = cells.values.len();
    let usable = cells.usable;
    cells.leak0.resize(len, 0.0);
    cells.leak1.resize(len, 0.0);
    cells.leak2.resize(len, 0.0);
    cells.leak3.resize(len, 0.0);

    for i in 0..len {
        let grain_mean = cells.grain_in_mean[i];
        let gradient = (cells.gradients[i] - grad_per_unit * grain_mean).max(0.0);
        let detail = (cells.details[i] - detail_per_unit * grain_mean).max(0.0);
        let excess = cells.growth[i] - growth_median;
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
        let score = speed * speed + cells.leak3[i] * inv_level;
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
    for i in 0..usable {
        let relative = scores[i] * inv_halving;
        let sq = relative * relative;
        cells.calm[i] = 1.0 / (1.0 + sq * sq);
        keys[i] = f32_total_key(cells.values[i]);
    }

    let flat_level = weighted_median_keys(&keys[..usable], &cells.calm[..usable], pairs);
    cells.flat_eta = flat_level.ln();

    let inv_start_median = 1.0 / start_median;
    let gamma = fit_leak_impl::<true>(cells, &[], &[], start_median, inv_start_median);
    cells.gamma_0 = gamma;

    let mut targets_0 = std::mem::take(&mut cells.targets_0);
    let mut solve_weights_0 = std::mem::take(&mut cells.solve_weights_0);
    targets_0.resize(len, 0.0);
    solve_weights_0.resize(usable, 0.0);

    let g0 = gamma[0] as f32;
    let g1 = gamma[1] as f32;
    let g2 = gamma[2] as f32;
    let g3 = gamma[3] as f32;
    let floor = (CORRECTED_FLOOR * start_median) as f32;
    let inv_grain = inv_start_median as f32;

    for i in 0..usable {
        let leak = cells.leak0[i] * g0 + cells.leak1[i] * g1 + cells.leak2[i] * g2 + cells.leak3[i] * g3;
        let corrected = (cells.values[i] - leak).max(floor);
        targets_0[i] = fast_ln_f32(corrected);
        keys[i] = f32_total_key(corrected);

        let share = leak * inv_grain;
        solve_weights_0[i] = cells.calm[i] / (1.0 + share * share);
    }

    cells.corrected_flat_level = weighted_median_keys(&keys[..usable], &solve_weights_0[..usable], pairs);

    for (i, target_slot) in targets_0.iter_mut().enumerate().take(len).skip(usable) {
        let leak = cells.leak0[i] * g0 + cells.leak1[i] * g1 + cells.leak2[i] * g2 + cells.leak3[i] * g3;
        let corrected = (cells.values[i] - leak).max(floor);
        *target_slot = fast_ln_f32(corrected);
    }

    cells.targets_0 = targets_0;
    cells.solve_weights_0 = solve_weights_0;
}

/// Runs the full alternating leak and colour curve fit for one colour group subset.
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
    let mut gamma = cells.gamma_0;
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
            gamma = fit_leak_impl::<false>(cells, &scratch.grain, &scratch.inv_grain, 0.0, 1.0);
            compute_iter_targets_impl(cells, gamma, scratch);
            accumulate_gram_impl::<LUMA, SAT, HUE>(
                cells,
                &scratch.targets,
                &scratch.solve_weights,
                &mut equations,
            );
        }

        for pseudo in prior {
            let target = if pseudo.reads_flat { cells.flat_eta } else { 0.0 };
            equations.add_row(&pseudo.row[..columns], target, pseudo.weight);
        }

        equations.solve_ridge_into(RIDGE, &mut beta);

        let targets_override = if iter == 0 {
            Some(cells.targets_0.as_slice())
        } else {
            None
        };
        if iter + 1 == ITERATIONS {
            eval_eta_impl::<LUMA, SAT, HUE, true>(cells, &beta, targets_override, scratch);
        } else {
            eval_eta_impl::<LUMA, SAT, HUE, false>(cells, &beta, targets_override, scratch);
        }

        let spread = MAD_SCALE * quantile_u32_in_place(&mut scratch.median_buf, 0.5) + SPREAD_FLOOR;
        let inv_threshold = (1.0 / (HUBER * spread)) as f32;

        let devs = &scratch.deviations[..usable];
        let weights = &mut scratch.weights[..usable];
        for i in 0..usable {
            weights[i] = 1.0 / (devs[i] * inv_threshold).max(1.0);
        }
    }

    let rss = compute_rss_impl(cells, gamma, scratch);

    GroupFit {
        beta,
        columns,
        gamma,
        rss,
    }
}

#[inline(always)]
fn fit_leak_impl<const CONST_GRAIN: bool>(
    cells: &SceneCells,
    grain: &[f32],
    inv_grain: &[f32],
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

    let mut upper = [0.0f64; 10];
    let mut cross = [0.0f64; 4];

    let mut offset = 0;
    while offset + ACCUM_BLOCK <= usable {
        let mut g0 = [0.0f32; 8];
        let mut g1 = [0.0f32; 8];
        let mut g2 = [0.0f32; 8];
        let mut g3 = [0.0f32; 8];
        let mut g4 = [0.0f32; 8];
        let mut g5 = [0.0f32; 8];
        let mut g6 = [0.0f32; 8];
        let mut g7 = [0.0f32; 8];
        let mut g8 = [0.0f32; 8];
        let mut g9 = [0.0f32; 8];
        let mut c0 = [0.0f32; 8];
        let mut c1 = [0.0f32; 8];
        let mut c2 = [0.0f32; 8];
        let mut c3 = [0.0f32; 8];

        let end = offset + ACCUM_BLOCK;
        let v_blk = &values[offset..end];
        let l0_blk = &leak0[offset..end];
        let l1_blk = &leak1[offset..end];
        let l2_blk = &leak2[offset..end];
        let l3_blk = &leak3[offset..end];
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

                c0[lane] += r0 * excess;
                c1[lane] += r1 * excess;
                c2[lane] += r2 * excess;
                c3[lane] += r3 * excess;

                g0[lane] += r0 * r0;
                g1[lane] += r0 * r1;
                g2[lane] += r0 * r2;
                g3[lane] += r0 * r3;
                g4[lane] += r1 * r1;
                g5[lane] += r1 * r2;
                g6[lane] += r1 * r3;
                g7[lane] += r2 * r2;
                g8[lane] += r2 * r3;
                g9[lane] += r3 * r3;
            }
        }

        upper[0] += hsum8_f64(g0);
        upper[1] += hsum8_f64(g1);
        upper[2] += hsum8_f64(g2);
        upper[3] += hsum8_f64(g3);
        upper[4] += hsum8_f64(g4);
        upper[5] += hsum8_f64(g5);
        upper[6] += hsum8_f64(g6);
        upper[7] += hsum8_f64(g7);
        upper[8] += hsum8_f64(g8);
        upper[9] += hsum8_f64(g9);
        cross[0] += hsum8_f64(c0);
        cross[1] += hsum8_f64(c1);
        cross[2] += hsum8_f64(c2);
        cross[3] += hsum8_f64(c3);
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

        cross[0] += r0 * excess;
        cross[1] += r1 * excess;
        cross[2] += r2 * excess;
        cross[3] += r3 * excess;

        upper[0] += r0 * r0;
        upper[1] += r0 * r1;
        upper[2] += r0 * r2;
        upper[3] += r0 * r3;
        upper[4] += r1 * r1;
        upper[5] += r1 * r2;
        upper[6] += r1 * r3;
        upper[7] += r2 * r2;
        upper[8] += r2 * r3;
        upper[9] += r3 * r3;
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
fn compute_iter_targets_impl(cells: &SceneCells, gamma: [f64; LEAK_FEATURES], scratch: &mut GroupScratch) {
    let len = cells.values.len();
    let usable = cells.usable;
    let g0 = gamma[0] as f32;
    let g1 = gamma[1] as f32;
    let g2 = gamma[2] as f32;
    let g3 = gamma[3] as f32;
    let floor_scale = CORRECTED_FLOOR as f32;

    let values = &cells.values;
    let leak0 = &cells.leak0;
    let leak1 = &cells.leak1;
    let leak2 = &cells.leak2;
    let leak3 = &cells.leak3;
    let calm = &cells.calm;
    let grain = &scratch.grain;
    let inv_grain = &scratch.inv_grain;
    let weights = &scratch.weights;
    let targets = &mut scratch.targets;
    let solve_weights = &mut scratch.solve_weights;

    for i in 0..usable {
        let leak = leak0[i] * g0 + leak1[i] * g1 + leak2[i] * g2 + leak3[i] * g3;
        let corrected = (values[i] - leak).max(floor_scale * grain[i]);
        targets[i] = fast_ln_f32(corrected);

        let share = leak * inv_grain[i];
        solve_weights[i] = weights[i] * calm[i] / (1.0 + share * share);
    }

    for i in usable..len {
        let leak = leak0[i] * g0 + leak1[i] * g1 + leak2[i] * g2 + leak3[i] * g3;
        let corrected = (values[i] - leak).max(floor_scale * grain[i]);
        targets[i] = fast_ln_f32(corrected);
    }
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
                            let sat = s_blk[idx];
                            let sat2 = sat * sat;
                            c0_s0[lane] += ww0 * sat;
                            c0_s1[lane] += ww0 * sat2;
                            c1_s0[lane] += ww1 * sat;
                            c1_s1[lane] += ww1 * sat2;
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
                    let sat = f64::from(sat_arr[idx]);
                    let sat2 = sat * sat;
                    luma_chroma[seg][0] += ww0 * sat;
                    luma_chroma[seg][1] += ww0 * sat2;
                    luma_chroma[seg + 1][0] += ww1 * sat;
                    luma_chroma[seg + 1][1] += ww1 * sat2;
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
                        let sat = s_blk[idx];
                        b2[lane] += weight * sat;
                        b3[lane] += weight * (sat * sat);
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
                let sat = f64::from(sat_arr[idx]);
                const_acc[2] += weight * sat;
                const_acc[3] += weight * sat * sat;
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
        let mut bs00 = [0.0f32; 8];
        let mut bs01 = [0.0f32; 8];
        let mut bs11 = [0.0f32; 8];
        let mut bs0r = [0.0f32; 8];
        let mut bs1r = [0.0f32; 8];
        let mut bh00 = [0.0f32; 8];
        let mut bh01 = [0.0f32; 8];
        let mut bh11 = [0.0f32; 8];
        let mut bh0r = [0.0f32; 8];
        let mut bh1r = [0.0f32; 8];
        let mut bsh00 = [0.0f32; 8];
        let mut bsh01 = [0.0f32; 8];
        let mut bsh10 = [0.0f32; 8];
        let mut bsh11 = [0.0f32; 8];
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
                let target = t_blk[idx];
                let hc = if HUE { hc_blk[idx] } else { 0.0 };
                let hs = if HUE { hs_blk[idx] } else { 0.0 };

                if SAT {
                    let sat = s_blk[idx];
                    let sat2 = sat * sat;
                    let ws0 = weight * sat;
                    let ws1 = weight * sat2;
                    bs00[lane] += ws0 * sat;
                    bs01[lane] += ws0 * sat2;
                    bs11[lane] += ws1 * sat2;
                    bs0r[lane] += ws0 * target;
                    bs1r[lane] += ws1 * target;
                    if HUE {
                        bsh00[lane] += ws0 * hc;
                        bsh01[lane] += ws0 * hs;
                        bsh10[lane] += ws1 * hc;
                        bsh11[lane] += ws1 * hs;
                    }
                }

                if HUE {
                    let wh0 = weight * hc;
                    let wh1 = weight * hs;
                    bh00[lane] += wh0 * hc;
                    bh01[lane] += wh0 * hs;
                    bh11[lane] += wh1 * hs;
                    bh0r[lane] += wh0 * target;
                    bh1r[lane] += wh1 * target;
                }
            }
        }

        if SAT {
            totals[0] += hsum8_f64(bs00);
            totals[1] += hsum8_f64(bs01);
            totals[2] += hsum8_f64(bs11);
            totals[3] += hsum8_f64(bs0r);
            totals[4] += hsum8_f64(bs1r);
            if HUE {
                totals[10] += hsum8_f64(bsh00);
                totals[11] += hsum8_f64(bsh01);
                totals[12] += hsum8_f64(bsh10);
                totals[13] += hsum8_f64(bsh11);
            }
        }
        if HUE {
            totals[5] += hsum8_f64(bh00);
            totals[6] += hsum8_f64(bh01);
            totals[7] += hsum8_f64(bh11);
            totals[8] += hsum8_f64(bh0r);
            totals[9] += hsum8_f64(bh1r);
        }
        offset = blk_end;
    }

    for idx in offset..usable {
        let weight = f64::from(solve_weights[idx]);
        let target = f64::from(targets[idx]);
        let hc = if HUE { f64::from(hue_cos_arr[idx]) } else { 0.0 };
        let hs = if HUE { f64::from(hue_sin_arr[idx]) } else { 0.0 };

        if SAT {
            let sat = f64::from(sat_arr[idx]);
            let sat2 = sat * sat;
            let ws0 = weight * sat;
            let ws1 = weight * sat2;
            totals[0] += ws0 * sat;
            totals[1] += ws0 * sat2;
            totals[2] += ws1 * sat2;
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
    targets_override: Option<&[f32]>,
    scratch: &mut GroupScratch,
) {
    let len = cells.values.len();
    let usable = cells.usable;
    let targets = targets_override.unwrap_or(&scratch.targets);
    let eta_out = &mut scratch.eta[..usable];
    let grain_out = &mut scratch.grain[..len];
    let inv_grain_out = &mut scratch.inv_grain[..usable];
    let dev_out = &mut scratch.deviations[..usable];
    let med_out = &mut scratch.median_buf[..len];

    if !LUMA && !SAT && !HUE {
        let constant_eta = beta[0] as f32;
        let constant_grain = fast_exp_f32(constant_eta);
        if SAVE_ETA {
            eta_out.fill(constant_eta);
        }
        grain_out.fill(constant_grain);
        inv_grain_out.fill(1.0 / constant_grain);

        for i in 0..usable {
            let dev = (targets[i] - constant_eta).abs();
            dev_out[i] = dev;
            med_out[i] = f32_total_key(dev);
        }
        for i in usable..len {
            med_out[i] = f32_total_key((targets[i] - constant_eta).abs());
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
            let gr_s = &mut grain_out[start..end];
            let ig_s = &mut inv_grain_out[start..end];
            let dev_s = &mut dev_out[start..end];
            let med_s = &mut med_out[start..end];

            for i in 0..count {
                let mut fitted = w0_s[i] * b0 + w1_s[i] * b1;
                if SAT {
                    let sat = sat_s[i];
                    fitted += sat * (b_s0 + sat * b_s1);
                }
                if HUE {
                    fitted += hc_s[i] * b_h0 + hs_s[i] * b_h1;
                }

                let cell_grain = fast_exp_f32(fitted);
                if SAVE_ETA {
                    eta_s[i] = fitted;
                }
                gr_s[i] = cell_grain;
                ig_s[i] = 1.0 / cell_grain;

                let dev = (tgt_s[i] - fitted).abs();
                dev_s[i] = dev;
                med_s[i] = f32_total_key(dev);
            }
        }
    } else {
        let b0 = b[0];
        let sat_s = &cells.sat[..usable];
        let hc_s = &cells.hue_cos[..usable];
        let hs_s = &cells.hue_sin[..usable];
        let tgt_s = &targets[..usable];
        let gr_s = &mut grain_out[..usable];

        for i in 0..usable {
            let mut fitted = b0;
            if SAT {
                let sat = sat_s[i];
                fitted += sat * (b_s0 + sat * b_s1);
            }
            if HUE {
                fitted += hc_s[i] * b_h0 + hs_s[i] * b_h1;
            }

            let cell_grain = fast_exp_f32(fitted);
            if SAVE_ETA {
                eta_out[i] = fitted;
            }
            gr_s[i] = cell_grain;
            inv_grain_out[i] = 1.0 / cell_grain;

            let dev = (tgt_s[i] - fitted).abs();
            dev_out[i] = dev;
            med_out[i] = f32_total_key(dev);
        }
    }

    for (offset, i) in (usable..len).enumerate() {
        let mut fitted = if LUMA {
            let seg = usize::from(cells.untrusted_luma_seg[offset]) & 3;
            cells.luma_w0[i] * b[seg] + cells.luma_w1[i] * b[seg + 1]
        } else {
            b[0]
        };
        if SAT {
            let sat = cells.sat[i];
            fitted += sat * (b_s0 + sat * b_s1);
        }
        if HUE {
            fitted += cells.hue_cos[i] * b_h0 + cells.hue_sin[i] * b_h1;
        }
        grain_out[i] = fast_exp_f32(fitted);
        med_out[i] = f32_total_key((targets[i] - fitted).abs());
    }
}

#[inline(always)]
fn compute_rss_impl(cells: &SceneCells, gamma: [f64; LEAK_FEATURES], scratch: &GroupScratch) -> f64 {
    let usable = cells.usable;
    let g0 = gamma[0] as f32;
    let g1 = gamma[1] as f32;
    let g2 = gamma[2] as f32;
    let g3 = gamma[3] as f32;
    let floor_scale = CORRECTED_FLOOR as f32;

    let values = &cells.values[..usable];
    let leak0 = &cells.leak0[..usable];
    let leak1 = &cells.leak1[..usable];
    let leak2 = &cells.leak2[..usable];
    let leak3 = &cells.leak3[..usable];
    let calm = &cells.calm[..usable];
    let weights = &scratch.weights[..usable];
    let grain = &scratch.grain[..usable];
    let inv_grain = &scratch.inv_grain[..usable];
    let eta = &scratch.eta[..usable];

    let mut weighted_sum = 0.0f64;
    let mut weight_total = 0.0f64;
    let mut offset = 0;

    while offset + ACCUM_BLOCK <= usable {
        let mut b_sum = [0.0f32; 8];
        let mut b_tot = [0.0f32; 8];
        let blk_end = offset + ACCUM_BLOCK;
        let v_blk = &values[offset..blk_end];
        let l0_blk = &leak0[offset..blk_end];
        let l1_blk = &leak1[offset..blk_end];
        let l2_blk = &leak2[offset..blk_end];
        let l3_blk = &leak3[offset..blk_end];
        let c_blk = &calm[offset..blk_end];
        let w_blk = &weights[offset..blk_end];
        let gr_blk = &grain[offset..blk_end];
        let ig_blk = &inv_grain[offset..blk_end];
        let e_blk = &eta[offset..blk_end];

        for chunk in 0..(ACCUM_BLOCK / 8) {
            let base = chunk * 8;
            for lane in 0..8 {
                let idx = base + lane;
                let leak = l0_blk[idx] * g0 + l1_blk[idx] * g1 + l2_blk[idx] * g2 + l3_blk[idx] * g3;
                let corrected = (v_blk[idx] - leak).max(floor_scale * gr_blk[idx]);
                let target = fast_ln_f32(corrected);
                let share = leak * ig_blk[idx];
                let score_weight = w_blk[idx] * c_blk[idx] / (1.0 + share * share);
                let residual = target - e_blk[idx];

                b_sum[lane] += score_weight * residual * residual;
                b_tot[lane] += score_weight;
            }
        }

        weighted_sum += hsum8_f64(b_sum);
        weight_total += hsum8_f64(b_tot);
        offset = blk_end;
    }

    for idx in offset..usable {
        let leak = leak0[idx] * g0 + leak1[idx] * g1 + leak2[idx] * g2 + leak3[idx] * g3;
        let corrected = (values[idx] - leak).max(floor_scale * grain[idx]);
        let target = f64::from(fast_ln_f32(corrected));
        let share = f64::from(leak * inv_grain[idx]);
        let score_weight = f64::from(weights[idx]) / (1.0 + share * share) * f64::from(calm[idx]);
        let residual = target - f64::from(eta[idx]);

        weighted_sum += score_weight * residual * residual;
        weight_total += score_weight;
    }

    weighted_sum / weight_total
}
