use super::gram::accumulate_gram_impl;
#[cfg(target_arch = "x86_64")]
use super::has_avx2_fma;
use super::{ACCUM_BLOCK, hsum8_f64};
use crate::noise::scene::fit::{
    GroupFit,
    GroupScratch,
    HUBER,
    ITERATIONS,
    MAD_SCALE,
    PriorRow,
    RIDGE,
    SPREAD_FLOOR,
    SceneCells,
};
use crate::noise::scene::fit_math::{f32_total_key, quantile_u32_in_place, sat_hat_pair_f32};
use crate::noise::scene::nnls::{MAX_EQUATION_COLUMNS, NormalEquations};

/// Runs the Huber-weighted colour curve fit for one colour group subset over frozen targets.
pub(in crate::noise::scene) fn run_fit_groups<const LUMA: bool, const SAT: bool, const HUE: bool>(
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

    let beta_f32 = beta.map(|value| value as f32);
    let sat_col = if LUMA { 5 } else { 1 };
    let hue_col = sat_col + if SAT { 2 } else { 0 };
    let b_s0 = if SAT { beta_f32[sat_col] } else { 0.0 };
    let b_s1 = if SAT { beta_f32[sat_col + 1] } else { 0.0 };
    let b_h0 = if HUE { beta_f32[hue_col] } else { 0.0 };
    let b_h1 = if HUE { beta_f32[hue_col + 1] } else { 0.0 };

    if LUMA {
        for seg in 0..4 {
            let start = cells.seg_offsets[seg];
            let end = cells.seg_offsets[seg + 1];
            let count = end - start;
            let b0 = beta_f32[seg];
            let b1 = beta_f32[seg + 1];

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
        let b0 = beta_f32[0];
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
