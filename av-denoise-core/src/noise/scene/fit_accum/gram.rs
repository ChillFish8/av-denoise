use super::{ACCUM_BLOCK, hsum8_f64};
use crate::noise::scene::fit::SceneCells;
use crate::noise::scene::fit_math::{sat_hat_pair, sat_hat_pair_f32};
use crate::noise::scene::nnls::NormalEquations;

#[inline(always)]
pub(super) fn accumulate_gram_impl<const LUMA: bool, const SAT: bool, const HUE: bool>(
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
