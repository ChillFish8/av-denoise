use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::pm_patch::{RefPatchChroma, RefPatchLuma};
#[cfg(target_arch = "spirv")]
use super::pm_patch::{
    INV_9,
    INV_CENSUS_3X3,
    effective_smooth_weight,
    eval_patch_data_cost_global,
    load_ref_patch_global_luma,
    load_ref_patch_global_with_chroma,
    smooth_penalty,
};
#[cfg(target_arch = "spirv")]
use super::{hash_u32, ternary_census_dist, unpack_chroma_u16x2};
#[cfg(target_arch = "spirv")]
use crate::helpers::{fmax, fmin, fround, read_unchecked, sclamp, to_i32_fast, unroll, write_unchecked};

/// Push constants for `flow_pm_propagate*` and `flow_pm_refine*`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PmStepPush {
    pub width: u32,
    pub height: u32,
    pub level_offset: u32,
    pub dir_stride_words: u32,
    pub stride: u32,
    pub frame_idx: u32,
    pub iter_flags: u32,
    pub weight_census: f32,
    pub weight_mrsad: f32,
    pub weight_smooth: f32,
    pub smooth_cap: f32,
    pub weight_chroma: f32,
    pub weight_smooth_flat: f32,
}

/// Computes the median of 4 floats (average of the two middle values).
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn median4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let min_ab = fmin(a, b);
    let max_ab = fmax(a, b);
    let min_cd = fmin(c, d);
    let max_cd = fmax(c, d);
    let mid_lo = fmax(min_ab, min_cd);
    let mid_hi = fmin(max_ab, max_cd);

    0.5 * (mid_lo + mid_hi)
}

/// Shared jump-flooding spatial propagation plus opposite-direction cross-check.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for luma and chroma PatchMatch propagation workgroup shapes"
)]
fn pm_propagate_impl<const HAS_CHROMA: bool>(
    global: UVec3,
    push: &PmStepPush,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    in_xy: &[f32],
    in_cost: &[f32],
    out_xy: &mut [f32],
    out_cost: &mut [f32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
) {
    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let dir = global.z;
    let other_dir = 1 - dir;
    let base = dir * push.dir_stride_words;
    let cost_base = dir * (push.dir_stride_words >> 1);
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let stride = push.stride as i32;
    let ipx = px as i32;
    let ipy = py as i32;

    let lx = sclamp(ipx - stride, 0, max_x) as u32;
    let rx = sclamp(ipx + stride, 0, max_x) as u32;
    let uy = sclamp(ipy - stride, 0, max_y) as u32;
    let dy = sclamp(ipy + stride, 0, max_y) as u32;

    let idx_l = base + (py * push.width + lx) * 2;
    let idx_r = base + (py * push.width + rx) * 2;
    let idx_u = base + (uy * push.width + px) * 2;
    let idx_d = base + (dy * push.width + px) * 2;

    let f_n0_x = read_unchecked(in_xy, idx_l);
    let f_n1_x = read_unchecked(in_xy, idx_r);
    let f_n2_x = read_unchecked(in_xy, idx_u);
    let f_n3_x = read_unchecked(in_xy, idx_d);

    let f_n0_y = read_unchecked(in_xy, idx_l + 1);
    let f_n1_y = read_unchecked(in_xy, idx_r + 1);
    let f_n2_y = read_unchecked(in_xy, idx_u + 1);
    let f_n3_y = read_unchecked(in_xy, idx_d + 1);

    let med_x = median4(f_n0_x, f_n1_x, f_n2_x, f_n3_x);
    let med_y = median4(f_n0_y, f_n1_y, f_n2_y, f_n3_y);

    let self_block = py * push.width + px;
    let self_idx = base + self_block * 2;
    let self_cost_idx = cost_base + self_block;
    let self_vx = to_i32_fast(fround(read_unchecked(in_xy, self_idx)));
    let self_vy = to_i32_fast(fround(read_unchecked(in_xy, self_idx + 1)));
    let self_data_cost = read_unchecked(in_cost, self_cost_idx);

    let mut best_vx = self_vx;
    let mut best_vy = self_vy;
    let mut best_data_cost = self_data_cost;

    let n0_x = to_i32_fast(fround(f_n0_x));
    let n0_y = to_i32_fast(fround(f_n0_y));
    let n1_x = to_i32_fast(fround(f_n1_x));
    let n1_y = to_i32_fast(fround(f_n1_y));
    let n2_x = to_i32_fast(fround(f_n2_x));
    let n2_y = to_i32_fast(fround(f_n2_y));
    let n3_x = to_i32_fast(fround(f_n3_x));
    let n3_y = to_i32_fast(fround(f_n3_y));

    let n0_diff = n0_x != self_vx || n0_y != self_vy;
    let n1_diff = (n1_x != self_vx || n1_y != self_vy) && (n1_x != n0_x || n1_y != n0_y);
    let n2_diff = (n2_x != self_vx || n2_y != self_vy)
        && (n2_x != n0_x || n2_y != n0_y)
        && (n2_x != n1_x || n2_y != n1_y);
    let n3_diff = (n3_x != self_vx || n3_y != self_vy)
        && (n3_x != n0_x || n3_y != n0_y)
        && (n3_x != n1_x || n3_y != n1_y)
        && (n3_x != n2_x || n3_y != n2_y);

    if !(n0_diff || n1_diff || n2_diff || n3_diff) {
        let ox = sclamp(ipx + self_vx, 0, max_x) as u32;
        let oy = sclamp(ipy + self_vy, 0, max_y) as u32;
        let other_idx = other_dir * push.dir_stride_words + (oy * push.width + ox) * 2;
        let cross_x = -to_i32_fast(fround(read_unchecked(in_xy, other_idx)));
        let cross_y = -to_i32_fast(fround(read_unchecked(in_xy, other_idx + 1)));
        if cross_x == self_vx && cross_y == self_vy {
            write_unchecked(out_xy, self_idx, self_vx as f32);
            write_unchecked(out_xy, self_idx + 1, self_vy as f32);
            write_unchecked(out_cost, self_cost_idx, self_data_cost);
            return;
        }
    }

    let (ref_luma, ref_chroma) = if HAS_CHROMA {
        load_ref_patch_global_with_chroma(
            dir,
            prev_luma,
            prev_census,
            curr_luma,
            curr_census,
            prev_chroma,
            curr_chroma,
            push.width,
            push.height,
            push.level_offset,
            ipx,
            ipy,
        )
    } else {
        (
            load_ref_patch_global_luma(
                dir,
                prev_luma,
                prev_census,
                curr_luma,
                curr_census,
                push.width,
                push.height,
                push.level_offset,
                ipx,
                ipy,
            ),
            RefPatchChroma::zeroed(),
        )
    };

    let eff_weight_smooth = effective_smooth_weight::<HAS_CHROMA>(
        &ref_luma,
        &ref_chroma,
        self_data_cost,
        push.weight_smooth,
        push.weight_smooth_flat,
    );
    let mut best_cost =
        self_data_cost + smooth_penalty(self_vx, self_vy, med_x, med_y, eff_weight_smooth, push.smooth_cap);

    let mut step = 0_u32;
    while step < 5 {
        let (cand_x, cand_y, should_eval) = match step {
            0 => (n0_x, n0_y, n0_diff),
            1 => (n1_x, n1_y, n1_diff),
            2 => (n2_x, n2_y, n2_diff),
            3 => (n3_x, n3_y, n3_diff),
            _ => {
                let ox = sclamp(ipx + best_vx, 0, max_x) as u32;
                let oy = sclamp(ipy + best_vy, 0, max_y) as u32;
                let other_idx = other_dir * push.dir_stride_words + (oy * push.width + ox) * 2;
                let cross_x = -to_i32_fast(fround(read_unchecked(in_xy, other_idx)));
                let cross_y = -to_i32_fast(fround(read_unchecked(in_xy, other_idx + 1)));
                let unique = (cross_x != self_vx || cross_y != self_vy)
                    && (cross_x != n0_x || cross_y != n0_y)
                    && (cross_x != n1_x || cross_y != n1_y)
                    && (cross_x != n2_x || cross_y != n2_y)
                    && (cross_x != n3_x || cross_y != n3_y);

                (cross_x, cross_y, unique)
            },
        };

        if should_eval {
            let data_cost = eval_patch_data_cost_global::<HAS_CHROMA>(
                &ref_luma,
                &ref_chroma,
                dir,
                prev_luma,
                prev_census,
                curr_luma,
                curr_census,
                prev_chroma,
                curr_chroma,
                push.width,
                push.height,
                push.level_offset,
                ipx,
                ipy,
                cand_x,
                cand_y,
                push.weight_census,
                push.weight_mrsad,
                push.weight_chroma,
            );
            let total_cost =
                data_cost + smooth_penalty(cand_x, cand_y, med_x, med_y, eff_weight_smooth, push.smooth_cap);
            if total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }
        }

        step += 1;
    }

    write_unchecked(out_xy, self_idx, best_vx as f32);
    write_unchecked(out_xy, self_idx + 1, best_vy as f32);
    write_unchecked(out_cost, self_cost_idx, best_data_cost);
}

/// Preloaded `5x5` target window around `(ipx + fine_x, ipy + fine_y)` for `flow_pm_refine`.
#[cfg_attr(
    not(target_arch = "spirv"),
    expect(dead_code, reason = "fields are read inside gpu_only refine helpers")
)]
struct TargetWindow5x5 {
    luma: [f32; 25],
    census: [u32; 25],
    chroma: [u32; 25],
}

/// Preloads the contiguous `5x5` target window centered at `(center_x, center_y)`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "loads 5x5 target patch across luma, census, and optional chroma buffers"
)]
fn load_target_window_5x5<const HAS_CHROMA: bool>(
    dir: u32,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
    width: u32,
    height: u32,
    level_offset: u32,
    center_x: i32,
    center_y: i32,
) -> TargetWindow5x5 {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let mut xs = [0_u32; 5];
    unroll!(COL in 0..5 => {
        write_unchecked(&mut xs, COL, sclamp(center_x + (COL as i32 - 2), 0, max_x) as u32);
    });

    let mut luma = [0.0_f32; 25];
    let mut census = [0_u32; 25];
    let mut chroma = [0_u32; 25];

    unroll!(ROW in 0..5 => {
        let ty = sclamp(center_y + (ROW as i32 - 2), 0, max_y) as u32;
        let t_row = level_offset + ty * width;
        unroll!(COL in 0..5 => {
            const SLOT: u32 = ROW * 5 + COL;
            let t_idx = t_row + read_unchecked(&xs, COL);
            let (dc, dl, packed) = if dir == 0 {
                let c = if HAS_CHROMA {
                    read_unchecked(curr_chroma, t_idx)
                } else {
                    0
                };
                (
                    read_unchecked(curr_census, t_idx),
                    read_unchecked(curr_luma, t_idx),
                    c,
                )
            } else {
                let c = if HAS_CHROMA {
                    read_unchecked(prev_chroma, t_idx)
                } else {
                    0
                };
                (
                    read_unchecked(prev_census, t_idx),
                    read_unchecked(prev_luma, t_idx),
                    c,
                )
            };
            write_unchecked(&mut luma, SLOT, dl);
            write_unchecked(&mut census, SLOT, dc);
            if HAS_CHROMA {
                write_unchecked(&mut chroma, SLOT, packed);
            }
        });
    });

    TargetWindow5x5 {
        luma,
        census,
        chroma,
    }
}

/// Evaluates pure 3x3 patch `data_cost` at constant sub-window origin `(OX, OY)` in `0..=2`
/// against a preloaded `5x5` target window (bit-exact with `eval_patch_data_cost_global`).
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn eval_patch_data_cost_win5x5<const HAS_CHROMA: bool, const OX: u32, const OY: u32>(
    ref_luma: &RefPatchLuma,
    ref_chroma: &RefPatchChroma,
    win: &TargetWindow5x5,
    weight_census: f32,
    weight_mrsad: f32,
    weight_chroma: f32,
) -> f32 {
    let mut census_sum = 0_u32;
    let mut dst_vals = [0.0_f32; 9];
    let mut dst_sum = 0.0_f32;
    let mut dst_cb = [0.0_f32; 9];
    let mut dst_cr = [0.0_f32; 9];
    let mut dst_cb_sum = 0.0_f32;
    let mut dst_cr_sum = 0.0_f32;

    unroll!(DY_U in 0..3 => {
        unroll!(DX_U in 0..3 => {
            const SLOT: u32 = DY_U * 3 + DX_U;
            let win_idx = (OY + DY_U) * 5 + (OX + DX_U);
            let dc = read_unchecked(&win.census, win_idx);
            let dl = read_unchecked(&win.luma, win_idx);
            census_sum += ternary_census_dist(read_unchecked(&ref_luma.census, SLOT), dc);
            write_unchecked(&mut dst_vals, SLOT, dl);
            dst_sum += dl;

            if HAS_CHROMA {
                let (tcb, tcr) = unpack_chroma_u16x2(read_unchecked(&win.chroma, win_idx));
                write_unchecked(&mut dst_cb, SLOT, tcb);
                write_unchecked(&mut dst_cr, SLOT, tcr);
                dst_cb_sum += tcb;
                dst_cr_sum += tcr;
            }
        });
    });

    let dst_mean = dst_sum * INV_9;
    let mut sad_sum = 0.0_f32;
    unroll!(K in 0..9 => {
        let ds = read_unchecked(&ref_luma.luma_d, K);
        let dd = read_unchecked(&dst_vals, K) - dst_mean;
        sad_sum += (ds - dd).abs();
    });

    let mut chroma_cost = 0.0_f32;
    if HAS_CHROMA {
        let dst_cb_mean = dst_cb_sum * INV_9;
        let dst_cr_mean = dst_cr_sum * INV_9;
        let mut c_sad = 0.0_f32;
        unroll!(K in 0..9 => {
            let d_cb = read_unchecked(&ref_chroma.cb_d, K)
                - (read_unchecked(&dst_cb, K) - dst_cb_mean);
            let d_cr = read_unchecked(&ref_chroma.cr_d, K)
                - (read_unchecked(&dst_cr, K) - dst_cr_mean);
            c_sad += d_cb.abs() + d_cr.abs();
        });
        chroma_cost = weight_chroma * (c_sad * INV_9);
    }

    let census_cost = (census_sum as f32) * INV_CENSUS_3X3;
    let mrsad_cost = sad_sum * INV_9;

    weight_census * census_cost + weight_mrsad * mrsad_cost + chroma_cost
}

/// Evaluates one `+-1` sub-window candidate `(OX, OY)` and updates `best_*` on strict improvement.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates one 5x5 sub-window offset and updates best flow state"
)]
fn try_win5x5_offset<const HAS_CHROMA: bool, const OX: u32, const OY: u32>(
    ref_luma: &RefPatchLuma,
    ref_chroma: &RefPatchChroma,
    win: &TargetWindow5x5,
    fine_x: i32,
    fine_y: i32,
    med_x: f32,
    med_y: f32,
    eff_weight_smooth: f32,
    push: &PmStepPush,
    best_cost: &mut f32,
    best_data_cost: &mut f32,
    best_vx: &mut i32,
    best_vy: &mut i32,
) {
    let cand_x = fine_x + (OX as i32 - 1);
    let cand_y = fine_y + (OY as i32 - 1);
    let data_cost = eval_patch_data_cost_win5x5::<HAS_CHROMA, OX, OY>(
        ref_luma,
        ref_chroma,
        win,
        push.weight_census,
        push.weight_mrsad,
        push.weight_chroma,
    );
    let total_cost =
        data_cost + smooth_penalty(cand_x, cand_y, med_x, med_y, eff_weight_smooth, push.smooth_cap);
    if total_cost < *best_cost {
        *best_cost = total_cost;
        *best_data_cost = data_cost;
        *best_vx = cand_x;
        *best_vy = cand_y;
    }
}

/// Shared stride-1 propagation plus local diamond/8-neighbour and optional hash-seeded perturbations.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for luma and chroma PatchMatch refine kernels"
)]
fn pm_refine_impl<const HAS_CHROMA: bool>(
    global: UVec3,
    push: &PmStepPush,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    in_xy: &[f32],
    in_cost: &[f32],
    out_xy: &mut [f32],
    out_cost: &mut [f32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
) {
    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let dir = global.z;
    let base = dir * push.dir_stride_words;
    let cost_base = dir * (push.dir_stride_words >> 1);
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let ipx = px as i32;
    let ipy = py as i32;

    let lx = sclamp(ipx - 1, 0, max_x) as u32;
    let rx = sclamp(ipx + 1, 0, max_x) as u32;
    let uy = sclamp(ipy - 1, 0, max_y) as u32;
    let dy = sclamp(ipy + 1, 0, max_y) as u32;

    let idx_l = base + (py * push.width + lx) * 2;
    let idx_r = base + (py * push.width + rx) * 2;
    let idx_u = base + (uy * push.width + px) * 2;
    let idx_d = base + (dy * push.width + px) * 2;

    let f_n0_x = read_unchecked(in_xy, idx_l);
    let f_n1_x = read_unchecked(in_xy, idx_r);
    let f_n2_x = read_unchecked(in_xy, idx_u);
    let f_n3_x = read_unchecked(in_xy, idx_d);

    let f_n0_y = read_unchecked(in_xy, idx_l + 1);
    let f_n1_y = read_unchecked(in_xy, idx_r + 1);
    let f_n2_y = read_unchecked(in_xy, idx_u + 1);
    let f_n3_y = read_unchecked(in_xy, idx_d + 1);

    let med_x = median4(f_n0_x, f_n1_x, f_n2_x, f_n3_x);
    let med_y = median4(f_n0_y, f_n1_y, f_n2_y, f_n3_y);

    let self_block = py * push.width + px;
    let self_idx = base + self_block * 2;
    let self_cost_idx = cost_base + self_block;
    let self_vx = to_i32_fast(fround(read_unchecked(in_xy, self_idx)));
    let self_vy = to_i32_fast(fround(read_unchecked(in_xy, self_idx + 1)));
    let self_data_cost = read_unchecked(in_cost, self_cost_idx);

    let mut best_vx = self_vx;
    let mut best_vy = self_vy;
    let mut best_data_cost = self_data_cost;

    let (ref_luma, ref_chroma) = if HAS_CHROMA {
        load_ref_patch_global_with_chroma(
            dir,
            prev_luma,
            prev_census,
            curr_luma,
            curr_census,
            prev_chroma,
            curr_chroma,
            push.width,
            push.height,
            push.level_offset,
            ipx,
            ipy,
        )
    } else {
        (
            load_ref_patch_global_luma(
                dir,
                prev_luma,
                prev_census,
                curr_luma,
                curr_census,
                push.width,
                push.height,
                push.level_offset,
                ipx,
                ipy,
            ),
            RefPatchChroma::zeroed(),
        )
    };

    let eff_weight_smooth = effective_smooth_weight::<HAS_CHROMA>(
        &ref_luma,
        &ref_chroma,
        self_data_cost,
        push.weight_smooth,
        push.weight_smooth_flat,
    );
    let mut best_cost =
        self_data_cost + smooth_penalty(self_vx, self_vy, med_x, med_y, eff_weight_smooth, push.smooth_cap);

    let n0_x = to_i32_fast(fround(f_n0_x));
    let n0_y = to_i32_fast(fround(f_n0_y));
    let n1_x = to_i32_fast(fround(f_n1_x));
    let n1_y = to_i32_fast(fround(f_n1_y));
    let n2_x = to_i32_fast(fround(f_n2_x));
    let n2_y = to_i32_fast(fround(f_n2_y));
    let n3_x = to_i32_fast(fround(f_n3_x));
    let n3_y = to_i32_fast(fround(f_n3_y));

    let mut anchor_x = best_vx;
    let mut anchor_y = best_vy;

    // Steps 0..4 (4-neighbour propagation) and optional steps 4..8 (diamond +-2).
    let step_limit = if (push.iter_flags & 1) != 0 { 8_u32 } else { 4_u32 };
    let mut step = 0_u32;
    while step < step_limit {
        if step == 4 {
            anchor_x = best_vx;
            anchor_y = best_vy;
        }

        let (cand_x, cand_y, should_eval) = match step {
            0 => (n0_x, n0_y, n0_x != self_vx || n0_y != self_vy),
            1 => (
                n1_x,
                n1_y,
                (n1_x != self_vx || n1_y != self_vy) && (n1_x != n0_x || n1_y != n0_y),
            ),
            2 => (
                n2_x,
                n2_y,
                (n2_x != self_vx || n2_y != self_vy)
                    && (n2_x != n0_x || n2_y != n0_y)
                    && (n2_x != n1_x || n2_y != n1_y),
            ),
            3 => (
                n3_x,
                n3_y,
                (n3_x != self_vx || n3_y != self_vy)
                    && (n3_x != n0_x || n3_y != n0_y)
                    && (n3_x != n1_x || n3_y != n1_y)
                    && (n3_x != n2_x || n3_y != n2_y),
            ),
            4 => (anchor_x - 2, anchor_y, true),
            5 => (anchor_x + 2, anchor_y, true),
            6 => (anchor_x, anchor_y - 2, true),
            _ => (anchor_x, anchor_y + 2, true),
        };

        if should_eval {
            let data_cost = eval_patch_data_cost_global::<HAS_CHROMA>(
                &ref_luma,
                &ref_chroma,
                dir,
                prev_luma,
                prev_census,
                curr_luma,
                curr_census,
                prev_chroma,
                curr_chroma,
                push.width,
                push.height,
                push.level_offset,
                ipx,
                ipy,
                cand_x,
                cand_y,
                push.weight_census,
                push.weight_mrsad,
                push.weight_chroma,
            );
            let total_cost =
                data_cost + smooth_penalty(cand_x, cand_y, med_x, med_y, eff_weight_smooth, push.smooth_cap);
            if total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }
        }

        step += 1;
    }

    // Steps 8..16: preload 5x5 target window around `(fine_x, fine_y)` and test all 8 `+-1` offsets.
    let fine_x = best_vx;
    let fine_y = best_vy;
    let win = load_target_window_5x5::<HAS_CHROMA>(
        dir,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        prev_chroma,
        curr_chroma,
        push.width,
        push.height,
        push.level_offset,
        ipx + fine_x,
        ipy + fine_y,
    );

    try_win5x5_offset::<HAS_CHROMA, 0, 0>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );
    try_win5x5_offset::<HAS_CHROMA, 1, 0>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );
    try_win5x5_offset::<HAS_CHROMA, 2, 0>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );
    try_win5x5_offset::<HAS_CHROMA, 0, 1>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );
    try_win5x5_offset::<HAS_CHROMA, 2, 1>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );
    try_win5x5_offset::<HAS_CHROMA, 0, 2>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );
    try_win5x5_offset::<HAS_CHROMA, 1, 2>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );
    try_win5x5_offset::<HAS_CHROMA, 2, 2>(
        &ref_luma,
        &ref_chroma,
        &win,
        fine_x,
        fine_y,
        med_x,
        med_y,
        eff_weight_smooth,
        push,
        &mut best_cost,
        &mut best_data_cost,
        &mut best_vx,
        &mut best_vy,
    );

    // Optional steps 16..18: 2 deterministic hash-seeded random perturbations.
    if (push.iter_flags & 2) != 0 {
        let mut rand_idx = 0_u32;
        while rand_idx < 2 {
            // Omit `frame_idx` so adjacent-pair flow is shift-invariant across stream reseeds.
            let seed = px.wrapping_mul(73_856_093)
                ^ py.wrapping_mul(19_349_663)
                ^ dir.wrapping_mul(83_492_791)
                ^ rand_idx.wrapping_mul(0x85EB_CA6B);
            let h = hash_u32(seed);
            let rx_off = ((h & 0xFFFF) % 17) as i32 - 8;
            let ry_off = (((h >> 16) & 0xFFFF) % 17) as i32 - 8;
            let cand_x = fine_x + rx_off;
            let cand_y = fine_y + ry_off;

            let data_cost = eval_patch_data_cost_global::<HAS_CHROMA>(
                &ref_luma,
                &ref_chroma,
                dir,
                prev_luma,
                prev_census,
                curr_luma,
                curr_census,
                prev_chroma,
                curr_chroma,
                push.width,
                push.height,
                push.level_offset,
                ipx,
                ipy,
                cand_x,
                cand_y,
                push.weight_census,
                push.weight_mrsad,
                push.weight_chroma,
            );
            let total_cost =
                data_cost + smooth_penalty(cand_x, cand_y, med_x, med_y, eff_weight_smooth, push.smooth_cap);
            if total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }

            rand_idx += 1;
        }
    }

    write_unchecked(out_xy, self_idx, best_vx as f32);
    write_unchecked(out_xy, self_idx + 1, best_vy as f32);
    write_unchecked(out_cost, self_cost_idx, best_data_cost);
}

macro_rules! define_pm_step_entry {
    ($name:ident, $tx:literal, $ty:literal, $impl_fn:ident, $has_chroma:literal) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
        )]
        #[spirv(compute(threads($tx, $ty, 1)))]
        pub fn $name(
            #[spirv(global_invocation_id)] global: UVec3,
            #[spirv(push_constant)] push: &PmStepPush,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev_census: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] curr_luma: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] in_xy: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] in_cost: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_xy: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_cost: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] prev_chroma: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] curr_chroma: &[u32],
        ) {
            $impl_fn::<$has_chroma>(
                global,
                push,
                prev_luma,
                prev_census,
                curr_luma,
                curr_census,
                in_xy,
                in_cost,
                out_xy,
                out_cost,
                prev_chroma,
                curr_chroma,
            );
        }
    };
}

define_pm_step_entry!(flow_pm_propagate, 16, 16, pm_propagate_impl, false);
define_pm_step_entry!(flow_pm_propagate_chroma, 16, 16, pm_propagate_impl, true);
define_pm_step_entry!(flow_pm_propagate_32x8, 32, 8, pm_propagate_impl, false);
define_pm_step_entry!(flow_pm_propagate_32x8_chroma, 32, 8, pm_propagate_impl, true);
define_pm_step_entry!(flow_pm_propagate_8x8, 8, 8, pm_propagate_impl, false);
define_pm_step_entry!(flow_pm_propagate_8x8_chroma, 8, 8, pm_propagate_impl, true);

define_pm_step_entry!(flow_pm_refine, 16, 16, pm_refine_impl, false);
define_pm_step_entry!(flow_pm_refine_chroma, 16, 16, pm_refine_impl, true);
define_pm_step_entry!(flow_pm_refine_32x8, 32, 8, pm_refine_impl, false);
define_pm_step_entry!(flow_pm_refine_32x8_chroma, 32, 8, pm_refine_impl, true);
define_pm_step_entry!(flow_pm_refine_8x8, 8, 8, pm_refine_impl, false);
define_pm_step_entry!(flow_pm_refine_8x8_chroma, 8, 8, pm_refine_impl, true);
