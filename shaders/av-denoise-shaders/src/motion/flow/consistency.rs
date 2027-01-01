use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::repeat::{STATE_CUT_COUNTERS, STATE_HAS_NON_REPEAT, STATE_LAST_NON_REPEAT_SLOT};
use super::{
    PAIR_FLAG_CUT,
    active_trit_count,
    bilinear_sample_vec2,
    sample_chroma_sigma_median5,
    sample_sigma_median5,
    ternary_census_dist,
    unpack_chroma_u16x2,
};
use crate::helpers::{
    atomic_add_relaxed_u32,
    clamp_fast,
    ffloor,
    fmax,
    fsqrt,
    read_unchecked,
    sclamp,
    sync_cube,
    to_i32_fast,
    unroll,
    workgroup_atomic_add_u32,
    write_unchecked,
};

/// Workgroup size for `flow_fb_consistency` (`16x16`).
const WG_THREADS: u32 = 256;

/// Shared source tile side length (`16 + 2` halo for `3x3` patch reads).
const TILE_SIDE: u32 = 18;

/// Element count of the `18x18` shared source tile.
const TILE_LEN: u32 = TILE_SIDE * TILE_SIDE;

/// Minimum 3x3 active trits required to trigger the gross photometric Census cut guard.
const GUARD_MIN_ACTIVE_TRITS: u32 = 12;

/// Normalized Census mismatch threshold above which textured blocks are demoted.
const GUARD_CENSUS_MISMATCH: f32 = 0.75;

/// Normalized Census mismatch threshold below which a block counts as valid for cut detection.
const CUT_CENSUS_VALID: f32 = 0.65;

/// Minimum `L1`/`L2` perceptual luma RMS threshold above which photometric guards engage.
const PHOTO_LUMA_MIN: f32 = 0.012;

/// Minimum `L1` chroma RMS threshold above which the optional chroma cut guard engages.
const PHOTO_CHROMA_MIN: f32 = 0.030;

/// Push constants for `flow_fb_consistency`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FbConsistencyPush {
    pub l1_width: u32,
    pub l1_height: u32,
    pub flow_base_words: u32,
    pub conf_base_words: u32,
    pub fb_tau0: f32,
    pub fb_alpha: f32,
    pub l2_width: u32,
    pub l2_height: u32,
    pub l2_offset: u32,
    pub has_chroma: u32,
    pub chroma_sigma_offset: u32,
}

/// Push constants for `flow_cut_decide`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CutDecidePush {
    pub total_blocks: u32,
    pub pair_slot: u32,
    pub flags_stride_words: u32,
    pub cut_valid_ratio: f32,
    pub cut_edge_ratio: f32,
}

/// Computes mean-removed `(var_a, var_b, var_diff)` for a 9-tap patch pair.
#[inline(always)]
fn patch_variances_3x3(src: &[f32; 9], dst: &[f32; 9]) -> (f32, f32, f32) {
    let mut sum_a = 0.0_f32;
    let mut sum_b = 0.0_f32;
    let mut i = 0_u32;
    while i < 9 {
        sum_a += read_unchecked(src, i);
        sum_b += read_unchecked(dst, i);
        i += 1;
    }

    let mean_a = sum_a * (1.0 / 9.0);
    let mean_b = sum_b * (1.0 / 9.0);
    let mut var_a = 0.0_f32;
    let mut var_b = 0.0_f32;
    let mut var_d = 0.0_f32;
    let mut j = 0_u32;
    while j < 9 {
        let da = read_unchecked(src, j) - mean_a;
        let db = read_unchecked(dst, j) - mean_b;
        let dd = da - db;
        var_a += da * da;
        var_b += db * db;
        var_d += dd * dd;
        j += 1;
    }

    (var_a * (1.0 / 9.0), var_b * (1.0 / 9.0), var_d * (1.0 / 9.0))
}

/// Computes forward-backward consistency confidence in `-1.0..=1.0`, or `-1.0` when out of bounds.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a direction flag, scalar coordinate, push constant, or flow buffer"
)]
#[inline(always)]
fn compute_fb_confidence(
    dir: u32,
    vx: f32,
    vy: f32,
    tx: f32,
    ty: f32,
    in_bounds: bool,
    push: &FbConsistencyPush,
    flow_fwd: &[f32],
    flow_bwd: &[f32],
) -> f32 {
    if !in_bounds {
        return -1.0;
    }

    let (ox, oy) = if dir == 0 {
        bilinear_sample_vec2(
            flow_bwd,
            push.flow_base_words,
            push.l1_width,
            push.l1_height,
            tx,
            ty,
        )
    } else {
        bilinear_sample_vec2(
            flow_fwd,
            push.flow_base_words,
            push.l1_width,
            push.l1_height,
            tx,
            ty,
        )
    };
    let ex = vx + ox;
    let ey = vy + oy;
    let err_sq = ex * ex + ey * ey;
    let mag = fsqrt(vx * vx + vy * vy);
    let tau = push.fb_tau0 + push.fb_alpha * mag;
    let tau_sq = tau * tau;
    (tau_sq - err_sq) / (tau_sq + err_sq)
}

/// Preloads the contiguous `4x4` target footprint and evaluates all 9 bilinear taps with hoisted
/// `(frac_x, frac_y)`.
#[inline(always)]
fn sample_target_patch_3x3(
    plane: &[f32],
    base: u32,
    width: u32,
    height: u32,
    center_x: f32,
    center_y: f32,
) -> [f32; 9] {
    let clamped_x = clamp_fast(center_x, -1.0, width as f32);
    let clamped_y = clamp_fast(center_y, -1.0, height as f32);
    let floor_x = ffloor(clamped_x);
    let floor_y = ffloor(clamped_y);
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;
    let base_x = to_i32_fast(floor_x) - 1;
    let base_y = to_i32_fast(floor_y) - 1;
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;

    let mut xs = [0_u32; 4];
    let mut ys = [0_u32; 4];
    unroll!(I in 0..4 => {
        write_unchecked(&mut xs, I, sclamp(base_x + I as i32, 0, max_x) as u32);
        write_unchecked(&mut ys, I, base + sclamp(base_y + I as i32, 0, max_y) as u32 * width);
    });

    let mut patch = [0.0_f32; 16];
    unroll!(ROW in 0..4 => {
        let row_off = read_unchecked(&ys, ROW);
        unroll!(COL in 0..4 => {
            let val = read_unchecked(plane, row_off + read_unchecked(&xs, COL));
            write_unchecked(&mut patch, ROW * 4 + COL, val);
        });
    });

    let mut out = [0.0_f32; 9];
    unroll!(ROW in 0..3 => {
        unroll!(COL in 0..3 => {
            let p00 = read_unchecked(&patch, ROW * 4 + COL);
            let p01 = read_unchecked(&patch, ROW * 4 + COL + 1);
            let p10 = read_unchecked(&patch, (ROW + 1) * 4 + COL);
            let p11 = read_unchecked(&patch, (ROW + 1) * 4 + COL + 1);
            let top = p00 + (p01 - p00) * frac_x;
            let bottom = p10 + (p11 - p10) * frac_x;
            write_unchecked(&mut out, ROW * 3 + COL, top + (bottom - top) * frac_y);
        });
    });

    out
}

/// Cooperatively loads the `18x18` source luma and Census tile for a `16x16` workgroup.
#[expect(
    clippy::too_many_arguments,
    reason = "binds workgroup coordinates, direction, pyramid buffers, and shared tiles"
)]
#[inline(always)]
fn load_source_tile_18x18(
    group: UVec3,
    local_idx: u32,
    dir: u32,
    l1_width: u32,
    l1_height: u32,
    prev_luma: &[f32],
    curr_luma: &[f32],
    prev_census: &[u32],
    curr_census: &[u32],
    tile_luma: &mut [f32; TILE_LEN as usize],
    tile_census: &mut [u32; TILE_LEN as usize],
) {
    let wg_x0 = (group.x * 16) as i32 - 1;
    let wg_y0 = (group.y * 16) as i32 - 1;
    let max_x = l1_width as i32 - 1;
    let max_y = l1_height as i32 - 1;

    let mut idx = local_idx;
    while idx < TILE_LEN {
        let ty = idx / TILE_SIDE;
        let tx = idx - ty * TILE_SIDE;
        let gx = sclamp(wg_x0 + tx as i32, 0, max_x) as u32;
        let gy = sclamp(wg_y0 + ty as i32, 0, max_y) as u32;
        let g_idx = gy * l1_width + gx;

        let (luma, census) = if dir == 0 {
            (read_unchecked(prev_luma, g_idx), read_unchecked(prev_census, g_idx))
        } else {
            (read_unchecked(curr_luma, g_idx), read_unchecked(curr_census, g_idx))
        };
        write_unchecked(tile_luma, idx, luma);
        write_unchecked(tile_census, idx, census);

        idx += WG_THREADS;
    }
}

/// Samples one packed chroma tap pair for direction `dir`.
#[inline(always)]
fn sample_chroma_pair(
    dir: u32,
    s_idx: u32,
    d_idx: u32,
    prev_chroma: &[u32],
    curr_chroma: &[u32],
) -> (u32, u32) {
    if dir == 0 {
        return (
            read_unchecked(prev_chroma, s_idx),
            read_unchecked(curr_chroma, d_idx),
        );
    }

    (
        read_unchecked(curr_chroma, s_idx),
        read_unchecked(prev_chroma, d_idx),
    )
}

/// Samples source and destination median-5 luma sigmas for direction `dir`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a direction flag, pyramid geometry, coordinate, or sigma buffer"
)]
#[inline(always)]
fn sample_luma_sigma_pair(
    dir: u32,
    offset: u32,
    width: u32,
    height: u32,
    src_x: u32,
    src_y: u32,
    dst_x: u32,
    dst_y: u32,
    stride: i32,
    prev_sigma: &[f32],
    curr_sigma: &[f32],
) -> (f32, f32) {
    if dir == 0 {
        return (
            sample_sigma_median5(prev_sigma, offset, width, height, src_x, src_y, stride),
            sample_sigma_median5(curr_sigma, offset, width, height, dst_x, dst_y, stride),
        );
    }

    (
        sample_sigma_median5(curr_sigma, offset, width, height, src_x, src_y, stride),
        sample_sigma_median5(prev_sigma, offset, width, height, dst_x, dst_y, stride),
    )
}

/// Samples source and destination median-5 chroma sigmas for direction `dir`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a direction flag, tile geometry, coordinate, or chroma buffer"
)]
#[inline(always)]
fn sample_chroma_sigma_pair(
    dir: u32,
    offset: u32,
    tiles_x: u32,
    tiles_y: u32,
    src_tile_x: u32,
    src_tile_y: u32,
    dst_tile_x: u32,
    dst_tile_y: u32,
    prev_chroma: &[u32],
    curr_chroma: &[u32],
) -> (f32, f32) {
    if dir == 0 {
        return (
            sample_chroma_sigma_median5(prev_chroma, offset, tiles_x, tiles_y, src_tile_x, src_tile_y),
            sample_chroma_sigma_median5(curr_chroma, offset, tiles_x, tiles_y, dst_tile_x, dst_tile_y),
        );
    }

    (
        sample_chroma_sigma_median5(curr_chroma, offset, tiles_x, tiles_y, src_tile_x, src_tile_y),
        sample_chroma_sigma_median5(prev_chroma, offset, tiles_x, tiles_y, dst_tile_x, dst_tile_y),
    )
}

/// Shared implementation for `flow_fb_consistency` (`HAS_CHROMA = false`) and
/// `flow_fb_consistency_chroma` (`HAS_CHROMA = true`).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute kernel implementation receives builtins, tiles, push constants, and buffers"
)]
#[inline(always)]
fn flow_fb_consistency_impl<const HAS_CHROMA: bool>(
    global: UVec3,
    group: UVec3,
    local: UVec3,
    local_idx: u32,
    push: &FbConsistencyPush,
    flow_fwd: &[f32],
    flow_bwd: &[f32],
    prev_census: &[u32],
    curr_census: &[u32],
    conf_fwd: &mut [f32],
    conf_bwd: &mut [f32],
    repeat_state: &mut [u32],
    prev_luma: &[f32],
    curr_luma: &[f32],
    prev_sigma: &[f32],
    curr_sigma: &[f32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
    tile_luma: &mut [f32; TILE_LEN as usize],
    tile_census: &mut [u32; TILE_LEN as usize],
    wg_counts: &mut [u32; 3],
) {
    let dir = global.z;
    if local_idx < 3 {
        write_unchecked(wg_counts, local_idx, 0);
    }

    load_source_tile_18x18(
        group,
        local_idx,
        dir,
        push.l1_width,
        push.l1_height,
        prev_luma,
        curr_luma,
        prev_census,
        curr_census,
        tile_luma,
        tile_census,
    );
    sync_cube();

    let bx = global.x;
    let by = global.y;
    if bx < push.l1_width && by < push.l1_height {
        let block = by * push.l1_width + bx;
        let f_idx = push.flow_base_words + block * 2;
        let (vx, vy) = if dir == 0 {
            (
                read_unchecked(flow_fwd, f_idx),
                read_unchecked(flow_fwd, f_idx + 1),
            )
        } else {
            (
                read_unchecked(flow_bwd, f_idx),
                read_unchecked(flow_bwd, f_idx + 1),
            )
        };

        let tx = bx as f32 + vx * 0.25;
        let ty = by as f32 + vy * 0.25;
        let max_xf = (push.l1_width - 1) as f32 + 0.5;
        let max_yf = (push.l1_height - 1) as f32 + 0.5;
        let in_bounds = tx >= -0.5 && ty >= -0.5 && tx <= max_xf && ty <= max_yf;

        let mut conf = compute_fb_confidence(dir, vx, vy, tx, ty, in_bounds, push, flow_fwd, flow_bwd);

        let l1_max_x = push.l1_width as i32 - 1;
        let l1_max_y = push.l1_height as i32 - 1;
        let txi = sclamp(bx as i32 + to_i32_fast(ffloor(vx * 0.25 + 0.5)), 0, l1_max_x);
        let tyi = sclamp(by as i32 + to_i32_fast(ffloor(vy * 0.25 + 0.5)), 0, l1_max_y);

        let dst_luma = if dir == 0 {
            sample_target_patch_3x3(curr_luma, 0, push.l1_width, push.l1_height, tx, ty)
        } else {
            sample_target_patch_3x3(prev_luma, 0, push.l1_width, push.l1_height, tx, ty)
        };

        let mut src_active = 0_u32;
        let mut dst_active = 0_u32;
        let mut census_dist = 0_u32;
        let mut src_luma = [0.0_f32; 9];
        let mut src_cb = [0.0_f32; 9];
        let mut src_cr = [0.0_f32; 9];
        let mut dst_cb = [0.0_f32; 9];
        let mut dst_cr = [0.0_f32; 9];

        let mut tap = 0_u32;
        let mut dy = -1_i32;
        while dy <= 1 {
            let tile_y = (local.y as i32 + 1 + dy) as u32;
            let tile_row = tile_y * TILE_SIDE;
            let sy = sclamp(by as i32 + dy, 0, l1_max_y) as u32;
            let d_y = sclamp(tyi + dy, 0, l1_max_y) as u32;
            let s_row = sy * push.l1_width;
            let d_row = d_y * push.l1_width;
            let mut dx = -1_i32;
            while dx <= 1 {
                let tile_x = (local.x as i32 + 1 + dx) as u32;
                let t_idx = tile_row + tile_x;
                let d_x = sclamp(txi + dx, 0, l1_max_x) as u32;
                let d_idx = d_row + d_x;

                let sc = read_unchecked(tile_census, t_idx);
                let sl = read_unchecked(tile_luma, t_idx);
                let dc = if dir == 0 {
                    read_unchecked(curr_census, d_idx)
                } else {
                    read_unchecked(prev_census, d_idx)
                };

                src_active += active_trit_count(sc);
                dst_active += active_trit_count(dc);
                census_dist += ternary_census_dist(sc, dc);
                write_unchecked(&mut src_luma, tap, sl);

                if HAS_CHROMA {
                    let sx = sclamp(bx as i32 + dx, 0, l1_max_x) as u32;
                    let s_idx = s_row + sx;
                    let (s_packed, d_packed) =
                        sample_chroma_pair(dir, s_idx, d_idx, prev_chroma, curr_chroma);
                    let (scb, scr) = unpack_chroma_u16x2(s_packed);
                    let (dcb, dcr) = unpack_chroma_u16x2(d_packed);
                    write_unchecked(&mut src_cb, tap, scb);
                    write_unchecked(&mut src_cr, tap, scr);
                    write_unchecked(&mut dst_cb, tap, dcb);
                    write_unchecked(&mut dst_cr, tap, dcr);
                }

                tap += 1;
                dx += 1;
            }
            dy += 1;
        }

        let max_active = src_active.max(dst_active);
        let norm_mismatch = if max_active > 0 {
            (census_dist as f32) / (max_active as f32)
        } else {
            0.0
        };

        let (var_a_l1, var_b_l1, var_d_l1) = patch_variances_3x3(&src_luma, &dst_luma);
        let rms_sig_l1 = fsqrt(fmax(var_a_l1, var_b_l1));
        let rms_diff_l1 = fsqrt(var_d_l1);
        let (sigma_l1_src, sigma_l1_dst) = sample_luma_sigma_pair(
            dir,
            0,
            push.l1_width,
            push.l1_height,
            bx,
            by,
            txi as u32,
            tyi as u32,
            4,
            prev_sigma,
            curr_sigma,
        );
        let sigma_l1 = 0.5 * (sigma_l1_src + sigma_l1_dst);
        let noise_guard_l1 = fmax(PHOTO_LUMA_MIN, 2.2 * sigma_l1);
        let l1_photo_textured = rms_sig_l1 > noise_guard_l1;
        let l1_photo_mismatch = rms_diff_l1 > noise_guard_l1 && rms_diff_l1 > 0.75 * rms_sig_l1;
        let l1_photo_cut_bad = rms_diff_l1 > noise_guard_l1 && rms_diff_l1 > 0.65 * rms_sig_l1;

        let mut l2_photo_textured = false;
        let mut l2_photo_mismatch = false;
        let mut l2_photo_cut_bad = false;
        if !l1_photo_textured {
            let l2_max_x = push.l2_width as i32 - 1;
            let l2_max_y = push.l2_height as i32 - 1;
            let sx2 = (bx >> 1) as i32;
            let sy2 = (by >> 1) as i32;
            let tx2_f = sx2 as f32 + vx * 0.125;
            let ty2_f = sy2 as f32 + vy * 0.125;
            let tx2 = sclamp(sx2 + to_i32_fast(ffloor(vx * 0.125 + 0.5)), 0, l2_max_x);
            let ty2 = sclamp(sy2 + to_i32_fast(ffloor(vy * 0.125 + 0.5)), 0, l2_max_y);

            let dst_l2 = if dir == 0 {
                sample_target_patch_3x3(curr_luma, push.l2_offset, push.l2_width, push.l2_height, tx2_f, ty2_f)
            } else {
                sample_target_patch_3x3(prev_luma, push.l2_offset, push.l2_width, push.l2_height, tx2_f, ty2_f)
            };

            let mut src_l2 = [0.0_f32; 9];
            let mut tap2 = 0_u32;
            let mut dy2 = -1_i32;
            while dy2 <= 1 {
                let s_y2 = sclamp(sy2 + dy2, 0, l2_max_y) as u32;
                let s_row2 = push.l2_offset + s_y2 * push.l2_width;
                let mut dx2 = -1_i32;
                while dx2 <= 1 {
                    let s_x2 = sclamp(sx2 + dx2, 0, l2_max_x) as u32;
                    let sl2 = if dir == 0 {
                        read_unchecked(prev_luma, s_row2 + s_x2)
                    } else {
                        read_unchecked(curr_luma, s_row2 + s_x2)
                    };
                    write_unchecked(&mut src_l2, tap2, sl2);
                    tap2 += 1;
                    dx2 += 1;
                }
                dy2 += 1;
            }

            let (var_a_l2, var_b_l2, var_d_l2) = patch_variances_3x3(&src_l2, &dst_l2);
            let rms_sig_l2 = fsqrt(fmax(var_a_l2, var_b_l2));
            let rms_diff_l2 = fsqrt(var_d_l2);
            let (sigma_l2_src, sigma_l2_dst) = sample_luma_sigma_pair(
                dir,
                push.l2_offset,
                push.l2_width,
                push.l2_height,
                sx2 as u32,
                sy2 as u32,
                tx2 as u32,
                ty2 as u32,
                2,
                prev_sigma,
                curr_sigma,
            );
            let sigma_l2 = 0.5 * (sigma_l2_src + sigma_l2_dst);
            let noise_guard_l2 = fmax(PHOTO_LUMA_MIN, 2.6 * sigma_l2);
            l2_photo_textured = rms_sig_l2 > noise_guard_l2;
            l2_photo_mismatch =
                l2_photo_textured && rms_diff_l2 > noise_guard_l2 && rms_diff_l2 > 0.75 * rms_sig_l2;
            l2_photo_cut_bad =
                l2_photo_textured && rms_diff_l2 > noise_guard_l2 && rms_diff_l2 > 0.65 * rms_sig_l2;
        }

        let mut chroma_photo_textured = false;
        let mut chroma_photo_mismatch = false;
        if HAS_CHROMA {
            let (var_cb_a, var_cb_b, var_cb_d) = patch_variances_3x3(&src_cb, &dst_cb);
            let (var_cr_a, var_cr_b, var_cr_d) = patch_variances_3x3(&src_cr, &dst_cr);
            let var_a_c = 0.5 * (var_cb_a + var_cr_a);
            let var_b_c = 0.5 * (var_cb_b + var_cr_b);
            let var_d_c = 0.5 * (var_cb_d + var_cr_d);
            let rms_sig_c = fsqrt(fmax(var_a_c, var_b_c));
            let rms_diff_c = fsqrt(var_d_c);

            let tiles_x = (push.l1_width + 15) >> 4;
            let tiles_y = (push.l1_height + 15) >> 4;
            let src_tile_x = bx >> 4;
            let src_tile_y = by >> 4;
            let dst_tile_x = (txi as u32) >> 4;
            let dst_tile_y = (tyi as u32) >> 4;
            let (sigma_c_src, sigma_c_dst) = sample_chroma_sigma_pair(
                dir,
                push.chroma_sigma_offset,
                tiles_x,
                tiles_y,
                src_tile_x,
                src_tile_y,
                dst_tile_x,
                dst_tile_y,
                prev_chroma,
                curr_chroma,
            );
            let sigma_c = 0.5 * (sigma_c_src + sigma_c_dst);
            let chroma_thresh = fmax(PHOTO_CHROMA_MIN, 2.2 * sigma_c);
            chroma_photo_textured = rms_sig_c > chroma_thresh;
            chroma_photo_mismatch =
                chroma_photo_textured && rms_diff_c > chroma_thresh && rms_diff_c > 0.85 * rms_sig_c;
        }

        let census_demote = l1_photo_textured
            && max_active >= GUARD_MIN_ACTIVE_TRITS
            && norm_mismatch > GUARD_CENSUS_MISMATCH
            && rms_diff_l1 > noise_guard_l1;
        let photo_demote = (l1_photo_textured && l1_photo_mismatch)
            || (!l1_photo_textured && l2_photo_mismatch)
            || (HAS_CHROMA && chroma_photo_mismatch);

        if census_demote || photo_demote {
            conf = -1.0;
        }

        let c_idx = push.conf_base_words + block;
        if dir == 0 {
            write_unchecked(conf_fwd, c_idx, conf);

            let is_textured =
                l1_photo_textured || l2_photo_textured || (HAS_CHROMA && chroma_photo_textured);
            let photo_ok =
                !l1_photo_cut_bad && !l2_photo_cut_bad && !(HAS_CHROMA && chroma_photo_mismatch);
            let census_ok = !l1_photo_textured
                || max_active < GUARD_MIN_ACTIVE_TRITS
                || norm_mismatch < CUT_CENSUS_VALID
                || rms_diff_l1 <= noise_guard_l1;
            let is_valid = conf > 0.0 && photo_ok && census_ok;

            if is_valid {
                // SAFETY: Index 0 is within `wg_counts: [u32; 3]`.
                let counter = unsafe { wg_counts.index_unchecked_mut(0) };
                workgroup_atomic_add_u32(counter, 1);
            }

            if is_textured {
                // SAFETY: Index 1 is within `wg_counts: [u32; 3]`.
                let total_ref = unsafe { wg_counts.index_unchecked_mut(1) };
                workgroup_atomic_add_u32(total_ref, 1);
                if is_valid {
                    // SAFETY: Index 2 is within `wg_counts: [u32; 3]`.
                    let valid_ref = unsafe { wg_counts.index_unchecked_mut(2) };
                    workgroup_atomic_add_u32(valid_ref, 1);
                }
            }
        } else {
            write_unchecked(conf_bwd, c_idx, conf);
        }
    }

    sync_cube();

    if dir == 0 && local_idx == 0 {
        let wg_valid = read_unchecked(wg_counts, 0);
        if wg_valid > 0 {
            // SAFETY: `STATE_CUT_COUNTERS` is within the 16-word `repeat_state` buffer.
            let counter = unsafe { repeat_state.index_unchecked_mut(STATE_CUT_COUNTERS as usize) };
            atomic_add_relaxed_u32(counter, wg_valid);
        }

        let wg_edge_total = read_unchecked(wg_counts, 1);
        if wg_edge_total > 0 {
            // SAFETY: `STATE_CUT_COUNTERS + 1` is within the 16-word `repeat_state` buffer.
            let total_ref = unsafe { repeat_state.index_unchecked_mut((STATE_CUT_COUNTERS + 1) as usize) };
            atomic_add_relaxed_u32(total_ref, wg_edge_total);
        }

        let wg_edge_valid = read_unchecked(wg_counts, 2);
        if wg_edge_valid > 0 {
            // SAFETY: `STATE_CUT_COUNTERS + 2` is within the 16-word `repeat_state` buffer.
            let valid_ref = unsafe { repeat_state.index_unchecked_mut((STATE_CUT_COUNTERS + 2) as usize) };
            atomic_add_relaxed_u32(valid_ref, wg_edge_valid);
        }
    }
}

/// Computes noise-independent forward-backward consistency confidence in `-1.0..=1.0`, applies
/// the noise-normalized `L1`/`L2` photometric and Census cut guards, and accumulates
/// cut-detection counters for `dir == 0` (luma-only, 11 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, tiles, push constants, and ring/guide buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_fb_consistency(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &FbConsistencyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] flow_fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flow_bwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] conf_fwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] conf_bwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] repeat_state: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] curr_sigma: &[f32],
    #[spirv(workgroup)] tile_luma: &mut [f32; TILE_LEN as usize],
    #[spirv(workgroup)] tile_census: &mut [u32; TILE_LEN as usize],
    #[spirv(workgroup)] wg_counts: &mut [u32; 3],
) {
    flow_fb_consistency_impl::<false>(
        global,
        group,
        local,
        local_idx,
        push,
        flow_fwd,
        flow_bwd,
        prev_census,
        curr_census,
        conf_fwd,
        conf_bwd,
        repeat_state,
        prev_luma,
        curr_luma,
        prev_sigma,
        curr_sigma,
        prev_census,
        curr_census,
        tile_luma,
        tile_census,
        wg_counts,
    );
}

/// Computes noise-independent forward-backward consistency confidence in `-1.0..=1.0`, applies
/// the noise-normalized `L1`/`L2`/chroma photometric and Census cut guards, and accumulates
/// cut-detection counters for `dir == 0` (chroma-assisted, 13 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, tiles, push constants, and ring/guide buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_fb_consistency_chroma(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &FbConsistencyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] flow_fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flow_bwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] conf_fwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] conf_bwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] repeat_state: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] curr_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] curr_chroma: &[u32],
    #[spirv(workgroup)] tile_luma: &mut [f32; TILE_LEN as usize],
    #[spirv(workgroup)] tile_census: &mut [u32; TILE_LEN as usize],
    #[spirv(workgroup)] wg_counts: &mut [u32; 3],
) {
    flow_fb_consistency_impl::<true>(
        global,
        group,
        local,
        local_idx,
        push,
        flow_fwd,
        flow_bwd,
        prev_census,
        curr_census,
        conf_fwd,
        conf_bwd,
        repeat_state,
        prev_luma,
        curr_luma,
        prev_sigma,
        curr_sigma,
        prev_chroma,
        curr_chroma,
        tile_luma,
        tile_census,
        wg_counts,
    );
}

/// Decides `PAIR_FLAG_CUT` from Stage 5 counters and updates `last_non_repeat_slot` / `has_non_repeat`.
#[spirv(compute(threads(1, 1, 1)))]
pub fn flow_cut_decide(
    #[spirv(push_constant)] push: &CutDecidePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] repeat_state: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flags: &mut [u32],
) {
    let valid_count = read_unchecked(repeat_state, STATE_CUT_COUNTERS);
    let active_edge_total = read_unchecked(repeat_state, STATE_CUT_COUNTERS + 1);
    let active_edge_valid = read_unchecked(repeat_state, STATE_CUT_COUNTERS + 2);

    let total_blocks_f = push.total_blocks as f32;
    let min_edge_blocks = fmax(32.0, 0.02 * total_blocks_f);
    let low_valid = (valid_count as f32) < push.cut_valid_ratio * total_blocks_f;
    let low_edge = (active_edge_total as f32) >= min_edge_blocks
        && (active_edge_valid as f32) < push.cut_edge_ratio * (active_edge_total as f32);
    let is_cut = low_valid || low_edge;

    let flag_idx = push.pair_slot * push.flags_stride_words;
    if is_cut {
        write_unchecked(flags, flag_idx, PAIR_FLAG_CUT);
        write_unchecked(repeat_state, STATE_HAS_NON_REPEAT, 0);
    } else {
        write_unchecked(flags, flag_idx, 0);
        write_unchecked(repeat_state, STATE_LAST_NON_REPEAT_SLOT, push.pair_slot);
        write_unchecked(repeat_state, STATE_HAS_NON_REPEAT, 1);
    }
}
