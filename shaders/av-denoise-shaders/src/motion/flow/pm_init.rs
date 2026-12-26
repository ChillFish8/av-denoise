use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{pack_chroma_u16x2, sample_sigma_median5};
#[cfg(target_arch = "spirv")]
use super::{ternary_census_dist, unpack_chroma_u16x2};
#[cfg(target_arch = "spirv")]
use crate::helpers::fmin;
use crate::helpers::{fmax, fround, read_unchecked, sclamp, sync_cube, to_i32_fast, write_unchecked};

/// Workgroup side for PatchMatch kernels.
const TILE: u32 = 16;

/// Coarse search radius (`±8` coarse pixels = `±128` full-res px at `L3`, `±256` px at `L4`).
const COARSE_RADIUS: i32 = 8;

/// Reference tile side (`16 + 2 = 18` for 3x3 patch halo).
const REF_SIDE: u32 = TILE + 2;

/// Reference tile element count (`18 * 18 = 324`).
const REF_LEN: usize = (REF_SIDE * REF_SIDE) as usize;

/// Packed `unorm16x2` luma words per reference tile row (`18 / 2 = 9`).
const REF_LUMA_ROW_WORDS: u32 = REF_SIDE / 2;

/// Packed `unorm16x2` reference luma word count (`9 * 18 = 162`, `648 B`).
const REF_LUMA_WORDS: usize = (REF_LUMA_ROW_WORDS * REF_SIDE) as usize;

/// Target tile side (`16 + 2 * 8 + 2 = 34` for `±8` search + 3x3 patch halo).
const TGT_SIDE: u32 = TILE + (COARSE_RADIUS as u32) * 2 + 2;

/// Target tile element count (`34 * 34 = 1156`).
const TGT_LEN: usize = (TGT_SIDE * TGT_SIDE) as usize;

/// Packed `unorm16x2` luma words per target tile row (`34 / 2 = 17`).
const TGT_LUMA_ROW_WORDS: u32 = TGT_SIDE / 2;

/// Packed `unorm16x2` target luma word count (`17 * 34 = 578`, `2,312 B`).
const TGT_LUMA_WORDS: usize = (TGT_LUMA_ROW_WORDS * TGT_SIDE) as usize;

/// Normalization factor for 3x3 Ternary Census distance (`9 * 32 = 288`).
const INV_CENSUS_3X3: f32 = 1.0 / 288.0;

/// Small per-coarse-pixel L1 magnitude tie-breaker in `flow_pm_init_coarse` so flat/periodic,
/// dark heavy-grain, and coarse AR(1) regions prefer small displacements over random noise dips.
const COARSE_MAG_PENALTY: f32 = 0.0033;

/// Reciprocal of 9 for 3x3 patch averages.
const INV_9: f32 = 1.0 / 9.0;

/// Push constants for `flow_pm_init_coarse`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PmInitCoarsePush {
    pub width: u32,
    pub height: u32,
    pub level_offset: u32,
    pub level_scale: f32,
    pub dir_stride_words: u32,
    pub l1_width: u32,
    pub l1_height: u32,
    pub flow_stride_words: u32,
    pub weight_census: f32,
    pub weight_mrsad: f32,
    pub weight_smooth: f32,
    pub smooth_cap: f32,
    pub weight_chroma: f32,
}

/// Push constants for `flow_pm_init_level`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PmInitLevelPush {
    pub width: u32,
    pub height: u32,
    pub level_offset: u32,
    pub level_scale: f32,
    pub parent_width: u32,
    pub parent_height: u32,
    pub dir_stride_words: u32,
    pub parent_dir_stride_words: u32,
    pub l1_width: u32,
    pub l1_height: u32,
    pub flow_stride_words: u32,
    pub weight_census: f32,
    pub weight_mrsad: f32,
    pub weight_smooth: f32,
    pub smooth_cap: f32,
    pub weight_chroma: f32,
}

/// Unpacks one luma sample from a horizontally-packed `unorm16x2` shared tile.
#[inline(always)]
fn unpack_tiled_luma<const N: usize>(packed: &[u32; N], row_words: u32, tx: u32, ty: u32) -> f32 {
    let word = read_unchecked(packed, ty * row_words + (tx >> 1));
    let quantized = if (tx & 1) == 0 { word & 0xFFFF } else { word >> 16 };

    quantized as f32 * (1.0 / 65535.0)
}

/// Evaluates the 3x3 Ternary Census + MRSAD + optional chroma MRSAD + capped L1 smoothness cost
/// directly from global memory.
///
/// Selects `prev` vs `curr` per read via `dir == 0` so SPIR-V never forms a dynamic slice fat
/// pointer (which would force `OpArrayLength` / `spvBufferSizeConstants` in Metal MSL).
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 3x3 patch cost across prev and curr luma, census, and optional chroma buffers"
)]
pub(crate) fn eval_patch_cost_global(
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
    px: i32,
    py: i32,
    vx: i32,
    vy: i32,
    med_x: f32,
    med_y: f32,
    weight_census: f32,
    weight_mrsad: f32,
    weight_smooth: f32,
    smooth_cap: f32,
    weight_chroma: f32,
) -> f32 {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;

    let mut census_sum = 0_u32;
    let mut src_vals = [0.0_f32; 9];
    let mut dst_vals = [0.0_f32; 9];
    let mut src_sum = 0.0_f32;
    let mut dst_sum = 0.0_f32;

    let mut src_cb = [0.0_f32; 9];
    let mut src_cr = [0.0_f32; 9];
    let mut dst_cb = [0.0_f32; 9];
    let mut dst_cr = [0.0_f32; 9];
    let mut src_cb_sum = 0.0_f32;
    let mut src_cr_sum = 0.0_f32;
    let mut dst_cb_sum = 0.0_f32;
    let mut dst_cr_sum = 0.0_f32;
    let use_chroma = weight_chroma > 0.0;

    let mut slot = 0_u32;
    let mut dy = -1_i32;
    while dy <= 1 {
        let sy = sclamp(py + dy, 0, max_y) as u32;
        let ty = sclamp(py + vy + dy, 0, max_y) as u32;
        let s_row = level_offset + sy * width;
        let t_row = level_offset + ty * width;
        let mut dx = -1_i32;
        while dx <= 1 {
            let sx = sclamp(px + dx, 0, max_x) as u32;
            let tx = sclamp(px + vx + dx, 0, max_x) as u32;
            let s_idx = s_row + sx;
            let t_idx = t_row + tx;
            let (sc, dc, sl, dl) = if dir == 0 {
                (
                    read_unchecked(prev_census, s_idx),
                    read_unchecked(curr_census, t_idx),
                    read_unchecked(prev_luma, s_idx),
                    read_unchecked(curr_luma, t_idx),
                )
            } else {
                (
                    read_unchecked(curr_census, s_idx),
                    read_unchecked(prev_census, t_idx),
                    read_unchecked(curr_luma, s_idx),
                    read_unchecked(prev_luma, t_idx),
                )
            };
            census_sum += ternary_census_dist(sc, dc);
            write_unchecked(&mut src_vals, slot, sl);
            write_unchecked(&mut dst_vals, slot, dl);
            src_sum += sl;
            dst_sum += dl;

            if use_chroma {
                let (s_packed, t_packed) = if dir == 0 {
                    (
                        read_unchecked(prev_chroma, s_idx),
                        read_unchecked(curr_chroma, t_idx),
                    )
                } else {
                    (
                        read_unchecked(curr_chroma, s_idx),
                        read_unchecked(prev_chroma, t_idx),
                    )
                };
                let (scb, scr) = unpack_chroma_u16x2(s_packed);
                let (tcb, tcr) = unpack_chroma_u16x2(t_packed);
                write_unchecked(&mut src_cb, slot, scb);
                write_unchecked(&mut src_cr, slot, scr);
                write_unchecked(&mut dst_cb, slot, tcb);
                write_unchecked(&mut dst_cr, slot, tcr);
                src_cb_sum += scb;
                src_cr_sum += scr;
                dst_cb_sum += tcb;
                dst_cr_sum += tcr;
            }

            slot += 1;
            dx += 1;
        }
        dy += 1;
    }

    let src_mean = src_sum * INV_9;
    let dst_mean = dst_sum * INV_9;
    let mut sad_sum = 0.0_f32;
    let mut k = 0_u32;
    while k < 9 {
        let ds = read_unchecked(&src_vals, k) - src_mean;
        let dd = read_unchecked(&dst_vals, k) - dst_mean;
        sad_sum += (ds - dd).abs();
        k += 1;
    }

    let mut chroma_cost = 0.0_f32;
    if use_chroma {
        let src_cb_mean = src_cb_sum * INV_9;
        let src_cr_mean = src_cr_sum * INV_9;
        let dst_cb_mean = dst_cb_sum * INV_9;
        let dst_cr_mean = dst_cr_sum * INV_9;
        let mut c_sad = 0.0_f32;
        let mut c_idx = 0_u32;
        while c_idx < 9 {
            let d_cb = (read_unchecked(&src_cb, c_idx) - src_cb_mean)
                - (read_unchecked(&dst_cb, c_idx) - dst_cb_mean);
            let d_cr = (read_unchecked(&src_cr, c_idx) - src_cr_mean)
                - (read_unchecked(&dst_cr, c_idx) - dst_cr_mean);
            c_sad += d_cb.abs() + d_cr.abs();
            c_idx += 1;
        }
        chroma_cost = weight_chroma * (c_sad * INV_9);
    }

    let smooth_dist = fmin((vx as f32 - med_x).abs() + (vy as f32 - med_y).abs(), smooth_cap);
    let census_cost = (census_sum as f32) * INV_CENSUS_3X3;
    let mrsad_cost = sad_sum * INV_9;

    weight_census * census_cost + weight_mrsad * mrsad_cost + chroma_cost + weight_smooth * smooth_dist
}

/// Evaluates the 3x3 patch cost from the shared-memory tiles loaded by `flow_pm_init_coarse`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 3x3 patch cost from shared memory tiles"
)]
fn eval_patch_cost_tiled(
    ref_luma_packed: &[u32; REF_LUMA_WORDS],
    ref_census: &[u32; REF_LEN],
    ref_chroma: &[u32; REF_LEN],
    tgt_luma_packed: &[u32; TGT_LUMA_WORDS],
    tgt_census: &[u32; TGT_LEN],
    tgt_chroma: &[u32; TGT_LEN],
    local_x: u32,
    local_y: u32,
    vx: i32,
    vy: i32,
    weight_census: f32,
    weight_mrsad: f32,
    weight_chroma: f32,
) -> f32 {
    let ref_cx = (local_x + 1) as i32;
    let ref_cy = (local_y + 1) as i32;
    let tgt_cx = (local_x + 1) as i32 + COARSE_RADIUS + vx;
    let tgt_cy = (local_y + 1) as i32 + COARSE_RADIUS + vy;

    let mut census_sum = 0_u32;
    let mut src_vals = [0.0_f32; 9];
    let mut dst_vals = [0.0_f32; 9];
    let mut src_sum = 0.0_f32;
    let mut dst_sum = 0.0_f32;

    let mut src_cb = [0.0_f32; 9];
    let mut src_cr = [0.0_f32; 9];
    let mut dst_cb = [0.0_f32; 9];
    let mut dst_cr = [0.0_f32; 9];
    let mut src_cb_sum = 0.0_f32;
    let mut src_cr_sum = 0.0_f32;
    let mut dst_cb_sum = 0.0_f32;
    let mut dst_cr_sum = 0.0_f32;
    let use_chroma = weight_chroma > 0.0;

    let mut slot = 0_u32;
    let mut dy = -1_i32;
    while dy <= 1 {
        let r_y = (ref_cy + dy) as u32;
        let t_y = (tgt_cy + dy) as u32;
        let r_row = r_y * REF_SIDE;
        let t_row = t_y * TGT_SIDE;
        let mut dx = -1_i32;
        while dx <= 1 {
            let r_x = (ref_cx + dx) as u32;
            let t_x = (tgt_cx + dx) as u32;
            let r_idx = r_row + r_x;
            let t_idx = t_row + t_x;
            census_sum += ternary_census_dist(
                read_unchecked(ref_census, r_idx),
                read_unchecked(tgt_census, t_idx),
            );
            let sl = unpack_tiled_luma(ref_luma_packed, REF_LUMA_ROW_WORDS, r_x, r_y);
            let dl = unpack_tiled_luma(tgt_luma_packed, TGT_LUMA_ROW_WORDS, t_x, t_y);
            write_unchecked(&mut src_vals, slot, sl);
            write_unchecked(&mut dst_vals, slot, dl);
            src_sum += sl;
            dst_sum += dl;

            if use_chroma {
                let (scb, scr) = unpack_chroma_u16x2(read_unchecked(ref_chroma, r_idx));
                let (tcb, tcr) = unpack_chroma_u16x2(read_unchecked(tgt_chroma, t_idx));
                write_unchecked(&mut src_cb, slot, scb);
                write_unchecked(&mut src_cr, slot, scr);
                write_unchecked(&mut dst_cb, slot, tcb);
                write_unchecked(&mut dst_cr, slot, tcr);
                src_cb_sum += scb;
                src_cr_sum += scr;
                dst_cb_sum += tcb;
                dst_cr_sum += tcr;
            }

            slot += 1;
            dx += 1;
        }
        dy += 1;
    }

    let src_mean = src_sum * INV_9;
    let dst_mean = dst_sum * INV_9;
    let mut sad_sum = 0.0_f32;
    let mut k = 0_u32;
    while k < 9 {
        let ds = read_unchecked(&src_vals, k) - src_mean;
        let dd = read_unchecked(&dst_vals, k) - dst_mean;
        sad_sum += (ds - dd).abs();
        k += 1;
    }

    let mut chroma_cost = 0.0_f32;
    if use_chroma {
        let src_cb_mean = src_cb_sum * INV_9;
        let src_cr_mean = src_cr_sum * INV_9;
        let dst_cb_mean = dst_cb_sum * INV_9;
        let dst_cr_mean = dst_cr_sum * INV_9;
        let mut c_sad = 0.0_f32;
        let mut c_idx = 0_u32;
        while c_idx < 9 {
            let d_cb = (read_unchecked(&src_cb, c_idx) - src_cb_mean)
                - (read_unchecked(&dst_cb, c_idx) - dst_cb_mean);
            let d_cr = (read_unchecked(&src_cr, c_idx) - src_cr_mean)
                - (read_unchecked(&dst_cr, c_idx) - dst_cr_mean);
            c_sad += d_cb.abs() + d_cr.abs();
            c_idx += 1;
        }
        chroma_cost = weight_chroma * (c_sad * INV_9);
    }

    weight_census * ((census_sum as f32) * INV_CENSUS_3X3) + weight_mrsad * (sad_sum * INV_9) + chroma_cost
}

/// Initializes the coarsest level (`L3` or `L4`) with `(0, 0)` and a tiled `±8` coarse-pixel
/// exhaustive search (`z = 0` Forward, `z = 1` Backward).
///
/// Total workgroup shared memory: `(162 + 578 + 324 + 1156 + 324 + 1156) * 4 = 14,800 B <= 16 KiB`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and workgroup tiles"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_init_coarse(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &PmInitCoarsePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] curr_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_flow: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] curr_sigma: &[f32],
    #[spirv(workgroup)] ref_luma_packed: &mut [u32; REF_LUMA_WORDS],
    #[spirv(workgroup)] ref_census: &mut [u32; REF_LEN],
    #[spirv(workgroup)] ref_chroma: &mut [u32; REF_LEN],
    #[spirv(workgroup)] tgt_luma_packed: &mut [u32; TGT_LUMA_WORDS],
    #[spirv(workgroup)] tgt_census: &mut [u32; TGT_LEN],
    #[spirv(workgroup)] tgt_chroma: &mut [u32; TGT_LEN],
) {
    let dir = group.z;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let ref_base_x = (group.x * TILE) as i32 - 1;
    let ref_base_y = (group.y * TILE) as i32 - 1;
    let tgt_base_x = ref_base_x - COARSE_RADIUS;
    let tgt_base_y = ref_base_y - COARSE_RADIUS;
    let use_chroma = push.weight_chroma > 0.0;

    let mut ref_luma_idx = local_idx;
    while ref_luma_idx < REF_LUMA_WORDS as u32 {
        let ty = ref_luma_idx / REF_LUMA_ROW_WORDS;
        let wx = ref_luma_idx - ty * REF_LUMA_ROW_WORDS;
        let sy = sclamp(ref_base_y + ty as i32, 0, max_y) as u32;
        let sx0 = sclamp(ref_base_x + (wx * 2) as i32, 0, max_x) as u32;
        let sx1 = sclamp(ref_base_x + (wx * 2 + 1) as i32, 0, max_x) as u32;
        let row_base = push.level_offset + sy * push.width;
        let (l0, l1) = if dir == 0 {
            (
                read_unchecked(prev_luma, row_base + sx0),
                read_unchecked(prev_luma, row_base + sx1),
            )
        } else {
            (
                read_unchecked(curr_luma, row_base + sx0),
                read_unchecked(curr_luma, row_base + sx1),
            )
        };
        write_unchecked(ref_luma_packed, ref_luma_idx, pack_chroma_u16x2(l0, l1));
        ref_luma_idx += TILE * TILE;
    }

    let mut load_idx = local_idx;
    while load_idx < REF_LEN as u32 {
        let ty = load_idx / REF_SIDE;
        let tx = load_idx - ty * REF_SIDE;
        let sx = sclamp(ref_base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(ref_base_y + ty as i32, 0, max_y) as u32;
        let idx = push.level_offset + sy * push.width + sx;
        let rc = if dir == 0 {
            read_unchecked(prev_census, idx)
        } else {
            read_unchecked(curr_census, idx)
        };
        write_unchecked(ref_census, load_idx, rc);
        if use_chroma {
            let r_ch = if dir == 0 {
                read_unchecked(prev_chroma, idx)
            } else {
                read_unchecked(curr_chroma, idx)
            };
            write_unchecked(ref_chroma, load_idx, r_ch);
        }
        load_idx += TILE * TILE;
    }

    let mut tgt_luma_idx = local_idx;
    while tgt_luma_idx < TGT_LUMA_WORDS as u32 {
        let ty = tgt_luma_idx / TGT_LUMA_ROW_WORDS;
        let wx = tgt_luma_idx - ty * TGT_LUMA_ROW_WORDS;
        let sy = sclamp(tgt_base_y + ty as i32, 0, max_y) as u32;
        let sx0 = sclamp(tgt_base_x + (wx * 2) as i32, 0, max_x) as u32;
        let sx1 = sclamp(tgt_base_x + (wx * 2 + 1) as i32, 0, max_x) as u32;
        let row_base = push.level_offset + sy * push.width;
        let (l0, l1) = if dir == 0 {
            (
                read_unchecked(curr_luma, row_base + sx0),
                read_unchecked(curr_luma, row_base + sx1),
            )
        } else {
            (
                read_unchecked(prev_luma, row_base + sx0),
                read_unchecked(prev_luma, row_base + sx1),
            )
        };
        write_unchecked(tgt_luma_packed, tgt_luma_idx, pack_chroma_u16x2(l0, l1));
        tgt_luma_idx += TILE * TILE;
    }

    let mut tgt_idx = local_idx;
    while tgt_idx < TGT_LEN as u32 {
        let ty = tgt_idx / TGT_SIDE;
        let tx = tgt_idx - ty * TGT_SIDE;
        let sx = sclamp(tgt_base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(tgt_base_y + ty as i32, 0, max_y) as u32;
        let idx = push.level_offset + sy * push.width + sx;
        let tc = if dir == 0 {
            read_unchecked(curr_census, idx)
        } else {
            read_unchecked(prev_census, idx)
        };
        write_unchecked(tgt_census, tgt_idx, tc);
        if use_chroma {
            let t_ch = if dir == 0 {
                read_unchecked(curr_chroma, idx)
            } else {
                read_unchecked(prev_chroma, idx)
            };
            write_unchecked(tgt_chroma, tgt_idx, t_ch);
        }
        tgt_idx += TILE * TILE;
    }

    sync_cube();

    let px = group.x * TILE + local.x;
    let py = group.y * TILE + local.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let local_sigma = if dir == 0 {
        sample_sigma_median5(prev_sigma, push.level_offset, push.width, push.height, px, py, 1)
    } else {
        sample_sigma_median5(curr_sigma, push.level_offset, push.width, push.height, px, py, 1)
    };
    let penalty_step = fmax(COARSE_MAG_PENALTY, 0.25 * local_sigma);

    let mut best_vx = 0_i32;
    let mut best_vy = 0_i32;
    let mut best_cost = eval_patch_cost_tiled(
        ref_luma_packed,
        ref_census,
        ref_chroma,
        tgt_luma_packed,
        tgt_census,
        tgt_chroma,
        local.x,
        local.y,
        0,
        0,
        push.weight_census,
        push.weight_mrsad,
        push.weight_chroma,
    ) - 1.0e-5;

    let mut vy = -COARSE_RADIUS;
    while vy <= COARSE_RADIUS {
        let mut vx = -COARSE_RADIUS;
        while vx <= COARSE_RADIUS {
            if vx != 0 || vy != 0 {
                let mag_penalty = penalty_step * (vx.abs() + vy.abs()) as f32;
                let cost = eval_patch_cost_tiled(
                    ref_luma_packed,
                    ref_census,
                    ref_chroma,
                    tgt_luma_packed,
                    tgt_census,
                    tgt_chroma,
                    local.x,
                    local.y,
                    vx,
                    vy,
                    push.weight_census,
                    push.weight_mrsad,
                    push.weight_chroma,
                ) + mag_penalty;
                if cost < best_cost {
                    best_cost = cost;
                    best_vx = vx;
                    best_vy = vy;
                }
            }
            vx += 1;
        }
        vy += 1;
    }

    let out_idx = dir * push.dir_stride_words + (py * push.width + px) * 3;
    write_unchecked(out_flow, out_idx, best_vx as f32);
    write_unchecked(out_flow, out_idx + 1, best_vy as f32);
    write_unchecked(out_flow, out_idx + 2, best_cost);
}

/// Initializes a finer level (`L3` at 4K, `L2`, `L1`) from upscaled parent candidates and `(0, 0)`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_init_level(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &PmInitLevelPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] parent_flow: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] curr_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_flow: &mut [f32],
) {
    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let dir = global.z;
    let parent_base = dir * push.parent_dir_stride_words;
    let p_cx = (px >> 1).min(push.parent_width - 1);
    let p_cy = (py >> 1).min(push.parent_height - 1);
    let p_idx = parent_base + (p_cy * push.parent_width + p_cx) * 3;
    let med_x = fround(read_unchecked(parent_flow, p_idx) * 2.0);
    let med_y = fround(read_unchecked(parent_flow, p_idx + 1) * 2.0);

    let mut best_vx = to_i32_fast(med_x);
    let mut best_vy = to_i32_fast(med_y);
    let mut best_cost = eval_patch_cost_global(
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
        px as i32,
        py as i32,
        best_vx,
        best_vy,
        med_x,
        med_y,
        push.weight_census,
        push.weight_mrsad,
        push.weight_smooth,
        push.smooth_cap,
        push.weight_chroma,
    );

    if best_vx != 0 || best_vy != 0 {
        let zero_cost = eval_patch_cost_global(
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
            px as i32,
            py as i32,
            0,
            0,
            med_x,
            med_y,
            push.weight_census,
            push.weight_mrsad,
            push.weight_smooth,
            push.smooth_cap,
            push.weight_chroma,
        );
        if zero_cost < best_cost {
            best_cost = zero_cost;
            best_vx = 0;
            best_vy = 0;
        }
    }

    let p_max_x = push.parent_width as i32 - 1;
    let p_max_y = push.parent_height as i32 - 1;
    let n_dx: [i32; 4] = [-1, 1, 0, 0];
    let n_dy: [i32; 4] = [0, 0, -1, 1];
    let mut n = 0_u32;
    while n < 4 {
        let nx = sclamp(p_cx as i32 + read_unchecked(&n_dx, n), 0, p_max_x) as u32;
        let ny = sclamp(p_cy as i32 + read_unchecked(&n_dy, n), 0, p_max_y) as u32;
        let n_idx = parent_base + (ny * push.parent_width + nx) * 3;
        let cand_x = to_i32_fast(fround(read_unchecked(parent_flow, n_idx) * 2.0));
        let cand_y = to_i32_fast(fround(read_unchecked(parent_flow, n_idx + 1) * 2.0));
        if cand_x != best_vx || cand_y != best_vy {
            let cost = eval_patch_cost_global(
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
                px as i32,
                py as i32,
                cand_x,
                cand_y,
                med_x,
                med_y,
                push.weight_census,
                push.weight_mrsad,
                push.weight_smooth,
                push.smooth_cap,
                push.weight_chroma,
            );
            if cost < best_cost {
                best_cost = cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }
        }
        n += 1;
    }

    let out_idx = dir * push.dir_stride_words + (py * push.width + px) * 3;
    write_unchecked(out_flow, out_idx, best_vx as f32);
    write_unchecked(out_flow, out_idx + 1, best_vy as f32);
    write_unchecked(out_flow, out_idx + 2, best_cost);
}
