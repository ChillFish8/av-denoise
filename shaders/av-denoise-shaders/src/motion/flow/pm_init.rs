use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::repeat::{STATE_HAS_NON_REPEAT, STATE_LAST_NON_REPEAT_SLOT};
#[cfg(target_arch = "spirv")]
use super::ternary_census_dist;
#[cfg(target_arch = "spirv")]
use crate::helpers::fmin;
use crate::helpers::{fround, read_unchecked, sclamp, sync_cube, to_i32_fast, write_unchecked};

/// Workgroup side for PatchMatch kernels.
const TILE: u32 = 16;

/// Coarse search radius (`±8` coarse pixels = `±128` full-res px at `L3`, `±256` px at `L4`).
const COARSE_RADIUS: i32 = 8;

/// Reference tile side (`16 + 2 = 18` for 3x3 patch halo).
const REF_SIDE: u32 = TILE + 2;

/// Reference tile element count (`18 * 18 = 324`).
const REF_LEN: usize = (REF_SIDE * REF_SIDE) as usize;

/// Target tile side (`16 + 2 * 8 + 2 = 34` for `±8` search + 3x3 patch halo).
const TGT_SIDE: u32 = TILE + (COARSE_RADIUS as u32) * 2 + 2;

/// Target tile element count (`34 * 34 = 1156`).
const TGT_LEN: usize = (TGT_SIDE * TGT_SIDE) as usize;

/// Normalization factor for 3x3 Ternary Census distance (`9 * 32 = 288`).
const INV_CENSUS_3X3: f32 = 1.0 / 288.0;

/// Small per-coarse-pixel L1 magnitude tie-breaker in `flow_pm_init_coarse` so flat/periodic
/// regions prefer small displacements over random far-away noise dips.
const COARSE_MAG_PENALTY: f32 = 0.002;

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
}

/// Evaluates the 3x3 Ternary Census + MRSAD + capped L1 smoothness cost directly from global memory.
///
/// Selects `prev` vs `curr` per read via `dir == 0` so SPIR-V never forms a dynamic slice fat
/// pointer (which would force `OpArrayLength` / `spvBufferSizeConstants` in Metal MSL).
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 3x3 patch cost across prev and curr luma and census buffers"
)]
pub(crate) fn eval_patch_cost_global(
    dir: u32,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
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
) -> f32 {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;

    let mut census_sum = 0_u32;
    let mut src_vals = [0.0_f32; 9];
    let mut dst_vals = [0.0_f32; 9];
    let mut src_sum = 0.0_f32;
    let mut dst_sum = 0.0_f32;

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

    let smooth_dist = fmin((vx as f32 - med_x).abs() + (vy as f32 - med_y).abs(), smooth_cap);
    let census_cost = (census_sum as f32) * INV_CENSUS_3X3;
    let mrsad_cost = sad_sum * INV_9;

    weight_census * census_cost + weight_mrsad * mrsad_cost + weight_smooth * smooth_dist
}

/// Evaluates the 3x3 patch cost from the shared-memory tiles loaded by `flow_pm_init_coarse`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 3x3 patch cost from shared memory tiles"
)]
fn eval_patch_cost_tiled(
    ref_luma: &[f32; REF_LEN],
    ref_census: &[u32; REF_LEN],
    tgt_luma: &[f32; TGT_LEN],
    tgt_census: &[u32; TGT_LEN],
    local_x: u32,
    local_y: u32,
    vx: i32,
    vy: i32,
    weight_census: f32,
    weight_mrsad: f32,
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

    let mut slot = 0_u32;
    let mut dy = -1_i32;
    while dy <= 1 {
        let r_row = (ref_cy + dy) as u32 * REF_SIDE;
        let t_row = (tgt_cy + dy) as u32 * TGT_SIDE;
        let mut dx = -1_i32;
        while dx <= 1 {
            let r_idx = r_row + (ref_cx + dx) as u32;
            let t_idx = t_row + (tgt_cx + dx) as u32;
            census_sum += ternary_census_dist(
                read_unchecked(ref_census, r_idx),
                read_unchecked(tgt_census, t_idx),
            );
            let sl = read_unchecked(ref_luma, r_idx);
            let dl = read_unchecked(tgt_luma, t_idx);
            write_unchecked(&mut src_vals, slot, sl);
            write_unchecked(&mut dst_vals, slot, dl);
            src_sum += sl;
            dst_sum += dl;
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

    weight_census * ((census_sum as f32) * INV_CENSUS_3X3) + weight_mrsad * (sad_sum * INV_9)
}

/// Initializes the coarsest level (`L3` or `L4`) with `(0, 0)`, scaled temporal non-repeat
/// predictor, and a tiled `±8` coarse-pixel exhaustive search (`z = 0` Forward, `z = 1` Backward).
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ring_flow_fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ring_flow_bwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] repeat_state: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_flow: &mut [f32],
    #[spirv(workgroup)] ref_luma: &mut [f32; REF_LEN],
    #[spirv(workgroup)] ref_census: &mut [u32; REF_LEN],
    #[spirv(workgroup)] tgt_luma: &mut [f32; TGT_LEN],
    #[spirv(workgroup)] tgt_census: &mut [u32; TGT_LEN],
) {
    let dir = group.z;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let ref_base_x = (group.x * TILE) as i32 - 1;
    let ref_base_y = (group.y * TILE) as i32 - 1;
    let tgt_base_x = ref_base_x - COARSE_RADIUS;
    let tgt_base_y = ref_base_y - COARSE_RADIUS;

    let mut load_idx = local_idx;
    while load_idx < REF_LEN as u32 {
        let ty = load_idx / REF_SIDE;
        let tx = load_idx - ty * REF_SIDE;
        let sx = sclamp(ref_base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(ref_base_y + ty as i32, 0, max_y) as u32;
        let idx = push.level_offset + sy * push.width + sx;
        let (rl, rc) = if dir == 0 {
            (read_unchecked(prev_luma, idx), read_unchecked(prev_census, idx))
        } else {
            (read_unchecked(curr_luma, idx), read_unchecked(curr_census, idx))
        };
        write_unchecked(ref_luma, load_idx, rl);
        write_unchecked(ref_census, load_idx, rc);
        load_idx += TILE * TILE;
    }

    let mut tgt_idx = local_idx;
    while tgt_idx < TGT_LEN as u32 {
        let ty = tgt_idx / TGT_SIDE;
        let tx = tgt_idx - ty * TGT_SIDE;
        let sx = sclamp(tgt_base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(tgt_base_y + ty as i32, 0, max_y) as u32;
        let idx = push.level_offset + sy * push.width + sx;
        let (tl, tc) = if dir == 0 {
            (read_unchecked(curr_luma, idx), read_unchecked(curr_census, idx))
        } else {
            (read_unchecked(prev_luma, idx), read_unchecked(prev_census, idx))
        };
        write_unchecked(tgt_luma, tgt_idx, tl);
        write_unchecked(tgt_census, tgt_idx, tc);
        tgt_idx += TILE * TILE;
    }

    sync_cube();

    let px = group.x * TILE + local.x;
    let py = group.y * TILE + local.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let mut best_vx = 0_i32;
    let mut best_vy = 0_i32;
    let mut best_cost = eval_patch_cost_tiled(
        ref_luma,
        ref_census,
        tgt_luma,
        tgt_census,
        local.x,
        local.y,
        0,
        0,
        push.weight_census,
        push.weight_mrsad,
    ) - 1.0e-5;

    let mut vy = -COARSE_RADIUS;
    while vy <= COARSE_RADIUS {
        let mut vx = -COARSE_RADIUS;
        while vx <= COARSE_RADIUS {
            if vx != 0 || vy != 0 {
                let mag_penalty = COARSE_MAG_PENALTY * (vx.abs() + vy.abs()) as f32;
                let cost = eval_patch_cost_tiled(
                    ref_luma,
                    ref_census,
                    tgt_luma,
                    tgt_census,
                    local.x,
                    local.y,
                    vx,
                    vy,
                    push.weight_census,
                    push.weight_mrsad,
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

    if read_unchecked(repeat_state, STATE_HAS_NON_REPEAT) != 0 {
        let prev_slot = read_unchecked(repeat_state, STATE_LAST_NON_REPEAT_SLOT);
        let l1_x = ((px as f32 + 0.5) * (push.level_scale * 0.25)) as u32;
        let l1_y = ((py as f32 + 0.5) * (push.level_scale * 0.25)) as u32;
        let cl1_x = l1_x.min(push.l1_width - 1);
        let cl1_y = l1_y.min(push.l1_height - 1);
        let ring_idx = prev_slot * push.flow_stride_words + (cl1_y * push.l1_width + cl1_x) * 2;
        let (rx_val, ry_val) = if dir == 0 {
            (
                read_unchecked(ring_flow_fwd, ring_idx),
                read_unchecked(ring_flow_fwd, ring_idx + 1),
            )
        } else {
            (
                read_unchecked(ring_flow_bwd, ring_idx),
                read_unchecked(ring_flow_bwd, ring_idx + 1),
            )
        };
        let inv_scale = 1.0 / push.level_scale;
        let tvx = to_i32_fast(fround(rx_val * inv_scale));
        let tvy = to_i32_fast(fround(ry_val * inv_scale));
        let cost = eval_patch_cost_global(
            dir,
            prev_luma,
            prev_census,
            curr_luma,
            curr_census,
            push.width,
            push.height,
            push.level_offset,
            px as i32,
            py as i32,
            tvx,
            tvy,
            0.0,
            0.0,
            push.weight_census,
            push.weight_mrsad,
            0.0,
            push.smooth_cap,
        );
        if cost < best_cost {
            best_cost = cost;
            best_vx = tvx;
            best_vy = tvy;
        }
    }

    let out_idx = dir * push.dir_stride_words + (py * push.width + px) * 3;
    write_unchecked(out_flow, out_idx, best_vx as f32);
    write_unchecked(out_flow, out_idx + 1, best_vy as f32);
    write_unchecked(out_flow, out_idx + 2, best_cost);
}

/// Initializes a finer level (`L3` at 4K, `L2`, `L1`) from upscaled parent candidates, `(0, 0)`,
/// and the scaled previous non-repeat temporal predictor.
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ring_flow_fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] ring_flow_bwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] repeat_state: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out_flow: &mut [f32],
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
    );

    if best_vx != 0 || best_vy != 0 {
        let zero_cost = eval_patch_cost_global(
            dir,
            prev_luma,
            prev_census,
            curr_luma,
            curr_census,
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
            );
            if cost < best_cost {
                best_cost = cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }
        }
        n += 1;
    }

    if read_unchecked(repeat_state, STATE_HAS_NON_REPEAT) != 0 {
        let prev_slot = read_unchecked(repeat_state, STATE_LAST_NON_REPEAT_SLOT);
        let l1_x = ((px as f32 + 0.5) * (push.level_scale * 0.25)) as u32;
        let l1_y = ((py as f32 + 0.5) * (push.level_scale * 0.25)) as u32;
        let cl1_x = l1_x.min(push.l1_width - 1);
        let cl1_y = l1_y.min(push.l1_height - 1);
        let ring_idx = prev_slot * push.flow_stride_words + (cl1_y * push.l1_width + cl1_x) * 2;
        let (rx_val, ry_val) = if dir == 0 {
            (
                read_unchecked(ring_flow_fwd, ring_idx),
                read_unchecked(ring_flow_fwd, ring_idx + 1),
            )
        } else {
            (
                read_unchecked(ring_flow_bwd, ring_idx),
                read_unchecked(ring_flow_bwd, ring_idx + 1),
            )
        };
        let inv_scale = 1.0 / push.level_scale;
        let tvx = to_i32_fast(fround(rx_val * inv_scale));
        let tvy = to_i32_fast(fround(ry_val * inv_scale));
        if tvx != best_vx || tvy != best_vy {
            let cost = eval_patch_cost_global(
                dir,
                prev_luma,
                prev_census,
                curr_luma,
                curr_census,
                push.width,
                push.height,
                push.level_offset,
                px as i32,
                py as i32,
                tvx,
                tvy,
                med_x,
                med_y,
                push.weight_census,
                push.weight_mrsad,
                push.weight_smooth,
                push.smooth_cap,
            );
            if cost < best_cost {
                best_cost = cost;
                best_vx = tvx;
                best_vy = tvy;
            }
        }
    }

    let out_idx = dir * push.dir_stride_words + (py * push.width + px) * 3;
    write_unchecked(out_flow, out_idx, best_vx as f32);
    write_unchecked(out_flow, out_idx + 1, best_vy as f32);
    write_unchecked(out_flow, out_idx + 2, best_cost);
}
