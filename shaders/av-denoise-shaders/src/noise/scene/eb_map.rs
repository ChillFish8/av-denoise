use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{FIELDS, LEVEL, LOOKS, LUMA_MAX, LUMA_MIN, SPATIAL_FINE, SPATIAL_MID};
use crate::helpers::{fmax, fmin, fsqrt, read_unchecked, sync_cube, to_u32_fast, unroll, write_unchecked};

/// Number of `8x8` cells along one side of a `32x32` super-block.
const SB_SIDE: u32 = 4;

/// Threads in one super-block reduction workgroup (`4 x 4 = 16`).
const SB_THREADS: u32 = SB_SIDE * SB_SIDE;

/// Threads in one `scene_map_eb_apply` workgroup.
const APPLY_THREADS: u32 = 64;

/// Empirical-Bayes prior cell weight controlling shrinkage toward the curve prediction.
const EB_PRIOR_CELLS: f32 = 8.0;

/// Minimum temporal looks required for a cell to participate in Empirical-Bayes agreement.
const MIN_EB_LOOKS: f32 = 2.0;

/// Push constants for [scene_map_eb_blocks].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct EbBlocksParams {
    pub cells_x: u32,
    pub cells_y: u32,
    pub sb_x: u32,
    pub alpha_sq_bits: u32,
    pub clip_low_bits: u32,
    pub clip_high_bits: u32,
}

/// Reduces each `32x32` super-block (`4x4` `8x8` cells) into `(block_var, n_agree)` where
/// `block_var = mean(max(temporal_var, alpha^2 * spatial_var))` over valid unclipped cells.
#[spirv(compute(threads(16)))]
pub fn scene_map_eb_blocks(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(push_constant)] params: &EbBlocksParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] readings: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] blocks: &mut [f32],
    #[spirv(workgroup)] var_scratch: &mut [f32; SB_THREADS as usize],
    #[spirv(workgroup)] count_scratch: &mut [f32; SB_THREADS as usize],
) {
    let tid = local_id.x;
    let dx = tid % SB_SIDE;
    let dy = tid / SB_SIDE;
    let cx = group_id.x * SB_SIDE + dx;
    let cy = group_id.y * SB_SIDE + dy;

    let alpha_sq = f32::from_bits(params.alpha_sq_bits);
    let clip_low = f32::from_bits(params.clip_low_bits);
    let clip_high = f32::from_bits(params.clip_high_bits);

    let mut agree_var = 0.0_f32;
    let mut valid = 0.0_f32;

    if (cx < params.cells_x) & (cy < params.cells_y) {
        let base = (cy * params.cells_x + cx) * FIELDS;
        let level = read_unchecked(readings, base + LEVEL);
        let sp_mid = read_unchecked(readings, base + SPATIAL_MID);
        let sp_fine = read_unchecked(readings, base + SPATIAL_FINE);
        let luma_min = read_unchecked(readings, base + LUMA_MIN);
        let luma_max = read_unchecked(readings, base + LUMA_MAX);
        let looks = read_unchecked(readings, base + LOOKS);

        let spatial_var = fmax(sp_mid, sp_fine);
        let finite_ok = level.is_finite()
            & spatial_var.is_finite()
            & luma_min.is_finite()
            & luma_max.is_finite()
            & looks.is_finite();
        let range_ok = (looks >= MIN_EB_LOOKS)
            & (level >= 0.0)
            & (spatial_var >= 0.0)
            & (luma_min >= clip_low)
            & (luma_max <= clip_high);

        if finite_ok & range_ok {
            agree_var = fmax(level, alpha_sq * spatial_var);
            valid = 1.0;
        }
    }

    write_unchecked(var_scratch, tid, agree_var);
    write_unchecked(count_scratch, tid, valid);
    sync_cube();

    unroll!(ROUND in 0..4 => {
        const STRIDE: u32 = SB_THREADS >> (ROUND + 1);
        if tid < STRIDE {
            let own_var = read_unchecked(var_scratch, tid);
            let partner_var = read_unchecked(var_scratch, tid + STRIDE);
            write_unchecked(var_scratch, tid, own_var + partner_var);

            let own_cnt = read_unchecked(count_scratch, tid);
            let partner_cnt = read_unchecked(count_scratch, tid + STRIDE);
            write_unchecked(count_scratch, tid, own_cnt + partner_cnt);
        }
        sync_cube();
    });

    if tid == 0 {
        let sum_var = read_unchecked(var_scratch, 0);
        let n_agree = read_unchecked(count_scratch, 0);
        let block_var = if n_agree > 0.0 { sum_var / n_agree } else { 0.0 };
        let out_base = (group_id.y * params.sb_x + group_id.x) * 2;
        write_unchecked(blocks, out_base, block_var);
        write_unchecked(blocks, out_base + 1, n_agree);
    }
}

/// Push constants for [scene_map_eb_apply].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct EbApplyParams {
    pub cells_x: u32,
    pub cells_y: u32,
    pub sb_x: u32,
    pub sb_y: u32,
    pub map_offset: u32,
}

/// Bilinearly interpolates `32x32` super-block Empirical-Bayes estimates onto each `8x8` cell and
/// applies a strictly downward-safe shrinkage cap (`sigma_local <= sigma_curve`).
#[spirv(compute(threads(64)))]
pub fn scene_map_eb_apply(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &EbApplyParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] blocks: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] map: &mut [f32],
) {
    let cell = global_id.x;
    let total_cells = params.cells_x * params.cells_y;
    if cell >= total_cells {
        return;
    }

    let map_idx = params.map_offset + cell;
    let sigma_curve = read_unchecked(map, map_idx);
    if !sigma_curve.is_finite() || sigma_curve <= 0.0 {
        return;
    }

    let cx = cell % params.cells_x;
    let cy = cell / params.cells_x;
    let max_sb_x = (params.sb_x - 1) as f32;
    let max_sb_y = (params.sb_y - 1) as f32;

    let fx = fmin(fmax((cx as f32 - 1.5) * 0.25, 0.0), max_sb_x);
    let fy = fmin(fmax((cy as f32 - 1.5) * 0.25, 0.0), max_sb_y);
    let x0 = to_u32_fast(fx).min(params.sb_x - 1);
    let y0 = to_u32_fast(fy).min(params.sb_y - 1);
    let x1 = (x0 + 1).min(params.sb_x - 1);
    let y1 = (y0 + 1).min(params.sb_y - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    let i00 = (y0 * params.sb_x + x0) * 2;
    let i10 = (y0 * params.sb_x + x1) * 2;
    let i01 = (y1 * params.sb_x + x0) * 2;
    let i11 = (y1 * params.sb_x + x1) * 2;

    let v00 = read_unchecked(blocks, i00);
    let n00 = read_unchecked(blocks, i00 + 1);
    let v10 = read_unchecked(blocks, i10);
    let n10 = read_unchecked(blocks, i10 + 1);
    let v01 = read_unchecked(blocks, i01);
    let n01 = read_unchecked(blocks, i01 + 1);
    let v11 = read_unchecked(blocks, i11);
    let n11 = read_unchecked(blocks, i11 + 1);

    let n_interp = w00 * n00 + w10 * n10 + w01 * n01 + w11 * n11;
    if n_interp <= 0.0 {
        return;
    }

    let weighted_var = w00 * n00 * v00 + w10 * n10 * v10 + w01 * n01 * v01 + w11 * n11 * v11;
    let block_var = weighted_var / n_interp;
    let eb_weight = n_interp / (n_interp + EB_PRIOR_CELLS);
    let curve_var = sigma_curve * sigma_curve;
    let var_post = eb_weight * block_var + (1.0 - eb_weight) * curve_var;
    let sigma_local = fmin(sigma_curve, fsqrt(fmax(var_post, 0.0)));

    write_unchecked(map, map_idx, sigma_local);
}

const _: () = assert!(APPLY_THREADS == 64, "eb apply uses 64-thread workgroups");
