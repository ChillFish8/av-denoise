use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[cfg(target_arch = "spirv")]
use super::pack_chroma_u16x2;
use super::pm_patch::{
    COARSE_RADIUS,
    REF_LEN,
    REF_LUMA_WORDS,
    REF_SIDE,
    TGT_LEN,
    TGT_LUMA_WORDS,
    TGT_SIDE,
    TILE,
    eval_coarse_cols_chroma,
    eval_coarse_cols_luma,
    load_coarse_col_chroma,
    load_coarse_col_luma,
    load_ref_patch_tiled_chroma,
    load_ref_patch_tiled_luma,
};
#[cfg(target_arch = "spirv")]
use super::pm_patch::{
    REF_LUMA_ROW_WORDS,
    RefPatchChroma,
    TGT_LUMA_ROW_WORDS,
    effective_smooth_weight,
    eval_patch_data_cost_global,
    load_ref_patch_global_luma,
    load_ref_patch_global_with_chroma,
    smooth_penalty,
};
use super::sample_sigma_median5;
use crate::helpers::{fmax, read_unchecked, sclamp, sync_cube, write_unchecked};
#[cfg(target_arch = "spirv")]
use crate::helpers::{fround, to_i32_fast};

/// Small per-coarse-pixel L1 magnitude tie-breaker in `flow_pm_init_coarse` so flat/periodic,
/// dark heavy-grain, and coarse AR(1) regions prefer small displacements over random noise dips.
const COARSE_MAG_PENALTY: f32 = 0.0033;

/// Push constants for `flow_pm_init_coarse` and `flow_pm_init_coarse_chroma`.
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

/// Push constants for `flow_pm_init_level` and `flow_pm_init_level_chroma`.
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
    pub weight_smooth_flat: f32,
}

/// Loads the shared luma and census tiles for `flow_pm_init_coarse` variants.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperatively populates reference and target luma and census tiles"
)]
fn load_coarse_luma_census_tiles(
    group: UVec3,
    local_idx: u32,
    push: &PmInitCoarsePush,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    ref_luma_packed: &mut [u32; REF_LUMA_WORDS],
    ref_census: &mut [u32; REF_LEN],
    tgt_luma_packed: &mut [u32; TGT_LUMA_WORDS],
    tgt_census: &mut [u32; TGT_LEN],
) {
    let dir = group.z;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let ref_base_x = (group.x * TILE) as i32 - 1;
    let ref_base_y = (group.y * TILE) as i32 - 1;
    let tgt_base_x = ref_base_x - COARSE_RADIUS;
    let tgt_base_y = ref_base_y - COARSE_RADIUS;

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

    let mut ref_idx = local_idx;
    while ref_idx < REF_LEN as u32 {
        let ty = ref_idx / REF_SIDE;
        let tx = ref_idx - ty * REF_SIDE;
        let sx = sclamp(ref_base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(ref_base_y + ty as i32, 0, max_y) as u32;
        let idx = push.level_offset + sy * push.width + sx;
        let rc = if dir == 0 {
            read_unchecked(prev_census, idx)
        } else {
            read_unchecked(curr_census, idx)
        };
        write_unchecked(ref_census, ref_idx, rc);
        ref_idx += TILE * TILE;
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
        tgt_idx += TILE * TILE;
    }
}

/// Initializes the coarsest level (`L3` or `L4`) with `(0, 0)` and a tiled `±8` coarse-pixel
/// exhaustive search on luma-only inputs (`z = 0` Forward, `z = 1` Backward).
///
/// Total workgroup shared memory: `(162 + 324 + 578 + 1156) * 4 = 8,880 B`.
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] _prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] _curr_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_xy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] curr_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] out_cost: &mut [f32],
    #[spirv(workgroup)] ref_luma_packed: &mut [u32; REF_LUMA_WORDS],
    #[spirv(workgroup)] ref_census: &mut [u32; REF_LEN],
    #[spirv(workgroup)] tgt_luma_packed: &mut [u32; TGT_LUMA_WORDS],
    #[spirv(workgroup)] tgt_census: &mut [u32; TGT_LEN],
) {
    load_coarse_luma_census_tiles(
        group,
        local_idx,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        ref_luma_packed,
        ref_census,
        tgt_luma_packed,
        tgt_census,
    );

    sync_cube();

    let px = group.x * TILE + local.x;
    let py = group.y * TILE + local.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let dir = group.z;
    let local_sigma = if dir == 0 {
        sample_sigma_median5(prev_sigma, push.level_offset, push.width, push.height, px, py, 1)
    } else {
        sample_sigma_median5(curr_sigma, push.level_offset, push.width, push.height, px, py, 1)
    };
    let penalty_step = fmax(COARSE_MAG_PENALTY, 0.25 * local_sigma);
    let ref_luma = load_ref_patch_tiled_luma(ref_luma_packed, ref_census, local.x, local.y);

    let mut best_vx = 0_i32;
    let mut best_vy = 0_i32;
    let mut best_data_cost = 1.0e30_f32;
    let mut best_cost = 1.0e30_f32;

    let mut vy = -COARSE_RADIUS;
    while vy <= COARSE_RADIUS {
        let t_y0 = ((local.y + 1) as i32 + COARSE_RADIUS + vy - 1) as u32;
        let x0 = local.x;
        let mut col0 = load_coarse_col_luma(tgt_luma_packed, tgt_census, x0, t_y0);
        let mut col1 = load_coarse_col_luma(tgt_luma_packed, tgt_census, x0 + 1, t_y0);
        let mut vx = -COARSE_RADIUS;
        while vx <= COARSE_RADIUS {
            let t_x2 = x0 + (vx + COARSE_RADIUS) as u32 + 2;
            let col2 = load_coarse_col_luma(tgt_luma_packed, tgt_census, t_x2, t_y0);
            let data_cost = eval_coarse_cols_luma(
                &ref_luma,
                &col0,
                &col1,
                &col2,
                push.weight_census,
                push.weight_mrsad,
            );
            let total_cost = if vx == 0 && vy == 0 {
                data_cost - 1.0e-5
            } else {
                data_cost + penalty_step * (vx.abs() + vy.abs()) as f32
            };
            if total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = vx;
                best_vy = vy;
            }
            col0 = col1;
            col1 = col2;
            vx += 1;
        }
        vy += 1;
    }

    let block = py * push.width + px;
    let xy_idx = dir * push.dir_stride_words + block * 2;
    let cost_idx = dir * (push.dir_stride_words >> 1) + block;
    write_unchecked(out_xy, xy_idx, best_vx as f32);
    write_unchecked(out_xy, xy_idx + 1, best_vy as f32);
    write_unchecked(out_cost, cost_idx, best_data_cost);
}

/// Initializes the coarsest level (`L3` or `L4`) with chroma-assisted tiled `±8` exhaustive search.
///
/// Total workgroup shared memory: `(162 + 578 + 324 + 1156 + 324 + 1156) * 4 = 14,800 B <= 16 KiB`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and workgroup tiles"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_init_coarse_chroma(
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_xy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] curr_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] out_cost: &mut [f32],
    #[spirv(workgroup)] ref_luma_packed: &mut [u32; REF_LUMA_WORDS],
    #[spirv(workgroup)] ref_census: &mut [u32; REF_LEN],
    #[spirv(workgroup)] ref_chroma: &mut [u32; REF_LEN],
    #[spirv(workgroup)] tgt_luma_packed: &mut [u32; TGT_LUMA_WORDS],
    #[spirv(workgroup)] tgt_census: &mut [u32; TGT_LEN],
    #[spirv(workgroup)] tgt_chroma: &mut [u32; TGT_LEN],
) {
    load_coarse_luma_census_tiles(
        group,
        local_idx,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        ref_luma_packed,
        ref_census,
        tgt_luma_packed,
        tgt_census,
    );

    let dir = group.z;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let ref_base_x = (group.x * TILE) as i32 - 1;
    let ref_base_y = (group.y * TILE) as i32 - 1;
    let tgt_base_x = ref_base_x - COARSE_RADIUS;
    let tgt_base_y = ref_base_y - COARSE_RADIUS;

    let mut ref_idx = local_idx;
    while ref_idx < REF_LEN as u32 {
        let ty = ref_idx / REF_SIDE;
        let tx = ref_idx - ty * REF_SIDE;
        let sx = sclamp(ref_base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(ref_base_y + ty as i32, 0, max_y) as u32;
        let idx = push.level_offset + sy * push.width + sx;
        let r_ch = if dir == 0 {
            read_unchecked(prev_chroma, idx)
        } else {
            read_unchecked(curr_chroma, idx)
        };
        write_unchecked(ref_chroma, ref_idx, r_ch);
        ref_idx += TILE * TILE;
    }

    let mut tgt_idx = local_idx;
    while tgt_idx < TGT_LEN as u32 {
        let ty = tgt_idx / TGT_SIDE;
        let tx = tgt_idx - ty * TGT_SIDE;
        let sx = sclamp(tgt_base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(tgt_base_y + ty as i32, 0, max_y) as u32;
        let idx = push.level_offset + sy * push.width + sx;
        let t_ch = if dir == 0 {
            read_unchecked(curr_chroma, idx)
        } else {
            read_unchecked(prev_chroma, idx)
        };
        write_unchecked(tgt_chroma, tgt_idx, t_ch);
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
    let ref_luma = load_ref_patch_tiled_luma(ref_luma_packed, ref_census, local.x, local.y);
    let ref_chroma_patch = load_ref_patch_tiled_chroma(ref_chroma, local.x, local.y);

    let mut best_vx = 0_i32;
    let mut best_vy = 0_i32;
    let mut best_data_cost = 1.0e30_f32;
    let mut best_cost = 1.0e30_f32;

    let mut vy = -COARSE_RADIUS;
    while vy <= COARSE_RADIUS {
        let t_y0 = ((local.y + 1) as i32 + COARSE_RADIUS + vy - 1) as u32;
        let x0 = local.x;
        let mut l0 = load_coarse_col_luma(tgt_luma_packed, tgt_census, x0, t_y0);
        let mut l1 = load_coarse_col_luma(tgt_luma_packed, tgt_census, x0 + 1, t_y0);
        let mut c0 = load_coarse_col_chroma(tgt_chroma, x0, t_y0);
        let mut c1 = load_coarse_col_chroma(tgt_chroma, x0 + 1, t_y0);
        let mut vx = -COARSE_RADIUS;
        while vx <= COARSE_RADIUS {
            let t_x2 = x0 + (vx + COARSE_RADIUS) as u32 + 2;
            let l2 = load_coarse_col_luma(tgt_luma_packed, tgt_census, t_x2, t_y0);
            let c2 = load_coarse_col_chroma(tgt_chroma, t_x2, t_y0);
            let data_cost = eval_coarse_cols_chroma(
                &ref_luma,
                &ref_chroma_patch,
                &l0,
                &l1,
                &l2,
                &c0,
                &c1,
                &c2,
                push.weight_census,
                push.weight_mrsad,
                push.weight_chroma,
            );
            let total_cost = if vx == 0 && vy == 0 {
                data_cost - 1.0e-5
            } else {
                data_cost + penalty_step * (vx.abs() + vy.abs()) as f32
            };
            if total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = vx;
                best_vy = vy;
            }
            l0 = l1;
            l1 = l2;
            c0 = c1;
            c1 = c2;
            vx += 1;
        }
        vy += 1;
    }

    let block = py * push.width + px;
    let xy_idx = dir * push.dir_stride_words + block * 2;
    let cost_idx = dir * (push.dir_stride_words >> 1) + block;
    write_unchecked(out_xy, xy_idx, best_vx as f32);
    write_unchecked(out_xy, xy_idx + 1, best_vy as f32);
    write_unchecked(out_cost, cost_idx, best_data_cost);
}

/// Shared implementation for `flow_pm_init_level` and `flow_pm_init_level_chroma`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for luma and chroma level initialization"
)]
fn run_pm_init_level<const HAS_CHROMA: bool>(
    global: UVec3,
    push: &PmInitLevelPush,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    parent_xy: &[f32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
    out_xy: &mut [f32],
    out_cost: &mut [f32],
) {
    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let dir = global.z;
    let ipx = px as i32;
    let ipy = py as i32;
    let parent_base = dir * push.parent_dir_stride_words;
    let p_cx = (px >> 1).min(push.parent_width - 1);
    let p_cy = (py >> 1).min(push.parent_height - 1);
    let p_idx = parent_base + (p_cy * push.parent_width + p_cx) * 2;
    let med_x = fround(read_unchecked(parent_xy, p_idx) * 2.0);
    let med_y = fround(read_unchecked(parent_xy, p_idx + 1) * 2.0);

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

    let c0_x = to_i32_fast(med_x);
    let c0_y = to_i32_fast(med_y);

    let p_max_x = push.parent_width as i32 - 1;
    let p_max_y = push.parent_height as i32 - 1;
    let lx = sclamp(p_cx as i32 - 1, 0, p_max_x) as u32;
    let rx = sclamp(p_cx as i32 + 1, 0, p_max_x) as u32;
    let uy = sclamp(p_cy as i32 - 1, 0, p_max_y) as u32;
    let dy = sclamp(p_cy as i32 + 1, 0, p_max_y) as u32;

    let n0_idx = parent_base + (p_cy * push.parent_width + lx) * 2;
    let n1_idx = parent_base + (p_cy * push.parent_width + rx) * 2;
    let n2_idx = parent_base + (uy * push.parent_width + p_cx) * 2;
    let n3_idx = parent_base + (dy * push.parent_width + p_cx) * 2;

    let n0_x = to_i32_fast(fround(read_unchecked(parent_xy, n0_idx) * 2.0));
    let n0_y = to_i32_fast(fround(read_unchecked(parent_xy, n0_idx + 1) * 2.0));
    let n1_x = to_i32_fast(fround(read_unchecked(parent_xy, n1_idx) * 2.0));
    let n1_y = to_i32_fast(fround(read_unchecked(parent_xy, n1_idx + 1) * 2.0));
    let n2_x = to_i32_fast(fround(read_unchecked(parent_xy, n2_idx) * 2.0));
    let n2_y = to_i32_fast(fround(read_unchecked(parent_xy, n2_idx + 1) * 2.0));
    let n3_x = to_i32_fast(fround(read_unchecked(parent_xy, n3_idx) * 2.0));
    let n3_y = to_i32_fast(fround(read_unchecked(parent_xy, n3_idx + 1) * 2.0));

    let mut best_vx = c0_x;
    let mut best_vy = c0_y;
    let mut best_data_cost = 1.0e30_f32;
    let mut best_cost = 1.0e30_f32;
    let mut eff_weight_smooth = push.weight_smooth;

    let mut step = 0_u32;
    while step < 6 {
        let (cand_x, cand_y, should_eval) = match step {
            0 => (c0_x, c0_y, true),
            1 => (0, 0, c0_x != 0 || c0_y != 0),
            2 => (
                n0_x,
                n0_y,
                (n0_x != c0_x || n0_y != c0_y) && (n0_x != 0 || n0_y != 0),
            ),
            3 => (
                n1_x,
                n1_y,
                (n1_x != c0_x || n1_y != c0_y) && (n1_x != 0 || n1_y != 0) && (n1_x != n0_x || n1_y != n0_y),
            ),
            4 => (
                n2_x,
                n2_y,
                (n2_x != c0_x || n2_y != c0_y)
                    && (n2_x != 0 || n2_y != 0)
                    && (n2_x != n0_x || n2_y != n0_y)
                    && (n2_x != n1_x || n2_y != n1_y),
            ),
            _ => (
                n3_x,
                n3_y,
                (n3_x != c0_x || n3_y != c0_y)
                    && (n3_x != 0 || n3_y != 0)
                    && (n3_x != n0_x || n3_y != n0_y)
                    && (n3_x != n1_x || n3_y != n1_y)
                    && (n3_x != n2_x || n3_y != n2_y),
            ),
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
            if step == 0 {
                eff_weight_smooth = effective_smooth_weight::<HAS_CHROMA>(
                    &ref_luma,
                    &ref_chroma,
                    data_cost,
                    push.weight_smooth,
                    push.weight_smooth_flat,
                );
            }

            let total_cost =
                data_cost + smooth_penalty(cand_x, cand_y, med_x, med_y, eff_weight_smooth, push.smooth_cap);
            if step == 0 || total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }
        }

        step += 1;
    }

    let block = py * push.width + px;
    let xy_idx = dir * push.dir_stride_words + block * 2;
    let cost_idx = dir * (push.dir_stride_words >> 1) + block;
    write_unchecked(out_xy, xy_idx, best_vx as f32);
    write_unchecked(out_xy, xy_idx + 1, best_vy as f32);
    write_unchecked(out_cost, cost_idx, best_data_cost);
}

/// Initializes a finer level (`L3` at 4K, `L2`, `L1`) on luma-only inputs.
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] parent_xy: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] curr_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_xy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out_cost: &mut [f32],
) {
    run_pm_init_level::<false>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        parent_xy,
        prev_chroma,
        curr_chroma,
        out_xy,
        out_cost,
    );
}

/// Initializes a finer level (`L3` at 4K, `L2`, `L1`) with chroma assistance.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_init_level_chroma(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &PmInitLevelPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] parent_xy: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] curr_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_xy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out_cost: &mut [f32],
) {
    run_pm_init_level::<true>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        parent_xy,
        prev_chroma,
        curr_chroma,
        out_xy,
        out_cost,
    );
}
