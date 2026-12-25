use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::ternary_census_dist;
use crate::helpers::{fexp, read_unchecked, sclamp, sync_cube, write_unchecked};

/// Workgroup side for `flow_edge_aware_smooth`.
const TILE: u32 = 16;

/// Halo radius for the 5x5 cross-bilateral filter.
const HALO: u32 = 2;

/// Padded shared tile side (`16 + 2 * 2 = 20`).
const PADDED_SIDE: u32 = TILE + 2 * HALO;

/// Padded shared tile element count (`20 * 20 = 400`, 5 tiles = 8,000 B <= 16 KiB).
const PADDED_LEN: usize = (PADDED_SIDE * PADDED_SIDE) as usize;

/// Reciprocal of `2 * sigma_s^2` with `sigma_s = 1.5`.
const INV_TWO_SIGMA_S_SQ: f32 = 1.0 / (2.0 * 1.5 * 1.5);

/// Reciprocal of `2 * sigma_r^2` with `sigma_r = 0.08` in perceptual luma units.
const INV_TWO_SIGMA_R_SQ: f32 = 1.0 / (2.0 * 0.08 * 0.08);

/// Push constants for `flow_edge_aware_smooth`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct SmoothPush {
    pub l1_width: u32,
    pub l1_height: u32,
    pub dir_stride_words: u32,
    pub flow_base_words: u32,
    pub use_ic_active: u32,
}

/// Computes the median of 9 floats via insertion sort.
#[inline(always)]
fn median9(mut vals: [f32; 9]) -> f32 {
    let mut i = 1_u32;
    while i < 9 {
        let key = read_unchecked(&vals, i);
        let mut j = i;
        while j > 0 && read_unchecked(&vals, j - 1) > key {
            let prev = read_unchecked(&vals, j - 1);
            write_unchecked(&mut vals, j, prev);
            j -= 1;
        }
        write_unchecked(&mut vals, j, key);
        i += 1;
    }

    read_unchecked(&vals, 4)
}

/// Stage 4: 5x5 edge-aware cross-bilateral smooth with median outlier rejection and IC-to-flat
/// sub-pixel diffusion, writing smoothed Forward and Backward flows directly into `FlowRing`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and 5 shared tiles"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_edge_aware_smooth(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &SmoothPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] in_flows: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] ic_active: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_flow_fwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_flow_bwd: &mut [f32],
    #[spirv(workgroup)] tile_vx: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] tile_vy: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] tile_luma: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] tile_census: &mut [u32; PADDED_LEN],
    #[spirv(workgroup)] tile_ic: &mut [f32; PADDED_LEN],
) {
    let dir = group.z;
    let l1_blocks = push.l1_width * push.l1_height;
    let base_x = (group.x * TILE) as i32 - HALO as i32;
    let base_y = (group.y * TILE) as i32 - HALO as i32;
    let max_x = push.l1_width as i32 - 1;
    let max_y = push.l1_height as i32 - 1;
    let flow_dir_base = dir * push.dir_stride_words;
    let ic_dir_base = dir * l1_blocks;

    let mut load_idx = local_idx;
    while load_idx < PADDED_LEN as u32 {
        let ty = load_idx / PADDED_SIDE;
        let tx = load_idx - ty * PADDED_SIDE;
        let sx = sclamp(base_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(base_y + ty as i32, 0, max_y) as u32;
        let block = sy * push.l1_width + sx;
        let f_idx = flow_dir_base + block * 3;
        write_unchecked(tile_vx, load_idx, read_unchecked(in_flows, f_idx));
        write_unchecked(tile_vy, load_idx, read_unchecked(in_flows, f_idx + 1));
        let (luma_val, census_val) = if dir == 0 {
            (
                read_unchecked(prev_luma, block),
                read_unchecked(prev_census, block),
            )
        } else {
            (
                read_unchecked(curr_luma, block),
                read_unchecked(curr_census, block),
            )
        };
        write_unchecked(tile_luma, load_idx, luma_val);
        write_unchecked(tile_census, load_idx, census_val);
        let ic_val = if push.use_ic_active != 0 {
            read_unchecked(ic_active, ic_dir_base + block)
        } else {
            0.0
        };
        write_unchecked(tile_ic, load_idx, ic_val);
        load_idx += TILE * TILE;
    }

    sync_cube();

    let bx = group.x * TILE + local.x;
    let by = group.y * TILE + local.y;
    if bx >= push.l1_width || by >= push.l1_height {
        return;
    }

    let cx = local.x + HALO;
    let cy = local.y + HALO;
    let center_pos = cy * PADDED_SIDE + cx;
    let center_luma = read_unchecked(tile_luma, center_pos);
    let center_census = read_unchecked(tile_census, center_pos);
    let center_ic = read_unchecked(tile_ic, center_pos);

    let mut med_vx_arr = [0.0_f32; 9];
    let mut med_vy_arr = [0.0_f32; 9];
    let mut slot = 0_u32;
    let mut mdy = -1_i32;
    while mdy <= 1 {
        let row = (cy as i32 + mdy) as u32 * PADDED_SIDE;
        let mut mdx = -1_i32;
        while mdx <= 1 {
            let pos = row + (cx as i32 + mdx) as u32;
            write_unchecked(&mut med_vx_arr, slot, read_unchecked(tile_vx, pos));
            write_unchecked(&mut med_vy_arr, slot, read_unchecked(tile_vy, pos));
            slot += 1;
            mdx += 1;
        }
        mdy += 1;
    }

    let med_x = median9(med_vx_arr);
    let med_y = median9(med_vy_arr);

    let mut sum_vx = 0.0_f32;
    let mut sum_vy = 0.0_f32;
    let mut sum_w = 0.0_f32;

    let mut dy = -2_i32;
    while dy <= 2 {
        let row = (cy as i32 + dy) as u32 * PADDED_SIDE;
        let dy_sq = (dy * dy) as f32;
        let mut dx = -2_i32;
        while dx <= 2 {
            let pos = row + (cx as i32 + dx) as u32;
            let nvx = read_unchecked(tile_vx, pos);
            let nvy = read_unchecked(tile_vy, pos);
            let outlier_dist = (nvx - med_x).abs() + (nvy - med_y).abs();
            if outlier_dist <= 2.0 {
                let nluma = read_unchecked(tile_luma, pos);
                let ncensus = read_unchecked(tile_census, pos);
                let nic = read_unchecked(tile_ic, pos);

                let dluma = nluma - center_luma;
                let spatial = (dx * dx) as f32 + dy_sq;
                let c_dist = ternary_census_dist(center_census, ncensus) as f32;
                let mut weight = fexp(
                    -spatial * INV_TWO_SIGMA_S_SQ
                        - dluma * dluma * INV_TWO_SIGMA_R_SQ
                        - c_dist * (1.0 / 12.0),
                );
                if center_ic < 0.5 && nic > 0.5 {
                    weight *= 4.0;
                }

                sum_vx += weight * nvx;
                sum_vy += weight * nvy;
                sum_w += weight;
            }
            dx += 1;
        }
        dy += 1;
    }

    let (out_x, out_y) = if sum_w > 1.0e-6 {
        (sum_vx / sum_w, sum_vy / sum_w)
    } else {
        (med_x, med_y)
    };

    let out_idx = push.flow_base_words + (by * push.l1_width + bx) * 2;
    if dir == 0 {
        write_unchecked(out_flow_fwd, out_idx, out_x);
        write_unchecked(out_flow_fwd, out_idx + 1, out_y);
    } else {
        write_unchecked(out_flow_bwd, out_idx, out_x);
        write_unchecked(out_flow_bwd, out_idx + 1, out_y);
    }
}
