use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{ternary_census_dist, unpack_chroma_u16x2};
use crate::helpers::{fexp2, median9_f32, read_unchecked, sclamp, sync_cube, unroll, write_unchecked};
#[cfg(target_arch = "spirv")]
use crate::helpers::{fmax, fmin};

/// Workgroup side for `flow_edge_aware_smooth`.
const TILE: u32 = 16;

/// Halo radius for the 5x5 cross-bilateral filter.
const HALO: u32 = 2;

/// Padded shared tile side (`16 + 2 * 2 = 20`).
const PADDED_SIDE: u32 = TILE + 2 * HALO;

/// Padded shared tile element count (`20 * 20 = 400`, 5 tiles = 8,000 B luma / 6 tiles = 9,600 B chroma).
const PADDED_LEN: usize = (PADDED_SIDE * PADDED_SIDE) as usize;

/// `-log2(e) / (2 * sigma_s^2)` with `sigma_s = 1.5`.
const NEG_INV_TWO_SIGMA_S_SQ_LOG2E: f32 = -(1.0 / (2.0 * 1.5 * 1.5)) * core::f32::consts::LOG2_E;

/// `-log2(e) / (2 * sigma_r^2)` with `sigma_r = 0.08` in perceptual luma units.
const NEG_INV_TWO_SIGMA_R_SQ_LOG2E: f32 = -(1.0 / (2.0 * 0.08 * 0.08)) * core::f32::consts::LOG2_E;

/// `-log2(e) / (2 * sigma_c^2)` with `sigma_c = 0.06` in normalized `(Cb, Cr)` units.
const NEG_INV_TWO_SIGMA_C_SQ_LOG2E: f32 = -(1.0 / (2.0 * 0.06 * 0.06)) * core::f32::consts::LOG2_E;

/// `-log2(e) / 12` for Census distance decay.
const NEG_INV_12_LOG2E: f32 = -(1.0 / 12.0) * core::f32::consts::LOG2_E;

/// Squared chroma similarity radius (`0.06^2`) for thin-feature `median9` protection.
const SIMILAR_CHROMA_SQ: f32 = 0.06 * 0.06;

/// Push constants for `flow_edge_aware_smooth` and `flow_edge_aware_smooth_chroma`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct SmoothPush {
    pub l1_width: u32,
    pub l1_height: u32,
    pub dir_stride_words: u32,
    pub flow_base_words: u32,
    pub use_ic_active: u32,
    pub has_chroma: u32,
}

/// Computes the median of `count` (`1..=4`) floats stored in `vals[..count]`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn median_small(vals: &[f32; 4], count: u32) -> f32 {
    let a = read_unchecked(vals, 0);
    if count <= 1 {
        return a;
    }

    let b = read_unchecked(vals, 1);
    if count == 2 {
        return 0.5 * (a + b);
    }

    let c = read_unchecked(vals, 2);
    if count == 3 {
        let lo = fmin(a, b);
        let hi = fmax(a, b);
        return fmax(lo, fmin(hi, c));
    }

    let d = read_unchecked(vals, 3);
    let min_ab = fmin(a, b);
    let max_ab = fmax(a, b);
    let min_cd = fmin(c, d);
    let max_cd = fmax(c, d);
    0.5 * (fmax(min_ab, min_cd) + fmin(max_ab, max_cd))
}

/// Shared Stage 4 5x5 edge-aware cross-bilateral smooth implementation specialized on `HAS_CHROMA`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute kernel implementation receives builtins, push constants, buffers, and shared tiles"
)]
#[inline(always)]
fn flow_edge_aware_smooth_impl<const HAS_CHROMA: bool, const CHROMA_TILE_LEN: usize>(
    group: UVec3,
    local: UVec3,
    local_idx: u32,
    push: &SmoothPush,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    in_flows: &[f32],
    ic_active: &[f32],
    out_flow_fwd: &mut [f32],
    out_flow_bwd: &mut [f32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
    tile_vx: &mut [f32; PADDED_LEN],
    tile_vy: &mut [f32; PADDED_LEN],
    tile_luma: &mut [f32; PADDED_LEN],
    tile_census: &mut [u32; PADDED_LEN],
    tile_ic: &mut [f32; PADDED_LEN],
    tile_chroma: &mut [u32; CHROMA_TILE_LEN],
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
        if HAS_CHROMA {
            let chroma_val = if dir == 0 {
                read_unchecked(prev_chroma, block)
            } else {
                read_unchecked(curr_chroma, block)
            };
            write_unchecked(tile_chroma, load_idx, chroma_val);
        }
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
    let (center_cb, center_cr) = if HAS_CHROMA {
        unpack_chroma_u16x2(read_unchecked(tile_chroma, center_pos))
    } else {
        (0.0, 0.0)
    };

    let mut med_vx_arr = [0.0_f32; 9];
    let mut med_vy_arr = [0.0_f32; 9];
    let mut sim_vx_arr = [0.0_f32; 4];
    let mut sim_vy_arr = [0.0_f32; 4];
    let mut similar_count = 0_u32;

    unroll!(MDY_U in 0..3 => {
        let mdy = MDY_U as i32 - 1;
        let row = (cy as i32 + mdy) as u32 * PADDED_SIDE;
        unroll!(MDX_U in 0..3 => {
            const SLOT: u32 = MDY_U * 3 + MDX_U;
            let mdx = MDX_U as i32 - 1;
            let pos = row + (cx as i32 + mdx) as u32;
            let nvx = read_unchecked(tile_vx, pos);
            let nvy = read_unchecked(tile_vy, pos);
            write_unchecked(&mut med_vx_arr, SLOT, nvx);
            write_unchecked(&mut med_vy_arr, SLOT, nvy);

            let same_luma = (read_unchecked(tile_luma, pos) - center_luma).abs() < 0.08;
            let same_chroma = if HAS_CHROMA {
                let (ncb, ncr) = unpack_chroma_u16x2(read_unchecked(tile_chroma, pos));
                let dcb = ncb - center_cb;
                let dcr = ncr - center_cr;
                dcb * dcb + dcr * dcr < SIMILAR_CHROMA_SQ
            } else {
                true
            };

            if same_luma && same_chroma {
                if similar_count < 4 {
                    write_unchecked(&mut sim_vx_arr, similar_count, nvx);
                    write_unchecked(&mut sim_vy_arr, similar_count, nvy);
                }
                similar_count += 1;
            }
        });
    });

    let (med_x, med_y) = if similar_count >= 5 {
        (median9_f32(med_vx_arr), median9_f32(med_vy_arr))
    } else {
        (
            median_small(&sim_vx_arr, similar_count),
            median_small(&sim_vy_arr, similar_count),
        )
    };

    let mut sum_vx = 0.0_f32;
    let mut sum_vy = 0.0_f32;
    let mut sum_w = 0.0_f32;

    unroll!(DY_U in 0..5 => {
        let dy = DY_U as i32 - 2;
        let row = (cy as i32 + dy) as u32 * PADDED_SIDE;
        let dy_sq = (dy * dy) as f32;
        unroll!(DX_U in 0..5 => {
            let dx = DX_U as i32 - 2;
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
                let chroma_term = if HAS_CHROMA {
                    let (ncb, ncr) = unpack_chroma_u16x2(read_unchecked(tile_chroma, pos));
                    let dcb = ncb - center_cb;
                    let dcr = ncr - center_cr;
                    (dcb * dcb + dcr * dcr) * NEG_INV_TWO_SIGMA_C_SQ_LOG2E
                } else {
                    0.0
                };
                let c_dist = ternary_census_dist(center_census, ncensus) as f32;
                let mut weight = fexp2(
                    spatial * NEG_INV_TWO_SIGMA_S_SQ_LOG2E
                        + dluma * dluma * NEG_INV_TWO_SIGMA_R_SQ_LOG2E
                        + chroma_term
                        + c_dist * NEG_INV_12_LOG2E,
                );
                if center_ic < 0.5 && nic > 0.5 {
                    weight *= 4.0;
                }

                sum_vx += weight * nvx;
                sum_vy += weight * nvy;
                sum_w += weight;
            }
        });
    });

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

/// Stage 4: 5x5 edge-aware cross-bilateral smooth (luma-only, 8 bindings, 5 shared tiles).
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
    let mut dummy_chroma = [0_u32; 1];
    flow_edge_aware_smooth_impl::<false, 1>(
        group,
        local,
        local_idx,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flows,
        ic_active,
        out_flow_fwd,
        out_flow_bwd,
        prev_census,
        curr_census,
        tile_vx,
        tile_vy,
        tile_luma,
        tile_census,
        tile_ic,
        &mut dummy_chroma,
    );
}

/// Stage 4: 5x5 edge-aware cross-bilateral smooth (chroma-assisted, 10 bindings, 6 shared tiles).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and 6 shared tiles"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_edge_aware_smooth_chroma(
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] curr_chroma: &[u32],
    #[spirv(workgroup)] tile_vx: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] tile_vy: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] tile_luma: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] tile_census: &mut [u32; PADDED_LEN],
    #[spirv(workgroup)] tile_ic: &mut [f32; PADDED_LEN],
    #[spirv(workgroup)] tile_chroma: &mut [u32; PADDED_LEN],
) {
    flow_edge_aware_smooth_impl::<true, PADDED_LEN>(
        group,
        local,
        local_idx,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flows,
        ic_active,
        out_flow_fwd,
        out_flow_bwd,
        prev_chroma,
        curr_chroma,
        tile_vx,
        tile_vy,
        tile_luma,
        tile_census,
        tile_ic,
        tile_chroma,
    );
}
