use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{active_trit_count, sample_sigma_median5};
use crate::helpers::{
    clamp_fast,
    ffloor,
    fsqrt,
    plane_broadcast,
    plane_sum,
    plane_sum_u32,
    read_unchecked,
    sclamp,
    sync_cube,
    sync_plane,
    to_i32_fast,
    unroll,
    write_unchecked,
};
#[cfg(target_arch = "spirv")]
use crate::helpers::{fmax, to_u32_fast, uclamp};

/// Threads per workgroup for exact baseline `flow_ic_subpixel` (4 pixels of the 16x16 window per thread).
const IC_THREADS: usize = 64;

/// Shared reduction scratch length for fused 3-component 64-lane reductions (`3 * 64`).
const IC_RED_LEN: usize = IC_THREADS * 3;

/// Template tile side length covering the 16x16 window plus a 1-pixel gradient halo.
const PREV_TILE_SIDE: u32 = 18;

/// Element count of the 18x18 template shared tile (`324` floats).
const PREV_TILE_LEN: u32 = PREV_TILE_SIDE * PREV_TILE_SIDE;

/// Target tile side length covering the 16x16 window plus `base_v +- 1` bilinear footprint.
const CURR_TILE_SIDE: u32 = 19;

/// Element count of the 19x19 target shared tile (`361` floats = `1,444 B` per block).
const CURR_TILE_LEN: u32 = CURR_TILE_SIDE * CURR_TILE_SIDE;

/// Maximum valid coordinate index inside the 19x19 target tile.
const CURR_TILE_MAX: u32 = CURR_TILE_SIDE - 1;

/// Push constants for `flow_ic_subpixel` and its subgroup variants.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct IcSubpixelPush {
    pub width: u32,
    pub height: u32,
    pub l1_width: u32,
    pub l1_height: u32,
    pub dir_stride_words: u32,
    pub ic_iters: u32,
    pub ic_min_active_trits: u32,
    pub ic_beta: f32,
}

/// Workgroup sum reduction over 64 threads using shared memory (subgroup-size independent).
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn reduce_sum_64_x1(local_idx: u32, value: f32, scratch: &mut [f32; IC_RED_LEN]) -> f32 {
    write_unchecked(scratch, local_idx, value);
    sync_cube();

    let mut stride = 32_u32;
    while stride > 0 {
        if local_idx < stride {
            let sum = read_unchecked(scratch, local_idx) + read_unchecked(scratch, local_idx + stride);
            write_unchecked(scratch, local_idx, sum);
        }
        sync_cube();
        stride >>= 1;
    }

    let total = read_unchecked(scratch, 0);
    sync_cube();

    total
}

/// Fused 2-component workgroup sum reduction over 64 threads with identical per-component tree order.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn reduce_sum_64_x2(local_idx: u32, v0: f32, v1: f32, scratch: &mut [f32; IC_RED_LEN]) -> (f32, f32) {
    let base1 = IC_THREADS as u32;
    write_unchecked(scratch, local_idx, v0);
    write_unchecked(scratch, base1 + local_idx, v1);
    sync_cube();

    let mut stride = 32_u32;
    while stride > 0 {
        if local_idx < stride {
            let sum0 = read_unchecked(scratch, local_idx) + read_unchecked(scratch, local_idx + stride);
            let sum1 = read_unchecked(scratch, base1 + local_idx)
                + read_unchecked(scratch, base1 + local_idx + stride);
            write_unchecked(scratch, local_idx, sum0);
            write_unchecked(scratch, base1 + local_idx, sum1);
        }
        sync_cube();
        stride >>= 1;
    }

    let total0 = read_unchecked(scratch, 0);
    let total1 = read_unchecked(scratch, base1);
    sync_cube();

    (total0, total1)
}

/// Fused 3-component workgroup sum reduction over 64 threads with identical per-component tree order.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn reduce_sum_64_x3(
    local_idx: u32,
    v0: f32,
    v1: f32,
    v2: f32,
    scratch: &mut [f32; IC_RED_LEN],
) -> (f32, f32, f32) {
    let base1 = IC_THREADS as u32;
    let base2 = (IC_THREADS * 2) as u32;
    write_unchecked(scratch, local_idx, v0);
    write_unchecked(scratch, base1 + local_idx, v1);
    write_unchecked(scratch, base2 + local_idx, v2);
    sync_cube();

    let mut stride = 32_u32;
    while stride > 0 {
        if local_idx < stride {
            let sum0 = read_unchecked(scratch, local_idx) + read_unchecked(scratch, local_idx + stride);
            let sum1 = read_unchecked(scratch, base1 + local_idx)
                + read_unchecked(scratch, base1 + local_idx + stride);
            let sum2 = read_unchecked(scratch, base2 + local_idx)
                + read_unchecked(scratch, base2 + local_idx + stride);
            write_unchecked(scratch, local_idx, sum0);
            write_unchecked(scratch, base1 + local_idx, sum1);
            write_unchecked(scratch, base2 + local_idx, sum2);
        }
        sync_cube();
        stride >>= 1;
    }

    let total0 = read_unchecked(scratch, 0);
    let total1 = read_unchecked(scratch, base1);
    let total2 = read_unchecked(scratch, base2);
    sync_cube();

    (total0, total1, total2)
}

/// Cooperatively loads the 18x18 template `L0` tile anchored at `(origin_x - 1, origin_y - 1)`.
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative tile loader takes tile buffer, plane buffers, and anchor coordinates"
)]
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn load_prev_tile<const TILE_WORDS: usize>(
    tile: &mut [f32; TILE_WORDS],
    tile_base_offset: u32,
    lane: u32,
    lane_stride: u32,
    prev_l0: &[f32],
    curr_l0: &[f32],
    dir: u32,
    width: u32,
    max_x: i32,
    max_y: i32,
    origin_x: i32,
    origin_y: i32,
) {
    let tile_origin_x = origin_x - 1;
    let tile_origin_y = origin_y - 1;
    let mut idx = lane;
    while idx < PREV_TILE_LEN {
        let ty = idx / PREV_TILE_SIDE;
        let tx = idx - ty * PREV_TILE_SIDE;
        let sx = sclamp(tile_origin_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(tile_origin_y + ty as i32, 0, max_y) as u32;
        let val = if dir == 0 {
            read_unchecked(prev_l0, sy * width + sx)
        } else {
            read_unchecked(curr_l0, sy * width + sx)
        };
        write_unchecked(tile, tile_base_offset + idx, val);
        idx += lane_stride;
    }
}

/// Cooperatively loads the 19x19 target `L0` tile anchored at `(origin_x + ivx - 1, origin_y + ivy - 1)`.
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative tile loader takes tile buffer, plane buffers, and anchor coordinates"
)]
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn load_curr_tile<const TILE_WORDS: usize>(
    tile: &mut [f32; TILE_WORDS],
    tile_base_offset: u32,
    lane: u32,
    lane_stride: u32,
    prev_l0: &[f32],
    curr_l0: &[f32],
    dir: u32,
    width: u32,
    max_x: i32,
    max_y: i32,
    tile_origin_x: i32,
    tile_origin_y: i32,
) {
    let mut idx = lane;
    while idx < CURR_TILE_LEN {
        let ty = idx / CURR_TILE_SIDE;
        let tx = idx - ty * CURR_TILE_SIDE;
        let sx = sclamp(tile_origin_x + tx as i32, 0, max_x) as u32;
        let sy = sclamp(tile_origin_y + ty as i32, 0, max_y) as u32;
        let val = if dir == 0 {
            read_unchecked(curr_l0, sy * width + sx)
        } else {
            read_unchecked(prev_l0, sy * width + sx)
        };
        write_unchecked(tile, tile_base_offset + idx, val);
        idx += lane_stride;
    }
}

/// Bilinearly samples the 19x19 target shared tile at `(1 + ux + dx_rel, 1 + uy + dy_rel)`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn sample_curr_tile<const TILE_WORDS: usize>(
    tile: &[f32; TILE_WORDS],
    tile_base_offset: u32,
    ux: u32,
    uy: u32,
    dx_rel: f32,
    dy_rel: f32,
) -> f32 {
    let rel_x = (1 + ux) as f32 + dx_rel;
    let rel_y = (1 + uy) as f32 + dy_rel;

    let floor_x = ffloor(rel_x);
    let floor_y = ffloor(rel_y);
    let lx0 = uclamp(to_u32_fast(fmax(floor_x, 0.0)), 0, CURR_TILE_MAX);
    let ly0 = uclamp(to_u32_fast(fmax(floor_y, 0.0)), 0, CURR_TILE_MAX);
    let lx1 = if lx0 < CURR_TILE_MAX {
        lx0 + 1
    } else {
        CURR_TILE_MAX
    };
    let ly1 = if ly0 < CURR_TILE_MAX {
        ly0 + 1
    } else {
        CURR_TILE_MAX
    };

    let frac_x = clamp_fast(rel_x - floor_x, 0.0, 1.0);
    let frac_y = clamp_fast(rel_y - floor_y, 0.0, 1.0);

    let row0 = tile_base_offset + ly0 * CURR_TILE_SIDE;
    let row1 = tile_base_offset + ly1 * CURR_TILE_SIDE;
    let top_left = read_unchecked(tile, row0 + lx0);
    let top_right = read_unchecked(tile, row0 + lx1);
    let bottom_left = read_unchecked(tile, row1 + lx0);
    let bottom_right = read_unchecked(tile, row1 + lx1);

    let top = top_left + (top_right - top_left) * frac_x;
    let bottom = bottom_left + (bottom_right - bottom_left) * frac_x;

    top + (bottom - top) * frac_y
}

/// Structure-gated 16x16 mean-removed Inverse Compositional Gauss-Newton sub-pixel refinement on `L0`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and workgroup scratch"
)]
#[spirv(compute(threads(64, 1, 1)))]
pub fn flow_ic_subpixel(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &IcSubpixelPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_l0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] curr_l0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] curr_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] in_flows: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_flows: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out_ic_active: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; CURR_TILE_LEN as usize],
    #[spirv(workgroup)] red: &mut [f32; IC_RED_LEN],
    #[spirv(workgroup)] gate: &mut [u32; 1],
) {
    let bx = group.x;
    let by = group.y;
    if bx >= push.l1_width || by >= push.l1_height {
        return;
    }

    let dir = group.z;
    let l1_blocks = push.l1_width * push.l1_height;
    let block_idx = by * push.l1_width + bx;
    let flow_idx = dir * push.dir_stride_words + block_idx * 3;
    let active_idx = dir * l1_blocks + block_idx;

    if local_idx == 0 {
        let l1_max_x = push.l1_width as i32 - 1;
        let l1_max_y = push.l1_height as i32 - 1;
        let mut active_trits = 0_u32;
        let mut ny = -1_i32;
        while ny <= 1 {
            let cy = sclamp(by as i32 + ny, 0, l1_max_y) as u32;
            let row = cy * push.l1_width;
            let mut nx = -1_i32;
            while nx <= 1 {
                let cx = sclamp(bx as i32 + nx, 0, l1_max_x) as u32;
                let census = if dir == 0 {
                    read_unchecked(prev_census, row + cx)
                } else {
                    read_unchecked(curr_census, row + cx)
                };
                active_trits += active_trit_count(census);
                nx += 1;
            }
            ny += 1;
        }
        write_unchecked(gate, 0, u32::from(active_trits >= push.ic_min_active_trits));
    }
    sync_cube();

    let base_vx = read_unchecked(in_flows, flow_idx);
    let base_vy = read_unchecked(in_flows, flow_idx + 1);
    let prev_cost = read_unchecked(in_flows, flow_idx + 2);

    if read_unchecked(gate, 0) == 0 {
        if local_idx == 0 {
            write_unchecked(out_flows, flow_idx, base_vx);
            write_unchecked(out_flows, flow_idx + 1, base_vy);
            write_unchecked(out_flows, flow_idx + 2, prev_cost);
            write_unchecked(out_ic_active, active_idx, 0.0);
        }

        return;
    }

    let origin_x = (bx * 4) as i32 - 6;
    let origin_y = (by * 4) as i32 - 6;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;

    load_prev_tile(
        tile,
        0,
        local_idx,
        IC_THREADS as u32,
        prev_l0,
        curr_l0,
        dir,
        push.width,
        max_x,
        max_y,
        origin_x,
        origin_y,
    );
    sync_cube();

    let mut t_vals = [0.0_f32; 4];
    let mut gx_vals = [0.0_f32; 4];
    let mut gy_vals = [0.0_f32; 4];
    let mut t_sum = 0.0_f32;

    let mut k = 0_u32;
    while k < 4 {
        let p = local_idx + k * 64;
        let tx = (p & 15) + 1;
        let ty = (p >> 4) + 1;
        let row = ty * PREV_TILE_SIDE;
        let center = read_unchecked(tile, row + tx);
        let left = read_unchecked(tile, row + tx - 1);
        let right = read_unchecked(tile, row + tx + 1);
        let up = read_unchecked(tile, row - PREV_TILE_SIDE + tx);
        let down = read_unchecked(tile, row + PREV_TILE_SIDE + tx);

        write_unchecked(&mut t_vals, k, center);
        write_unchecked(&mut gx_vals, k, 0.5 * (right - left));
        write_unchecked(&mut gy_vals, k, 0.5 * (down - up));
        t_sum += center;
        k += 1;
    }

    let mean_t = reduce_sum_64_x1(local_idx, t_sum, red) * (1.0 / 256.0);
    let mut h00_part = 0.0_f32;
    let mut h01_part = 0.0_f32;
    let mut h11_part = 0.0_f32;

    let mut k2 = 0_u32;
    while k2 < 4 {
        let demeaned = read_unchecked(&t_vals, k2) - mean_t;
        write_unchecked(&mut t_vals, k2, demeaned);
        let gx = read_unchecked(&gx_vals, k2);
        let gy = read_unchecked(&gy_vals, k2);
        h00_part += gx * gx;
        h01_part += gx * gy;
        h11_part += gy * gy;
        k2 += 1;
    }

    let (h00, h01, h11) = reduce_sum_64_x3(local_idx, h00_part, h01_part, h11_part, red);

    let sigma_l1 = if dir == 0 {
        sample_sigma_median5(prev_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
    } else {
        sample_sigma_median5(curr_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
    };
    let eps_noise = 384.0 * sigma_l1 * sigma_l1 + 1.0e-6;
    let trace = h00 + h11;
    let reg = eps_noise + push.ic_beta * trace;

    let diff = h00 - h11;
    let disc = fsqrt(diff * diff + 4.0 * h01 * h01);
    let l_max = 0.5 * (trace + disc);
    let l_min = 0.5 * (trace - disc);
    let is_1d = l_min < 0.05 * l_max;

    let (eig_x, eig_y) = principal_eigenvector_2x2(h00, h01, h11, l_max);

    let ivx = to_i32_fast(ffloor(base_vx));
    let ivy = to_i32_fast(ffloor(base_vy));
    load_curr_tile(
        tile,
        0,
        local_idx,
        IC_THREADS as u32,
        prev_l0,
        curr_l0,
        dir,
        push.width,
        max_x,
        max_y,
        origin_x + ivx - 1,
        origin_y + ivy - 1,
    );
    sync_cube();

    let mut vx = base_vx;
    let mut vy = base_vy;
    let mut iter = 0_u32;
    while iter < push.ic_iters {
        let dx_rel = vx - ivx as f32;
        let dy_rel = vy - ivy as f32;
        let mut w_vals = [0.0_f32; 4];
        let mut w_sum = 0.0_f32;
        let mut j = 0_u32;
        while j < 4 {
            let p = local_idx + j * 64;
            let ux = p & 15;
            let uy = p >> 4;
            let w_val = sample_curr_tile(tile, 0, ux, uy, dx_rel, dy_rel);
            write_unchecked(&mut w_vals, j, w_val);
            w_sum += w_val;
            j += 1;
        }

        let mean_w = reduce_sum_64_x1(local_idx, w_sum, red) * (1.0 / 256.0);
        let mut bx_part = 0.0_f32;
        let mut by_part = 0.0_f32;
        let mut j2 = 0_u32;
        while j2 < 4 {
            let res = (read_unchecked(&w_vals, j2) - mean_w) - read_unchecked(&t_vals, j2);
            bx_part += res * read_unchecked(&gx_vals, j2);
            by_part += res * read_unchecked(&gy_vals, j2);
            j2 += 1;
        }

        let (rhs_x, rhs_y) = reduce_sum_64_x2(local_idx, bx_part, by_part, red);

        let (dvx, dvy) = solve_ic_step(h00, h01, h11, reg, l_max, is_1d, eig_x, eig_y, rhs_x, rhs_y);

        vx = clamp_fast(vx + dvx, base_vx - 1.0, base_vx + 1.0);
        vy = clamp_fast(vy + dvy, base_vy - 1.0, base_vy + 1.0);
        iter += 1;
    }

    if local_idx == 0 {
        let out_vx = shrink_ic_flow(base_vx, vx, sigma_l1, h00, reg);
        let out_vy = shrink_ic_flow(base_vy, vy, sigma_l1, h11, reg);
        write_unchecked(out_flows, flow_idx, out_vx);
        write_unchecked(out_flows, flow_idx + 1, out_vy);
        write_unchecked(out_flows, flow_idx + 2, prev_cost);
        write_unchecked(out_ic_active, active_idx, 1.0);
    }
}

/// Defines a subgroup-cooperative `flow_ic_subpixel` entry point with zero workgroup barriers.
macro_rules! define_ic_subpixel_subgroup {
    (
        $fn_name:ident,
        threads = $threads:literal,
        width = $sub_w:literal,
        blocks = $blocks:literal,
        pixels = $pixels:literal,
        tile_words = $tile_words:literal
    ) => {
        /// Subgroup-cooperative 16x16 Inverse Compositional sub-pixel refinement on `L0`.
        #[expect(
            clippy::too_many_arguments,
            reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and workgroup scratch"
        )]
        #[spirv(compute(threads($threads, 1, 1)))]
        pub fn $fn_name(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(subgroup_id)] sub_id: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] push: &IcSubpixelPush,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_l0: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] curr_l0: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev_census: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev_sigma: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] curr_sigma: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] in_flows: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_flows: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out_ic_active: &mut [f32],
            #[spirv(workgroup)] tile: &mut [f32; $tile_words],
        ) {
            let bx = group.x * $blocks + sub_id;
            let by = group.y;
            if bx >= push.l1_width || by >= push.l1_height {
                return;
            }

            let dir = group.z;
            let l1_blocks = push.l1_width * push.l1_height;
            let block_idx = by * push.l1_width + bx;
            let flow_idx = dir * push.dir_stride_words + block_idx * 3;
            let active_idx = dir * l1_blocks + block_idx;

            let local_trits = if lane < 9 {
                let l1_max_x = push.l1_width as i32 - 1;
                let l1_max_y = push.l1_height as i32 - 1;
                let ny = (lane / 3) as i32 - 1;
                let nx = (lane % 3) as i32 - 1;
                let cx = sclamp(bx as i32 + nx, 0, l1_max_x) as u32;
                let cy = sclamp(by as i32 + ny, 0, l1_max_y) as u32;
                let census = if dir == 0 {
                    read_unchecked(prev_census, cy * push.l1_width + cx)
                } else {
                    read_unchecked(curr_census, cy * push.l1_width + cx)
                };
                active_trit_count(census)
            } else {
                0_u32
            };
            let active_trits = plane_sum_u32(local_trits);

            let base_vx = read_unchecked(in_flows, flow_idx);
            let base_vy = read_unchecked(in_flows, flow_idx + 1);

            if active_trits < push.ic_min_active_trits {
                if lane == 0 {
                    let prev_cost = read_unchecked(in_flows, flow_idx + 2);
                    write_unchecked(out_flows, flow_idx, base_vx);
                    write_unchecked(out_flows, flow_idx + 1, base_vy);
                    write_unchecked(out_flows, flow_idx + 2, prev_cost);
                    write_unchecked(out_ic_active, active_idx, 0.0);
                }

                return;
            }

            let origin_x = (bx * 4) as i32 - 6;
            let origin_y = (by * 4) as i32 - 6;
            let max_x = push.width as i32 - 1;
            let max_y = push.height as i32 - 1;
            let tile_base_offset = sub_id * CURR_TILE_LEN;

            load_prev_tile(
                tile,
                tile_base_offset,
                lane,
                $sub_w,
                prev_l0,
                curr_l0,
                dir,
                push.width,
                max_x,
                max_y,
                origin_x,
                origin_y,
            );
            sync_plane();

            let mut t_vals = [0.0_f32; $pixels];
            let mut gx_vals = [0.0_f32; $pixels];
            let mut gy_vals = [0.0_f32; $pixels];
            let mut t_sum = 0.0_f32;

            unroll!(K in 0..$pixels => {
                let p = lane + K * $sub_w;
                let tx = (p & 15) + 1;
                let ty = (p >> 4) + 1;
                let row = tile_base_offset + ty * PREV_TILE_SIDE;
                let center = read_unchecked(tile, row + tx);
                let left = read_unchecked(tile, row + tx - 1);
                let right = read_unchecked(tile, row + tx + 1);
                let up = read_unchecked(tile, row - PREV_TILE_SIDE + tx);
                let down = read_unchecked(tile, row + PREV_TILE_SIDE + tx);

                t_vals[K as usize] = center;
                gx_vals[K as usize] = 0.5 * (right - left);
                gy_vals[K as usize] = 0.5 * (down - up);
                t_sum += center;
            });

            let mean_t = plane_sum(t_sum) * (1.0 / 256.0);
            let mut h00_part = 0.0_f32;
            let mut h01_part = 0.0_f32;
            let mut h11_part = 0.0_f32;
            let mut gx_sum_part = 0.0_f32;
            let mut gy_sum_part = 0.0_f32;

            unroll!(K in 0..$pixels => {
                t_vals[K as usize] -= mean_t;
                let gx = gx_vals[K as usize];
                let gy = gy_vals[K as usize];
                h00_part += gx * gx;
                h01_part += gx * gy;
                h11_part += gy * gy;
                gx_sum_part += gx;
                gy_sum_part += gy;
            });

            let h00 = plane_sum(h00_part);
            let h01 = plane_sum(h01_part);
            let h11 = plane_sum(h11_part);
            let gx_sum = plane_sum(gx_sum_part);
            let gy_sum = plane_sum(gy_sum_part);

            let mut sigma_l1 = 0.0_f32;
            let mut reg = 0.0_f32;
            let mut l_max = 0.0_f32;
            let mut is_1d = false;
            let mut eig_x = 0.0_f32;
            let mut eig_y = 0.0_f32;

            if lane == 0 {
                sigma_l1 = if dir == 0 {
                    sample_sigma_median5(prev_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
                } else {
                    sample_sigma_median5(curr_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
                };
                let eps_noise = 384.0 * sigma_l1 * sigma_l1 + 1.0e-6;
                let trace = h00 + h11;
                reg = eps_noise + push.ic_beta * trace;

                let diff = h00 - h11;
                let disc = fsqrt(diff * diff + 4.0 * h01 * h01);
                l_max = 0.5 * (trace + disc);
                let l_min = 0.5 * (trace - disc);
                is_1d = l_min < 0.05 * l_max;
                (eig_x, eig_y) = principal_eigenvector_2x2(h00, h01, h11, l_max);
            }

            // WAR barrier: `plane_sum` has no workgroup-memory barrier semantics, so wait for all
            // lanes to finish reading `prev_l0` from `tile` before overwriting it with `curr_l0`.
            sync_plane();

            let ivx = to_i32_fast(ffloor(base_vx));
            let ivy = to_i32_fast(ffloor(base_vy));
            load_curr_tile(
                tile,
                tile_base_offset,
                lane,
                $sub_w,
                prev_l0,
                curr_l0,
                dir,
                push.width,
                max_x,
                max_y,
                origin_x + ivx - 1,
                origin_y + ivy - 1,
            );
            sync_plane();

            let mut vx = base_vx;
            let mut vy = base_vy;
            let mut iter = 0_u32;
            while iter < push.ic_iters {
                let dx_rel = vx - ivx as f32;
                let dy_rel = vy - ivy as f32;
                let mut dw_sum = 0.0_f32;
                let mut raw_bx = 0.0_f32;
                let mut raw_by = 0.0_f32;

                unroll!(K in 0..$pixels => {
                    let p = lane + K * $sub_w;
                    let ux = p & 15;
                    let uy = p >> 4;
                    let warped = sample_curr_tile(tile, tile_base_offset, ux, uy, dx_rel, dy_rel);
                    let delta_w = warped - mean_t;
                    let res = delta_w - t_vals[K as usize];
                    dw_sum += delta_w;
                    raw_bx += res * gx_vals[K as usize];
                    raw_by += res * gy_vals[K as usize];
                });

                let delta_mean_w = plane_sum(dw_sum) * (1.0 / 256.0);
                let rhs_x = plane_sum(raw_bx) - delta_mean_w * gx_sum;
                let rhs_y = plane_sum(raw_by) - delta_mean_w * gy_sum;

                if lane == 0 {
                    let (dvx, dvy) =
                        solve_ic_step(h00, h01, h11, reg, l_max, is_1d, eig_x, eig_y, rhs_x, rhs_y);
                    vx = clamp_fast(vx + dvx, base_vx - 1.0, base_vx + 1.0);
                    vy = clamp_fast(vy + dvy, base_vy - 1.0, base_vy + 1.0);
                }

                vx = plane_broadcast(vx, 0);
                vy = plane_broadcast(vy, 0);
                iter += 1;
            }

            if lane == 0 {
                let out_vx = shrink_ic_flow(base_vx, vx, sigma_l1, h00, reg);
                let out_vy = shrink_ic_flow(base_vy, vy, sigma_l1, h11, reg);
                let prev_cost = read_unchecked(in_flows, flow_idx + 2);
                write_unchecked(out_flows, flow_idx, out_vx);
                write_unchecked(out_flows, flow_idx + 1, out_vy);
                write_unchecked(out_flows, flow_idx + 2, prev_cost);
                write_unchecked(out_ic_active, active_idx, 1.0);
            }
        }
    };
}

define_ic_subpixel_subgroup!(
    flow_ic_subpixel_sub32_b4,
    threads = 128,
    width = 32,
    blocks = 4,
    pixels = 8,
    tile_words = 1444
);
define_ic_subpixel_subgroup!(
    flow_ic_subpixel_sub32_b8,
    threads = 256,
    width = 32,
    blocks = 8,
    pixels = 8,
    tile_words = 2888
);
define_ic_subpixel_subgroup!(
    flow_ic_subpixel_sub16_b8,
    threads = 128,
    width = 16,
    blocks = 8,
    pixels = 16,
    tile_words = 2888
);
define_ic_subpixel_subgroup!(
    flow_ic_subpixel_sub16_b16,
    threads = 256,
    width = 16,
    blocks = 16,
    pixels = 16,
    tile_words = 5776
);

/// Computes the unit principal eigenvector of a 2x2 symmetric Hessian matrix.
#[inline(always)]
fn principal_eigenvector_2x2(h00: f32, h01: f32, h11: f32, l_max: f32) -> (f32, f32) {
    if h00 >= h11 {
        let vx = l_max - h11;
        let vy = h01;
        let norm = fsqrt(vx * vx + vy * vy);
        if norm > 1.0e-7 {
            return (vx / norm, vy / norm);
        }

        return (1.0, 0.0);
    }

    let vx = h01;
    let vy = l_max - h00;
    let norm = fsqrt(vx * vx + vy * vy);
    if norm > 1.0e-7 {
        return (vx / norm, vy / norm);
    }

    (0.0, 1.0)
}

/// Solves one regularized inverse-compositional update step `(dvx, dvy)`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a scalar Hessian entry, eigenvector, or right-hand-side component"
)]
#[inline(always)]
fn solve_ic_step(
    h00: f32,
    h01: f32,
    h11: f32,
    reg: f32,
    l_max: f32,
    is_1d: bool,
    eig_x: f32,
    eig_y: f32,
    rhs_x: f32,
    rhs_y: f32,
) -> (f32, f32) {
    if l_max <= 1.0e-7 {
        return (0.0, 0.0);
    }

    if is_1d {
        let proj = -(rhs_x * eig_x + rhs_y * eig_y) / (l_max + reg);
        return (proj * eig_x, proj * eig_y);
    }

    let a00 = h00 + reg;
    let a11 = h11 + reg;
    let det = a00 * a11 - h01 * h01;
    if det <= 1.0e-12 {
        return (0.0, 0.0);
    }

    let inv_det = 1.0 / det;
    (
        -(a11 * rhs_x - h01 * rhs_y) * inv_det,
        -(-h01 * rhs_x + a00 * rhs_y) * inv_det,
    )
}

/// Applies non-negative Garrote shrinkage to a noisy IC sub-pixel update using a Cramér-Rao floor.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn shrink_ic_flow(base: f32, refined: f32, sigma_l1: f32, h_diag: f32, reg: f32) -> f32 {
    let excess_sigma = fmax(sigma_l1 - 0.0035, 0.0);
    if excess_sigma == 0.0 {
        return refined;
    }

    let thresh = 4.5 * excess_sigma / fsqrt(h_diag + reg);
    let delta = refined - base;
    if delta.abs() <= thresh {
        base
    } else {
        base + (delta - (thresh * thresh) / delta)
    }
}
