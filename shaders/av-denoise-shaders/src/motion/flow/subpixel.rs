use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{active_trit_count, bilinear_sample_f32, sample_sigma_median5};
use crate::helpers::{clamp_fast, fsqrt, read_unchecked, sclamp, sync_cube, write_unchecked};

/// Threads per workgroup for `flow_ic_subpixel` (4 pixels of the 16x16 window per thread).
const IC_THREADS: usize = 64;

/// Push constants for `flow_ic_subpixel`.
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
fn reduce_sum_64(local_idx: u32, value: f32, scratch: &mut [f32; IC_THREADS]) -> f32 {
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
    #[spirv(workgroup)] red: &mut [f32; IC_THREADS],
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

    let mut t_vals = [0.0_f32; 4];
    let mut gx_vals = [0.0_f32; 4];
    let mut gy_vals = [0.0_f32; 4];
    let mut t_sum = 0.0_f32;

    let mut k = 0_u32;
    while k < 4 {
        let p = local_idx + k * 64;
        let ux = (p & 15) as i32;
        let uy = (p >> 4) as i32;
        let sx = sclamp(origin_x + ux, 0, max_x) as u32;
        let sy = sclamp(origin_y + uy, 0, max_y) as u32;
        let xm = sclamp(origin_x + ux - 1, 0, max_x) as u32;
        let xp = sclamp(origin_x + ux + 1, 0, max_x) as u32;
        let ym = sclamp(origin_y + uy - 1, 0, max_y) as u32;
        let yp = sclamp(origin_y + uy + 1, 0, max_y) as u32;

        let (center, left, right, up, down) = if dir == 0 {
            (
                read_unchecked(prev_l0, sy * push.width + sx),
                read_unchecked(prev_l0, sy * push.width + xm),
                read_unchecked(prev_l0, sy * push.width + xp),
                read_unchecked(prev_l0, ym * push.width + sx),
                read_unchecked(prev_l0, yp * push.width + sx),
            )
        } else {
            (
                read_unchecked(curr_l0, sy * push.width + sx),
                read_unchecked(curr_l0, sy * push.width + xm),
                read_unchecked(curr_l0, sy * push.width + xp),
                read_unchecked(curr_l0, ym * push.width + sx),
                read_unchecked(curr_l0, yp * push.width + sx),
            )
        };

        write_unchecked(&mut t_vals, k, center);
        write_unchecked(&mut gx_vals, k, 0.5 * (right - left));
        write_unchecked(&mut gy_vals, k, 0.5 * (down - up));
        t_sum += center;
        k += 1;
    }

    let mean_t = reduce_sum_64(local_idx, t_sum, red) * (1.0 / 256.0);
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

    let h00 = reduce_sum_64(local_idx, h00_part, red);
    let h01 = reduce_sum_64(local_idx, h01_part, red);
    let h11 = reduce_sum_64(local_idx, h11_part, red);

    let sigma_l1 = if dir == 0 {
        sample_sigma_median5(prev_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
    } else {
        sample_sigma_median5(curr_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
    };
    let eps_noise = 64.0 * sigma_l1 * sigma_l1 + 1.0e-6;
    let trace = h00 + h11;
    let reg = eps_noise + push.ic_beta * trace;

    let diff = h00 - h11;
    let disc = fsqrt(diff * diff + 4.0 * h01 * h01);
    let l_max = 0.5 * (trace + disc);
    let l_min = 0.5 * (trace - disc);
    let is_1d = l_min < 0.05 * l_max;

    let (eig_x, eig_y) = principal_eigenvector_2x2(h00, h01, h11, l_max);

    let mut vx = base_vx;
    let mut vy = base_vy;
    let mut iter = 0_u32;
    while iter < push.ic_iters {
        let mut w_vals = [0.0_f32; 4];
        let mut w_sum = 0.0_f32;
        let mut j = 0_u32;
        while j < 4 {
            let p = local_idx + j * 64;
            let ux = (p & 15) as f32;
            let uy = (p >> 4) as f32;
            let sample_x = origin_x as f32 + ux + vx;
            let sample_y = origin_y as f32 + uy + vy;
            let w_val = if dir == 0 {
                bilinear_sample_f32(curr_l0, 0, push.width, push.height, sample_x, sample_y)
            } else {
                bilinear_sample_f32(prev_l0, 0, push.width, push.height, sample_x, sample_y)
            };
            write_unchecked(&mut w_vals, j, w_val);
            w_sum += w_val;
            j += 1;
        }

        let mean_w = reduce_sum_64(local_idx, w_sum, red) * (1.0 / 256.0);
        let mut bx_part = 0.0_f32;
        let mut by_part = 0.0_f32;
        let mut j2 = 0_u32;
        while j2 < 4 {
            let res = (read_unchecked(&w_vals, j2) - mean_w) - read_unchecked(&t_vals, j2);
            bx_part += res * read_unchecked(&gx_vals, j2);
            by_part += res * read_unchecked(&gy_vals, j2);
            j2 += 1;
        }

        let rhs_x = reduce_sum_64(local_idx, bx_part, red);
        let rhs_y = reduce_sum_64(local_idx, by_part, red);

        let (dvx, dvy) = solve_ic_step(h00, h01, h11, reg, l_max, is_1d, eig_x, eig_y, rhs_x, rhs_y);

        vx = clamp_fast(vx + dvx, base_vx - 1.0, base_vx + 1.0);
        vy = clamp_fast(vy + dvy, base_vy - 1.0, base_vy + 1.0);
        iter += 1;
    }

    if local_idx == 0 {
        write_unchecked(out_flows, flow_idx, vx);
        write_unchecked(out_flows, flow_idx + 1, vy);
        write_unchecked(out_flows, flow_idx + 2, prev_cost);
        write_unchecked(out_ic_active, active_idx, 1.0);
    }
}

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
