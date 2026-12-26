use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::pm_init::eval_patch_cost_global;
use super::{hash_u32, sample_sigma_median5};
#[cfg(target_arch = "spirv")]
use crate::helpers::fmin;
use crate::helpers::{fmax, fround, read_unchecked, sclamp, to_i32_fast, write_unchecked};

/// Push constants for `flow_pm_propagate` and `flow_pm_refine`.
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
}

/// Push constants for `flow_pm_l0_int_refine`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PmL0RefinePush {
    pub width: u32,
    pub height: u32,
    pub l1_width: u32,
    pub l1_height: u32,
    pub dir_stride_words: u32,
}

/// Computes the median of 4 floats (average of the two middle values).
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn median4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let min_ab = fmin(a, b);
    let max_ab = fmax(a, b);
    let min_cd = fmin(c, d);
    let max_cd = fmax(c, d);
    let mid_lo = fmax(min_ab, min_cd);
    let mid_hi = fmin(max_ab, max_cd);

    0.5 * (mid_lo + mid_hi)
}

/// Jump-flooding spatial propagation plus opposite-direction cross-check (double-buffered).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_propagate(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &PmStepPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] in_flow: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_flow: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] curr_chroma: &[u32],
) {
    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let dir = global.z;
    let other_dir = 1 - dir;
    let base = dir * push.dir_stride_words;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;
    let step = push.stride as i32;

    let lx = sclamp(px as i32 - step, 0, max_x) as u32;
    let rx = sclamp(px as i32 + step, 0, max_x) as u32;
    let uy = sclamp(py as i32 - step, 0, max_y) as u32;
    let dy = sclamp(py as i32 + step, 0, max_y) as u32;

    let idx_l = base + (py * push.width + lx) * 3;
    let idx_r = base + (py * push.width + rx) * 3;
    let idx_u = base + (uy * push.width + px) * 3;
    let idx_d = base + (dy * push.width + px) * 3;

    let n_vx = [
        read_unchecked(in_flow, idx_l),
        read_unchecked(in_flow, idx_r),
        read_unchecked(in_flow, idx_u),
        read_unchecked(in_flow, idx_d),
    ];
    let n_vy = [
        read_unchecked(in_flow, idx_l + 1),
        read_unchecked(in_flow, idx_r + 1),
        read_unchecked(in_flow, idx_u + 1),
        read_unchecked(in_flow, idx_d + 1),
    ];

    let med_x = median4(n_vx[0], n_vx[1], n_vx[2], n_vx[3]);
    let med_y = median4(n_vy[0], n_vy[1], n_vy[2], n_vy[3]);

    let self_idx = base + (py * push.width + px) * 3;
    let mut best_vx = to_i32_fast(fround(read_unchecked(in_flow, self_idx)));
    let mut best_vy = to_i32_fast(fround(read_unchecked(in_flow, self_idx + 1)));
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

    let mut i = 0_u32;
    while i < 4 {
        let cand_x = to_i32_fast(fround(read_unchecked(&n_vx, i)));
        let cand_y = to_i32_fast(fround(read_unchecked(&n_vy, i)));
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
        i += 1;
    }

    let ox = sclamp(px as i32 + best_vx, 0, max_x) as u32;
    let oy = sclamp(py as i32 + best_vy, 0, max_y) as u32;
    let other_idx = other_dir * push.dir_stride_words + (oy * push.width + ox) * 3;
    let cross_x = -to_i32_fast(fround(read_unchecked(in_flow, other_idx)));
    let cross_y = -to_i32_fast(fround(read_unchecked(in_flow, other_idx + 1)));
    if cross_x != best_vx || cross_y != best_vy {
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
            cross_x,
            cross_y,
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
            best_vx = cross_x;
            best_vy = cross_y;
        }
    }

    write_unchecked(out_flow, self_idx, best_vx as f32);
    write_unchecked(out_flow, self_idx + 1, best_vy as f32);
    write_unchecked(out_flow, self_idx + 2, best_cost);
}

/// Stride-1 propagation plus deterministic local diamond/8-neighbour and optional hash-seeded
/// random perturbations.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_refine(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &PmStepPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] in_flow: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_flow: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] curr_chroma: &[u32],
) {
    let px = global.x;
    let py = global.y;
    if px >= push.width || py >= push.height {
        return;
    }

    let dir = global.z;
    let base = dir * push.dir_stride_words;
    let max_x = push.width as i32 - 1;
    let max_y = push.height as i32 - 1;

    let lx = sclamp(px as i32 - 1, 0, max_x) as u32;
    let rx = sclamp(px as i32 + 1, 0, max_x) as u32;
    let uy = sclamp(py as i32 - 1, 0, max_y) as u32;
    let dy = sclamp(py as i32 + 1, 0, max_y) as u32;

    let idx_l = base + (py * push.width + lx) * 3;
    let idx_r = base + (py * push.width + rx) * 3;
    let idx_u = base + (uy * push.width + px) * 3;
    let idx_d = base + (dy * push.width + px) * 3;

    let n_vx = [
        read_unchecked(in_flow, idx_l),
        read_unchecked(in_flow, idx_r),
        read_unchecked(in_flow, idx_u),
        read_unchecked(in_flow, idx_d),
    ];
    let n_vy = [
        read_unchecked(in_flow, idx_l + 1),
        read_unchecked(in_flow, idx_r + 1),
        read_unchecked(in_flow, idx_u + 1),
        read_unchecked(in_flow, idx_d + 1),
    ];

    let med_x = median4(n_vx[0], n_vx[1], n_vx[2], n_vx[3]);
    let med_y = median4(n_vy[0], n_vy[1], n_vy[2], n_vy[3]);

    let self_idx = base + (py * push.width + px) * 3;
    let mut best_vx = to_i32_fast(fround(read_unchecked(in_flow, self_idx)));
    let mut best_vy = to_i32_fast(fround(read_unchecked(in_flow, self_idx + 1)));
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

    let mut i = 0_u32;
    while i < 4 {
        let cand_x = to_i32_fast(fround(read_unchecked(&n_vx, i)));
        let cand_y = to_i32_fast(fround(read_unchecked(&n_vy, i)));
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
        i += 1;
    }

    let anchor_x = best_vx;
    let anchor_y = best_vy;
    if (push.iter_flags & 1) != 0 {
        let d_dx: [i32; 4] = [-2, 2, 0, 0];
        let d_dy: [i32; 4] = [0, 0, -2, 2];
        let mut d = 0_u32;
        while d < 4 {
            let cand_x = anchor_x + read_unchecked(&d_dx, d);
            let cand_y = anchor_y + read_unchecked(&d_dy, d);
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
            d += 1;
        }
    }

    let fine_x = best_vx;
    let fine_y = best_vy;
    let mut oy = -1_i32;
    while oy <= 1 {
        let mut ox = -1_i32;
        while ox <= 1 {
            if ox != 0 || oy != 0 {
                let cand_x = fine_x + ox;
                let cand_y = fine_y + oy;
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
            ox += 1;
        }
        oy += 1;
    }

    if (push.iter_flags & 2) != 0 {
        let mut r = 0_u32;
        while r < 2 {
            // Omit `frame_idx` so adjacent-pair flow is shift-invariant across stream reseeds.
            let seed = px.wrapping_mul(73_856_093)
                ^ py.wrapping_mul(19_349_663)
                ^ dir.wrapping_mul(83_492_791)
                ^ r.wrapping_mul(0x85EB_CA6B);
            let h = hash_u32(seed);
            let rx_off = ((h & 0xFFFF) % 17) as i32 - 8;
            let ry_off = (((h >> 16) & 0xFFFF) % 17) as i32 - 8;
            let cand_x = fine_x + rx_off;
            let cand_y = fine_y + ry_off;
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
            r += 1;
        }
    }

    write_unchecked(out_flow, self_idx, best_vx as f32);
    write_unchecked(out_flow, self_idx + 1, best_vy as f32);
    write_unchecked(out_flow, self_idx + 2, best_cost);
}

/// Evaluates a contiguous 14x14 raw mean-removed SAD on `L0` perceptual luma.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 14x14 L0 mean-removed SAD at one integer candidate"
)]
fn eval_l0_mrsad_14x14(
    dir: u32,
    prev_l0: &[f32],
    curr_l0: &[f32],
    width: u32,
    height: u32,
    origin_x: i32,
    origin_y: i32,
    vx: i32,
    vy: i32,
) -> f32 {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let mut src_sum = 0.0_f32;
    let mut dst_sum = 0.0_f32;

    let mut row = 0_i32;
    while row < 14 {
        let sy = sclamp(origin_y + row, 0, max_y) as u32;
        let ty = sclamp(origin_y + row + vy, 0, max_y) as u32;
        let s_row = sy * width;
        let t_row = ty * width;
        let mut col = 0_i32;
        while col < 14 {
            let sx = sclamp(origin_x + col, 0, max_x) as u32;
            let tx = sclamp(origin_x + col + vx, 0, max_x) as u32;
            let (sv, dv) = if dir == 0 {
                (
                    read_unchecked(prev_l0, s_row + sx),
                    read_unchecked(curr_l0, t_row + tx),
                )
            } else {
                (
                    read_unchecked(curr_l0, s_row + sx),
                    read_unchecked(prev_l0, t_row + tx),
                )
            };
            src_sum += sv;
            dst_sum += dv;
            col += 1;
        }
        row += 1;
    }

    let mean_diff = (src_sum - dst_sum) * (1.0 / 196.0);
    let mut sad = 0.0_f32;
    let mut row2 = 0_i32;
    while row2 < 14 {
        let sy = sclamp(origin_y + row2, 0, max_y) as u32;
        let ty = sclamp(origin_y + row2 + vy, 0, max_y) as u32;
        let s_row = sy * width;
        let t_row = ty * width;
        let mut col2 = 0_i32;
        while col2 < 14 {
            let sx = sclamp(origin_x + col2, 0, max_x) as u32;
            let tx = sclamp(origin_x + col2 + vx, 0, max_x) as u32;
            let (sv, dv) = if dir == 0 {
                (
                    read_unchecked(prev_l0, s_row + sx),
                    read_unchecked(curr_l0, t_row + tx),
                )
            } else {
                (
                    read_unchecked(curr_l0, s_row + sx),
                    read_unchecked(prev_l0, t_row + tx),
                )
            };
            let diff = sv - dv - mean_diff;
            sad += diff.abs();
            col2 += 1;
        }
        row2 += 1;
    }

    sad * (1.0 / 196.0)
}

/// Scores an `L0` candidate with a `±3` quantization deadzone around `med` and a tiny anchor
/// tie-breaker.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "scores one L0 integer refinement candidate against its median and anchor"
)]
fn score_l0_candidate(
    mrsad: f32,
    vx: i32,
    vy: i32,
    med_x: i32,
    med_y: i32,
    anchor_x: i32,
    anchor_y: i32,
    smooth_weight: f32,
) -> f32 {
    let dx = (vx - med_x).abs();
    let dy = (vy - med_y).abs();
    let dead_x = if dx > 3 { dx - 3 } else { 0 };
    let dead_y = if dy > 3 { dy - 3 } else { 0 };
    let deadzone_dist = dead_x + dead_y;
    let anchor_tie = ((vx - anchor_x).abs() + (vy - anchor_y).abs()) as f32 * 0.0003;

    mrsad + fmin(deadzone_dist as f32, 4.0) * smooth_weight + anchor_tie
}

/// Refines `4 * v_L1` to full-resolution integer accuracy on `L0` via a 2-step `±2` then `±1`
/// 14x14 mean-removed SAD search, eliminating `L1`'s 4-px quantization gap.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_l0_int_refine(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &PmL0RefinePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_l0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] curr_l0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] in_flow_l1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_flow: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] curr_sigma: &[f32],
) {
    let bx = global.x;
    let by = global.y;
    if bx >= push.l1_width || by >= push.l1_height {
        return;
    }

    let dir = global.z;
    let base = dir * push.dir_stride_words;
    let block_idx = by * push.l1_width + bx;
    let self_idx = base + block_idx * 3;
    let local_sigma = if dir == 0 {
        sample_sigma_median5(prev_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
    } else {
        sample_sigma_median5(curr_sigma, 0, push.l1_width, push.l1_height, bx, by, 4)
    };
    let excess_sigma = fmax(local_sigma - 0.0035, 0.0);
    let smooth_weight = 0.0003 + 0.75 * excess_sigma;
    let anchor_x = to_i32_fast(fround(read_unchecked(in_flow_l1, self_idx))) * 4;
    let anchor_y = to_i32_fast(fround(read_unchecked(in_flow_l1, self_idx + 1))) * 4;

    let l1_max_x = push.l1_width as i32 - 1;
    let l1_max_y = push.l1_height as i32 - 1;
    let lx = sclamp(bx as i32 - 1, 0, l1_max_x) as u32;
    let rx = sclamp(bx as i32 + 1, 0, l1_max_x) as u32;
    let uy = sclamp(by as i32 - 1, 0, l1_max_y) as u32;
    let dy = sclamp(by as i32 + 1, 0, l1_max_y) as u32;
    let med_x = to_i32_fast(fround(
        median4(
            read_unchecked(in_flow_l1, base + (by * push.l1_width + lx) * 3),
            read_unchecked(in_flow_l1, base + (by * push.l1_width + rx) * 3),
            read_unchecked(in_flow_l1, base + (uy * push.l1_width + bx) * 3),
            read_unchecked(in_flow_l1, base + (dy * push.l1_width + bx) * 3),
        ) * 4.0,
    ));
    let med_y = to_i32_fast(fround(
        median4(
            read_unchecked(in_flow_l1, base + (by * push.l1_width + lx) * 3 + 1),
            read_unchecked(in_flow_l1, base + (by * push.l1_width + rx) * 3 + 1),
            read_unchecked(in_flow_l1, base + (uy * push.l1_width + bx) * 3 + 1),
            read_unchecked(in_flow_l1, base + (dy * push.l1_width + bx) * 3 + 1),
        ) * 4.0,
    ));

    let origin_x = (bx * 4) as i32 - 5;
    let origin_y = (by * 4) as i32 - 5;

    // Preserve chroma-locked or propagated L1 vectors when L0 luma has no structure above noise.
    let l0_max_x = push.width as i32 - 1;
    let l0_max_y = push.height as i32 - 1;
    let mut src_sum = 0.0_f32;
    let mut row = 0_i32;
    while row < 14 {
        let sy = sclamp(origin_y + row, 0, l0_max_y) as u32;
        let s_row = sy * push.width;
        let mut col = 0_i32;
        while col < 14 {
            let sx = sclamp(origin_x + col, 0, l0_max_x) as u32;
            src_sum += if dir == 0 {
                read_unchecked(prev_l0, s_row + sx)
            } else {
                read_unchecked(curr_l0, s_row + sx)
            };
            col += 1;
        }
        row += 1;
    }

    let src_mean = src_sum * (1.0 / 196.0);
    let mut src_abs_sum = 0.0_f32;
    let mut row2 = 0_i32;
    while row2 < 14 {
        let sy = sclamp(origin_y + row2, 0, l0_max_y) as u32;
        let s_row = sy * push.width;
        let mut col2 = 0_i32;
        while col2 < 14 {
            let sx = sclamp(origin_x + col2, 0, l0_max_x) as u32;
            let sample = if dir == 0 {
                read_unchecked(prev_l0, s_row + sx)
            } else {
                read_unchecked(curr_l0, s_row + sx)
            };
            src_abs_sum += (sample - src_mean).abs();
            col2 += 1;
        }
        row2 += 1;
    }

    let src_mad = src_abs_sum * (1.0 / 196.0);
    if src_mad < 0.001 {
        write_unchecked(out_flow, self_idx, anchor_x as f32);
        write_unchecked(out_flow, self_idx + 1, anchor_y as f32);
        write_unchecked(out_flow, self_idx + 2, read_unchecked(in_flow_l1, self_idx + 2));
        return;
    }

    let anchor_sad = eval_l0_mrsad_14x14(
        dir,
        prev_l0,
        curr_l0,
        push.width,
        push.height,
        origin_x,
        origin_y,
        anchor_x,
        anchor_y,
    );
    let mut best_vx = anchor_x;
    let mut best_vy = anchor_y;
    let mut best_sad = anchor_sad;
    let mut best_score = score_l0_candidate(
        anchor_sad,
        anchor_x,
        anchor_y,
        med_x,
        med_y,
        anchor_x,
        anchor_y,
        smooth_weight,
    );

    if med_x != best_vx || med_y != best_vy {
        let med_sad = eval_l0_mrsad_14x14(
            dir,
            prev_l0,
            curr_l0,
            push.width,
            push.height,
            origin_x,
            origin_y,
            med_x,
            med_y,
        );
        let med_score = score_l0_candidate(
            med_sad,
            med_x,
            med_y,
            med_x,
            med_y,
            anchor_x,
            anchor_y,
            smooth_weight,
        );
        if med_score < best_score {
            best_score = med_score;
            best_sad = med_sad;
            best_vx = med_x;
            best_vy = med_y;
        }
    }

    if best_vx != 0 || best_vy != 0 {
        let zero_sad = eval_l0_mrsad_14x14(
            dir,
            prev_l0,
            curr_l0,
            push.width,
            push.height,
            origin_x,
            origin_y,
            0,
            0,
        );
        let zero_score = score_l0_candidate(zero_sad, 0, 0, med_x, med_y, anchor_x, anchor_y, smooth_weight);
        if zero_score < best_score {
            best_score = zero_score;
            best_sad = zero_sad;
            best_vx = 0;
            best_vy = 0;
        }
    }

    let mut step = 2_i32;
    while step >= 1 {
        let cx = best_vx;
        let cy = best_vy;
        let mut oy = -step;
        while oy <= step {
            let mut ox = -step;
            while ox <= step {
                if ox != 0 || oy != 0 {
                    let cand_x = cx + ox;
                    let cand_y = cy + oy;
                    let cand_sad = eval_l0_mrsad_14x14(
                        dir,
                        prev_l0,
                        curr_l0,
                        push.width,
                        push.height,
                        origin_x,
                        origin_y,
                        cand_x,
                        cand_y,
                    );
                    let cand_score = score_l0_candidate(
                        cand_sad,
                        cand_x,
                        cand_y,
                        med_x,
                        med_y,
                        anchor_x,
                        anchor_y,
                        smooth_weight,
                    );
                    if cand_score < best_score {
                        best_score = cand_score;
                        best_sad = cand_sad;
                        best_vx = cand_x;
                        best_vy = cand_y;
                    }
                }
                ox += step;
            }
            oy += step;
        }
        step >>= 1;
    }

    let moved_from_anchor = (best_vx != anchor_x) || (best_vy != anchor_y);
    let gain_ok = (best_sad < 0.93 * src_mad) && (best_sad < 0.95 * anchor_sad);
    if moved_from_anchor && !gain_ok {
        best_vx = anchor_x;
        best_vy = anchor_y;
        best_sad = anchor_sad;
    }

    write_unchecked(out_flow, self_idx, best_vx as f32);
    write_unchecked(out_flow, self_idx + 1, best_vy as f32);
    write_unchecked(out_flow, self_idx + 2, best_sad);
}
