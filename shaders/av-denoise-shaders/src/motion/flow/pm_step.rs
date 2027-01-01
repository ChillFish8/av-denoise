use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[cfg(target_arch = "spirv")]
use super::hash_u32;
#[cfg(target_arch = "spirv")]
use super::pm_patch::{
    RefPatchChroma,
    effective_smooth_weight,
    eval_patch_data_cost_global,
    load_ref_patch_global_luma,
    load_ref_patch_global_with_chroma,
    smooth_penalty,
};
#[cfg(target_arch = "spirv")]
use crate::helpers::{fmax, fmin, fround, read_unchecked, sclamp, to_i32_fast, write_unchecked};

/// Push constants for `flow_pm_propagate*` and `flow_pm_refine*`.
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
    pub weight_smooth_flat: f32,
}

/// Computes the median of 4 floats (average of the two middle values).
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn median4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let min_ab = fmin(a, b);
    let max_ab = fmax(a, b);
    let min_cd = fmin(c, d);
    let max_cd = fmax(c, d);
    let mid_lo = fmax(min_ab, min_cd);
    let mid_hi = fmin(max_ab, max_cd);

    0.5 * (mid_lo + mid_hi)
}

/// Shared jump-flooding spatial propagation plus opposite-direction cross-check.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for luma and chroma PatchMatch propagation workgroup shapes"
)]
fn pm_propagate_impl<const HAS_CHROMA: bool>(
    global: UVec3,
    push: &PmStepPush,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    in_flow: &[f32],
    out_flow: &mut [f32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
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
    let stride = push.stride as i32;
    let ipx = px as i32;
    let ipy = py as i32;

    let lx = sclamp(ipx - stride, 0, max_x) as u32;
    let rx = sclamp(ipx + stride, 0, max_x) as u32;
    let uy = sclamp(ipy - stride, 0, max_y) as u32;
    let dy = sclamp(ipy + stride, 0, max_y) as u32;

    let idx_l = base + (py * push.width + lx) * 3;
    let idx_r = base + (py * push.width + rx) * 3;
    let idx_u = base + (uy * push.width + px) * 3;
    let idx_d = base + (dy * push.width + px) * 3;

    let f_n0_x = read_unchecked(in_flow, idx_l);
    let f_n1_x = read_unchecked(in_flow, idx_r);
    let f_n2_x = read_unchecked(in_flow, idx_u);
    let f_n3_x = read_unchecked(in_flow, idx_d);

    let f_n0_y = read_unchecked(in_flow, idx_l + 1);
    let f_n1_y = read_unchecked(in_flow, idx_r + 1);
    let f_n2_y = read_unchecked(in_flow, idx_u + 1);
    let f_n3_y = read_unchecked(in_flow, idx_d + 1);

    let med_x = median4(f_n0_x, f_n1_x, f_n2_x, f_n3_x);
    let med_y = median4(f_n0_y, f_n1_y, f_n2_y, f_n3_y);

    let self_idx = base + (py * push.width + px) * 3;
    let self_vx = to_i32_fast(fround(read_unchecked(in_flow, self_idx)));
    let self_vy = to_i32_fast(fround(read_unchecked(in_flow, self_idx + 1)));
    let self_data_cost = read_unchecked(in_flow, self_idx + 2);

    let mut best_vx = self_vx;
    let mut best_vy = self_vy;
    let mut best_data_cost = self_data_cost;

    let n0_x = to_i32_fast(fround(f_n0_x));
    let n0_y = to_i32_fast(fround(f_n0_y));
    let n1_x = to_i32_fast(fround(f_n1_x));
    let n1_y = to_i32_fast(fround(f_n1_y));
    let n2_x = to_i32_fast(fround(f_n2_x));
    let n2_y = to_i32_fast(fround(f_n2_y));
    let n3_x = to_i32_fast(fround(f_n3_x));
    let n3_y = to_i32_fast(fround(f_n3_y));

    let n0_diff = n0_x != self_vx || n0_y != self_vy;
    let n1_diff = (n1_x != self_vx || n1_y != self_vy) && (n1_x != n0_x || n1_y != n0_y);
    let n2_diff = (n2_x != self_vx || n2_y != self_vy)
        && (n2_x != n0_x || n2_y != n0_y)
        && (n2_x != n1_x || n2_y != n1_y);
    let n3_diff = (n3_x != self_vx || n3_y != self_vy)
        && (n3_x != n0_x || n3_y != n0_y)
        && (n3_x != n1_x || n3_y != n1_y)
        && (n3_x != n2_x || n3_y != n2_y);

    if !(n0_diff || n1_diff || n2_diff || n3_diff) {
        let ox = sclamp(ipx + self_vx, 0, max_x) as u32;
        let oy = sclamp(ipy + self_vy, 0, max_y) as u32;
        let other_idx = other_dir * push.dir_stride_words + (oy * push.width + ox) * 3;
        let cross_x = -to_i32_fast(fround(read_unchecked(in_flow, other_idx)));
        let cross_y = -to_i32_fast(fround(read_unchecked(in_flow, other_idx + 1)));
        if cross_x == self_vx && cross_y == self_vy {
            write_unchecked(out_flow, self_idx, self_vx as f32);
            write_unchecked(out_flow, self_idx + 1, self_vy as f32);
            write_unchecked(out_flow, self_idx + 2, self_data_cost);
            return;
        }
    }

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

    let eff_weight_smooth = effective_smooth_weight::<HAS_CHROMA>(
        &ref_luma,
        &ref_chroma,
        self_data_cost,
        push.weight_smooth,
        push.weight_smooth_flat,
    );
    let mut best_cost =
        self_data_cost + smooth_penalty(self_vx, self_vy, med_x, med_y, eff_weight_smooth, push.smooth_cap);

    let mut step = 0_u32;
    while step < 5 {
        let (cand_x, cand_y, should_eval) = match step {
            0 => (n0_x, n0_y, n0_diff),
            1 => (n1_x, n1_y, n1_diff),
            2 => (n2_x, n2_y, n2_diff),
            3 => (n3_x, n3_y, n3_diff),
            _ => {
                let ox = sclamp(ipx + best_vx, 0, max_x) as u32;
                let oy = sclamp(ipy + best_vy, 0, max_y) as u32;
                let other_idx = other_dir * push.dir_stride_words + (oy * push.width + ox) * 3;
                let cross_x = -to_i32_fast(fround(read_unchecked(in_flow, other_idx)));
                let cross_y = -to_i32_fast(fround(read_unchecked(in_flow, other_idx + 1)));
                let unique = (cross_x != self_vx || cross_y != self_vy)
                    && (cross_x != n0_x || cross_y != n0_y)
                    && (cross_x != n1_x || cross_y != n1_y)
                    && (cross_x != n2_x || cross_y != n2_y)
                    && (cross_x != n3_x || cross_y != n3_y);

                (cross_x, cross_y, unique)
            },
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
            let total_cost =
                data_cost + smooth_penalty(cand_x, cand_y, med_x, med_y, eff_weight_smooth, push.smooth_cap);
            if total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }
        }

        step += 1;
    }

    write_unchecked(out_flow, self_idx, best_vx as f32);
    write_unchecked(out_flow, self_idx + 1, best_vy as f32);
    write_unchecked(out_flow, self_idx + 2, best_data_cost);
}

/// Shared stride-1 propagation plus local diamond/8-neighbour and optional hash-seeded perturbations.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared implementation for luma and chroma PatchMatch refine kernels"
)]
fn pm_refine_impl<const HAS_CHROMA: bool>(
    global: UVec3,
    push: &PmStepPush,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    in_flow: &[f32],
    out_flow: &mut [f32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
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
    let ipx = px as i32;
    let ipy = py as i32;

    let lx = sclamp(ipx - 1, 0, max_x) as u32;
    let rx = sclamp(ipx + 1, 0, max_x) as u32;
    let uy = sclamp(ipy - 1, 0, max_y) as u32;
    let dy = sclamp(ipy + 1, 0, max_y) as u32;

    let idx_l = base + (py * push.width + lx) * 3;
    let idx_r = base + (py * push.width + rx) * 3;
    let idx_u = base + (uy * push.width + px) * 3;
    let idx_d = base + (dy * push.width + px) * 3;

    let f_n0_x = read_unchecked(in_flow, idx_l);
    let f_n1_x = read_unchecked(in_flow, idx_r);
    let f_n2_x = read_unchecked(in_flow, idx_u);
    let f_n3_x = read_unchecked(in_flow, idx_d);

    let f_n0_y = read_unchecked(in_flow, idx_l + 1);
    let f_n1_y = read_unchecked(in_flow, idx_r + 1);
    let f_n2_y = read_unchecked(in_flow, idx_u + 1);
    let f_n3_y = read_unchecked(in_flow, idx_d + 1);

    let med_x = median4(f_n0_x, f_n1_x, f_n2_x, f_n3_x);
    let med_y = median4(f_n0_y, f_n1_y, f_n2_y, f_n3_y);

    let self_idx = base + (py * push.width + px) * 3;
    let self_vx = to_i32_fast(fround(read_unchecked(in_flow, self_idx)));
    let self_vy = to_i32_fast(fround(read_unchecked(in_flow, self_idx + 1)));
    let self_data_cost = read_unchecked(in_flow, self_idx + 2);

    let mut best_vx = self_vx;
    let mut best_vy = self_vy;
    let mut best_data_cost = self_data_cost;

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

    let eff_weight_smooth = effective_smooth_weight::<HAS_CHROMA>(
        &ref_luma,
        &ref_chroma,
        self_data_cost,
        push.weight_smooth,
        push.weight_smooth_flat,
    );
    let mut best_cost =
        self_data_cost + smooth_penalty(self_vx, self_vy, med_x, med_y, eff_weight_smooth, push.smooth_cap);

    let n0_x = to_i32_fast(fround(f_n0_x));
    let n0_y = to_i32_fast(fround(f_n0_y));
    let n1_x = to_i32_fast(fround(f_n1_x));
    let n1_y = to_i32_fast(fround(f_n1_y));
    let n2_x = to_i32_fast(fround(f_n2_x));
    let n2_y = to_i32_fast(fround(f_n2_y));
    let n3_x = to_i32_fast(fround(f_n3_x));
    let n3_y = to_i32_fast(fround(f_n3_y));

    let mut anchor_x = best_vx;
    let mut anchor_y = best_vy;
    let mut fine_x = best_vx;
    let mut fine_y = best_vy;

    let mut step = 0_u32;
    while step < 18 {
        if step == 4 {
            anchor_x = best_vx;
            anchor_y = best_vy;
            if (push.iter_flags & 1) == 0 {
                step = 8;
            }
        }

        if step == 8 {
            fine_x = best_vx;
            fine_y = best_vy;
        }

        if step == 16 && (push.iter_flags & 2) == 0 {
            break;
        }

        let (cand_x, cand_y, should_eval) = match step {
            0 => (n0_x, n0_y, n0_x != self_vx || n0_y != self_vy),
            1 => (
                n1_x,
                n1_y,
                (n1_x != self_vx || n1_y != self_vy) && (n1_x != n0_x || n1_y != n0_y),
            ),
            2 => (
                n2_x,
                n2_y,
                (n2_x != self_vx || n2_y != self_vy)
                    && (n2_x != n0_x || n2_y != n0_y)
                    && (n2_x != n1_x || n2_y != n1_y),
            ),
            3 => (
                n3_x,
                n3_y,
                (n3_x != self_vx || n3_y != self_vy)
                    && (n3_x != n0_x || n3_y != n0_y)
                    && (n3_x != n1_x || n3_y != n1_y)
                    && (n3_x != n2_x || n3_y != n2_y),
            ),
            4 => (anchor_x - 2, anchor_y, true),
            5 => (anchor_x + 2, anchor_y, true),
            6 => (anchor_x, anchor_y - 2, true),
            7 => (anchor_x, anchor_y + 2, true),
            8 => (fine_x - 1, fine_y - 1, true),
            9 => (fine_x, fine_y - 1, true),
            10 => (fine_x + 1, fine_y - 1, true),
            11 => (fine_x - 1, fine_y, true),
            12 => (fine_x + 1, fine_y, true),
            13 => (fine_x - 1, fine_y + 1, true),
            14 => (fine_x, fine_y + 1, true),
            15 => (fine_x + 1, fine_y + 1, true),
            _ => {
                // Omit `frame_idx` so adjacent-pair flow is shift-invariant across stream reseeds.
                let rand_idx = step - 16;
                let seed = px.wrapping_mul(73_856_093)
                    ^ py.wrapping_mul(19_349_663)
                    ^ dir.wrapping_mul(83_492_791)
                    ^ rand_idx.wrapping_mul(0x85EB_CA6B);
                let h = hash_u32(seed);
                let rx_off = ((h & 0xFFFF) % 17) as i32 - 8;
                let ry_off = (((h >> 16) & 0xFFFF) % 17) as i32 - 8;

                (fine_x + rx_off, fine_y + ry_off, true)
            },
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
            let total_cost =
                data_cost + smooth_penalty(cand_x, cand_y, med_x, med_y, eff_weight_smooth, push.smooth_cap);
            if total_cost < best_cost {
                best_cost = total_cost;
                best_data_cost = data_cost;
                best_vx = cand_x;
                best_vy = cand_y;
            }
        }

        step += 1;
    }

    write_unchecked(out_flow, self_idx, best_vx as f32);
    write_unchecked(out_flow, self_idx + 1, best_vy as f32);
    write_unchecked(out_flow, self_idx + 2, best_data_cost);
}

/// Jump-flooding spatial propagation plus cross-check (`16x16`, luma-only, 6 bindings).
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
    pm_propagate_impl::<false>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}

/// Jump-flooding spatial propagation plus cross-check (`16x16`, chroma-assisted, 8 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_propagate_chroma(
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
    pm_propagate_impl::<true>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}

/// Jump-flooding spatial propagation plus cross-check (`32x8`, luma-only, 6 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(32, 8, 1)))]
pub fn flow_pm_propagate_32x8(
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
    pm_propagate_impl::<false>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}

/// Jump-flooding spatial propagation plus cross-check (`32x8`, chroma-assisted, 8 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(32, 8, 1)))]
pub fn flow_pm_propagate_32x8_chroma(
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
    pm_propagate_impl::<true>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}

/// Jump-flooding spatial propagation plus cross-check (`8x8`, luma-only, 6 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(8, 8, 1)))]
pub fn flow_pm_propagate_8x8(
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
    pm_propagate_impl::<false>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}

/// Jump-flooding spatial propagation plus cross-check (`8x8`, chroma-assisted, 8 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(8, 8, 1)))]
pub fn flow_pm_propagate_8x8_chroma(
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
    pm_propagate_impl::<true>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}

/// Stride-1 propagation plus local diamond/8-neighbour and optional random perturbations
/// (`16x16`, luma-only, 6 bindings).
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
    pm_refine_impl::<false>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}

/// Stride-1 propagation plus local diamond/8-neighbour and optional random perturbations
/// (`16x16`, chroma-assisted, 8 bindings).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and storage buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_pm_refine_chroma(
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
    pm_refine_impl::<true>(
        global,
        push,
        prev_luma,
        prev_census,
        curr_luma,
        curr_census,
        in_flow,
        out_flow,
        prev_chroma,
        curr_chroma,
    );
}
