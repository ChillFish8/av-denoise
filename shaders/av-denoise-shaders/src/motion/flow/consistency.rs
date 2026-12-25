use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::repeat::{STATE_CUT_COUNTERS, STATE_HAS_NON_REPEAT, STATE_LAST_NON_REPEAT_SLOT};
use super::{PAIR_FLAG_CUT, active_trit_count, bilinear_sample_vec2, ternary_census_dist};
use crate::helpers::{
    atomic_add_relaxed_u32,
    fround,
    fsqrt,
    read_unchecked,
    sclamp,
    to_i32_fast,
    write_unchecked,
};

/// Minimum 3x3 active trits required to trigger the gross photometric Census cut guard.
const GUARD_MIN_ACTIVE_TRITS: u32 = 12;

/// Normalized Census mismatch threshold above which FB-consistent textured blocks are demoted.
const GUARD_CENSUS_MISMATCH: f32 = 0.75;

/// Normalized Census mismatch threshold below which a block counts as valid for cut detection.
const CUT_CENSUS_VALID: f32 = 0.5;

/// Push constants for `flow_fb_consistency`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FbConsistencyPush {
    pub l1_width: u32,
    pub l1_height: u32,
    pub flow_base_words: u32,
    pub conf_base_words: u32,
    pub fb_tau0: f32,
    pub fb_alpha: f32,
}

/// Push constants for `flow_cut_decide`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CutDecidePush {
    pub total_blocks: u32,
    pub pair_slot: u32,
    pub flags_stride_words: u32,
    pub cut_valid_ratio: f32,
    pub cut_edge_ratio: f32,
}

/// Computes noise-independent forward-backward consistency confidence in `-1.0..=1.0`, applies
/// the gross photometric Census guard, and accumulates cut-detection counters for `dir == 0`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, and ring/guide buffers"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_fb_consistency(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &FbConsistencyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] flow_fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flow_bwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] prev_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] curr_census: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] conf_fwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] conf_bwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] repeat_state: &mut [u32],
) {
    let bx = global.x;
    let by = global.y;
    if bx >= push.l1_width || by >= push.l1_height {
        return;
    }

    let dir = global.z;
    let block = by * push.l1_width + bx;
    let f_idx = push.flow_base_words + block * 2;
    let (vx, vy) = if dir == 0 {
        (
            read_unchecked(flow_fwd, f_idx),
            read_unchecked(flow_fwd, f_idx + 1),
        )
    } else {
        (
            read_unchecked(flow_bwd, f_idx),
            read_unchecked(flow_bwd, f_idx + 1),
        )
    };

    let tx = bx as f32 + vx * 0.25;
    let ty = by as f32 + vy * 0.25;
    let max_xf = (push.l1_width - 1) as f32 + 0.5;
    let max_yf = (push.l1_height - 1) as f32 + 0.5;
    let in_bounds = tx >= -0.5 && ty >= -0.5 && tx <= max_xf && ty <= max_yf;

    let mut conf = if in_bounds {
        let (ox, oy) = if dir == 0 {
            bilinear_sample_vec2(
                flow_bwd,
                push.flow_base_words,
                push.l1_width,
                push.l1_height,
                tx,
                ty,
            )
        } else {
            bilinear_sample_vec2(
                flow_fwd,
                push.flow_base_words,
                push.l1_width,
                push.l1_height,
                tx,
                ty,
            )
        };
        let ex = vx + ox;
        let ey = vy + oy;
        let err_sq = ex * ex + ey * ey;
        let mag = fsqrt(vx * vx + vy * vy);
        let tau = push.fb_tau0 + push.fb_alpha * mag;
        let tau_sq = tau * tau;
        (tau_sq - err_sq) / (tau_sq + err_sq)
    } else {
        -1.0
    };

    // Evaluate 3x3 Ternary Census agreement for the gross photometric guard and cut counters.
    let l1_max_x = push.l1_width as i32 - 1;
    let l1_max_y = push.l1_height as i32 - 1;
    let txi = sclamp(to_i32_fast(fround(tx)), 0, l1_max_x);
    let tyi = sclamp(to_i32_fast(fround(ty)), 0, l1_max_y);

    let mut src_active = 0_u32;
    let mut dst_active = 0_u32;
    let mut census_dist = 0_u32;
    let mut dy = -1_i32;
    while dy <= 1 {
        let sy = sclamp(by as i32 + dy, 0, l1_max_y) as u32;
        let d_y = sclamp(tyi + dy, 0, l1_max_y) as u32;
        let s_row = sy * push.l1_width;
        let d_row = d_y * push.l1_width;
        let mut dx = -1_i32;
        while dx <= 1 {
            let sx = sclamp(bx as i32 + dx, 0, l1_max_x) as u32;
            let d_x = sclamp(txi + dx, 0, l1_max_x) as u32;
            let (sc, dc) = if dir == 0 {
                (
                    read_unchecked(prev_census, s_row + sx),
                    read_unchecked(curr_census, d_row + d_x),
                )
            } else {
                (
                    read_unchecked(curr_census, s_row + sx),
                    read_unchecked(prev_census, d_row + d_x),
                )
            };
            src_active += active_trit_count(sc);
            dst_active += active_trit_count(dc);
            census_dist += ternary_census_dist(sc, dc);
            dx += 1;
        }
        dy += 1;
    }

    let max_active = src_active.max(dst_active);
    let norm_mismatch = if max_active > 0 {
        (census_dist as f32) / (max_active as f32)
    } else {
        0.0
    };

    if conf > 0.0 && max_active >= GUARD_MIN_ACTIVE_TRITS && norm_mismatch > GUARD_CENSUS_MISMATCH {
        conf = -1.0;
    }

    let c_idx = push.conf_base_words + block;
    if dir == 0 {
        write_unchecked(conf_fwd, c_idx, conf);

        let is_textured = max_active >= GUARD_MIN_ACTIVE_TRITS;
        let is_valid = conf > 0.0 && (!is_textured || norm_mismatch < CUT_CENSUS_VALID);
        if is_valid {
            // SAFETY: `STATE_CUT_COUNTERS` is within the 16-word `repeat_state` buffer.
            let counter = unsafe { repeat_state.index_unchecked_mut(STATE_CUT_COUNTERS as usize) };
            atomic_add_relaxed_u32(counter, 1);
        }
        if is_textured {
            // SAFETY: `STATE_CUT_COUNTERS + 1` is within the 16-word `repeat_state` buffer.
            let total_ref = unsafe { repeat_state.index_unchecked_mut((STATE_CUT_COUNTERS + 1) as usize) };
            atomic_add_relaxed_u32(total_ref, 1);
            if is_valid {
                // SAFETY: `STATE_CUT_COUNTERS + 2` is within the 16-word `repeat_state` buffer.
                let valid_ref =
                    unsafe { repeat_state.index_unchecked_mut((STATE_CUT_COUNTERS + 2) as usize) };
                atomic_add_relaxed_u32(valid_ref, 1);
            }
        }
    } else {
        write_unchecked(conf_bwd, c_idx, conf);
    }
}

/// Decides `PAIR_FLAG_CUT` from Stage 5 counters and updates `last_non_repeat_slot` / `has_non_repeat`.
#[spirv(compute(threads(1, 1, 1)))]
pub fn flow_cut_decide(
    #[spirv(push_constant)] push: &CutDecidePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] repeat_state: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flags: &mut [u32],
) {
    let valid_count = read_unchecked(repeat_state, STATE_CUT_COUNTERS);
    let active_edge_total = read_unchecked(repeat_state, STATE_CUT_COUNTERS + 1);
    let active_edge_valid = read_unchecked(repeat_state, STATE_CUT_COUNTERS + 2);

    let low_valid = (valid_count as f32) < push.cut_valid_ratio * (push.total_blocks as f32);
    let low_edge = active_edge_total >= 32
        && (active_edge_valid as f32) < push.cut_edge_ratio * (active_edge_total as f32);
    let is_cut = low_valid || low_edge;

    let flag_idx = push.pair_slot * push.flags_stride_words;
    if is_cut {
        write_unchecked(flags, flag_idx, PAIR_FLAG_CUT);
        write_unchecked(repeat_state, STATE_HAS_NON_REPEAT, 0);
    } else {
        write_unchecked(flags, flag_idx, 0);
        write_unchecked(repeat_state, STATE_LAST_NON_REPEAT_SLOT, push.pair_slot);
        write_unchecked(repeat_state, STATE_HAS_NON_REPEAT, 1);
    }
}
