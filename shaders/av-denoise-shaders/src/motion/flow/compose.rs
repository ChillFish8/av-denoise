use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{
    PAIR_FLAG_CUT,
    PAIR_FLAG_REPEAT,
    STATS_CUT,
    STATS_PAIR_FLAGS,
    bilinear_sample_f32,
    bilinear_sample_vec2,
};
use crate::helpers::{fmin, fround, fsqrt, read_unchecked, to_i32_fast, write_unchecked};

/// Maximum number of adjacent-pair hops in one composed lag (covers off-centre `R = 8` windows).
pub const MAX_COMPOSE_STEPS: u32 = 16;

/// `u32` words per lag descriptor in `lag_table`:
/// `[lag_signed, steps, out_vec_base, out_conf_base, out_stats_base, present, step_slots[16], rev_slots[16]]`.
pub const COMPOSE_ENTRY_WORDS: u32 = 6 + MAX_COMPOSE_STEPS * 2;

/// Push constants for `flow_compose_lags`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ComposePush {
    pub l1_width: u32,
    pub l1_height: u32,
    pub flow_stride_words: u32,
    pub conf_stride_words: u32,
    pub flags_stride_words: u32,
    /// `0` = do not write `out_offsets`; `1` = write fractional `mv - round(mv)`; `2` = write total `mv`.
    pub write_offsets: u32,
    pub write_stats: u32,
}

/// Composes arbitrary multi-lag motion fields on demand from adjacent pairs in `FlowRing`,
/// skipping `PAIR_FLAG_REPEAT`, halting at `PAIR_FLAG_CUT`, and applying a multi-step FB check
/// for `steps >= 3`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds FlowRing inputs, lag table, and consumer outputs"
)]
#[spirv(compute(threads(64, 1, 1)))]
pub fn flow_compose_lags(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &ComposePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] flow_fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flow_bwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] conf_fwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] conf_bwd: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] lag_table: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_offsets: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out_confidence: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] out_stats: &mut [u32],
) {
    let block = global.x;
    let total_blocks = push.l1_width * push.l1_height;
    if block >= total_blocks {
        return;
    }

    let lag_idx = global.y;
    let entry_base = lag_idx * COMPOSE_ENTRY_WORDS;
    let lag_signed = read_unchecked(lag_table, entry_base) as i32;
    let steps = read_unchecked(lag_table, entry_base + 1).min(MAX_COMPOSE_STEPS);
    let out_vec_base = read_unchecked(lag_table, entry_base + 2);
    let out_conf_base = read_unchecked(lag_table, entry_base + 3);
    let out_stats_base = read_unchecked(lag_table, entry_base + 4);
    let present = read_unchecked(lag_table, entry_base + 5);

    if present == 0 || steps == 0 {
        let v_idx = out_vec_base + block * 2;
        write_unchecked(out_vectors, v_idx, 0);
        write_unchecked(out_vectors, v_idx + 1, 0);
        if push.write_offsets != 0 {
            write_unchecked(out_offsets, v_idx, 0.0);
            write_unchecked(out_offsets, v_idx + 1, 0.0);
        }
        write_unchecked(out_confidence, out_conf_base + block, -1.0);
        if block == 0 && push.write_stats != 0 {
            write_unchecked(out_stats, out_stats_base + STATS_PAIR_FLAGS, PAIR_FLAG_CUT);
            write_unchecked(out_stats, out_stats_base + STATS_CUT, 1);
        }

        return;
    }

    let by = block / push.l1_width;
    let bx = block - by * push.l1_width;
    let is_fwd = lag_signed > 0;
    let max_xf = (push.l1_width - 1) as f32 + 0.5;
    let max_yf = (push.l1_height - 1) as f32 + 0.5;

    let mut accum_flags = 0_u32;
    let mut hit_cut = 0_u32;
    let mut f = 0_u32;
    while f < steps {
        let slot = read_unchecked(lag_table, entry_base + 6 + f);
        let pair_flag = read_unchecked(flags, slot * push.flags_stride_words);
        accum_flags |= pair_flag;
        if (pair_flag & PAIR_FLAG_CUT) != 0 {
            hit_cut = 1;
        }
        f += 1;
    }

    if hit_cut != 0 {
        let v_idx = out_vec_base + block * 2;
        write_unchecked(out_vectors, v_idx, 0);
        write_unchecked(out_vectors, v_idx + 1, 0);
        if push.write_offsets != 0 {
            write_unchecked(out_offsets, v_idx, 0.0);
            write_unchecked(out_offsets, v_idx + 1, 0.0);
        }
        write_unchecked(out_confidence, out_conf_base + block, -1.0);
        if block == 0 && push.write_stats != 0 {
            write_unchecked(out_stats, out_stats_base + STATS_PAIR_FLAGS, accum_flags);
            write_unchecked(out_stats, out_stats_base + STATS_CUT, 1);
        }

        return;
    }

    let mut px = bx as f32;
    let mut py = by as f32;
    let mut conf = 1.0_f32;
    let mut at_integer_origin = true;
    let mut s = 0_u32;
    while s < steps {
        let slot = read_unchecked(lag_table, entry_base + 6 + s);
        let pair_flag = read_unchecked(flags, slot * push.flags_stride_words);
        if (pair_flag & PAIR_FLAG_REPEAT) != 0 {
            s += 1;
            continue;
        }

        if px < -0.5 || py < -0.5 || px > max_xf || py > max_yf {
            conf = -1.0;
            break;
        }

        let flow_base = slot * push.flow_stride_words;
        let conf_base = slot * push.conf_stride_words;

        let vx;
        let vy;
        let c_step;
        if at_integer_origin {
            at_integer_origin = false;
            let vec_idx = flow_base + block * 2;
            let conf_idx = conf_base + block;
            if is_fwd {
                vx = read_unchecked(flow_fwd, vec_idx);
                vy = read_unchecked(flow_fwd, vec_idx + 1);
                c_step = read_unchecked(conf_fwd, conf_idx);
            } else {
                vx = read_unchecked(flow_bwd, vec_idx);
                vy = read_unchecked(flow_bwd, vec_idx + 1);
                c_step = read_unchecked(conf_bwd, conf_idx);
            }
        } else if is_fwd {
            let (sampled_x, sampled_y) =
                bilinear_sample_vec2(flow_fwd, flow_base, push.l1_width, push.l1_height, px, py);
            vx = sampled_x;
            vy = sampled_y;
            c_step = bilinear_sample_f32(conf_fwd, conf_base, push.l1_width, push.l1_height, px, py);
        } else {
            let (sampled_x, sampled_y) =
                bilinear_sample_vec2(flow_bwd, flow_base, push.l1_width, push.l1_height, px, py);
            vx = sampled_x;
            vy = sampled_y;
            c_step = bilinear_sample_f32(conf_bwd, conf_base, push.l1_width, push.l1_height, px, py);
        }

        px += vx * 0.25;
        py += vy * 0.25;
        conf = fmin(conf, c_step);
        s += 1;
    }

    if px < -0.5 || py < -0.5 || px > max_xf || py > max_yf {
        conf = -1.0;
    }

    let dx = (px - bx as f32) * 4.0;
    let dy = (py - by as f32) * 4.0;

    if steps >= 3 && conf > 0.0 {
        let mut rx = px;
        let mut ry = py;
        let mut r = 0_u32;
        let mut rev_oob = false;
        while r < steps {
            let rev_slot = read_unchecked(lag_table, entry_base + 6 + MAX_COMPOSE_STEPS + r);
            let pair_flag = read_unchecked(flags, rev_slot * push.flags_stride_words);
            if (pair_flag & PAIR_FLAG_REPEAT) != 0 {
                r += 1;
                continue;
            }

            if rx < -0.5 || ry < -0.5 || rx > max_xf || ry > max_yf {
                rev_oob = true;
                break;
            }
            let flow_base = rev_slot * push.flow_stride_words;
            let (rvx, rvy) = if is_fwd {
                bilinear_sample_vec2(flow_bwd, flow_base, push.l1_width, push.l1_height, rx, ry)
            } else {
                bilinear_sample_vec2(flow_fwd, flow_base, push.l1_width, push.l1_height, rx, ry)
            };
            rx += rvx * 0.25;
            ry += rvy * 0.25;
            r += 1;
        }

        if rev_oob {
            conf = -1.0;
        } else {
            let ex = (rx - bx as f32) * 4.0;
            let ey = (ry - by as f32) * 4.0;
            let err_sq = ex * ex + ey * ey;
            let mag = fsqrt(dx * dx + dy * dy);
            let tau = 1.5 + 0.05 * mag;
            let tau_sq = tau * tau;
            let c_multi = (tau_sq - err_sq) / (tau_sq + err_sq);
            conf = fmin(conf, c_multi);
        }
    }

    let mv_x = dx;
    let mv_y = dy;

    let ivx = fround(mv_x);
    let ivy = fround(mv_y);
    let v_idx = out_vec_base + block * 2;
    write_unchecked(out_vectors, v_idx, to_i32_fast(ivx));
    write_unchecked(out_vectors, v_idx + 1, to_i32_fast(ivy));

    if push.write_offsets == 1 {
        write_unchecked(out_offsets, v_idx, mv_x - ivx);
        write_unchecked(out_offsets, v_idx + 1, mv_y - ivy);
    } else if push.write_offsets == 2 {
        write_unchecked(out_offsets, v_idx, mv_x);
        write_unchecked(out_offsets, v_idx + 1, mv_y);
    }

    write_unchecked(out_confidence, out_conf_base + block, conf);

    if block == 0 && push.write_stats != 0 {
        write_unchecked(out_stats, out_stats_base + STATS_PAIR_FLAGS, accum_flags);
        write_unchecked(out_stats, out_stats_base + STATS_CUT, hit_cut);
    }
}
