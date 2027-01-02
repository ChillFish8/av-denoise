use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{PAIR_FLAG_REPEAT, unpack_chroma_u16x2};
use crate::helpers::{
    clamp_fast,
    fexp,
    flog,
    fmax,
    read_unchecked,
    sync_cube,
    to_u32_fast,
    workgroup_atomic_add_u32,
    write_unchecked,
};

/// Workgroup side for `flow_repeat_energy`.
const TILE: u32 = 16;

/// Element count of one `16x16` workgroup tile.
const TILE_LEN: usize = (TILE * TILE) as usize;

/// Thread count for `flow_repeat_decide` and `flow_emit_zero`.
const DECIDE_THREADS: u32 = 256;

/// Number of log-spaced histogram bins over `1e-8..=1.0`.
const HIST_BINS: usize = 64;

/// Lower energy bound of the log histogram.
const HIST_MIN: f32 = 1.0e-8;

/// Natural log of `HIST_MIN` (`ln(1e-8)`).
const LOG_HIST_MIN: f32 = -18.420_681;

/// Reciprocal of `0.0 - LOG_HIST_MIN` to map `ln(1e-8)..=0.0` onto `0.0..=1.0`.
const INV_LOG_HIST_RANGE: f32 = 1.0 / 18.420_681;

/// Absolute MSE threshold below which a pair is treated as an exact/lossless held repeat.
const ABS_REPEAT_MSE: f32 = (0.25 / 255.0) * (0.25 / 255.0);

/// Maximum single-block MSE allowed for a held repeat so sparse moving lines wake PatchMatch.
const MAX_LOCAL_REPEAT_MSE: f32 = 16.0 * ABS_REPEAT_MSE;

/// Word offset of `count` in `RepeatScratch::state`.
pub const STATE_COUNT: u32 = 8;

/// Word offset of `head` in `RepeatScratch::state`.
pub const STATE_HEAD: u32 = 9;

/// Word offset of `last_non_repeat_slot` in `RepeatScratch::state`.
pub const STATE_LAST_NON_REPEAT_SLOT: u32 = 10;

/// Word offset of `has_non_repeat` in `RepeatScratch::state`.
pub const STATE_HAS_NON_REPEAT: u32 = 11;

/// First word offset of `cut_counters[0..4]` in `RepeatScratch::state`.
pub const STATE_CUT_COUNTERS: u32 = 12;

/// Push constants for `flow_repeat_energy`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct RepeatEnergyPush {
    pub l1_width: u32,
    pub l1_height: u32,
    pub energy_width: u32,
    pub energy_height: u32,
    pub has_chroma: u32,
}

/// Push constants for `flow_repeat_decide`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct RepeatDecidePush {
    pub energy_count: u32,
    pub pair_slot: u32,
    pub flags_stride_words: u32,
    pub zero_groups_x: u32,
    pub l4_groups_x: u32,
    pub l4_groups_y: u32,
    pub l3_groups_x: u32,
    pub l3_groups_y: u32,
    pub l2_groups_x: u32,
    pub l2_groups_y: u32,
    pub l1_groups_x: u32,
    pub l1_groups_y: u32,
    pub ic_groups_x: u32,
    pub ic_groups_y: u32,
    pub subpixel_enabled: u32,
    pub has_l4: u32,
    pub l0_groups_x: u32,
    pub l0_groups_y: u32,
    pub pm_l1_groups_x: u32,
    pub pm_l1_groups_y: u32,
    pub pm_refine_groups_x: u32,
    pub pm_refine_groups_y: u32,
}

/// Push constants for `flow_emit_zero`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct EmitZeroPush {
    pub l1_blocks: u32,
    pub flow_base_words: u32,
    pub conf_base_words: u32,
}

/// Computes per-4x4-`L1`-block zero-shift MSE between consecutive frames (luma + optional chroma).
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and workgroup memory"
)]
#[spirv(compute(threads(16, 16, 1)))]
pub fn flow_repeat_energy(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(push_constant)] push: &RepeatEnergyPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] curr_luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] block_energies: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] prev_chroma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] curr_chroma: &[u32],
    #[spirv(workgroup)] sq_tile: &mut [f32; TILE_LEN],
) {
    let px = group.x * TILE + local.x;
    let py = group.y * TILE + local.y;
    let sq_diff = if px < push.l1_width && py < push.l1_height {
        let idx = py * push.l1_width + px;
        let diff = read_unchecked(curr_luma, idx) - read_unchecked(prev_luma, idx);
        let mut total_sq = diff * diff;
        if push.has_chroma != 0 {
            let (p_cb, p_cr) = unpack_chroma_u16x2(read_unchecked(prev_chroma, idx));
            let (c_cb, c_cr) = unpack_chroma_u16x2(read_unchecked(curr_chroma, idx));
            let d_cb = c_cb - p_cb;
            let d_cr = c_cr - p_cr;
            total_sq += d_cb * d_cb + d_cr * d_cr;
        }

        total_sq
    } else {
        0.0
    };

    let tile_pos = local.y * TILE + local.x;
    write_unchecked(sq_tile, tile_pos, sq_diff);
    sync_cube();

    if (local.x & 3) == 0 && (local.y & 3) == 0 {
        let bx = group.x * 4 + (local.x >> 2);
        let by = group.y * 4 + (local.y >> 2);
        if bx < push.energy_width && by < push.energy_height {
            let mut sum = 0.0_f32;
            let mut count = 0.0_f32;
            let mut sub_y = 0_u32;
            while sub_y < 4 {
                if py + sub_y < push.l1_height {
                    let row = (local.y + sub_y) * TILE + local.x;
                    let mut sub_x = 0_u32;
                    while sub_x < 4 {
                        if px + sub_x < push.l1_width {
                            sum += read_unchecked(sq_tile, row + sub_x);
                            count += 1.0;
                        }
                        sub_x += 1;
                    }
                }
                sub_y += 1;
            }
            write_unchecked(
                block_energies,
                by * push.energy_width + bx,
                sum / fmax(count, 1.0),
            );
        }
    }
}

#[inline(always)]
fn write_indirect(indirect: &mut [u32], slot: u32, x: u32, y: u32, z: u32) {
    let base = slot * 3;
    write_unchecked(indirect, base, x);
    write_unchecked(indirect, base + 1, y);
    write_unchecked(indirect, base + 2, z);
}

/// Decides whether the adjacent pair is a held repeat, updates the 8-entry non-repeat rolling
/// reference, resets cut counters, and populates all 9 indirect dispatch triples.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, storage buffers, and workgroup memory"
)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn flow_repeat_decide(
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &RepeatDecidePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] block_energies: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] state: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] flags: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] indirect: &mut [u32],
    #[spirv(workgroup)] hist: &mut [u32; HIST_BINS],
    #[spirv(workgroup)] max_scratch: &mut [f32; DECIDE_THREADS as usize],
) {
    if local_idx < HIST_BINS as u32 {
        write_unchecked(hist, local_idx, 0);
    }
    sync_cube();

    let mut local_max = 0.0_f32;
    let mut idx = local_idx;
    while idx < push.energy_count {
        let energy = read_unchecked(block_energies, idx);
        local_max = fmax(local_max, energy);
        let bin = if energy <= HIST_MIN {
            0_u32
        } else {
            let norm = (flog(energy) - LOG_HIST_MIN) * INV_LOG_HIST_RANGE;
            let scaled = clamp_fast(norm * ((HIST_BINS - 1) as f32), 0.0, (HIST_BINS - 1) as f32);
            to_u32_fast(scaled)
        };
        // SAFETY: `bin` is clamped to `0..HIST_BINS`.
        let bin_ref = unsafe { hist.index_unchecked_mut(bin as usize) };
        workgroup_atomic_add_u32(bin_ref, 1);
        idx += DECIDE_THREADS;
    }

    write_unchecked(max_scratch, local_idx, local_max);
    sync_cube();

    let mut stride = DECIDE_THREADS >> 1;
    while stride > 0 {
        if local_idx < stride {
            let other = read_unchecked(max_scratch, local_idx + stride);
            let cur = read_unchecked(max_scratch, local_idx);
            write_unchecked(max_scratch, local_idx, fmax(cur, other));
        }
        sync_cube();
        stride >>= 1;
    }

    if local_idx == 0 {
        let max_energy = read_unchecked(max_scratch, 0);
        let target_rank = (push.energy_count * 3).div_ceil(4);
        let mut accum = 0_u32;
        let mut p75_bin = 0_u32;
        let mut b = 0_u32;
        while b < HIST_BINS as u32 {
            accum += read_unchecked(hist, b);
            if accum >= target_rank {
                p75_bin = b;
                break;
            }
            b += 1;
        }

        let d_pair = if p75_bin == 0 {
            0.0_f32
        } else {
            let frac = (p75_bin as f32 + 0.5) / ((HIST_BINS - 1) as f32);
            fexp(LOG_HIST_MIN + frac * (-LOG_HIST_MIN))
        };

        let count = read_unchecked(state, STATE_COUNT).min(8);
        // Use the absolute MSE threshold plus localized max-energy guard so held-frame detection
        // is shift-invariant across reseeds while sparse moving chroma/luma lines wake PatchMatch.
        let is_repeat = d_pair < ABS_REPEAT_MSE && max_energy < MAX_LOCAL_REPEAT_MSE;

        let flag_idx = push.pair_slot * push.flags_stride_words;
        if is_repeat {
            write_unchecked(flags, flag_idx, PAIR_FLAG_REPEAT);
        } else {
            write_unchecked(flags, flag_idx, 0);
            let head = read_unchecked(state, STATE_HEAD) & 7;
            write_unchecked(state, head, d_pair.to_bits());
            write_unchecked(state, STATE_HEAD, (head + 1) & 7);
            if count < 8 {
                write_unchecked(state, STATE_COUNT, count + 1);
            }
        }

        // Reset cut counters for Stage 5; `last_non_repeat_slot` and `has_non_repeat` are updated
        // by Stage 5 (`flow_cut_decide`) only after Stage 4 writes `FlowRing[pair_slot]`.
        write_unchecked(state, STATE_CUT_COUNTERS, 0);
        write_unchecked(state, STATE_CUT_COUNTERS + 1, 0);
        write_unchecked(state, STATE_CUT_COUNTERS + 2, 0);
        write_unchecked(state, STATE_CUT_COUNTERS + 3, 0);

        if is_repeat {
            write_indirect(indirect, 0, push.zero_groups_x, 1, 1);
            write_indirect(indirect, 1, 0, 1, 1);
            write_indirect(indirect, 2, 0, 1, 1);
            write_indirect(indirect, 3, 0, 1, 1);
            write_indirect(indirect, 4, 0, 1, 1);
            write_indirect(indirect, 5, 0, 1, 1);
            write_indirect(indirect, 6, 0, 1, 1);
            write_indirect(indirect, 7, 0, 1, 1);
            write_indirect(indirect, 8, 0, 1, 1);
            write_indirect(indirect, 9, 0, 1, 1);
        } else {
            write_indirect(indirect, 0, 0, 1, 1);
            if push.has_l4 != 0 {
                write_indirect(indirect, 1, push.l4_groups_x, push.l4_groups_y, 2);
            } else {
                write_indirect(indirect, 1, 0, 1, 1);
            }
            write_indirect(indirect, 2, push.l3_groups_x, push.l3_groups_y, 2);
            write_indirect(indirect, 3, push.l2_groups_x, push.l2_groups_y, 2);
            write_indirect(indirect, 4, push.l1_groups_x, push.l1_groups_y, 2);
            if push.subpixel_enabled != 0 {
                write_indirect(indirect, 5, push.ic_groups_x, push.ic_groups_y, 2);
            } else {
                write_indirect(indirect, 5, 0, 1, 1);
            }
            write_indirect(indirect, 6, 1, 1, 1);
            write_indirect(indirect, 7, push.l0_groups_x, push.l0_groups_y, 2);
            write_indirect(indirect, 8, push.pm_l1_groups_x, push.pm_l1_groups_y, 2);
            write_indirect(indirect, 9, push.pm_refine_groups_x, push.pm_refine_groups_y, 2);
        }
    }
}

/// Emits zero forward/backward flows and `1.0` confidence for a held repeat pair.
#[spirv(compute(threads(256, 1, 1)))]
pub fn flow_emit_zero(
    #[spirv(global_invocation_id)] global: UVec3,
    #[spirv(push_constant)] push: &EmitZeroPush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] flow_fwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] flow_bwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] conf_fwd: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] conf_bwd: &mut [f32],
) {
    let block = global.x;
    if block >= push.l1_blocks {
        return;
    }

    let flow_idx = push.flow_base_words + block * 2;
    write_unchecked(flow_fwd, flow_idx, 0.0);
    write_unchecked(flow_fwd, flow_idx + 1, 0.0);
    write_unchecked(flow_bwd, flow_idx, 0.0);
    write_unchecked(flow_bwd, flow_idx + 1, 0.0);

    let conf_idx = push.conf_base_words + block;
    write_unchecked(conf_fwd, conf_idx, 1.0);
    write_unchecked(conf_bwd, conf_idx, 1.0);
}
