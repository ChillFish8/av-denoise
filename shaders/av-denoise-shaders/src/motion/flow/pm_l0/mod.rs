mod subgroup;
mod tiles;

use spirv_std::glam::UVec3;
use spirv_std::spirv;

pub use self::subgroup::{
    flow_pm_l0_int_refine_sub16_b8,
    flow_pm_l0_int_refine_sub32_b4,
    flow_pm_l0_int_refine_sub32_b8,
    flow_pm_l0_int_refine_sub64_b4,
};
use self::tiles::{load_prev_tile_8x8, read_packed_u16};
#[cfg(target_arch = "spirv")]
use super::pm_step::median4;
use super::read_l0_unorm16_raw;
#[cfg(target_arch = "spirv")]
use super::sample_sigma_median5;
#[cfg(target_arch = "spirv")]
use crate::helpers::{fmax, fmin, fround, read_unchecked, to_i32_fast};
use crate::helpers::{sclamp, sync_cube, write_unchecked};

/// Side length of the 14x14 `L0` mean-removed SAD window.
pub(super) const PATCH_SIDE: u32 = 14;

/// Pixel count of the 14x14 `L0` window (`196`).
pub(super) const PATCH_PIXELS: u32 = PATCH_SIDE * PATCH_SIDE;

/// Scale factor converting raw `unorm16` integer units (`0..=65_535`) to perceptual luma (`0.0..=2.0`).
pub(super) const UNORM16_SCALE: f32 = 2.0 / 65_535.0;

/// Combined scale converting exact integer `196 * |diff|` 14x14 SAD sums directly to perceptual
/// mean SAD (`(2.0 / 65_535.0) / (196.0 * 196.0)`).
pub(super) const INV_PATCH_PIXELS_SQ_SCALED: f32 =
    UNORM16_SCALE / (PATCH_PIXELS as f32 * PATCH_PIXELS as f32);

/// Shared `prev_l0` tile side length for an 8x8 workgroup of `L1` blocks (`7 * 4 + 14 = 42`).
pub(super) const PREV_TILE_SIDE_8X8: u32 = 42;

/// Packed `u32` row stride of the 42x42 `prev_l0` shared tile (`42 / 2 + 1 = 22` words).
pub(super) const PREV_TILE_ROW_WORDS_8X8: u32 = PREV_TILE_SIDE_8X8 / 2 + 1;

/// Packed `u32` word count of the 42x42 `prev_l0` shared tile (`42 * 22 = 924` words = `3,696 B`).
pub(super) const PREV_TILE_LEN_8X8: u32 = PREV_TILE_SIDE_8X8 * PREV_TILE_ROW_WORDS_8X8;

/// Shared `curr_l0` tile side length covering `step = 2` and `step = 1` local offsets (`14 + 6 = 20`).
pub(super) const CURR_TILE_SIDE: u32 = 20;

/// Packed `u32` row stride of a per-block 20x20 `curr_l0` shared tile (`20 / 2 + 1 = 11` words).
pub(super) const CURR_TILE_ROW_WORDS: u32 = CURR_TILE_SIDE / 2 + 1;

/// Packed `u32` word count of a per-block 20x20 `curr_l0` shared tile (`20 * 11 = 220` words = `880 B`).
pub(super) const CURR_TILE_U32_WORDS: u32 = CURR_TILE_SIDE * CURR_TILE_ROW_WORDS;

/// Minimum `L1` noise sigma above which `L0` noise regularization (`smooth_weight`,
/// `anchor_weight`, `noise_margin`) engages, calibrated to `sigma_l1 = 0.18 * sigma_0`.
#[cfg(target_arch = "spirv")]
const L0_SIGMA_FLOOR: f32 = 0.0035;

/// Push constants for `flow_pm_l0_int_refine` and its tiled and subgroup variants.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PmL0RefinePush {
    pub width: u32,
    pub height: u32,
    pub l1_width: u32,
    pub l1_height: u32,
    pub dir_stride_words: u32,
}

/// Per-block priors loaded from `in_flow_l1` and `pyramid_sigma`.
#[derive(Clone, Copy)]
pub(super) struct L0Priors {
    pub(super) smooth_weight: f32,
    pub(super) anchor_weight: f32,
    pub(super) noise_margin: f32,
    pub(super) anchor_x: i32,
    pub(super) anchor_y: i32,
    pub(super) med_x: i32,
    pub(super) med_y: i32,
}

/// Per-block geometry and direction parameters for `L0` 14x14 patch evaluation.
#[derive(Clone, Copy)]
pub(super) struct L0BlockCtx {
    pub(super) dir: u32,
    pub(super) row_words: u32,
    pub(super) max_x: i32,
    pub(super) max_y: i32,
    pub(super) origin_x: i32,
    pub(super) origin_y: i32,
}

/// Evaluates a contiguous 14x14 raw mean-removed SAD on `L0` perceptual luma in exact unscaled
/// `unorm16` integer units, reusing `src_sum_u32`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn eval_l0_mrsad_14x14(
    ctx: L0BlockCtx,
    prev_l0: &[u32],
    curr_l0: &[u32],
    vx: i32,
    vy: i32,
    src_sum_u32: u32,
) -> f32 {
    let mut dst_sum_u32 = 0_u32;
    let mut row = 0_i32;
    while row < 14 {
        let ty = sclamp(ctx.origin_y + row + vy, 0, ctx.max_y) as u32;
        let mut col = 0_i32;
        while col < 14 {
            let tx = sclamp(ctx.origin_x + col + vx, 0, ctx.max_x) as u32;
            dst_sum_u32 += if ctx.dir == 0 {
                read_l0_unorm16_raw(curr_l0, ctx.row_words, tx, ty)
            } else {
                read_l0_unorm16_raw(prev_l0, ctx.row_words, tx, ty)
            };
            col += 1;
        }
        row += 1;
    }

    let sum_diff = src_sum_u32 as i32 - dst_sum_u32 as i32;
    let mut sad_u32 = 0_u32;
    let mut row2 = 0_i32;
    while row2 < 14 {
        let sy = sclamp(ctx.origin_y + row2, 0, ctx.max_y) as u32;
        let ty = sclamp(ctx.origin_y + row2 + vy, 0, ctx.max_y) as u32;
        let mut col2 = 0_i32;
        while col2 < 14 {
            let sx = sclamp(ctx.origin_x + col2, 0, ctx.max_x) as u32;
            let tx = sclamp(ctx.origin_x + col2 + vx, 0, ctx.max_x) as u32;
            let (src_val, dst_val) = if ctx.dir == 0 {
                (
                    read_l0_unorm16_raw(prev_l0, ctx.row_words, sx, sy) as i32,
                    read_l0_unorm16_raw(curr_l0, ctx.row_words, tx, ty) as i32,
                )
            } else {
                (
                    read_l0_unorm16_raw(curr_l0, ctx.row_words, sx, sy) as i32,
                    read_l0_unorm16_raw(prev_l0, ctx.row_words, tx, ty) as i32,
                )
            };
            let diff = (src_val - dst_val) * (PATCH_PIXELS as i32) - sum_diff;
            sad_u32 += diff.unsigned_abs();
            col2 += 1;
        }
        row2 += 1;
    }

    sad_u32 as f32 * INV_PATCH_PIXELS_SQ_SCALED
}

/// Evaluates a 14x14 mean-removed SAD reading `src` from the packed `u32` 42x22 `prev_tile`,
/// bit-identical to `eval_l0_mrsad_14x14`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 14x14 L0 mean-removed SAD from packed prev_tile and global target plane"
)]
fn eval_l0_mrsad_14x14_tiled(
    ctx: L0BlockCtx,
    prev_tile: &[u32; PREV_TILE_LEN_8X8 as usize],
    base_tx: u32,
    base_ty: u32,
    tile_parity: u32,
    prev_l0: &[u32],
    curr_l0: &[u32],
    vx: i32,
    vy: i32,
    src_sum_u32: u32,
) -> f32 {
    let mut dst_sum_u32 = 0_u32;
    let mut row = 0_i32;
    while row < 14 {
        let ty = sclamp(ctx.origin_y + row + vy, 0, ctx.max_y) as u32;
        let mut col = 0_i32;
        while col < 14 {
            let tx = sclamp(ctx.origin_x + col + vx, 0, ctx.max_x) as u32;
            dst_sum_u32 += if ctx.dir == 0 {
                read_l0_unorm16_raw(curr_l0, ctx.row_words, tx, ty)
            } else {
                read_l0_unorm16_raw(prev_l0, ctx.row_words, tx, ty)
            };
            col += 1;
        }
        row += 1;
    }

    let sum_diff = src_sum_u32 as i32 - dst_sum_u32 as i32;
    let x_base = base_tx + tile_parity;
    let mut sad_u32 = 0_u32;
    let mut row2 = 0_u32;
    while row2 < PATCH_SIDE {
        let tile_row = (base_ty + row2) * PREV_TILE_ROW_WORDS_8X8;
        let ty = sclamp(ctx.origin_y + row2 as i32 + vy, 0, ctx.max_y) as u32;
        let mut col2 = 0_u32;
        while col2 < PATCH_SIDE {
            let tx = sclamp(ctx.origin_x + col2 as i32 + vx, 0, ctx.max_x) as u32;
            let src_val = read_packed_u16(prev_tile, tile_row, x_base + col2) as i32;
            let dst_val = if ctx.dir == 0 {
                read_l0_unorm16_raw(curr_l0, ctx.row_words, tx, ty) as i32
            } else {
                read_l0_unorm16_raw(prev_l0, ctx.row_words, tx, ty) as i32
            };
            let diff = (src_val - dst_val) * (PATCH_PIXELS as i32) - sum_diff;
            sad_u32 += diff.unsigned_abs();
            col2 += 1;
        }
        row2 += 1;
    }

    sad_u32 as f32 * INV_PATCH_PIXELS_SQ_SCALED
}

/// Scores an `L0` candidate with a `±3` quantization deadzone around `med` and a tiny anchor
/// tie-breaker.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn score_l0_candidate(mrsad: f32, vx: i32, vy: i32, priors: L0Priors) -> f32 {
    let dx = (vx - priors.med_x).abs();
    let dy = (vy - priors.med_y).abs();
    let dead_x = if dx > 3 { dx - 3 } else { 0 };
    let dead_y = if dy > 3 { dy - 3 } else { 0 };
    let deadzone_dist = dead_x + dead_y;
    let anchor_tie =
        ((vx - priors.anchor_x).abs() + (vy - priors.anchor_y).abs()) as f32 * priors.anchor_weight;

    mrsad + fmin(deadzone_dist as f32, 4.0) * priors.smooth_weight + anchor_tie
}

/// Loads `smooth_weight`, `anchor`, and 4-neighbor `med` for one `L1` block.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "gathers per-block sigma weight, anchor vector, and 4-neighbor median vector"
)]
pub(super) fn load_block_priors(
    dir: u32,
    bx: u32,
    by: u32,
    l1_width: u32,
    l1_height: u32,
    base: u32,
    self_idx: u32,
    in_flow_l1: &[f32],
    prev_sigma: &[f32],
    curr_sigma: &[f32],
) -> L0Priors {
    let local_sigma = if dir == 0 {
        sample_sigma_median5(prev_sigma, 0, l1_width, l1_height, bx, by, 4)
    } else {
        sample_sigma_median5(curr_sigma, 0, l1_width, l1_height, bx, by, 4)
    };
    let excess_sigma = fmax(local_sigma - L0_SIGMA_FLOOR, 0.0);
    let smooth_weight = 0.0003 + 0.75 * excess_sigma;
    let anchor_weight = 0.0003 + 0.25 * excess_sigma;
    let noise_margin = 0.85 * excess_sigma;
    let anchor_x = to_i32_fast(fround(read_unchecked(in_flow_l1, self_idx))) * 4;
    let anchor_y = to_i32_fast(fround(read_unchecked(in_flow_l1, self_idx + 1))) * 4;

    let l1_max_x = l1_width as i32 - 1;
    let l1_max_y = l1_height as i32 - 1;
    let lx = sclamp(bx as i32 - 1, 0, l1_max_x) as u32;
    let rx = sclamp(bx as i32 + 1, 0, l1_max_x) as u32;
    let uy = sclamp(by as i32 - 1, 0, l1_max_y) as u32;
    let dy = sclamp(by as i32 + 1, 0, l1_max_y) as u32;
    let med_x = to_i32_fast(fround(
        median4(
            read_unchecked(in_flow_l1, base + (by * l1_width + lx) * 2),
            read_unchecked(in_flow_l1, base + (by * l1_width + rx) * 2),
            read_unchecked(in_flow_l1, base + (uy * l1_width + bx) * 2),
            read_unchecked(in_flow_l1, base + (dy * l1_width + bx) * 2),
        ) * 4.0,
    ));
    let med_y = to_i32_fast(fround(
        median4(
            read_unchecked(in_flow_l1, base + (by * l1_width + lx) * 2 + 1),
            read_unchecked(in_flow_l1, base + (by * l1_width + rx) * 2 + 1),
            read_unchecked(in_flow_l1, base + (uy * l1_width + bx) * 2 + 1),
            read_unchecked(in_flow_l1, base + (dy * l1_width + bx) * 2 + 1),
        ) * 4.0,
    ));

    L0Priors {
        smooth_weight,
        anchor_weight,
        noise_margin,
        anchor_x,
        anchor_y,
        med_x,
        med_y,
    }
}

/// Runs the shared exact `L0` candidate search (`anchor`, bit-exact gain-gate early-out, `med`,
/// `zero`, `step = 2`, `step = 1`, gain gate) using `$eval` to score each `(vx, vy)` candidate.
macro_rules! run_exact_l0_search {
    ($priors:ident, $src_mad:ident, |$vx:ident, $vy:ident| $eval:expr) => {{
        let ($vx, $vy) = ($priors.anchor_x, $priors.anchor_y);
        let anchor_sad = $eval;
        let gain_possible = $priors.noise_margin < 0.95 * anchor_sad;

        if !gain_possible {
            ($priors.anchor_x, $priors.anchor_y, anchor_sad)
        } else {
            let mut best_vx = $priors.anchor_x;
            let mut best_vy = $priors.anchor_y;
            let mut best_sad = anchor_sad;
            let mut best_score = score_l0_candidate(anchor_sad, best_vx, best_vy, $priors);

            if $priors.med_x != best_vx || $priors.med_y != best_vy {
                let ($vx, $vy) = ($priors.med_x, $priors.med_y);
                let med_sad = $eval;
                let med_score = score_l0_candidate(med_sad, $vx, $vy, $priors);
                if med_score < best_score {
                    best_score = med_score;
                    best_sad = med_sad;
                    best_vx = $vx;
                    best_vy = $vy;
                }
            }

            if ($priors.anchor_x != 0 || $priors.anchor_y != 0)
                && ($priors.med_x != 0 || $priors.med_y != 0)
            {
                let ($vx, $vy) = (0_i32, 0_i32);
                let zero_sad = $eval;
                let zero_score = score_l0_candidate(zero_sad, 0, 0, $priors);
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
                            let $vx = cx + ox;
                            let $vy = cy + oy;
                            let cand_sad = $eval;
                            let cand_score = score_l0_candidate(cand_sad, $vx, $vy, $priors);
                            if cand_score < best_score {
                                best_score = cand_score;
                                best_sad = cand_sad;
                                best_vx = $vx;
                                best_vy = $vy;
                            }
                        }
                        ox += step;
                    }
                    oy += step;
                }
                step >>= 1;
            }

            let moved_from_anchor = (best_vx != $priors.anchor_x) || (best_vy != $priors.anchor_y);
            let gain_ok =
                (best_sad < 0.93 * $src_mad) && (best_sad + $priors.noise_margin < 0.95 * anchor_sad);
            if moved_from_anchor && !gain_ok {
                best_vx = $priors.anchor_x;
                best_vy = $priors.anchor_y;
                best_sad = anchor_sad;
            }

            (best_vx, best_vy, best_sad)
        }
    }};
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_l0: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] curr_l0: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] in_flow_l1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_xy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] curr_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_cost: &mut [f32],
) {
    let bx = global.x;
    let by = global.y;
    if bx >= push.l1_width || by >= push.l1_height {
        return;
    }

    let dir = global.z;
    let base = dir * push.dir_stride_words;
    let block_idx = by * push.l1_width + bx;
    let self_idx = base + block_idx * 2;
    let cost_idx = dir * (push.dir_stride_words >> 1) + block_idx;
    let priors = load_block_priors(
        dir,
        bx,
        by,
        push.l1_width,
        push.l1_height,
        base,
        self_idx,
        in_flow_l1,
        prev_sigma,
        curr_sigma,
    );
    let ctx = L0BlockCtx {
        dir,
        row_words: push.width.div_ceil(2),
        max_x: push.width as i32 - 1,
        max_y: push.height as i32 - 1,
        origin_x: (bx * 4) as i32 - 5,
        origin_y: (by * 4) as i32 - 5,
    };

    // Preserve chroma-locked or propagated L1 vectors when L0 luma has no structure above noise.
    let mut src_sum_u32 = 0_u32;
    let mut row = 0_i32;
    while row < 14 {
        let sy = sclamp(ctx.origin_y + row, 0, ctx.max_y) as u32;
        let mut col = 0_i32;
        while col < 14 {
            let sx = sclamp(ctx.origin_x + col, 0, ctx.max_x) as u32;
            src_sum_u32 += if dir == 0 {
                read_l0_unorm16_raw(prev_l0, ctx.row_words, sx, sy)
            } else {
                read_l0_unorm16_raw(curr_l0, ctx.row_words, sx, sy)
            };
            col += 1;
        }
        row += 1;
    }

    let src_sum_i32 = src_sum_u32 as i32;
    let mut src_abs_sum_u32 = 0_u32;
    let mut row2 = 0_i32;
    while row2 < 14 {
        let sy = sclamp(ctx.origin_y + row2, 0, ctx.max_y) as u32;
        let mut col2 = 0_i32;
        while col2 < 14 {
            let sx = sclamp(ctx.origin_x + col2, 0, ctx.max_x) as u32;
            let sample = if dir == 0 {
                read_l0_unorm16_raw(prev_l0, ctx.row_words, sx, sy) as i32
            } else {
                read_l0_unorm16_raw(curr_l0, ctx.row_words, sx, sy) as i32
            };
            src_abs_sum_u32 += (sample * (PATCH_PIXELS as i32) - src_sum_i32).unsigned_abs();
            col2 += 1;
        }
        row2 += 1;
    }

    let src_mad = src_abs_sum_u32 as f32 * INV_PATCH_PIXELS_SQ_SCALED;
    if src_mad < 0.001 {
        write_unchecked(out_xy, self_idx, priors.anchor_x as f32);
        write_unchecked(out_xy, self_idx + 1, priors.anchor_y as f32);
        write_unchecked(out_cost, cost_idx, 0.0_f32);

        return;
    }

    let (best_vx, best_vy, best_sad) = run_exact_l0_search!(priors, src_mad, |vx, vy| {
        eval_l0_mrsad_14x14(ctx, prev_l0, curr_l0, vx, vy, src_sum_u32)
    });

    write_unchecked(out_xy, self_idx, best_vx as f32);
    write_unchecked(out_xy, self_idx + 1, best_vy as f32);
    write_unchecked(out_cost, cost_idx, best_sad);
}

/// Exact deterministic 8x8 workgroup variant of `flow_pm_l0_int_refine` with a packed `u32` 42x22
/// `prev_l0` tile (`3,696 B`), bit-identical to `flow_pm_l0_int_refine`.
#[expect(
    clippy::too_many_arguments,
    reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and workgroup tile"
)]
#[spirv(compute(threads(8, 8, 1)))]
pub fn flow_pm_l0_int_refine_wg8x8_tiled(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(local_invocation_index)] local_idx: u32,
    #[spirv(push_constant)] push: &PmL0RefinePush,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_l0: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] curr_l0: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] in_flow_l1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_xy: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] curr_sigma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_cost: &mut [f32],
    #[spirv(workgroup)] prev_tile: &mut [u32; PREV_TILE_LEN_8X8 as usize],
) {
    let dir = group.z;
    let row_words = push.width.div_ceil(2);
    let l0_max_x = push.width as i32 - 1;
    let l0_max_y = push.height as i32 - 1;
    let tile_origin_x = (group.x * 32) as i32 - 5;
    let tile_origin_y = (group.y * 32) as i32 - 5;
    let tile_parity = load_prev_tile_8x8(
        prev_tile,
        local_idx,
        dir,
        row_words,
        l0_max_x,
        l0_max_y,
        tile_origin_x,
        tile_origin_y,
        prev_l0,
        curr_l0,
    );
    sync_cube();

    let bx = group.x * 8 + local.x;
    let by = group.y * 8 + local.y;
    if bx >= push.l1_width || by >= push.l1_height {
        return;
    }

    let base = dir * push.dir_stride_words;
    let block_idx = by * push.l1_width + bx;
    let self_idx = base + block_idx * 2;
    let cost_idx = dir * (push.dir_stride_words >> 1) + block_idx;
    let priors = load_block_priors(
        dir,
        bx,
        by,
        push.l1_width,
        push.l1_height,
        base,
        self_idx,
        in_flow_l1,
        prev_sigma,
        curr_sigma,
    );
    let ctx = L0BlockCtx {
        dir,
        row_words,
        max_x: l0_max_x,
        max_y: l0_max_y,
        origin_x: (bx * 4) as i32 - 5,
        origin_y: (by * 4) as i32 - 5,
    };
    let base_tx = local.x * 4;
    let base_ty = local.y * 4;
    let x_base = base_tx + tile_parity;

    let mut src_sum_u32 = 0_u32;
    let mut row = 0_u32;
    while row < PATCH_SIDE {
        let tile_row = (base_ty + row) * PREV_TILE_ROW_WORDS_8X8;
        let mut col = 0_u32;
        while col < PATCH_SIDE {
            src_sum_u32 += read_packed_u16(prev_tile, tile_row, x_base + col);
            col += 1;
        }
        row += 1;
    }

    let src_sum_i32 = src_sum_u32 as i32;
    let mut src_abs_sum_u32 = 0_u32;
    let mut row2 = 0_u32;
    while row2 < PATCH_SIDE {
        let tile_row = (base_ty + row2) * PREV_TILE_ROW_WORDS_8X8;
        let mut col2 = 0_u32;
        while col2 < PATCH_SIDE {
            let sample = read_packed_u16(prev_tile, tile_row, x_base + col2) as i32;
            src_abs_sum_u32 += (sample * (PATCH_PIXELS as i32) - src_sum_i32).unsigned_abs();
            col2 += 1;
        }
        row2 += 1;
    }

    let src_mad = src_abs_sum_u32 as f32 * INV_PATCH_PIXELS_SQ_SCALED;
    if src_mad < 0.001 {
        write_unchecked(out_xy, self_idx, priors.anchor_x as f32);
        write_unchecked(out_xy, self_idx + 1, priors.anchor_y as f32);
        write_unchecked(out_cost, cost_idx, 0.0_f32);

        return;
    }

    let (best_vx, best_vy, best_sad) = run_exact_l0_search!(priors, src_mad, |vx, vy| {
        eval_l0_mrsad_14x14_tiled(
            ctx,
            prev_tile,
            base_tx,
            base_ty,
            tile_parity,
            prev_l0,
            curr_l0,
            vx,
            vy,
            src_sum_u32,
        )
    });

    write_unchecked(out_xy, self_idx, best_vx as f32);
    write_unchecked(out_xy, self_idx + 1, best_vy as f32);
    write_unchecked(out_cost, cost_idx, best_sad);
}
