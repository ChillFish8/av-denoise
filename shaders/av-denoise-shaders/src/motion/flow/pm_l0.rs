use spirv_std::glam::UVec3;
use spirv_std::spirv;

#[cfg(target_arch = "spirv")]
use super::pm_step::median4;
use super::read_l0_unorm16;
#[cfg(target_arch = "spirv")]
use super::sample_sigma_median5;
#[cfg(target_arch = "spirv")]
use crate::helpers::{fmax, fmin, fround, to_i32_fast};
use crate::helpers::{
    plane_broadcast,
    plane_broadcast_u32,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    sync_plane,
    unroll,
    write_unchecked,
};

/// Side length of the 14x14 `L0` mean-removed SAD window.
const PATCH_SIDE: u32 = 14;

/// Pixel count of the 14x14 `L0` window (`196`).
const PATCH_PIXELS: u32 = PATCH_SIDE * PATCH_SIDE;

/// Reciprocal of `PATCH_PIXELS` (`1.0 / 196.0`).
const INV_PATCH_PIXELS: f32 = 1.0 / 196.0;

/// Shared `prev_l0` tile side length for an 8x8 workgroup of `L1` blocks (`7 * 4 + 14 = 42`).
const PREV_TILE_SIDE_8X8: u32 = 42;

/// Element count of the 42x42 `prev_l0` shared tile (`1,764` floats = `7,056 B`).
const PREV_TILE_LEN_8X8: u32 = PREV_TILE_SIDE_8X8 * PREV_TILE_SIDE_8X8;

/// Shared `curr_l0` tile side length covering `step = 2` and `step = 1` local offsets (`14 + 6 = 20`).
const CURR_TILE_SIDE: u32 = 20;

/// Element count of the 20x20 `curr_l0` shared tile (`400` floats = `1,600 B` per block).
const CURR_TILE_LEN: u32 = CURR_TILE_SIDE * CURR_TILE_SIDE;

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
struct L0Priors {
    smooth_weight: f32,
    anchor_weight: f32,
    noise_margin: f32,
    anchor_x: i32,
    anchor_y: i32,
    med_x: i32,
    med_y: i32,
}

/// Per-block geometry and direction parameters for `L0` 14x14 patch evaluation.
#[derive(Clone, Copy)]
struct L0BlockCtx {
    dir: u32,
    row_words: u32,
    max_x: i32,
    max_y: i32,
    origin_x: i32,
    origin_y: i32,
}

/// Evaluates a contiguous 14x14 raw mean-removed SAD on `L0` perceptual luma, reusing `src_sum`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn eval_l0_mrsad_14x14(
    ctx: L0BlockCtx,
    prev_l0: &[u32],
    curr_l0: &[u32],
    vx: i32,
    vy: i32,
    src_sum: f32,
) -> f32 {
    let mut dst_sum = 0.0_f32;
    let mut row = 0_i32;
    while row < 14 {
        let ty = sclamp(ctx.origin_y + row + vy, 0, ctx.max_y) as u32;
        let mut col = 0_i32;
        while col < 14 {
            let tx = sclamp(ctx.origin_x + col + vx, 0, ctx.max_x) as u32;
            dst_sum += if ctx.dir == 0 {
                read_l0_unorm16(curr_l0, ctx.row_words, tx, ty)
            } else {
                read_l0_unorm16(prev_l0, ctx.row_words, tx, ty)
            };
            col += 1;
        }
        row += 1;
    }

    let mean_diff = (src_sum - dst_sum) * INV_PATCH_PIXELS;
    let mut sad = 0.0_f32;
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
                    read_l0_unorm16(prev_l0, ctx.row_words, sx, sy),
                    read_l0_unorm16(curr_l0, ctx.row_words, tx, ty),
                )
            } else {
                (
                    read_l0_unorm16(curr_l0, ctx.row_words, sx, sy),
                    read_l0_unorm16(prev_l0, ctx.row_words, tx, ty),
                )
            };
            let diff = src_val - dst_val - mean_diff;
            sad += diff.abs();
            col2 += 1;
        }
        row2 += 1;
    }

    sad * INV_PATCH_PIXELS
}

/// Evaluates a 14x14 mean-removed SAD reading `src` from the shared 42x42 `prev_tile`, bit-identical
/// to `eval_l0_mrsad_14x14`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 14x14 L0 mean-removed SAD from shared prev_tile and global target plane"
)]
fn eval_l0_mrsad_14x14_tiled(
    ctx: L0BlockCtx,
    prev_tile: &[f32; PREV_TILE_LEN_8X8 as usize],
    base_tx: u32,
    base_ty: u32,
    prev_l0: &[u32],
    curr_l0: &[u32],
    vx: i32,
    vy: i32,
    src_sum: f32,
) -> f32 {
    let mut dst_sum = 0.0_f32;
    let mut row = 0_i32;
    while row < 14 {
        let ty = sclamp(ctx.origin_y + row + vy, 0, ctx.max_y) as u32;
        let mut col = 0_i32;
        while col < 14 {
            let tx = sclamp(ctx.origin_x + col + vx, 0, ctx.max_x) as u32;
            dst_sum += if ctx.dir == 0 {
                read_l0_unorm16(curr_l0, ctx.row_words, tx, ty)
            } else {
                read_l0_unorm16(prev_l0, ctx.row_words, tx, ty)
            };
            col += 1;
        }
        row += 1;
    }

    let mean_diff = (src_sum - dst_sum) * INV_PATCH_PIXELS;
    let mut sad = 0.0_f32;
    let mut row2 = 0_u32;
    while row2 < PATCH_SIDE {
        let tile_row = (base_ty + row2) * PREV_TILE_SIDE_8X8 + base_tx;
        let ty = sclamp(ctx.origin_y + row2 as i32 + vy, 0, ctx.max_y) as u32;
        let mut col2 = 0_u32;
        while col2 < PATCH_SIDE {
            let tx = sclamp(ctx.origin_x + col2 as i32 + vx, 0, ctx.max_x) as u32;
            let src_val = read_unchecked(prev_tile, tile_row + col2);
            let dst_val = if ctx.dir == 0 {
                read_l0_unorm16(curr_l0, ctx.row_words, tx, ty)
            } else {
                read_l0_unorm16(prev_l0, ctx.row_words, tx, ty)
            };
            let diff = src_val - dst_val - mean_diff;
            sad += diff.abs();
            col2 += 1;
        }
        row2 += 1;
    }

    sad * INV_PATCH_PIXELS
}

/// Scores an `L0` candidate with a `±3` quantization deadzone around `med` and a tiny anchor
/// tie-breaker.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn score_l0_candidate(mrsad: f32, vx: i32, vy: i32, priors: L0Priors) -> f32 {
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
fn load_block_priors(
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

/// Cooperatively loads the 20x20 target `L0` tile anchored at `(tile_origin_x, tile_origin_y)`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative tile loader takes tile buffer, plane buffers, and anchor coordinates"
)]
fn load_curr_tile_20x20<const TILE_WORDS: usize>(
    tile: &mut [f32; TILE_WORDS],
    tile_base_offset: u32,
    lane: u32,
    lane_stride: u32,
    ctx: L0BlockCtx,
    prev_l0: &[u32],
    curr_l0: &[u32],
    tile_origin_x: i32,
    tile_origin_y: i32,
) {
    let mut idx = lane;
    while idx < CURR_TILE_LEN {
        let ty = idx / CURR_TILE_SIDE;
        let tx = idx - ty * CURR_TILE_SIDE;
        let sx = sclamp(tile_origin_x + tx as i32, 0, ctx.max_x) as u32;
        let sy = sclamp(tile_origin_y + ty as i32, 0, ctx.max_y) as u32;
        let val = if ctx.dir == 0 {
            read_l0_unorm16(curr_l0, ctx.row_words, sx, sy)
        } else {
            read_l0_unorm16(prev_l0, ctx.row_words, sx, sy)
        };
        write_unchecked(tile, tile_base_offset + idx, val);
        idx += lane_stride;
    }
}

/// Runs the shared exact `L0` candidate search (`anchor`, `med`, `zero`, `step = 2`, `step = 1`,
/// gain gate) using `$eval` to score each `(vx, vy)` candidate.
macro_rules! run_exact_l0_search {
    ($priors:ident, $src_mad:ident, |$vx:ident, $vy:ident| $eval:expr) => {{
        let ($vx, $vy) = ($priors.anchor_x, $priors.anchor_y);
        let anchor_sad = $eval;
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

        if ($priors.anchor_x != 0 || $priors.anchor_y != 0) && ($priors.med_x != 0 || $priors.med_y != 0) {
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
        let gain_ok = (best_sad < 0.93 * $src_mad) && (best_sad + $priors.noise_margin < 0.95 * anchor_sad);
        if moved_from_anchor && !gain_ok {
            best_vx = $priors.anchor_x;
            best_vy = $priors.anchor_y;
            best_sad = anchor_sad;
        }

        (best_vx, best_vy, best_sad)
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
    let mut src_sum = 0.0_f32;
    let mut row = 0_i32;
    while row < 14 {
        let sy = sclamp(ctx.origin_y + row, 0, ctx.max_y) as u32;
        let mut col = 0_i32;
        while col < 14 {
            let sx = sclamp(ctx.origin_x + col, 0, ctx.max_x) as u32;
            src_sum += if dir == 0 {
                read_l0_unorm16(prev_l0, ctx.row_words, sx, sy)
            } else {
                read_l0_unorm16(curr_l0, ctx.row_words, sx, sy)
            };
            col += 1;
        }
        row += 1;
    }

    let src_mean = src_sum * INV_PATCH_PIXELS;
    let mut src_abs_sum = 0.0_f32;
    let mut row2 = 0_i32;
    while row2 < 14 {
        let sy = sclamp(ctx.origin_y + row2, 0, ctx.max_y) as u32;
        let mut col2 = 0_i32;
        while col2 < 14 {
            let sx = sclamp(ctx.origin_x + col2, 0, ctx.max_x) as u32;
            let sample = if dir == 0 {
                read_l0_unorm16(prev_l0, ctx.row_words, sx, sy)
            } else {
                read_l0_unorm16(curr_l0, ctx.row_words, sx, sy)
            };
            src_abs_sum += (sample - src_mean).abs();
            col2 += 1;
        }
        row2 += 1;
    }

    let src_mad = src_abs_sum * INV_PATCH_PIXELS;
    if src_mad < 0.001 {
        write_unchecked(out_xy, self_idx, priors.anchor_x as f32);
        write_unchecked(out_xy, self_idx + 1, priors.anchor_y as f32);
        write_unchecked(out_cost, cost_idx, 0.0_f32);

        return;
    }

    let (best_vx, best_vy, best_sad) = run_exact_l0_search!(priors, src_mad, |vx, vy| {
        eval_l0_mrsad_14x14(ctx, prev_l0, curr_l0, vx, vy, src_sum)
    });

    write_unchecked(out_xy, self_idx, best_vx as f32);
    write_unchecked(out_xy, self_idx + 1, best_vy as f32);
    write_unchecked(out_cost, cost_idx, best_sad);
}

/// Exact deterministic 8x8 workgroup variant of `flow_pm_l0_int_refine` with a shared 42x42
/// `prev_l0` tile (`7,056 B`), bit-identical to `flow_pm_l0_int_refine`.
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
    #[spirv(workgroup)] prev_tile: &mut [f32; PREV_TILE_LEN_8X8 as usize],
) {
    let dir = group.z;
    let row_words = push.width.div_ceil(2);
    let l0_max_x = push.width as i32 - 1;
    let l0_max_y = push.height as i32 - 1;
    let tile_origin_x = (group.x * 32) as i32 - 5;
    let tile_origin_y = (group.y * 32) as i32 - 5;

    let mut idx = local_idx;
    while idx < PREV_TILE_LEN_8X8 {
        let ty = idx / PREV_TILE_SIDE_8X8;
        let tx = idx - ty * PREV_TILE_SIDE_8X8;
        let sx = sclamp(tile_origin_x + tx as i32, 0, l0_max_x) as u32;
        let sy = sclamp(tile_origin_y + ty as i32, 0, l0_max_y) as u32;
        let val = if dir == 0 {
            read_l0_unorm16(prev_l0, row_words, sx, sy)
        } else {
            read_l0_unorm16(curr_l0, row_words, sx, sy)
        };
        write_unchecked(prev_tile, idx, val);
        idx += 64;
    }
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

    let mut src_sum = 0.0_f32;
    let mut row = 0_u32;
    while row < PATCH_SIDE {
        let tile_row = (base_ty + row) * PREV_TILE_SIDE_8X8 + base_tx;
        let mut col = 0_u32;
        while col < PATCH_SIDE {
            src_sum += read_unchecked(prev_tile, tile_row + col);
            col += 1;
        }
        row += 1;
    }

    let src_mean = src_sum * INV_PATCH_PIXELS;
    let mut src_abs_sum = 0.0_f32;
    let mut row2 = 0_u32;
    while row2 < PATCH_SIDE {
        let tile_row = (base_ty + row2) * PREV_TILE_SIDE_8X8 + base_tx;
        let mut col2 = 0_u32;
        while col2 < PATCH_SIDE {
            let sample = read_unchecked(prev_tile, tile_row + col2);
            src_abs_sum += (sample - src_mean).abs();
            col2 += 1;
        }
        row2 += 1;
    }

    let src_mad = src_abs_sum * INV_PATCH_PIXELS;
    if src_mad < 0.001 {
        write_unchecked(out_xy, self_idx, priors.anchor_x as f32);
        write_unchecked(out_xy, self_idx + 1, priors.anchor_y as f32);
        write_unchecked(out_cost, cost_idx, 0.0_f32);

        return;
    }

    let (best_vx, best_vy, best_sad) = run_exact_l0_search!(priors, src_mad, |vx, vy| {
        eval_l0_mrsad_14x14_tiled(
            ctx, prev_tile, base_tx, base_ty, prev_l0, curr_l0, vx, vy, src_sum,
        )
    });

    write_unchecked(out_xy, self_idx, best_vx as f32);
    write_unchecked(out_xy, self_idx + 1, best_vy as f32);
    write_unchecked(out_cost, cost_idx, best_sad);
}

/// Evaluates one Stage-B global candidate across a subgroup using pre-demeaned `sv_d` in registers.
macro_rules! eval_l0_sub_global {
    (
        $sub_w:literal,
        $k_count:literal,
        $lane:ident,
        $ctx:ident,
        $prev_l0:ident,
        $curr_l0:ident,
        $sv_d:ident,
        $cand_x:expr,
        $cand_y:expr
    ) => {{
        let cand_x_val: i32 = $cand_x;
        let cand_y_val: i32 = $cand_y;
        let mut dst_vals = [0.0_f32; $k_count];
        let mut dst_part = 0.0_f32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let row = (p / PATCH_SIDE) as i32;
                let col = (p % PATCH_SIDE) as i32;
                let tx = sclamp($ctx.origin_x + col + cand_x_val, 0, $ctx.max_x) as u32;
                let ty = sclamp($ctx.origin_y + row + cand_y_val, 0, $ctx.max_y) as u32;
                let sample = if $ctx.dir == 0 {
                    read_l0_unorm16($curr_l0, $ctx.row_words, tx, ty)
                } else {
                    read_l0_unorm16($prev_l0, $ctx.row_words, tx, ty)
                };
                dst_vals[STEP as usize] = sample;
                dst_part += sample;
            }
        });

        let dst_mean = plane_sum(dst_part) * INV_PATCH_PIXELS;
        let mut sad_part = 0.0_f32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                sad_part += ($sv_d[STEP as usize] - dst_vals[STEP as usize] + dst_mean).abs();
            }
        });

        plane_sum(sad_part) * INV_PATCH_PIXELS
    }};
}

/// Evaluates one candidate from the per-subgroup 20x20 shared target tile using precomputed `base_off`.
macro_rules! eval_l0_sub_tile {
    (
        $sub_w:literal,
        $k_count:literal,
        $lane:ident,
        $tile:ident,
        $tile_base_offset:ident,
        $base_off:ident,
        $sv_d:ident,
        $rel_dx:expr,
        $rel_dy:expr
    ) => {{
        let rel_base = $tile_base_offset + ($rel_dy) * CURR_TILE_SIDE + ($rel_dx);
        let mut dst_vals = [0.0_f32; $k_count];
        let mut dst_part = 0.0_f32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let sample = read_unchecked($tile, rel_base + $base_off[STEP as usize]);
                dst_vals[STEP as usize] = sample;
                dst_part += sample;
            }
        });

        let dst_mean = plane_sum(dst_part) * INV_PATCH_PIXELS;
        let mut sad_part = 0.0_f32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                sad_part += ($sv_d[STEP as usize] - dst_vals[STEP as usize] + dst_mean).abs();
            }
        });

        plane_sum(sad_part) * INV_PATCH_PIXELS
    }};
}

/// Defines a subgroup-cooperative `flow_pm_l0_int_refine` entry point with cooperative `prev_l0`
/// strip-tiling and per-subgroup 20x20 target tiles.
macro_rules! define_l0_refine_subgroup {
    (
        $fn_name:ident,
        threads = $threads:literal,
        width = $sub_w:literal,
        blocks = $blocks:literal,
        k_count = $k_count:literal,
        tile_words = $tile_words:literal
    ) => {
        /// Subgroup-cooperative 14x14 `L0` integer refinement with cooperative `prev_l0`
        /// strip-tiling and a 20x20 shared target tile.
        #[expect(
            clippy::too_many_arguments,
            reason = "SPIR-V compute entry point binds builtins, push constants, buffers, and workgroup tile"
        )]
        #[spirv(compute(threads($threads, 1, 1)))]
        pub fn $fn_name(
            #[spirv(workgroup_id)] group: UVec3,
            #[spirv(local_invocation_index)] local_idx: u32,
            #[spirv(subgroup_id)] sub_id: u32,
            #[spirv(subgroup_local_invocation_id)] lane: u32,
            #[spirv(push_constant)] push: &PmL0RefinePush,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] prev_l0: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] curr_l0: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] in_flow_l1: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_xy: &mut [f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] prev_sigma: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] curr_sigma: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_cost: &mut [f32],
            #[spirv(workgroup)] tile: &mut [f32; $tile_words],
        ) {
            const STRIP_W: u32 = ($blocks - 1) * 4 + PATCH_SIDE;
            const STRIP_LEN: u32 = STRIP_W * PATCH_SIDE;
            const _: () = assert!(STRIP_LEN as usize <= $tile_words);

            let dir = group.z;
            let row_words = push.width.div_ceil(2);
            let l0_max_x = push.width as i32 - 1;
            let l0_max_y = push.height as i32 - 1;
            let strip_origin_x = (group.x * $blocks * 4) as i32 - 5;
            let strip_origin_y = (group.y * 4) as i32 - 5;

            let mut strip_idx = local_idx;
            while strip_idx < STRIP_LEN {
                let ty = strip_idx / STRIP_W;
                let tx = strip_idx - ty * STRIP_W;
                let sx = sclamp(strip_origin_x + tx as i32, 0, l0_max_x) as u32;
                let sy = sclamp(strip_origin_y + ty as i32, 0, l0_max_y) as u32;
                let sample = if dir == 0 {
                    read_l0_unorm16(prev_l0, row_words, sx, sy)
                } else {
                    read_l0_unorm16(curr_l0, row_words, sx, sy)
                };
                write_unchecked(tile, strip_idx, sample);
                strip_idx += $threads;
            }
            sync_cube();

            let bx = group.x * $blocks + sub_id;
            let by = group.y;
            let in_bounds = bx < push.l1_width && by < push.l1_height;
            let base = dir * push.dir_stride_words;
            let block_idx = by * push.l1_width + bx;
            let self_idx = base + block_idx * 2;
            let cost_idx = dir * (push.dir_stride_words >> 1) + block_idx;

            let mut priors = L0Priors {
                smooth_weight: 0.0,
                anchor_weight: 0.0,
                noise_margin: 0.0,
                anchor_x: 0,
                anchor_y: 0,
                med_x: 0,
                med_y: 0,
            };
            let mut sv_d = [0.0_f32; $k_count];
            let mut src_mad = 0.0_f32;

            if in_bounds {
                if lane == 0 {
                    priors = load_block_priors(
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
                }

                priors.smooth_weight = plane_broadcast(priors.smooth_weight, 0);
                priors.anchor_weight = plane_broadcast(priors.anchor_weight, 0);
                priors.noise_margin = plane_broadcast(priors.noise_margin, 0);
                priors.anchor_x = plane_broadcast_u32(priors.anchor_x as u32, 0) as i32;
                priors.anchor_y = plane_broadcast_u32(priors.anchor_y as u32, 0) as i32;
                priors.med_x = plane_broadcast_u32(priors.med_x as u32, 0) as i32;
                priors.med_y = plane_broadcast_u32(priors.med_y as u32, 0) as i32;

                let strip_x_off = sub_id * 4;
                let mut src_part = 0.0_f32;
                unroll!(STEP in 0..$k_count => {
                    let p = lane + STEP * $sub_w;
                    if STEP + 1 < $k_count || p < PATCH_PIXELS {
                        let row = p / PATCH_SIDE;
                        let col = p % PATCH_SIDE;
                        let sample = read_unchecked(tile, row * STRIP_W + strip_x_off + col);
                        sv_d[STEP as usize] = sample;
                        src_part += sample;
                    }
                });

                let src_mean = plane_sum(src_part) * INV_PATCH_PIXELS;
                let mut abs_part = 0.0_f32;
                unroll!(STEP in 0..$k_count => {
                    let p = lane + STEP * $sub_w;
                    if STEP + 1 < $k_count || p < PATCH_PIXELS {
                        let demeaned = sv_d[STEP as usize] - src_mean;
                        sv_d[STEP as usize] = demeaned;
                        abs_part += demeaned.abs();
                    }
                });

                src_mad = plane_sum(abs_part) * INV_PATCH_PIXELS;
            }

            // WAR barrier before any subgroup returns or overwrites `tile` with its 20x20 target tile.
            sync_cube();

            if !in_bounds {
                return;
            }

            if src_mad < 0.001 {
                if lane == 0 {
                    write_unchecked(out_xy, self_idx, priors.anchor_x as f32);
                    write_unchecked(out_xy, self_idx + 1, priors.anchor_y as f32);
                    write_unchecked(out_cost, cost_idx, 0.0_f32);
                }

                return;
            }

            let ctx = L0BlockCtx {
                dir,
                row_words,
                max_x: l0_max_x,
                max_y: l0_max_y,
                origin_x: (bx * 4) as i32 - 5,
                origin_y: (by * 4) as i32 - 5,
            };

            let mut base_off = [0_u32; $k_count];
            unroll!(STEP in 0..$k_count => {
                let p = lane + STEP * $sub_w;
                if STEP + 1 < $k_count || p < PATCH_PIXELS {
                    base_off[STEP as usize] = (p / PATCH_SIDE) * CURR_TILE_SIDE + (p % PATCH_SIDE);
                }
            });

            let tile_base_offset = sub_id * CURR_TILE_LEN;
            let tile_cx = priors.anchor_x;
            let tile_cy = priors.anchor_y;
            load_curr_tile_20x20(
                tile,
                tile_base_offset,
                lane,
                $sub_w,
                ctx,
                prev_l0,
                curr_l0,
                ctx.origin_x + tile_cx - 3,
                ctx.origin_y + tile_cy - 3,
            );
            sync_plane();

            let anchor_sad = eval_l0_sub_tile!(
                $sub_w, $k_count, lane, tile, tile_base_offset, base_off, sv_d, 3_u32, 3_u32
            );
            let mut best_vx = priors.anchor_x;
            let mut best_vy = priors.anchor_y;
            let mut best_sad = anchor_sad;
            let mut best_score = score_l0_candidate(anchor_sad, best_vx, best_vy, priors);

            if priors.med_x != best_vx || priors.med_y != best_vy {
                let med_dx = priors.med_x - tile_cx;
                let med_dy = priors.med_y - tile_cy;
                let med_sad = if med_dx.abs() <= 3 && med_dy.abs() <= 3 {
                    eval_l0_sub_tile!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        base_off,
                        sv_d,
                        (med_dx + 3) as u32,
                        (med_dy + 3) as u32
                    )
                } else {
                    eval_l0_sub_global!(
                        $sub_w, $k_count, lane, ctx, prev_l0, curr_l0, sv_d, priors.med_x, priors.med_y
                    )
                };
                let med_score = score_l0_candidate(med_sad, priors.med_x, priors.med_y, priors);
                if med_score < best_score {
                    best_score = med_score;
                    best_sad = med_sad;
                    best_vx = priors.med_x;
                    best_vy = priors.med_y;
                }
            }

            if (priors.anchor_x != 0 || priors.anchor_y != 0) && (priors.med_x != 0 || priors.med_y != 0) {
                let zero_dx = -tile_cx;
                let zero_dy = -tile_cy;
                let zero_sad = if zero_dx.abs() <= 3 && zero_dy.abs() <= 3 {
                    eval_l0_sub_tile!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        base_off,
                        sv_d,
                        (zero_dx + 3) as u32,
                        (zero_dy + 3) as u32
                    )
                } else {
                    eval_l0_sub_global!(
                        $sub_w, $k_count, lane, ctx, prev_l0, curr_l0, sv_d, 0, 0
                    )
                };
                let zero_score = score_l0_candidate(zero_sad, 0, 0, priors);
                if zero_score < best_score {
                    best_score = zero_score;
                    best_sad = zero_sad;
                    best_vx = 0;
                    best_vy = 0;
                }
            }

            let mut cx0 = tile_cx;
            let mut cy0 = tile_cy;
            if best_vx != tile_cx || best_vy != tile_cy {
                cx0 = best_vx;
                cy0 = best_vy;
                sync_plane();
                load_curr_tile_20x20(
                    tile,
                    tile_base_offset,
                    lane,
                    $sub_w,
                    ctx,
                    prev_l0,
                    curr_l0,
                    ctx.origin_x + cx0 - 3,
                    ctx.origin_y + cy0 - 3,
                );
                sync_plane();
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
                            let rel_dx = (cand_x - cx0 + 3) as u32;
                            let rel_dy = (cand_y - cy0 + 3) as u32;
                            let cand_sad = eval_l0_sub_tile!(
                                $sub_w, $k_count, lane, tile, tile_base_offset, base_off, sv_d, rel_dx, rel_dy
                            );
                            let cand_score = score_l0_candidate(cand_sad, cand_x, cand_y, priors);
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

            let moved_from_anchor = (best_vx != priors.anchor_x) || (best_vy != priors.anchor_y);
            let gain_ok =
                (best_sad < 0.93 * src_mad) && (best_sad + priors.noise_margin < 0.95 * anchor_sad);
            if moved_from_anchor && !gain_ok {
                best_vx = priors.anchor_x;
                best_vy = priors.anchor_y;
                best_sad = anchor_sad;
            }

            if lane == 0 {
                write_unchecked(out_xy, self_idx, best_vx as f32);
                write_unchecked(out_xy, self_idx + 1, best_vy as f32);
                write_unchecked(out_cost, cost_idx, best_sad);
            }
        }
    };
}

define_l0_refine_subgroup!(
    flow_pm_l0_int_refine_sub32_b4,
    threads = 128,
    width = 32,
    blocks = 4,
    k_count = 7,
    tile_words = 1600
);
define_l0_refine_subgroup!(
    flow_pm_l0_int_refine_sub32_b8,
    threads = 256,
    width = 32,
    blocks = 8,
    k_count = 7,
    tile_words = 3200
);
define_l0_refine_subgroup!(
    flow_pm_l0_int_refine_sub16_b8,
    threads = 128,
    width = 16,
    blocks = 8,
    k_count = 13,
    tile_words = 3200
);
define_l0_refine_subgroup!(
    flow_pm_l0_int_refine_sub64_b4,
    threads = 256,
    width = 64,
    blocks = 4,
    k_count = 4,
    tile_words = 1600
);
