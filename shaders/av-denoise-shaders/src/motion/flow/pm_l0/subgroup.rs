use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::tiles::{load_curr_shared_strip, load_curr_tile_20x11, load_prev_strip_u32, read_packed_u16};
use super::{
    CURR_TILE_ROW_WORDS,
    CURR_TILE_SIDE,
    CURR_TILE_U32_WORDS,
    INV_PATCH_PIXELS_SQ_SCALED,
    L0BlockCtx,
    L0Priors,
    PATCH_PIXELS,
    PATCH_SIDE,
    PmL0RefinePush,
    load_block_priors,
    score_l0_candidate,
};
use crate::helpers::{
    plane_broadcast,
    plane_broadcast_u32,
    plane_sum_u32,
    read_unchecked,
    sclamp,
    sync_cube,
    sync_plane,
    unroll,
    write_unchecked,
};
use crate::motion::flow::read_l0_unorm16_raw;

/// Evaluates one global candidate across a subgroup using unscaled `u16` `sv` in registers and
/// exact integer `plane_sum_u32` means matching `wg16x16`'s `mean_diff` formulation.
macro_rules! eval_l0_sub_global {
    (
        $sub_w:literal,
        $k_count:literal,
        $lane:ident,
        $ctx:ident,
        $prev_l0:ident,
        $curr_l0:ident,
        $sv:ident,
        $src_sum_u32:ident,
        $cand_x:expr,
        $cand_y:expr
    ) => {{
        let cand_x_val: i32 = $cand_x;
        let cand_y_val: i32 = $cand_y;
        let mut dst_vals = [0_u32; $k_count];
        let mut dst_part_u32 = 0_u32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let row = (p / PATCH_SIDE) as i32;
                let col = (p % PATCH_SIDE) as i32;
                let tx = sclamp($ctx.origin_x + col + cand_x_val, 0, $ctx.max_x) as u32;
                let ty = sclamp($ctx.origin_y + row + cand_y_val, 0, $ctx.max_y) as u32;
                let sample = if $ctx.dir == 0 {
                    read_l0_unorm16_raw($curr_l0, $ctx.row_words, tx, ty)
                } else {
                    read_l0_unorm16_raw($prev_l0, $ctx.row_words, tx, ty)
                };
                dst_vals[STEP as usize] = sample;
                dst_part_u32 += sample;
            }
        });

        let dst_sum_u32 = plane_sum_u32(dst_part_u32);
        let sum_diff = $src_sum_u32 as i32 - dst_sum_u32 as i32;
        let mut sad_part_u32 = 0_u32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let diff = ($sv[STEP as usize] - dst_vals[STEP as usize] as i32) * (PATCH_PIXELS as i32)
                    - sum_diff;
                sad_part_u32 += diff.unsigned_abs();
            }
        });

        plane_sum_u32(sad_part_u32) as f32 * INV_PATCH_PIXELS_SQ_SCALED
    }};
}

/// Evaluates one candidate from the packed `u32` shared target tile using precomputed `base_row_off`.
macro_rules! eval_l0_sub_tile {
    (
        $sub_w:literal,
        $k_count:literal,
        $lane:ident,
        $tile:ident,
        $tile_base_offset:ident,
        $curr_row_words:ident,
        $curr_parity:ident,
        $base_row_off:ident,
        $sv:ident,
        $src_sum_u32:ident,
        $rel_dx:expr,
        $rel_dy:expr
    ) => {{
        let row_base = $tile_base_offset + ($rel_dy) * $curr_row_words;
        let x_base = ($rel_dx) + $curr_parity;
        let mut dst_vals = [0_u32; $k_count];
        let mut dst_part_u32 = 0_u32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let col = p % PATCH_SIDE;
                let sample = read_packed_u16($tile, row_base + $base_row_off[STEP as usize], x_base + col);
                dst_vals[STEP as usize] = sample;
                dst_part_u32 += sample;
            }
        });

        let dst_sum_u32 = plane_sum_u32(dst_part_u32);
        let sum_diff = $src_sum_u32 as i32 - dst_sum_u32 as i32;
        let mut sad_part_u32 = 0_u32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let diff = ($sv[STEP as usize] - dst_vals[STEP as usize] as i32) * (PATCH_PIXELS as i32)
                    - sum_diff;
                sad_part_u32 += diff.unsigned_abs();
            }
        });

        plane_sum_u32(sad_part_u32) as f32 * INV_PATCH_PIXELS_SQ_SCALED
    }};
}

/// Evaluates two candidates simultaneously from the packed `u32` shared target tile, packing both
/// `u16` samples into `[u32; $k_count]` for zero extra VGPRs and overlapping subgroup reductions.
macro_rules! eval_l0_sub_tile_pair {
    (
        $sub_w:literal,
        $k_count:literal,
        $lane:ident,
        $tile:ident,
        $tile_base_offset:ident,
        $curr_row_words:ident,
        $curr_parity:ident,
        $base_row_off:ident,
        $sv:ident,
        $src_sum_u32:ident,
        $rel_dx_a:expr,
        $rel_dy_a:expr,
        $rel_dx_b:expr,
        $rel_dy_b:expr
    ) => {{
        let row_base_a = $tile_base_offset + ($rel_dy_a) * $curr_row_words;
        let x_base_a = ($rel_dx_a) + $curr_parity;
        let row_base_b = $tile_base_offset + ($rel_dy_b) * $curr_row_words;
        let x_base_b = ($rel_dx_b) + $curr_parity;
        let mut dst_ab = [0_u32; $k_count];
        let mut dst_part_a = 0_u32;
        let mut dst_part_b = 0_u32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let col = p % PATCH_SIDE;
                let row_off = $base_row_off[STEP as usize];
                let sample_a = read_packed_u16($tile, row_base_a + row_off, x_base_a + col);
                let sample_b = read_packed_u16($tile, row_base_b + row_off, x_base_b + col);
                dst_ab[STEP as usize] = sample_a | (sample_b << 16);
                dst_part_a += sample_a;
                dst_part_b += sample_b;
            }
        });

        let dst_sum_a = plane_sum_u32(dst_part_a);
        let dst_sum_b = plane_sum_u32(dst_part_b);
        let sum_diff_a = $src_sum_u32 as i32 - dst_sum_a as i32;
        let sum_diff_b = $src_sum_u32 as i32 - dst_sum_b as i32;
        let mut sad_part_a = 0_u32;
        let mut sad_part_b = 0_u32;
        unroll!(STEP in 0..$k_count => {
            let p = $lane + STEP * $sub_w;
            if STEP + 1 < $k_count || p < PATCH_PIXELS {
                let packed = dst_ab[STEP as usize];
                let sv_val = $sv[STEP as usize];
                let sa = (packed & 0xFFFF) as i32;
                let sb = (packed >> 16) as i32;
                sad_part_a += ((sv_val - sa) * (PATCH_PIXELS as i32) - sum_diff_a).unsigned_abs();
                sad_part_b += ((sv_val - sb) * (PATCH_PIXELS as i32) - sum_diff_b).unsigned_abs();
            }
        });

        let sad_a = plane_sum_u32(sad_part_a) as f32 * INV_PATCH_PIXELS_SQ_SCALED;
        let sad_b = plane_sum_u32(sad_part_b) as f32 * INV_PATCH_PIXELS_SQ_SCALED;

        (sad_a, sad_b)
    }};
}

/// Updates `(best_score, best_sad, best_vx, best_vy)` in strict raster tie-breaking order.
macro_rules! update_l0_best {
    ($cand_sad:expr, $cand_x:expr, $cand_y:expr, $priors:ident, $best_score:ident, $best_sad:ident, $best_vx:ident, $best_vy:ident) => {{
        let cand_sad_val = $cand_sad;
        let cand_x_val = $cand_x;
        let cand_y_val = $cand_y;
        let cand_score = score_l0_candidate(cand_sad_val, cand_x_val, cand_y_val, $priors);
        if cand_score < $best_score {
            $best_score = cand_score;
            $best_sad = cand_sad_val;
            $best_vx = cand_x_val;
            $best_vy = cand_y_val;
        }
    }};
}

/// Defines a subgroup-cooperative `flow_pm_l0_int_refine` entry point with packed `u32` LDS,
/// bit-exact gain-gate early-out, paired tile evaluation, and convergent shared-strip loading.
macro_rules! define_l0_refine_subgroup {
    (
        $fn_name:ident,
        threads = $threads:literal,
        width = $sub_w:literal,
        blocks = $blocks:literal,
        k_count = $k_count:literal,
        tile_words = $tile_words:literal
    ) => {
        /// Subgroup-cooperative 14x14 `L0` integer refinement with packed `unorm16x2` LDS and
        /// cooperative strip-tiling.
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
            #[spirv(workgroup)] tile: &mut [u32; $tile_words],
            #[spirv(workgroup)] wg_meta: &mut [i32; $blocks * 3],
        ) {
            const STRIP_W: u32 = ($blocks - 1) * 4 + PATCH_SIDE;
            const STRIP_ROW_WORDS: u32 = STRIP_W / 2 + 1;
            const STRIP_WORDS: u32 = STRIP_ROW_WORDS * PATCH_SIDE;
            const MAX_SHARED_CURR_W: u32 = ($blocks - 1) * 4 + 8 + CURR_TILE_SIDE;
            const MAX_SHARED_CURR_ROW_WORDS: u32 = (MAX_SHARED_CURR_W + 1).div_ceil(2);
            const MAX_SHARED_CURR_WORDS: u32 = MAX_SHARED_CURR_ROW_WORDS * (8 + CURR_TILE_SIDE);
            const _: () = assert!(STRIP_WORDS as usize <= $tile_words);
            const _: () = assert!(MAX_SHARED_CURR_WORDS as usize <= $tile_words);

            let dir = group.z;
            let row_words = push.width.div_ceil(2);
            let l0_max_x = push.width as i32 - 1;
            let l0_max_y = push.height as i32 - 1;
            let strip_origin_x = (group.x * $blocks * 4) as i32 - 5;
            let strip_origin_y = (group.y * 4) as i32 - 5;

            let strip_parity = load_prev_strip_u32::<$tile_words, STRIP_W, STRIP_ROW_WORDS, $threads>(
                tile,
                local_idx,
                dir,
                row_words,
                l0_max_x,
                l0_max_y,
                strip_origin_x,
                strip_origin_y,
                prev_l0,
                curr_l0,
            );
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
            let mut sv = [0_i32; $k_count];
            let mut src_sum_u32 = 0_u32;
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

                let strip_x_base = sub_id * 4 + strip_parity;
                let mut src_part_u32 = 0_u32;
                unroll!(STEP in 0..$k_count => {
                    let p = lane + STEP * $sub_w;
                    if STEP + 1 < $k_count || p < PATCH_PIXELS {
                        let row = p / PATCH_SIDE;
                        let col = p % PATCH_SIDE;
                        let sample = read_packed_u16(tile, row * STRIP_ROW_WORDS, strip_x_base + col);
                        sv[STEP as usize] = sample as i32;
                        src_part_u32 += sample;
                    }
                });

                src_sum_u32 = plane_sum_u32(src_part_u32);
                let src_sum_i32 = src_sum_u32 as i32;
                let mut abs_part_u32 = 0_u32;
                unroll!(STEP in 0..$k_count => {
                    let p = lane + STEP * $sub_w;
                    if STEP + 1 < $k_count || p < PATCH_PIXELS {
                        abs_part_u32 += (sv[STEP as usize] * (PATCH_PIXELS as i32) - src_sum_i32).unsigned_abs();
                    }
                });

                src_mad = plane_sum_u32(abs_part_u32) as f32 * INV_PATCH_PIXELS_SQ_SCALED;
            }

            if lane == 0 {
                let active = if in_bounds && src_mad >= 0.001 { 1_i32 } else { 0_i32 };
                let meta_base = sub_id * 3;
                write_unchecked(wg_meta, meta_base, active);
                write_unchecked(wg_meta, meta_base + 1, priors.anchor_x);
                write_unchecked(wg_meta, meta_base + 2, priors.anchor_y);
            }

            // WAR barrier before any subgroup returns or overwrites `tile` with target data.
            sync_cube();

            let mut any_active = 0_i32;
            let mut min_ax = 0_i32;
            let mut max_ax = 0_i32;
            let mut min_ay = 0_i32;
            let mut max_ay = 0_i32;
            let mut meta_block = 0_u32;
            while meta_block < $blocks {
                let meta_base = meta_block * 3;
                if read_unchecked(wg_meta, meta_base) != 0 {
                    let ax = read_unchecked(wg_meta, meta_base + 1);
                    let ay = read_unchecked(wg_meta, meta_base + 2);
                    if any_active == 0 {
                        min_ax = ax;
                        max_ax = ax;
                        min_ay = ay;
                        max_ay = ay;
                    } else {
                        if ax < min_ax {
                            min_ax = ax;
                        }
                        if ax > max_ax {
                            max_ax = ax;
                        }
                        if ay < min_ay {
                            min_ay = ay;
                        }
                        if ay > max_ay {
                            max_ay = ay;
                        }
                    }
                    any_active = 1;
                }
                meta_block += 1;
            }

            if any_active == 0 {
                if in_bounds && lane == 0 {
                    write_unchecked(out_xy, self_idx, priors.anchor_x as f32);
                    write_unchecked(out_xy, self_idx + 1, priors.anchor_y as f32);
                    write_unchecked(out_cost, cost_idx, 0.0_f32);
                }

                return;
            }

            let use_shared_curr = (max_ax - min_ax <= 8) && (max_ay - min_ay <= 8);
            let ctx = L0BlockCtx {
                dir,
                row_words,
                max_x: l0_max_x,
                max_y: l0_max_y,
                origin_x: (bx * 4) as i32 - 5,
                origin_y: (by * 4) as i32 - 5,
            };

            let tile_base_offset: u32;
            let curr_row_words: u32;
            let mut curr_parity: u32;

            if use_shared_curr {
                let shared_origin_x = strip_origin_x + min_ax - 3;
                let shared_origin_y = strip_origin_y + min_ay - 3;
                let strip_w = ($blocks - 1) * 4 + (max_ax - min_ax) as u32 + CURR_TILE_SIDE;
                let strip_h = (max_ay - min_ay) as u32 + CURR_TILE_SIDE;
                let (loaded_row_words, loaded_parity) = load_curr_shared_strip::<$tile_words, $threads>(
                    tile,
                    local_idx,
                    dir,
                    row_words,
                    l0_max_x,
                    l0_max_y,
                    shared_origin_x,
                    shared_origin_y,
                    strip_w,
                    strip_h,
                    prev_l0,
                    curr_l0,
                );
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

                tile_base_offset = 0;
                curr_row_words = loaded_row_words;
                curr_parity = loaded_parity;
            } else {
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

                tile_base_offset = sub_id * CURR_TILE_U32_WORDS;
                curr_row_words = CURR_TILE_ROW_WORDS;
                curr_parity = load_curr_tile_20x11(
                    tile,
                    tile_base_offset,
                    lane,
                    $sub_w,
                    ctx,
                    prev_l0,
                    curr_l0,
                    ctx.origin_x + priors.anchor_x - 3,
                    ctx.origin_y + priors.anchor_y - 3,
                );
                sync_plane();
            }

            let mut base_row_off = [0_u32; $k_count];
            unroll!(STEP in 0..$k_count => {
                let p = lane + STEP * $sub_w;
                if STEP + 1 < $k_count || p < PATCH_PIXELS {
                    base_row_off[STEP as usize] = (p / PATCH_SIDE) * curr_row_words;
                }
            });

            let anchor_rel_dx = if use_shared_curr {
                (sub_id * 4) + (priors.anchor_x - min_ax + 3) as u32
            } else {
                3_u32
            };
            let anchor_rel_dy = if use_shared_curr {
                (priors.anchor_y - min_ay + 3) as u32
            } else {
                3_u32
            };
            let anchor_sad = eval_l0_sub_tile!(
                $sub_w,
                $k_count,
                lane,
                tile,
                tile_base_offset,
                curr_row_words,
                curr_parity,
                base_row_off,
                sv,
                src_sum_u32,
                anchor_rel_dx,
                anchor_rel_dy
            );

            // Bit-exact gain-gate early-out: when noise_margin >= 0.95 * anchor_sad, no non-negative
            // candidate SAD can satisfy best_sad + noise_margin < 0.95 * anchor_sad.
            let gain_possible = priors.noise_margin < 0.95 * anchor_sad;
            if !gain_possible {
                if lane == 0 {
                    write_unchecked(out_xy, self_idx, priors.anchor_x as f32);
                    write_unchecked(out_xy, self_idx + 1, priors.anchor_y as f32);
                    write_unchecked(out_cost, cost_idx, anchor_sad);
                }

                return;
            }

            let mut best_vx = priors.anchor_x;
            let mut best_vy = priors.anchor_y;
            let mut best_sad = anchor_sad;
            let mut best_score = score_l0_candidate(anchor_sad, best_vx, best_vy, priors);

            if priors.med_x != best_vx || priors.med_y != best_vy {
                let med_in_tile = if use_shared_curr {
                    priors.med_x >= min_ax - 3
                        && priors.med_x <= max_ax + 3
                        && priors.med_y >= min_ay - 3
                        && priors.med_y <= max_ay + 3
                } else {
                    (priors.med_x - priors.anchor_x).abs() <= 3 && (priors.med_y - priors.anchor_y).abs() <= 3
                };
                let med_sad = if med_in_tile {
                    let rel_dx = if use_shared_curr {
                        (sub_id * 4) + (priors.med_x - min_ax + 3) as u32
                    } else {
                        (priors.med_x - priors.anchor_x + 3) as u32
                    };
                    let rel_dy = if use_shared_curr {
                        (priors.med_y - min_ay + 3) as u32
                    } else {
                        (priors.med_y - priors.anchor_y + 3) as u32
                    };
                    eval_l0_sub_tile!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        curr_row_words,
                        curr_parity,
                        base_row_off,
                        sv,
                        src_sum_u32,
                        rel_dx,
                        rel_dy
                    )
                } else {
                    eval_l0_sub_global!(
                        $sub_w,
                        $k_count,
                        lane,
                        ctx,
                        prev_l0,
                        curr_l0,
                        sv,
                        src_sum_u32,
                        priors.med_x,
                        priors.med_y
                    )
                };
                update_l0_best!(
                    med_sad,
                    priors.med_x,
                    priors.med_y,
                    priors,
                    best_score,
                    best_sad,
                    best_vx,
                    best_vy
                );
            }

            if (priors.anchor_x != 0 || priors.anchor_y != 0) && (priors.med_x != 0 || priors.med_y != 0) {
                let zero_in_tile = if use_shared_curr {
                    min_ax - 3 <= 0 && max_ax + 3 >= 0 && min_ay - 3 <= 0 && max_ay + 3 >= 0
                } else {
                    priors.anchor_x.abs() <= 3 && priors.anchor_y.abs() <= 3
                };
                let zero_sad = if zero_in_tile {
                    let rel_dx = if use_shared_curr {
                        (sub_id * 4) + (-min_ax + 3) as u32
                    } else {
                        (-priors.anchor_x + 3) as u32
                    };
                    let rel_dy = if use_shared_curr {
                        (-min_ay + 3) as u32
                    } else {
                        (-priors.anchor_y + 3) as u32
                    };
                    eval_l0_sub_tile!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        curr_row_words,
                        curr_parity,
                        base_row_off,
                        sv,
                        src_sum_u32,
                        rel_dx,
                        rel_dy
                    )
                } else {
                    eval_l0_sub_global!(
                        $sub_w, $k_count, lane, ctx, prev_l0, curr_l0, sv, src_sum_u32, 0, 0
                    )
                };
                update_l0_best!(zero_sad, 0, 0, priors, best_score, best_sad, best_vx, best_vy);
            }

            let cx0 = best_vx;
            let cy0 = best_vy;
            let step_uses_tile = if use_shared_curr {
                cx0 >= min_ax && cx0 <= max_ax && cy0 >= min_ay && cy0 <= max_ay
            } else {
                if cx0 != priors.anchor_x || cy0 != priors.anchor_y {
                    sync_plane();
                    curr_parity = load_curr_tile_20x11(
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
                true
            };

            let mut step = 2_i32;
            if step_uses_tile {
                let origin_dx_bias = if use_shared_curr {
                    (sub_id * 4) as i32 - min_ax + 3
                } else {
                    -cx0 + 3
                };
                let origin_dy_bias = if use_shared_curr { -min_ay + 3 } else { -cy0 + 3 };

                while step >= 1 {
                    let cx = best_vx;
                    let cy = best_vy;

                    // Pair 0: (-s, -s), (0, -s)
                    let (sad_a, sad_b) = eval_l0_sub_tile_pair!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        curr_row_words,
                        curr_parity,
                        base_row_off,
                        sv,
                        src_sum_u32,
                        (cx - step + origin_dx_bias) as u32,
                        (cy - step + origin_dy_bias) as u32,
                        (cx + origin_dx_bias) as u32,
                        (cy - step + origin_dy_bias) as u32
                    );
                    update_l0_best!(
                        sad_a, cx - step, cy - step, priors, best_score, best_sad, best_vx, best_vy
                    );
                    update_l0_best!(
                        sad_b, cx, cy - step, priors, best_score, best_sad, best_vx, best_vy
                    );

                    // Pair 1: (+s, -s), (-s, 0)
                    let (sad_a, sad_b) = eval_l0_sub_tile_pair!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        curr_row_words,
                        curr_parity,
                        base_row_off,
                        sv,
                        src_sum_u32,
                        (cx + step + origin_dx_bias) as u32,
                        (cy - step + origin_dy_bias) as u32,
                        (cx - step + origin_dx_bias) as u32,
                        (cy + origin_dy_bias) as u32
                    );
                    update_l0_best!(
                        sad_a, cx + step, cy - step, priors, best_score, best_sad, best_vx, best_vy
                    );
                    update_l0_best!(
                        sad_b, cx - step, cy, priors, best_score, best_sad, best_vx, best_vy
                    );

                    // Pair 2: (+s, 0), (-s, +s)
                    let (sad_a, sad_b) = eval_l0_sub_tile_pair!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        curr_row_words,
                        curr_parity,
                        base_row_off,
                        sv,
                        src_sum_u32,
                        (cx + step + origin_dx_bias) as u32,
                        (cy + origin_dy_bias) as u32,
                        (cx - step + origin_dx_bias) as u32,
                        (cy + step + origin_dy_bias) as u32
                    );
                    update_l0_best!(
                        sad_a, cx + step, cy, priors, best_score, best_sad, best_vx, best_vy
                    );
                    update_l0_best!(
                        sad_b, cx - step, cy + step, priors, best_score, best_sad, best_vx, best_vy
                    );

                    // Pair 3: (0, +s), (+s, +s)
                    let (sad_a, sad_b) = eval_l0_sub_tile_pair!(
                        $sub_w,
                        $k_count,
                        lane,
                        tile,
                        tile_base_offset,
                        curr_row_words,
                        curr_parity,
                        base_row_off,
                        sv,
                        src_sum_u32,
                        (cx + origin_dx_bias) as u32,
                        (cy + step + origin_dy_bias) as u32,
                        (cx + step + origin_dx_bias) as u32,
                        (cy + step + origin_dy_bias) as u32
                    );
                    update_l0_best!(
                        sad_a, cx, cy + step, priors, best_score, best_sad, best_vx, best_vy
                    );
                    update_l0_best!(
                        sad_b, cx + step, cy + step, priors, best_score, best_sad, best_vx, best_vy
                    );

                    step >>= 1;
                }
            } else {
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
                                let cand_sad = eval_l0_sub_global!(
                                    $sub_w,
                                    $k_count,
                                    lane,
                                    ctx,
                                    prev_l0,
                                    curr_l0,
                                    sv,
                                    src_sum_u32,
                                    cand_x,
                                    cand_y
                                );
                                update_l0_best!(
                                    cand_sad, cand_x, cand_y, priors, best_score, best_sad, best_vx, best_vy
                                );
                            }
                            ox += step;
                        }
                        oy += step;
                    }
                    step >>= 1;
                }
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
    tile_words = 880
);
define_l0_refine_subgroup!(
    flow_pm_l0_int_refine_sub32_b8,
    threads = 256,
    width = 32,
    blocks = 8,
    k_count = 7,
    tile_words = 1760
);
define_l0_refine_subgroup!(
    flow_pm_l0_int_refine_sub16_b8,
    threads = 128,
    width = 16,
    blocks = 8,
    k_count = 13,
    tile_words = 1760
);
define_l0_refine_subgroup!(
    flow_pm_l0_int_refine_sub64_b4,
    threads = 256,
    width = 64,
    blocks = 4,
    k_count = 4,
    tile_words = 880
);
