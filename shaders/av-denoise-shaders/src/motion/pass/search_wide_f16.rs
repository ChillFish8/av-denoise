use spirv_std::glam::UVec3;

use super::common::{
    MAX_PLANES,
    MAX_STARTS,
    NO_MATCH_COST,
    SEARCH_UNITS,
    SubgroupInfo,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    clamp_position,
    scaled_camera_vector,
};
use super::search::{
    LevelSearchParams,
    ParentPlace,
    SAMPLE_PIXELS,
    SAMPLE_SIDE,
    STRIDE2_TILE_SIDE,
    deduplicate_starts,
    find_window_index,
    stage_samples_and_sum,
    wide_deviation_weight,
};
use super::search_wide_levels::{
    CandBatch,
    MAX_SHARED_SPAN,
    MERGE_STRIDE,
    PlaneDims,
    REFINE_REACH,
    TOP_K,
    TileRect,
    TopEntry,
    WideScratch,
    closest_parent_fused,
    covered_by_earlier_peak,
    covered_by_earlier_stride2,
    exact_full_ssd_fused,
    insert_top4,
    is_better,
    make_entry,
    reduce_fused_ssds,
    reduce_top4_tree,
    sum_tile_planes,
};
use super::{STATS_QUICK_AREA, STATS_QUICK_V};
#[cfg(target_arch = "spirv")]
use crate::helpers::pack_f16x2;
use crate::helpers::{
    Half2,
    fma_f16x2,
    half2_from_bits,
    plane_shuffle_xor,
    read_unchecked,
    sub_f16x2,
    sum_f16x2_to_f32,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};

/// Number of packed `Half2` words per row of `samples`.
const SAMPLE_HALF2_COLS: u32 = SAMPLE_SIDE / 2;

/// Number of packed `Half2` words per row of one parity view in `tile`.
const TILE_HALF2_COLS: u32 = STRIDE2_TILE_SIDE / 2;

/// Base word offset of the odd-shifted `Half2` view inside `tile`.
const TILE_ODD_BASE: u32 = TILE_HALF2_COLS * STRIDE2_TILE_SIDE;

/// Searches level 1 using packed `Half2` LDS stages with exact `f32` Top-4 finalist re-scoring.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
pub(super) fn pass_level_search_wide_f16<
    const BLOCK: u32,
    const STEP: u32,
    const RADIUS: u32,
    const SEEDED: bool,
    const PARENTED: bool,
    const SCALE: u32,
    const PARENT_SCALE: u32,
    const STARTS: usize,
    const TILE_PIXELS: usize,
>(
    block_id: UVec3,
    grid: UVec3,
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &LevelSearchParams,
    centre: &[f32],
    neighbour: &[f32],
    parent: &[i32],
    seeds: &[i32],
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    samples: &mut [f32; SAMPLE_PIXELS],
    tile: &mut [f32; TILE_PIXELS],
    scratch: WideScratch<'_>,
) {
    const {
        assert!(STARTS == 2 + SEEDED as usize + PARENTED as usize);
        assert!(RADIUS == 12);
        assert!(BLOCK == SAMPLE_SIDE * 2);
        assert!(TILE_PIXELS == (STRIDE2_TILE_SIDE * STRIDE2_TILE_SIDE) as usize);
        assert!(TILE_PIXELS >= (MERGE_STRIDE * 3) as usize);
        assert!(TILE_PIXELS >= TOP_K * MAX_PLANES);
    };

    let (block_x, block_y, blocks_x, blocks_y) = (block_id.x, block_id.y, grid.x, grid.y);
    let (width, height) = (params.width, params.height);
    let dims = PlaneDims { width, height };
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;
    let block_index = block_y * blocks_x + block_x;
    let plane = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(SEARCH_UNITS, plane_dim);
    let subgroup = SubgroupInfo {
        unit,
        plane,
        plane_lane,
        planes,
    };

    let local_total = stage_samples_and_sum::<true>(unit, centre, samples, origin_x, origin_y, width, height);
    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);

    let weight = wide_deviation_weight::<BLOCK, true>(
        subgroup,
        local_total,
        samples,
        quick_v,
        quick_area,
        params,
        scratch.plane_costs,
        scratch.plane_ssds,
    );

    pack_samples_half2(unit, samples);

    let camera_start =
        scaled_camera_vector::<STEP, SCALE>(camera, params.camera_index, block_x, block_y, width, height);
    let predictor = camera_start;
    let (mut start_x, mut start_y) = ([0_i32; MAX_STARTS], [0_i32; MAX_STARTS]);
    write_unchecked(&mut start_x, 0, camera_start.dx);
    write_unchecked(&mut start_y, 0, camera_start.dy);
    write_unchecked(&mut start_x, 1, 0);
    write_unchecked(&mut start_y, 1, 0);

    if SEEDED {
        let seed_index = block_index * 2;
        let seed_x = read_unchecked(seeds, seed_index);
        let seed_y = read_unchecked(seeds, seed_index + 1);
        write_unchecked(&mut start_x, 2, seed_x);
        write_unchecked(&mut start_y, 2, seed_y);
    }

    if PARENTED {
        let parent_slot = 2 + SEEDED as u32;
        let place = ParentPlace {
            parent_x: block_x / 2,
            parent_y: block_y / 2,
            parent_blocks_x: blocks_x.div_ceil(2),
            parent_blocks_y: blocks_y.div_ceil(2),
            origin_x,
            origin_y,
        };
        let closest = closest_parent_fused::<BLOCK, PARENT_SCALE, TILE_PIXELS>(
            subgroup,
            centre,
            neighbour,
            parent,
            place,
            dims,
            scratch.parent_x,
            scratch.parent_y,
            tile,
        );
        write_unchecked(&mut start_x, parent_slot, closest.dx);
        write_unchecked(&mut start_y, parent_slot, closest.dy);
    }

    let (mut distinct_x, mut distinct_y) = ([0_i32; MAX_STARTS], [0_i32; MAX_STARTS]);
    let distinct = deduplicate_starts::<STARTS>(&start_x, &start_y, &mut distinct_x, &mut distinct_y);

    let (coarse_side, reach) = (RADIUS + 1, RADIUS as i32);
    let coarse_window = coarse_side * coarse_side;
    let empty_entry = TopEntry {
        cost: UNSEARCHED_COST,
        dev: UNSEARCHED_INDEX,
        idx: UNSEARCHED_INDEX,
    };
    let mut local_top = [empty_entry; TOP_K];
    let (quad_slot, quad_lane) = (unit >> 2, unit & 3);
    let total_stage_a_groups = coarse_side * 2;

    let mut start = 0_u32;
    while start < distinct {
        if start > 0 {
            sync_cube();
        }

        let window_x = read_unchecked(&distinct_x, start);
        let window_y = read_unchecked(&distinct_y, start);
        let rect = TileRect {
            ox: origin_x + window_x - reach,
            oy: origin_y + window_y - reach,
            tw: STRIDE2_TILE_SIDE,
            th: STRIDE2_TILE_SIDE,
        };
        stage_stride2_half2::<true, TILE_PIXELS>(unit, neighbour, tile, rect, dims);
        sync_cube();

        if quad_slot < total_stage_a_groups {
            let ky = quad_slot % coarse_side;
            let gx = quad_slot / coarse_side;
            let pair_x = gx * 3;
            let kx_base = pair_x * 2;
            let min_kx = if gx == 0 { 0_u32 } else { 7_u32 };
            let cand_y = window_y + (ky as i32) * 2 - reach;
            let mut active_mask = 0_u32;

            unroll!(K in 0..7 => {
                let kx = kx_base + K;
                let cand_x = window_x + (kx as i32) * 2 - reach;
                let seen = if kx >= min_kx {
                    covered_by_earlier_stride2(start, &distinct_x, &distinct_y, cand_x, cand_y, reach)
                } else {
                    true
                };
                if !seen {
                    active_mask |= 1_u32 << K;
                }
            });

            let mut ssds = [0.0_f32; 7];
            if active_mask != 0 {
                ssds = stride2_tile_ssd_7wide_quarter_f16::<TILE_PIXELS>(
                    samples,
                    tile,
                    pair_x,
                    ky,
                    quad_lane,
                    params.loop_base,
                );
            }

            unroll!(K in 0..7 => {
                let p1 = plane_shuffle_xor(ssds[K as usize], 1);
                ssds[K as usize] += p1;
                let p2 = plane_shuffle_xor(ssds[K as usize], 2);
                ssds[K as usize] += p2;
            });

            if quad_lane == 0 {
                let mut k = 0_u32;
                while k < 7 {
                    if (active_mask & (1_u32 << k)) != 0 {
                        let kx = kx_base + k;
                        let cand_x = window_x + (kx as i32) * 2 - reach;
                        let ssd = read_unchecked(&ssds, k) * 4.0;
                        let offset = ky * coarse_side + kx;
                        let idx = start * coarse_window + offset;
                        let entry = make_entry(ssd, cand_x, cand_y, predictor, weight, idx);
                        insert_top4(&mut local_top, entry);
                    }

                    k += 1;
                }
            }
        }

        start += 1;
    }

    sync_cube();
    reduce_top4_tree::<TILE_PIXELS>(unit, local_top, tile);

    let (mut peak_x, mut peak_y) = ([0_i32; TOP_K], [0_i32; TOP_K]);
    let mut peak_count = 0_u32;
    let idx_base = MERGE_STRIDE * 2;
    unroll!(PEAK in 0..4 => {
        let peak_word = read_unchecked(tile, idx_base + PEAK);
        let peak_idx = peak_word.to_bits();
        if peak_idx != UNSEARCHED_INDEX {
            let p_start = peak_idx / coarse_window;
            let p_offset = peak_idx % coarse_window;
            let p_wx = read_unchecked(&distinct_x, p_start);
            let p_wy = read_unchecked(&distinct_y, p_start);
            let px = p_wx + ((p_offset % coarse_side) as i32) * 2 - reach;
            let py = p_wy + ((p_offset / coarse_side) as i32) * 2 - reach;
            write_unchecked(&mut peak_x, PEAK, px);
            write_unchecked(&mut peak_y, PEAK, py);
            peak_count += 1;
        }
    });

    // Wait for every thread to copy Stage-A peaks before Stage B overwrites `tile`.
    sync_cube();

    let mut stage_b_top = [empty_entry; TOP_K];
    let full_side = 2 * RADIUS + 1;
    let full_window = full_side * full_side;

    if peak_count > 0 {
        let p0x = read_unchecked(&peak_x, 0);
        let p0y = read_unchecked(&peak_y, 0);
        let (mut min_px, mut max_px, mut min_py, mut max_py) = (p0x, p0x, p0y, p0y);
        let mut peak_i = 1_u32;
        while peak_i < peak_count {
            let px = read_unchecked(&peak_x, peak_i);
            let py = read_unchecked(&peak_y, peak_i);
            min_px = if px < min_px { px } else { min_px };
            max_px = if px > max_px { px } else { max_px };
            min_py = if py < min_py { py } else { min_py };
            max_py = if py > max_py { py } else { max_py };
            peak_i += 1;
        }

        let fits_together = (max_px - min_px <= MAX_SHARED_SPAN) & (max_py - min_py <= MAX_SHARED_SPAN);
        let group_count = if fits_together { 1_u32 } else { peak_count };

        let mut group = 0_u32;
        while group < group_count {
            let group_start = if fits_together { 0_u32 } else { group };
            let group_len = if fits_together { peak_count } else { 1_u32 };
            let g_px = read_unchecked(&peak_x, group);
            let g_py = read_unchecked(&peak_y, group);
            let (bx0, bx1) = if fits_together {
                (min_px, max_px)
            } else {
                (g_px, g_px)
            };
            let (by0, by1) = if fits_together {
                (min_py, max_py)
            } else {
                (g_py, g_py)
            };
            let (box_min_x, box_max_x) = (bx0 - REFINE_REACH, bx1 + REFINE_REACH);
            let (box_min_y, box_max_y) = (by0 - REFINE_REACH, by1 + REFINE_REACH);

            let mut parity = 0_u32;
            while parity < 4 {
                let par_x = (parity & 1) as i32;
                let par_y = (parity >> 1) as i32;
                let start_gx = box_min_x + ((par_x - box_min_x) & 1);
                let start_gy = box_min_y + ((par_y - box_min_y) & 1);
                let span_cols = ((box_max_x - start_gx) >> 1) as u32 + 1;
                let span_rows = ((box_max_y - start_gy) >> 1) as u32 + 1;
                let rect = TileRect {
                    ox: origin_x + start_gx,
                    oy: origin_y + start_gy,
                    tw: SAMPLE_SIDE + span_cols - 1,
                    th: SAMPLE_SIDE + span_rows - 1,
                };
                stage_stride2_half2::<false, TILE_PIXELS>(unit, neighbour, tile, rect, dims);
                sync_cube();

                let mut max_cells = 0_u32;
                let mut gp = 0_u32;
                while gp < group_len {
                    let px = read_unchecked(&peak_x, group_start + gp);
                    let py = read_unchecked(&peak_y, group_start + gp);
                    let cells = (if (px & 1) == par_x { 3_u32 } else { 2_u32 })
                        * (if (py & 1) == par_y { 3_u32 } else { 2_u32 });
                    max_cells = if cells > max_cells { cells } else { max_cells };
                    gp += 1;
                }

                let total_slots = group_len * max_cells;
                let mut cand_id = quad_slot;
                while cand_id < total_slots {
                    let local_peak = if max_cells == 4 {
                        cand_id >> 2
                    } else if max_cells == 6 {
                        cand_id / 6
                    } else {
                        cand_id / 9
                    };
                    let local_cell = cand_id - local_peak * max_cells;
                    let peak_slot = group_start + local_peak;
                    let px = read_unchecked(&peak_x, peak_slot);
                    let py = read_unchecked(&peak_y, peak_slot);
                    let p_start_x = (px - REFINE_REACH) + ((par_x - (px - REFINE_REACH)) & 1);
                    let p_start_y = (py - REFINE_REACH) + ((par_y - (py - REFINE_REACH)) & 1);
                    let p_cols = if (px & 1) == par_x { 3_u32 } else { 2_u32 };
                    let p_rows = if (py & 1) == par_y { 3_u32 } else { 2_u32 };

                    let (mut partial, mut valid) = (0.0_f32, false);
                    let (mut cand_x, mut cand_y, mut win_idx) = (0_i32, 0_i32, UNSEARCHED_INDEX);

                    if local_cell < p_cols * p_rows {
                        let (cx_local, cy_local) = if p_cols == 2 {
                            (local_cell & 1, local_cell >> 1)
                        } else {
                            (local_cell % 3, local_cell / 3)
                        };
                        cand_x = p_start_x + (cx_local as i32) * 2;
                        cand_y = p_start_y + (cy_local as i32) * 2;
                        let dup = covered_by_earlier_peak(peak_slot, &peak_x, &peak_y, cand_x, cand_y);
                        win_idx = find_window_index(
                            distinct,
                            &distinct_x,
                            &distinct_y,
                            cand_x,
                            cand_y,
                            reach,
                            full_side,
                            full_window,
                        );
                        valid = (!dup) & (win_idx != UNSEARCHED_INDEX);

                        if valid {
                            let tx = ((cand_x - start_gx) >> 1) as u32;
                            let ty = ((cand_y - start_gy) >> 1) as u32;
                            let base = params.loop_base;
                            partial = stage_b_quarter_ssd_f16::<TILE_PIXELS>(
                                samples, tile, tx, ty, quad_lane, base,
                            );
                        }
                    }

                    let p1 = plane_shuffle_xor(partial, 1);
                    partial += p1;
                    let p2 = plane_shuffle_xor(partial, 2);
                    partial += p2;

                    if (quad_lane == 0) & valid {
                        let ssd = partial * 4.0;
                        let entry = make_entry(ssd, cand_x, cand_y, predictor, weight, win_idx);
                        if entry.cost < UNSEARCHED_COST {
                            insert_top4(&mut stage_b_top, entry);
                        }
                    }

                    cand_id += SEARCH_UNITS / 4;
                }

                sync_cube();
                parity += 1;
            }

            group += 1;
        }
    }

    reduce_top4_tree::<TILE_PIXELS>(unit, stage_b_top, tile);

    let mut final_idxs = [UNSEARCHED_INDEX; TOP_K];
    let (mut cand_xs, mut cand_ys) = ([0_i32; TOP_K], [0_i32; TOP_K]);
    let mut final_count = 0_u32;
    unroll!(SLOT in 0..4 => {
        let idx_word = read_unchecked(tile, idx_base + SLOT);
        let win_idx = idx_word.to_bits();
        write_unchecked(&mut final_idxs, SLOT, win_idx);
        if win_idx != UNSEARCHED_INDEX {
            let w_start = win_idx / full_window;
            let w_offset = win_idx % full_window;
            let w_wx = read_unchecked(&distinct_x, w_start);
            let w_wy = read_unchecked(&distinct_y, w_start);
            let cx = w_wx + (w_offset % full_side) as i32 - reach;
            let cy = w_wy + (w_offset / full_side) as i32 - reach;
            write_unchecked(&mut cand_xs, SLOT, cx);
            write_unchecked(&mut cand_ys, SLOT, cy);
            final_count += 1;
        }
    });

    // Wait for every thread to copy finalists before Stage C writes subgroup sums into `tile`.
    sync_cube();

    let (mut out_dx, mut out_dy, mut out_cost) = (predictor.dx, predictor.dy, NO_MATCH_COST);

    if final_count > 0 {
        let batch = CandBatch {
            xs: cand_xs,
            ys: cand_ys,
            count: final_count,
        };
        let local_ssds =
            exact_full_ssd_fused::<BLOCK>(unit, centre, neighbour, origin_x, origin_y, &batch, dims);
        reduce_fused_ssds::<TILE_PIXELS>(subgroup, &local_ssds, final_count, tile);

        if unit == 0 {
            let mut best_entry = empty_entry;
            let mut slot = 0_u32;

            while slot < final_count {
                let exact_ssd = sum_tile_planes::<TILE_PIXELS>(tile, slot, planes);
                let cx = read_unchecked(&cand_xs, slot);
                let cy = read_unchecked(&cand_ys, slot);
                let win_idx = read_unchecked(&final_idxs, slot);
                let cand_entry = make_entry(exact_ssd, cx, cy, predictor, weight, win_idx);
                if is_better(cand_entry, best_entry) {
                    best_entry = cand_entry;
                    out_dx = cx;
                    out_dy = cy;
                    out_cost = exact_ssd;
                }

                slot += 1;
            }
        }
    }

    if unit == 0 {
        let vector_index = block_index * 2;
        write_unchecked(out_vectors, vector_index, out_dx);
        write_unchecked(out_vectors, vector_index + 1, out_dy);
        write_unchecked(out_costs, block_index, out_cost);
    }
}

/// Packs two `f32` samples into one bitcast `f32` word holding two `f16` lanes.
#[cfg(target_arch = "spirv")]
#[inline(always)]
fn pack_f16_word(lo: f32, hi: f32) -> f32 {
    let pair = pack_f16x2(lo as f16, hi as f16);
    let mut result = 0.0_f32;
    unsafe {
        core::arch::asm!(
            "%vec = OpLoad _ {pair}",
            "%word = OpBitcast typeof*{result} %vec",
            "OpStore {result} %word",
            pair = in(reg) &pair,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Packs two `f32` samples into one bitcast `f32` word holding two `f16` lanes.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
fn pack_f16_word(lo: f32, hi: f32) -> f32 {
    let lo_bits = (lo as f16).to_bits() as u32;
    let hi_bits = (hi as f16).to_bits() as u32;
    f32::from_bits(lo_bits | (hi_bits << 16))
}

/// Packs `samples[0..1024]` in-place into 512 `Half2` words in `samples[0..512]`.
#[inline(always)]
fn pack_samples_half2(unit: u32, samples: &mut [f32; SAMPLE_PIXELS]) {
    let mut packed = [0.0_f32; 4];
    unroll!(PASS in 0..4 => {
        let dst = unit + PASS * SEARCH_UNITS;
        let a = read_unchecked(samples, dst * 2);
        let b = read_unchecked(samples, dst * 2 + 1);
        packed[PASS as usize] = pack_f16_word(a, b);
    });

    sync_cube();

    unroll!(PASS in 0..4 => {
        let dst = unit + PASS * SEARCH_UNITS;
        write_unchecked(samples, dst, packed[PASS as usize]);
    });

    sync_cube();
}

/// Stages even and odd `Half2` views of a stride-2 neighbour tile into `tile`.
#[inline(always)]
fn stage_stride2_half2<const FULL_TILE: bool, const TILE_PIXELS: usize>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    rect: TileRect,
    dims: PlaneDims,
) {
    let total_words = if FULL_TILE {
        TILE_ODD_BASE
    } else {
        rect.th * TILE_HALF2_COLS
    };
    let max_x = rect.ox + ((rect.tw - 1) as i32) * 2;
    let max_y = rect.oy + ((rect.th - 1) as i32) * 2;
    let inside = (rect.ox >= 0) & (rect.oy >= 0) & (max_x < dims.width as i32) & (max_y < dims.height as i32);
    let mut word = unit;

    if inside {
        let (base_x, base_y) = (rect.ox as u32, rect.oy as u32);
        while word < total_words {
            let (tx, ty) = ((word % TILE_HALF2_COLS) * 2, word / TILE_HALF2_COLS);
            if FULL_TILE | (tx < rect.tw) {
                let row_base = (base_y + ty * 2) * dims.width + base_x;
                let p0 = read_unchecked(neighbour, row_base + tx * 2);
                let p1_x = if FULL_TILE | (tx + 1 < rect.tw) {
                    tx + 1
                } else {
                    tx
                };
                let p1 = read_unchecked(neighbour, row_base + p1_x * 2);
                let p2_x = if tx + 2 < rect.tw { tx + 2 } else { p1_x };
                let p2 = read_unchecked(neighbour, row_base + p2_x * 2);
                let even_word = pack_f16_word(p0, p1);
                let odd_word = pack_f16_word(p1, p2);
                write_unchecked(tile, word, even_word);
                write_unchecked(tile, TILE_ODD_BASE + word, odd_word);
            }

            word += SEARCH_UNITS;
        }
    } else {
        while word < total_words {
            let (tx, ty) = ((word % TILE_HALF2_COLS) * 2, word / TILE_HALF2_COLS);
            if FULL_TILE | (tx < rect.tw) {
                let sy = clamp_position(rect.oy + (ty as i32) * 2, dims.height);
                let row_base = sy * dims.width;
                let sx0 = clamp_position(rect.ox + (tx as i32) * 2, dims.width);
                let sx1 = clamp_position(rect.ox + ((tx + 1) as i32) * 2, dims.width);
                let sx2 = clamp_position(rect.ox + ((tx + 2) as i32) * 2, dims.width);
                let p0 = read_unchecked(neighbour, row_base + sx0);
                let p1 = read_unchecked(neighbour, row_base + sx1);
                let p2 = read_unchecked(neighbour, row_base + sx2);
                let even_word = pack_f16_word(p0, p1);
                let odd_word = pack_f16_word(p1, p2);
                write_unchecked(tile, word, even_word);
                write_unchecked(tile, TILE_ODD_BASE + word, odd_word);
            }

            word += SEARCH_UNITS;
        }
    }
}

/// Computes one 8-row interleaved quarter of seven adjacent stride-2 SSDs using `Half2` FMAs.
#[inline(always)]
fn stride2_tile_ssd_7wide_quarter_f16<const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    pair_x: u32,
    ky: u32,
    quad_lane: u32,
    loop_base: u32,
) -> [f32; 7] {
    let end_row = loop_base + SAMPLE_SIDE / 4;
    let mut acc = [Half2::ZERO; 7];
    let mut row = loop_base;
    let mut staged_row = quad_lane * SAMPLE_HALF2_COLS;
    let mut tile_row = (ky + quad_lane) * TILE_HALF2_COLS + pair_x;

    while row < end_row {
        let mut e = [Half2::ZERO; 3];
        let mut o = [Half2::ZERO; 2];
        unroll!(I in 0..3 => {
            let word = read_unchecked(tile, tile_row + I);
            e[I as usize] = half2_from_bits(word.to_bits());
        });
        unroll!(I in 0..2 => {
            let word = read_unchecked(tile, TILE_ODD_BASE + tile_row + I);
            o[I as usize] = half2_from_bits(word.to_bits());
        });

        let mut col = 0_u32;
        while col < SAMPLE_HALF2_COLS {
            unroll!(LANE in 0..4 => {
                let s_word = read_unchecked(samples, staged_row + col + LANE);
                let e_word = read_unchecked(tile, tile_row + col + LANE + 3);
                let o_word = read_unchecked(tile, TILE_ODD_BASE + tile_row + col + LANE + 2);
                let s_pair = half2_from_bits(s_word.to_bits());
                let e3 = half2_from_bits(e_word.to_bits());
                let o2 = half2_from_bits(o_word.to_bits());
                let cands = [e[0], o[0], e[1], o[1], e[2], o2, e3];
                unroll!(K in 0..7 => {
                    let diff = sub_f16x2(cands[K as usize], s_pair);
                    acc[K as usize] = fma_f16x2(diff, diff, acc[K as usize]);
                });
                e[0] = e[1];
                e[1] = e[2];
                e[2] = e3;
                o[0] = o[1];
                o[1] = o2;
            });
            col += 4;
        }

        staged_row += SAMPLE_HALF2_COLS * 4;
        tile_row += TILE_HALF2_COLS * 4;
        row += 1;
    }

    let mut out = [0.0_f32; 7];
    unroll!(K in 0..7 => {
        out[K as usize] = sum_f16x2_to_f32(acc[K as usize]);
    });
    out
}

/// Computes one 8-row interleaved quarter of a Stage-B stride-2 SSD using packed `Half2` FMAs.
#[inline(always)]
fn stage_b_quarter_ssd_f16<const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    tx: u32,
    ty: u32,
    quad_lane: u32,
    loop_base: u32,
) -> f32 {
    let end_row = loop_base + SAMPLE_SIDE / 4;
    let view_base = if (tx & 1) != 0 { TILE_ODD_BASE } else { 0_u32 };
    let mut acc = Half2::ZERO;
    let mut row = loop_base;
    let mut staged_row = quad_lane * SAMPLE_HALF2_COLS;
    let mut tile_row = view_base + (ty + quad_lane) * TILE_HALF2_COLS + (tx >> 1);

    while row < end_row {
        let mut col = 0_u32;
        while col < SAMPLE_HALF2_COLS {
            unroll!(LANE in 0..4 => {
                let s_word = read_unchecked(samples, staged_row + col + LANE);
                let t_word = read_unchecked(tile, tile_row + col + LANE);
                let s_pair = half2_from_bits(s_word.to_bits());
                let t_pair = half2_from_bits(t_word.to_bits());
                let diff = sub_f16x2(t_pair, s_pair);
                acc = fma_f16x2(diff, diff, acc);
            });
            col += 4;
        }

        staged_row += SAMPLE_HALF2_COLS * 4;
        tile_row += TILE_HALF2_COLS * 4;
        row += 1;
    }

    sum_f16x2_to_f32(acc)
}
