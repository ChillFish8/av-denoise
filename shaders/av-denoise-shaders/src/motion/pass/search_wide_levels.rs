use spirv_std::glam::UVec3;

use super::common::{
    LevelVector,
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
    PARENT_CHOICES,
    ParentPlace,
    SAMPLE_PIXELS,
    SAMPLE_SIDE,
    STRIDE2_TILE_SIDE,
    closest_parent_exact,
    deduplicate_starts,
    exact_full_ssd,
    find_window_index,
    stage_samples_and_sum,
    stage_stride2_tile,
    stride2_plane_ssd,
    stride2_tile_ssd,
    wide_deviation_weight,
};
use super::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::helpers::{
    ffma,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};

/// Number of Stage-A peaks and Stage-B finalists kept for exact re-scoring.
pub(super) const TOP_K: usize = 4;

/// Half-workgroup count for the deterministic Top-K merge tree.
const MERGE_HALF: u32 = SEARCH_UNITS / 2;

/// Number of words per array in the tile-reused merge tree.
pub(super) const MERGE_STRIDE: u32 = MERGE_HALF * (TOP_K as u32);

/// Radius of the Stage-B 1-px refinement square around each peak.
pub(super) const REFINE_REACH: i32 = 2;

/// Number of pixels in the full 44x44 stride-2 neighbour tile.
const FULL_TILE_PIXELS: u32 = STRIDE2_TILE_SIDE * STRIDE2_TILE_SIDE;

/// Maximum peak coordinate span that fits inside one shared 44x44 parity tile.
pub(super) const MAX_SHARED_SPAN: i32 = ((STRIDE2_TILE_SIDE - SAMPLE_SIDE) * 2) as i32 - REFINE_REACH * 2;

/// Shared scratch arrays for a level-1 wide search workgroup.
pub(super) struct WideScratch<'a> {
    /// Parent neighbourhood x vectors for level-1 parent selection.
    pub parent_x: &'a mut [i32; PARENT_CHOICES],
    /// Parent neighbourhood y vectors for level-1 parent selection.
    pub parent_y: &'a mut [i32; PARENT_CHOICES],
    /// Subgroup reduction partial sums.
    pub plane_costs: &'a mut [f32; MAX_PLANES],
    /// Subgroup reduction secondary sums.
    pub plane_ssds: &'a mut [f32; MAX_PLANES],
}

/// One ranked candidate entry ordered by `(cost, dev, idx)`.
#[derive(Copy, Clone)]
pub(super) struct TopEntry {
    pub cost: f32,
    pub dev: u32,
    pub idx: u32,
}

/// Plane dimensions passed to tiling and SSD helpers.
#[derive(Copy, Clone)]
pub(super) struct PlaneDims {
    pub width: u32,
    pub height: u32,
}

/// Stride-2 neighbour tile origin and dimensions for `stage_stride2_tile_44`.
#[derive(Copy, Clone)]
pub(super) struct TileRect {
    pub ox: i32,
    pub oy: i32,
    pub tw: u32,
    pub th: u32,
}

/// Up to four candidate offsets evaluated together in `exact_full_ssd_fused`.
#[derive(Copy, Clone)]
pub(super) struct CandBatch {
    pub xs: [i32; TOP_K],
    pub ys: [i32; TOP_K],
    pub count: u32,
}

/// Searches level 1 using a 2-stage `f32` LDS stride-2 search with exact Top-4 finalist re-scoring.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
pub(super) fn pass_level_search_wide<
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
        stage_stride2_tile_44::<true, TILE_PIXELS>(unit, neighbour, tile, rect, dims);
        sync_cube();

        if quad_slot < total_stage_a_groups {
            let ky = quad_slot % coarse_side;
            let gx = quad_slot / coarse_side;
            let kx_base = gx * 6;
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
                ssds = stride2_tile_ssd_7wide_quarter::<TILE_PIXELS>(
                    samples,
                    tile,
                    kx_base,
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
                stage_stride2_tile_44::<false, TILE_PIXELS>(unit, neighbour, tile, rect, dims);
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
                            partial =
                                stage_b_quarter_ssd::<TILE_PIXELS>(samples, tile, tx, ty, quad_lane, base);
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

    let _ = (
        closest_parent_exact::<BLOCK, PARENT_SCALE>,
        exact_full_ssd::<BLOCK>,
        stage_stride2_tile::<TILE_PIXELS>,
        stride2_tile_ssd::<TILE_PIXELS>,
        stride2_plane_ssd,
    );
}

/// Stages a `tw x th` stride-2 neighbour tile into `tile` with fixed stride 44.
#[inline(always)]
fn stage_stride2_tile_44<const FULL_TILE: bool, const TILE_PIXELS: usize>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    rect: TileRect,
    dims: PlaneDims,
) {
    let total_words = if FULL_TILE {
        FULL_TILE_PIXELS
    } else {
        rect.th * STRIDE2_TILE_SIDE
    };
    let max_x = rect.ox + ((rect.tw - 1) as i32) * 2;
    let max_y = rect.oy + ((rect.th - 1) as i32) * 2;
    let inside = (rect.ox >= 0) & (rect.oy >= 0) & (max_x < dims.width as i32) & (max_y < dims.height as i32);
    let mut pixel = unit;

    if inside {
        let (base_x, base_y) = (rect.ox as u32, rect.oy as u32);
        while pixel < total_words {
            let (tx, ty) = (pixel % STRIDE2_TILE_SIDE, pixel / STRIDE2_TILE_SIDE);
            if FULL_TILE | (tx < rect.tw) {
                let sample = read_unchecked(neighbour, (base_y + ty * 2) * dims.width + base_x + tx * 2);
                write_unchecked(tile, pixel, sample);
            }

            pixel += SEARCH_UNITS;
        }
    } else {
        while pixel < total_words {
            let (tx, ty) = (pixel % STRIDE2_TILE_SIDE, pixel / STRIDE2_TILE_SIDE);
            if FULL_TILE | (tx < rect.tw) {
                let sx = clamp_position(rect.ox + (tx as i32) * 2, dims.width);
                let sy = clamp_position(rect.oy + (ty as i32) * 2, dims.height);
                let sample = read_unchecked(neighbour, sy * dims.width + sx);
                write_unchecked(tile, pixel, sample);
            }

            pixel += SEARCH_UNITS;
        }
    }
}

/// Computes one 8-row interleaved quarter of seven adjacent stride-2 `f32` SSDs.
#[inline(always)]
fn stride2_tile_ssd_7wide_quarter<const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    kx_base: u32,
    ky: u32,
    quad_lane: u32,
    loop_base: u32,
) -> [f32; 7] {
    let end_row = loop_base + SAMPLE_SIDE / 4;
    let mut acc = [0.0_f32; 7];
    let mut row = loop_base;
    let mut staged_row = quad_lane * SAMPLE_SIDE;
    let mut tile_row = (ky + quad_lane) * STRIDE2_TILE_SIDE + kx_base;

    while row < end_row {
        let mut m = [0.0_f32; 6];
        unroll!(I in 0..6 => {
            m[I as usize] = read_unchecked(tile, tile_row + I);
        });

        let mut col = 0_u32;
        while col < SAMPLE_SIDE {
            unroll!(LANE in 0..4 => {
                let staged = read_unchecked(samples, staged_row + col + LANE);
                let m6 = read_unchecked(tile, tile_row + col + LANE + 6);
                let cands = [m[0], m[1], m[2], m[3], m[4], m[5], m6];
                unroll!(K in 0..7 => {
                    let diff = cands[K as usize] - staged;
                    acc[K as usize] = ffma(diff, diff, acc[K as usize]);
                });
                m[0] = m[1];
                m[1] = m[2];
                m[2] = m[3];
                m[3] = m[4];
                m[4] = m[5];
                m[5] = m6;
            });
            col += 4;
        }

        staged_row += SAMPLE_SIDE * 4;
        tile_row += STRIDE2_TILE_SIDE * 4;
        row += 1;
    }

    acc
}

/// Computes one 8-row interleaved quarter of a Stage-B stride-2 `f32` SSD.
#[inline(always)]
fn stage_b_quarter_ssd<const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    tx: u32,
    ty: u32,
    quad_lane: u32,
    loop_base: u32,
) -> f32 {
    let end_row = loop_base + SAMPLE_SIDE / 4;
    let mut acc = 0.0_f32;
    let mut row = loop_base;
    let mut staged_row = quad_lane * SAMPLE_SIDE;
    let mut tile_row = (ty + quad_lane) * STRIDE2_TILE_SIDE + tx;

    while row < end_row {
        let mut col = 0_u32;
        while col < SAMPLE_SIDE {
            unroll!(LANE in 0..4 => {
                let staged = read_unchecked(samples, staged_row + col + LANE);
                let moved = read_unchecked(tile, tile_row + col + LANE);
                let diff = moved - staged;
                acc = ffma(diff, diff, acc);
            });
            col += 4;
        }

        staged_row += SAMPLE_SIDE * 4;
        tile_row += STRIDE2_TILE_SIDE * 4;
        row += 1;
    }

    acc
}

/// Chooses the lowest-SSD scaled vector from the 3x3 parent neighbourhood using fused exact SSD.
#[expect(
    clippy::too_many_arguments,
    reason = "binds centre, neighbour, parent field, placement and shared scratch"
)]
#[inline(always)]
pub(super) fn closest_parent_fused<const BLOCK: u32, const PARENT_SCALE: u32, const TILE_PIXELS: usize>(
    subgroup: SubgroupInfo,
    centre: &[f32],
    neighbour: &[f32],
    parent: &[i32],
    place: ParentPlace,
    dims: PlaneDims,
    vectors_x: &mut [i32; PARENT_CHOICES],
    vectors_y: &mut [i32; PARENT_CHOICES],
    tile: &mut [f32; TILE_PIXELS],
) -> LevelVector {
    let factor = PARENT_SCALE as i32;
    if subgroup.unit < PARENT_CHOICES as u32 {
        let neighbour_index = (subgroup.unit + 4) % (PARENT_CHOICES as u32);
        let column = place.parent_x as i32 + (neighbour_index % 3) as i32 - 1;
        let row = place.parent_y as i32 + (neighbour_index / 3) as i32 - 1;
        let clamped_col = clamp_position(column, place.parent_blocks_x);
        let clamped_row = clamp_position(row, place.parent_blocks_y);
        let index = (clamped_row * place.parent_blocks_x + clamped_col) * 2;
        let vx = read_unchecked(parent, index) * factor;
        let vy = read_unchecked(parent, index + 1) * factor;
        write_unchecked(vectors_x, subgroup.unit, vx);
        write_unchecked(vectors_y, subgroup.unit, vy);
    }

    sync_cube();

    let (mut uniq_x, mut uniq_y) = ([0_i32; PARENT_CHOICES], [0_i32; PARENT_CHOICES]);
    let mut uniq_count = 0_u32;
    let mut choice = 0_u32;
    while choice < PARENT_CHOICES as u32 {
        let vx = read_unchecked(vectors_x, choice);
        let vy = read_unchecked(vectors_y, choice);
        let mut duplicate = false;
        let mut prev = 0_u32;
        while prev < uniq_count {
            let prev_x = read_unchecked(&uniq_x, prev);
            let prev_y = read_unchecked(&uniq_y, prev);
            duplicate |= (prev_x == vx) & (prev_y == vy);
            prev += 1;
        }

        if !duplicate {
            write_unchecked(&mut uniq_x, uniq_count, vx);
            write_unchecked(&mut uniq_y, uniq_count, vy);
            uniq_count += 1;
        }

        choice += 1;
    }

    let mut best_x = read_unchecked(&uniq_x, 0);
    let mut best_y = read_unchecked(&uniq_y, 0);
    if uniq_count <= 1 {
        return LevelVector {
            dx: best_x,
            dy: best_y,
        };
    }

    let mut best_ssd = 0.0_f32;
    let mut batch_start = 0_u32;
    while batch_start < uniq_count {
        let remaining = uniq_count - batch_start;
        let batch_len = if remaining < TOP_K as u32 {
            remaining
        } else {
            TOP_K as u32
        };
        let mut batch = CandBatch {
            xs: [0_i32; TOP_K],
            ys: [0_i32; TOP_K],
            count: batch_len,
        };
        unroll!(SLOT in 0..4 => {
            if SLOT < batch_len {
                batch.xs[SLOT as usize] = read_unchecked(&uniq_x, batch_start + SLOT);
                batch.ys[SLOT as usize] = read_unchecked(&uniq_y, batch_start + SLOT);
            }
        });

        let local_ssds = exact_full_ssd_fused::<BLOCK>(
            subgroup.unit,
            centre,
            neighbour,
            place.origin_x,
            place.origin_y,
            &batch,
            dims,
        );
        if batch_start > 0 {
            sync_cube();
        }

        reduce_fused_ssds::<TILE_PIXELS>(subgroup, &local_ssds, batch_len, tile);

        let mut slot = 0_u32;
        while slot < batch_len {
            let ssd = sum_tile_planes::<TILE_PIXELS>(tile, slot, subgroup.planes);
            if ((batch_start == 0) & (slot == 0)) | (ssd < best_ssd) {
                best_ssd = ssd;
                best_x = read_unchecked(&batch.xs, slot);
                best_y = read_unchecked(&batch.ys, slot);
            }

            slot += 1;
        }

        batch_start += TOP_K as u32;
    }

    sync_cube();
    LevelVector {
        dx: best_x,
        dy: best_y,
    }
}

/// Reduces up to four subgroup SSDs into `tile[0..32]` and synchronizes the workgroup.
#[inline(always)]
pub(super) fn reduce_fused_ssds<const TILE_PIXELS: usize>(
    subgroup: SubgroupInfo,
    local_ssds: &[f32; TOP_K],
    count: u32,
    tile: &mut [f32; TILE_PIXELS],
) {
    unroll!(SLOT in 0..4 => {
        if SLOT < count {
            let sub_ssd = plane_sum(local_ssds[SLOT as usize]);
            if subgroup.plane_lane == 0 {
                write_unchecked(tile, SLOT * (MAX_PLANES as u32) + subgroup.plane, sub_ssd);
            }
        }
    });

    sync_cube();
}

/// Sums the first `planes` subgroup partial sums stored for `slot` in `tile`.
#[inline(always)]
pub(super) fn sum_tile_planes<const TILE_PIXELS: usize>(
    tile: &[f32; TILE_PIXELS],
    slot: u32,
    planes: u32,
) -> f32 {
    let base = slot * (MAX_PLANES as u32);
    let mut sum = read_unchecked(tile, base);
    let mut plane = 1_u32;
    while plane < planes {
        let part = read_unchecked(tile, base + plane);
        sum += part;
        plane += 1;
    }

    sum
}

/// Computes this thread's partial exact full-resolution SSDs for up to four candidates in one pass.
#[inline(always)]
pub(super) fn exact_full_ssd_fused<const BLOCK: u32>(
    unit: u32,
    centre: &[f32],
    neighbour: &[f32],
    origin_x: i32,
    origin_y: i32,
    batch: &CandBatch,
    dims: PlaneDims,
) -> [f32; TOP_K] {
    let (width, height) = (dims.width, dims.height);
    let (block_i32, width_i32, height_i32) = (BLOCK as i32, width as i32, height as i32);
    let mut all_inside = (origin_x >= 0)
        & (origin_y >= 0)
        & (origin_x + block_i32 <= width_i32)
        & (origin_y + block_i32 <= height_i32);

    let (mut moved_xs, mut moved_ys) = ([origin_x + batch.xs[0]; TOP_K], [origin_y + batch.ys[0]; TOP_K]);
    unroll!(SLOT in 0..4 => {
        if SLOT < batch.count {
            let (mx, my) = (origin_x + batch.xs[SLOT as usize], origin_y + batch.ys[SLOT as usize]);
            moved_xs[SLOT as usize] = mx;
            moved_ys[SLOT as usize] = my;
            all_inside &= (mx >= 0) & (my >= 0) & (mx + block_i32 <= width_i32) & (my + block_i32 <= height_i32);
        }
    });

    let mut local_ssds = [0.0_f32; TOP_K];
    let (px, py0, row_step) = (unit % BLOCK, unit / BLOCK, SEARCH_UNITS / BLOCK);

    if all_inside {
        let stride = row_step * width;
        let mut c_idx = ((origin_y as u32) + py0) * width + (origin_x as u32) + px;
        let mut m_idx = [0_u32; TOP_K];
        unroll!(SLOT in 0..4 => {
            m_idx[SLOT as usize] =
                ((moved_ys[SLOT as usize] as u32) + py0) * width + (moved_xs[SLOT as usize] as u32) + px;
        });

        let mut py = py0;
        while py < BLOCK {
            unroll!(_ROW in 0..2 => {
                let c = read_unchecked(centre, c_idx);
                unroll!(SLOT in 0..4 => {
                    let m = read_unchecked(neighbour, m_idx[SLOT as usize]);
                    let diff = m - c;
                    local_ssds[SLOT as usize] = ffma(diff, diff, local_ssds[SLOT as usize]);
                    m_idx[SLOT as usize] += stride;
                });
                c_idx += stride;
            });

            py += row_step * 2;
        }
    } else {
        let px_i32 = px as i32;
        let cx = clamp_position(origin_x + px_i32, width);
        let mut clamped_mx = [0_u32; TOP_K];
        unroll!(SLOT in 0..4 => {
            clamped_mx[SLOT as usize] = clamp_position(moved_xs[SLOT as usize] + px_i32, width);
        });

        let mut py = py0;
        while py < BLOCK {
            let cy = clamp_position(origin_y + py as i32, height);
            let c = read_unchecked(centre, cy * width + cx);
            unroll!(SLOT in 0..4 => {
                let my = clamp_position(moved_ys[SLOT as usize] + py as i32, height);
                let m = read_unchecked(neighbour, my * width + clamped_mx[SLOT as usize]);
                let diff = m - c;
                local_ssds[SLOT as usize] = ffma(diff, diff, local_ssds[SLOT as usize]);
            });

            py += row_step;
        }
    }

    local_ssds
}

/// Builds a ranked candidate entry from its SSD, coordinates, predictor and weight.
#[inline(always)]
pub(super) fn make_entry(
    ssd: f32,
    cand_x: i32,
    cand_y: i32,
    predictor: LevelVector,
    weight: f32,
    idx: u32,
) -> TopEntry {
    let abs_x = (cand_x - predictor.dx).abs();
    let abs_y = (cand_y - predictor.dy).abs();
    let dev = (abs_x + abs_y) as u32;
    let cost = ffma(weight, dev as f32, ssd);
    TopEntry { cost, dev, idx }
}

/// Reports whether `lhs` strictly beats `rhs` in `(cost, dev, idx)` order.
#[inline(always)]
pub(super) fn is_better(lhs: TopEntry, rhs: TopEntry) -> bool {
    (lhs.cost < rhs.cost)
        | ((lhs.cost == rhs.cost) & ((lhs.dev < rhs.dev) | ((lhs.dev == rhs.dev) & (lhs.idx < rhs.idx))))
}

/// Inserts `entry` into a sorted 4-element Top-K list.
#[inline(always)]
pub(super) fn insert_top4(top: &mut [TopEntry; TOP_K], entry: TopEntry) {
    if !is_better(entry, top[3]) {
        return;
    }

    if !is_better(entry, top[2]) {
        top[3] = entry;
        return;
    }

    top[3] = top[2];
    if !is_better(entry, top[1]) {
        top[2] = entry;
        return;
    }

    top[2] = top[1];
    if is_better(entry, top[0]) {
        top[1] = top[0];
        top[0] = entry;
    } else {
        top[1] = entry;
    }
}

/// Writes a 4-element Top-K list to `tile` at `base`.
#[inline(always)]
fn write_top4_to_tile<const TILE_PIXELS: usize>(
    top: &[TopEntry; TOP_K],
    tile: &mut [f32; TILE_PIXELS],
    base: u32,
) {
    let dev_base = MERGE_STRIDE;
    let idx_base = MERGE_STRIDE * 2;
    unroll!(SLOT in 0..4 => {
        let entry = top[SLOT as usize];
        let dev_bits = f32::from_bits(entry.dev);
        let idx_bits = f32::from_bits(entry.idx);
        write_unchecked(tile, base + SLOT, entry.cost);
        write_unchecked(tile, dev_base + base + SLOT, dev_bits);
        write_unchecked(tile, idx_base + base + SLOT, idx_bits);
    });
}

/// Reads one `TopEntry` from `tile` at `offset`.
#[inline(always)]
fn read_top4_entry<const TILE_PIXELS: usize>(tile: &[f32; TILE_PIXELS], offset: u32) -> TopEntry {
    let cost = read_unchecked(tile, offset);
    let dev_word = read_unchecked(tile, MERGE_STRIDE + offset);
    let idx_word = read_unchecked(tile, MERGE_STRIDE * 2 + offset);
    let dev = dev_word.to_bits();
    let idx = idx_word.to_bits();
    TopEntry { cost, dev, idx }
}

/// Reduces the 32 quad-leader Top-4 lists (`unit & 3 == 0`) into `tile` in 3 barriers.
#[inline(always)]
pub(super) fn reduce_top4_tree<const TILE_PIXELS: usize>(
    unit: u32,
    mut top: [TopEntry; TOP_K],
    tile: &mut [f32; TILE_PIXELS],
) {
    if (unit & 3) == 0 {
        write_top4_to_tile(&top, tile, (unit >> 2) * (TOP_K as u32));
    }

    sync_cube();

    if unit < 8 {
        let base = unit * (TOP_K as u32);
        unroll!(SLOT in 0..4 => { top[SLOT as usize] = read_top4_entry(tile, base + SLOT); });
        let mut g = 1_u32;
        while g < 4 {
            let other = (unit + g * 8) * (TOP_K as u32);
            let mut slot = 0_u32;
            while slot < TOP_K as u32 {
                let entry = read_top4_entry(tile, other + slot);
                insert_top4(&mut top, entry);
                slot += 1;
            }

            g += 1;
        }

        write_top4_to_tile(&top, tile, base);
    }

    sync_cube();

    if unit == 0 {
        let mut idx = TOP_K as u32;
        while idx < 8 * (TOP_K as u32) {
            let entry = read_top4_entry(tile, idx);
            insert_top4(&mut top, entry);
            idx += 1;
        }

        write_top4_to_tile(&top, tile, 0);
    }

    sync_cube();
}

/// Reports whether `(cand_x, cand_y)` was already visited by an earlier start's stride-2 grid.
#[inline(always)]
pub(super) fn covered_by_earlier_stride2(
    start: u32,
    distinct_x: &[i32; MAX_STARTS],
    distinct_y: &[i32; MAX_STARTS],
    cand_x: i32,
    cand_y: i32,
    reach: i32,
) -> bool {
    let mut covered = false;
    unroll!(EARLIER in 0..3 => {
        if EARLIER < start {
            let ex = read_unchecked(distinct_x, EARLIER);
            let ey = read_unchecked(distinct_y, EARLIER);
            let dx = cand_x - ex;
            let dy = cand_y - ey;
            covered |= ((dx & 1) == 0) & ((dy & 1) == 0) & (dx.abs() <= reach) & (dy.abs() <= reach);
        }
    });

    covered
}

/// Reports whether `(cand_x, cand_y)` lies inside an earlier peak's 5x5 refinement box.
#[inline(always)]
pub(super) fn covered_by_earlier_peak(
    peak_slot: u32,
    peak_x: &[i32; TOP_K],
    peak_y: &[i32; TOP_K],
    cand_x: i32,
    cand_y: i32,
) -> bool {
    let mut covered = false;
    unroll!(EARLIER in 0..3 => {
        if EARLIER < peak_slot {
            let ex = read_unchecked(peak_x, EARLIER);
            let ey = read_unchecked(peak_y, EARLIER);
            let dx = (cand_x - ex).abs();
            let dy = (cand_y - ey).abs();
            covered |= (dx <= REFINE_REACH) & (dy <= REFINE_REACH);
        }
    });

    covered
}
