use spirv_std::glam::UVec3;

use super::common::{
    MAX_PLANES,
    MAX_STARTS,
    NO_MATCH_COST,
    SEARCH_UNITS,
    SubgroupInfo,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    scaled_camera_vector,
    sum_planes,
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
use crate::helpers::{ffma, plane_sum, read_unchecked, sync_cube, udiv_unchecked, unroll, write_unchecked};

/// Number of Stage-A peaks and Stage-B finalists kept for exact re-scoring.
const TOP_K: usize = 4;

/// Half-workgroup count for the deterministic Top-K merge tree.
const MERGE_HALF: u32 = SEARCH_UNITS / 2;

/// Number of words per array in the tile-reused merge tree.
const MERGE_STRIDE: u32 = MERGE_HALF * (TOP_K as u32);

/// Side of the Stage-B 1-px refinement square around each peak.
const REFINE_SIDE: u32 = 5;

/// Radius of the Stage-B 1-px refinement square around each peak.
const REFINE_REACH: i32 = 2;

/// Number of raw 1-px candidates per Stage-A peak.
const REFINE_WINDOW: u32 = REFINE_SIDE * REFINE_SIDE;

/// Total raw 1-px candidates across all peaks in one wave.
const STAGE_B_SLOTS: u32 = (TOP_K as u32) * REFINE_WINDOW;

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
struct TopEntry {
    cost: f32,
    dev: u32,
    idx: u32,
}

/// Searches level 1 using a 2-stage LDS stride-2 search with exact Top-4 finalist re-scoring.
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
        let expected_starts = 2 + SEEDED as usize + PARENTED as usize;
        assert!(STARTS == expected_starts, "one start slot per start");
        assert!(RADIUS.is_multiple_of(2), "wide search radius must be even");
        assert!(BLOCK == SAMPLE_SIDE * 2, "level-1 block is 64 px");
        assert!(
            TILE_PIXELS == (STRIDE2_TILE_SIDE * STRIDE2_TILE_SIDE) as usize,
            "tile holds the 44x44 stride-2 neighbour window"
        );
        assert!(
            TILE_PIXELS >= (MERGE_STRIDE * 3) as usize,
            "tile has room for the Top-K merge tree"
        );
    };

    let block_x = block_id.x;
    let block_y = block_id.y;
    let blocks_x = grid.x;
    let blocks_y = grid.y;
    let width = params.width;
    let height = params.height;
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
    let mut start_x = [0_i32; MAX_STARTS];
    let mut start_y = [0_i32; MAX_STARTS];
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
        let closest = closest_parent_exact::<BLOCK, PARENT_SCALE>(
            subgroup,
            centre,
            neighbour,
            parent,
            place,
            width,
            height,
            scratch.parent_x,
            scratch.parent_y,
            scratch.plane_costs,
        );
        write_unchecked(&mut start_x, parent_slot, closest.dx);
        write_unchecked(&mut start_y, parent_slot, closest.dy);
    }

    let mut distinct_x = [0_i32; MAX_STARTS];
    let mut distinct_y = [0_i32; MAX_STARTS];
    let distinct = deduplicate_starts::<STARTS>(&start_x, &start_y, &mut distinct_x, &mut distinct_y);

    let coarse_side = RADIUS + 1;
    let coarse_window = coarse_side * coarse_side;
    let reach = RADIUS as i32;
    let empty_entry = TopEntry {
        cost: UNSEARCHED_COST,
        dev: UNSEARCHED_INDEX,
        idx: UNSEARCHED_INDEX,
    };
    let mut local_top = [empty_entry; TOP_K];

    let mut start = 0_u32;
    while start < distinct {
        if start > 0 {
            sync_cube();
        }

        let window_x = read_unchecked(&distinct_x, start);
        let window_y = read_unchecked(&distinct_y, start);
        stage_stride2_tile::<TILE_PIXELS>(
            unit,
            neighbour,
            tile,
            origin_x + window_x - reach,
            origin_y + window_y - reach,
            width,
            height,
        );
        sync_cube();

        let mut offset = unit;
        while offset < coarse_window {
            let kx = offset % coarse_side;
            let ky = offset / coarse_side;
            let cand_x = window_x + (kx as i32) * 2 - reach;
            let cand_y = window_y + (ky as i32) * 2 - reach;
            let seen = covered_by_earlier_stride2(start, &distinct_x, &distinct_y, cand_x, cand_y, reach);

            if !seen {
                let ssd = stride2_tile_ssd::<TILE_PIXELS>(samples, tile, kx, ky, params.loop_base);
                let abs_x = (cand_x - predictor.dx).abs();
                let abs_y = (cand_y - predictor.dy).abs();
                let dev = (abs_x + abs_y) as u32;
                let cost = ffma(weight, dev as f32, ssd);
                let orig_index = start * coarse_window + offset;
                let entry = TopEntry {
                    cost,
                    dev,
                    idx: orig_index,
                };
                insert_top4(&mut local_top, entry);
            }

            offset += SEARCH_UNITS;
        }

        start += 1;
    }

    sync_cube();
    reduce_top4_tree::<TILE_PIXELS>(unit, local_top, tile);

    let mut peak_x = [0_i32; TOP_K];
    let mut peak_y = [0_i32; TOP_K];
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

    let mut stage_b_entry = empty_entry;
    let full_side = 2 * RADIUS + 1;
    let full_window = full_side * full_side;

    if unit < STAGE_B_SLOTS {
        let peak_slot = unit / REFINE_WINDOW;
        if peak_slot < peak_count {
            let local_off = unit % REFINE_WINDOW;
            let ox = (local_off % REFINE_SIDE) as i32 - REFINE_REACH;
            let oy = (local_off / REFINE_SIDE) as i32 - REFINE_REACH;
            let px = read_unchecked(&peak_x, peak_slot);
            let py = read_unchecked(&peak_y, peak_slot);
            let cand_x = px + ox;
            let cand_y = py + oy;
            let dup = covered_by_earlier_peak(peak_slot, &peak_x, &peak_y, cand_x, cand_y);
            let win_idx = find_window_index(
                distinct,
                &distinct_x,
                &distinct_y,
                cand_x,
                cand_y,
                reach,
                full_side,
                full_window,
            );

            if !dup & (win_idx != UNSEARCHED_INDEX) {
                let moved_x = origin_x + cand_x;
                let moved_y = origin_y + cand_y;
                let ssd = stride2_plane_ssd(
                    neighbour,
                    samples,
                    moved_x,
                    moved_y,
                    width,
                    height,
                    params.loop_base,
                );
                let abs_x = (cand_x - predictor.dx).abs();
                let abs_y = (cand_y - predictor.dy).abs();
                let dev = (abs_x + abs_y) as u32;
                let cost = ffma(weight, dev as f32, ssd);
                if cost < UNSEARCHED_COST {
                    stage_b_entry = TopEntry {
                        cost,
                        dev,
                        idx: win_idx,
                    };
                }
            }
        }
    }

    let local_finalists = [stage_b_entry, empty_entry, empty_entry, empty_entry];
    sync_cube();
    reduce_top4_tree::<TILE_PIXELS>(unit, local_finalists, tile);

    let mut final_idxs = [UNSEARCHED_INDEX; TOP_K];
    let mut final_count = 0_u32;
    unroll!(SLOT in 0..4 => {
        let idx_word = read_unchecked(tile, idx_base + SLOT);
        let win_idx = idx_word.to_bits();
        write_unchecked(&mut final_idxs, SLOT, win_idx);
        if win_idx != UNSEARCHED_INDEX {
            final_count += 1;
        }
    });

    if final_count > 0 {
        let mut best_entry = empty_entry;
        let mut best_dx = predictor.dx;
        let mut best_dy = predictor.dy;
        let mut best_ssd = NO_MATCH_COST;
        let mut found = false;
        let mut slot = 0_u32;

        while slot < final_count {
            let win_idx = read_unchecked(&final_idxs, slot);
            let w_start = win_idx / full_window;
            let w_offset = win_idx % full_window;
            let w_wx = read_unchecked(&distinct_x, w_start);
            let w_wy = read_unchecked(&distinct_y, w_start);
            let cand_x = w_wx + (w_offset % full_side) as i32 - reach;
            let cand_y = w_wy + (w_offset / full_side) as i32 - reach;

            let local_ssd = exact_full_ssd::<BLOCK>(
                unit,
                centre,
                neighbour,
                origin_x,
                origin_y,
                origin_x + cand_x,
                origin_y + cand_y,
                width,
                height,
            );
            let sub_ssd = plane_sum(local_ssd);
            if slot > 0 {
                sync_cube();
            }

            if plane_lane == 0 {
                write_unchecked(scratch.plane_costs, plane, sub_ssd);
            }

            sync_cube();

            if unit == 0 {
                let exact_ssd = sum_planes(scratch.plane_costs, planes);
                let abs_x = (cand_x - predictor.dx).abs();
                let abs_y = (cand_y - predictor.dy).abs();
                let dev = (abs_x + abs_y) as u32;
                let exact_cost = ffma(weight, dev as f32, exact_ssd);
                let cand_entry = TopEntry {
                    cost: exact_cost,
                    dev,
                    idx: win_idx,
                };
                if is_better(cand_entry, best_entry) {
                    best_entry = cand_entry;
                    best_dx = cand_x;
                    best_dy = cand_y;
                    best_ssd = exact_ssd;
                    found = true;
                }
            }

            slot += 1;
        }

        if unit == 0 {
            let out_dx = if found { best_dx } else { predictor.dx };
            let out_dy = if found { best_dy } else { predictor.dy };
            let out_cost = if found { best_ssd } else { NO_MATCH_COST };
            let vector_index = block_index * 2;
            write_unchecked(out_vectors, vector_index, out_dx);
            write_unchecked(out_vectors, vector_index + 1, out_dy);
            write_unchecked(out_costs, block_index, out_cost);
        }
    } else if unit == 0 {
        let vector_index = block_index * 2;
        write_unchecked(out_vectors, vector_index, predictor.dx);
        write_unchecked(out_vectors, vector_index + 1, predictor.dy);
        write_unchecked(out_costs, block_index, NO_MATCH_COST);
    }
}

/// Reports whether `lhs` strictly beats `rhs` in `(cost, dev, idx)` order.
#[inline(always)]
fn is_better(lhs: TopEntry, rhs: TopEntry) -> bool {
    let cheaper = lhs.cost < rhs.cost;
    let same_cost = lhs.cost == rhs.cost;
    let closer = lhs.dev < rhs.dev;
    let same_dev = lhs.dev == rhs.dev;
    let earlier = lhs.idx < rhs.idx;
    cheaper | (same_cost & (closer | (same_dev & earlier)))
}

/// Inserts `entry` into a sorted 4-element Top-K list.
#[inline(always)]
fn insert_top4(top: &mut [TopEntry; TOP_K], entry: TopEntry) {
    if is_better(entry, top[3]) {
        if is_better(entry, top[2]) {
            top[3] = top[2];
            if is_better(entry, top[1]) {
                top[2] = top[1];
                if is_better(entry, top[0]) {
                    top[1] = top[0];
                    top[0] = entry;
                } else {
                    top[1] = entry;
                }
            } else {
                top[2] = entry;
            }
        } else {
            top[3] = entry;
        }
    }
}

/// Reduces all 128 threads' Top-4 lists into `tile` via a deterministic fixed tree.
#[inline(always)]
fn reduce_top4_tree<const TILE_PIXELS: usize>(
    unit: u32,
    mut top: [TopEntry; TOP_K],
    tile: &mut [f32; TILE_PIXELS],
) {
    let dev_base = MERGE_STRIDE;
    let idx_base = MERGE_STRIDE * 2;
    let mut stride = MERGE_HALF;

    while stride > 0 {
        let double = stride * 2;
        if (unit >= stride) & (unit < double) {
            let base = (unit - stride) * (TOP_K as u32);
            unroll!(SLOT in 0..4 => {
                let entry = top[SLOT as usize];
                let dev_bits = f32::from_bits(entry.dev);
                let idx_bits = f32::from_bits(entry.idx);
                write_unchecked(tile, base + SLOT, entry.cost);
                write_unchecked(tile, dev_base + base + SLOT, dev_bits);
                write_unchecked(tile, idx_base + base + SLOT, idx_bits);
            });
        }

        sync_cube();

        if unit < stride {
            let base = unit * (TOP_K as u32);
            unroll!(SLOT in 0..4 => {
                let cost = read_unchecked(tile, base + SLOT);
                let dev_word = read_unchecked(tile, dev_base + base + SLOT);
                let idx_word = read_unchecked(tile, idx_base + base + SLOT);
                let other = TopEntry {
                    cost,
                    dev: dev_word.to_bits(),
                    idx: idx_word.to_bits(),
                };
                insert_top4(&mut top, other);
            });
        }

        sync_cube();
        stride >>= 1;
    }

    if unit == 0 {
        unroll!(SLOT in 0..4 => {
            let entry = top[SLOT as usize];
            let dev_bits = f32::from_bits(entry.dev);
            let idx_bits = f32::from_bits(entry.idx);
            write_unchecked(tile, SLOT, entry.cost);
            write_unchecked(tile, dev_base + SLOT, dev_bits);
            write_unchecked(tile, idx_base + SLOT, idx_bits);
        });
    }

    sync_cube();
}

/// Reports whether `(cand_x, cand_y)` was already visited by an earlier start's stride-2 grid.
#[inline(always)]
fn covered_by_earlier_stride2(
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
            let same_parity = ((dx & 1) == 0) & ((dy & 1) == 0);
            let in_box = (dx.abs() <= reach) & (dy.abs() <= reach);
            covered |= same_parity & in_box;
        }
    });

    covered
}

/// Reports whether `(cand_x, cand_y)` lies inside an earlier peak's 5x5 refinement box.
#[inline(always)]
fn covered_by_earlier_peak(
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
