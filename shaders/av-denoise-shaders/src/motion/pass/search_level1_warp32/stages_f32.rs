use spirv_std::glam::UVec3;

use super::{
    BLOCK_SIDE,
    BLOCK_STEP,
    LEVEL_SCALE,
    SEARCH_RADIUS,
    WARP_LANES,
    closest_parent_fused_w32,
    empty_entry,
    exact_full_ssd_fused_w32,
    reduce_fused_ssds_w32,
    reduce_top4_w32,
    sum_tile_planes_w32,
    sum_warp_scratch,
};
use crate::helpers::{
    fadd_unfused,
    ffma,
    fmax,
    fsqrt,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sync_cube,
    unroll,
    write_unchecked,
};
use crate::motion::pass::common::{
    MAX_PLANES,
    MAX_STARTS,
    NO_MATCH_COST,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    clamp_position,
    scaled_camera_vector,
};
use crate::motion::pass::search::{
    LevelSearchParams,
    ParentPlace,
    SAMPLE_PIXELS,
    SAMPLE_SIDE,
    STRIDE2_TILE_SIDE,
    deduplicate_starts,
    find_window_index,
};
use crate::motion::pass::search_wide_levels::{
    CandBatch,
    MAX_SHARED_SPAN,
    PlaneDims,
    REFINE_REACH,
    TOP_K,
    TileRect,
    WideScratch,
    covered_by_earlier_peak,
    covered_by_earlier_stride2,
    insert_top4,
    is_better,
    make_entry,
};
use crate::motion::pass::{STATS_QUICK_AREA, STATS_QUICK_V};

/// Floor on expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// Odd row stride for the 32x32 staged `f32` centre block.
const SAMPLES_STRIDE: u32 = SAMPLE_SIDE + 1;

/// Total `f32` words in the odd-padded 32x33 centre sample tile.
pub(super) const SAMPLES_F32_WORDS: usize = (SAMPLE_SIDE * SAMPLES_STRIDE) as usize;

/// Odd row stride for the 44x44 staged `f32` stride-2 neighbour tile.
const TILE_STRIDE: u32 = STRIDE2_TILE_SIDE + 1;

/// Total `f32` words in the odd-padded 44x45 stride-2 neighbour tile.
pub(super) const TILE_F32_WORDS: usize = (STRIDE2_TILE_SIDE * TILE_STRIDE) as usize;

/// Number of teams per workgroup across Stage A and Stage B.
const STAGE_TEAMS: u32 = 32;

/// Runs Warp32 odd-padded `f32` level-1 search at 128 or 256 threads per workgroup.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
pub(super) fn pass_level1_warp32_f32<const UNITS: u32, const SEEDED: bool, const STARTS: usize>(
    block_id: UVec3,
    grid: UVec3,
    unit: u32,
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
    samples: &mut [f32; SAMPLES_F32_WORDS],
    tile: &mut [f32; TILE_F32_WORDS],
    scratch: WideScratch<'_>,
) {
    const {
        assert!(UNITS == 128 || UNITS == 256);
        assert!(STARTS == 3 + SEEDED as usize);
    };

    let (block_x, block_y, blocks_x, blocks_y) = (block_id.x, block_id.y, grid.x, grid.y);
    let (width, height) = (params.width, params.height);
    let dims = PlaneDims { width, height };
    let margin = ((BLOCK_SIDE - BLOCK_STEP) / 2) as i32;
    let origin_x = (block_x * BLOCK_STEP) as i32 - margin;
    let origin_y = (block_y * BLOCK_STEP) as i32 - margin;
    let block_index = block_y * blocks_x + block_x;
    let planes = UNITS / WARP_LANES;

    let local_total = stage_samples_odd::<UNITS>(unit, centre, samples, origin_x, origin_y, width, height);
    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);

    let weight = deviation_weight_odd::<UNITS>(
        unit,
        plane_lane,
        local_total,
        samples,
        quick_v,
        quick_area,
        params,
        scratch.plane_costs,
        scratch.plane_ssds,
    );

    let camera_start = scaled_camera_vector::<BLOCK_STEP, LEVEL_SCALE>(
        camera,
        params.camera_index,
        block_x,
        block_y,
        width,
        height,
    );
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

    let parent_slot = 2 + SEEDED as u32;
    let place = ParentPlace {
        parent_x: block_x / 2,
        parent_y: block_y / 2,
        parent_blocks_x: blocks_x.div_ceil(2),
        parent_blocks_y: blocks_y.div_ceil(2),
        origin_x,
        origin_y,
    };
    let closest = closest_parent_fused_w32::<UNITS, TILE_F32_WORDS>(
        unit,
        plane_lane,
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

    let (mut distinct_x, mut distinct_y) = ([0_i32; MAX_STARTS], [0_i32; MAX_STARTS]);
    let distinct = deduplicate_starts::<STARTS>(&start_x, &start_y, &mut distinct_x, &mut distinct_y);

    let (coarse_side, reach) = (SEARCH_RADIUS + 1, SEARCH_RADIUS as i32);
    let coarse_window = coarse_side * coarse_side;
    let empty = empty_entry();
    let mut local_top = [empty; TOP_K];
    let team_size = UNITS / STAGE_TEAMS;
    let team_id = unit / team_size;
    let team_lane = unit & (team_size - 1);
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
        stage_stride2_tile_odd::<true, UNITS>(unit, neighbour, tile, rect, dims);
        sync_cube();

        let mut ssds = [0.0_f32; 7];
        let mut active_mask = 0_u32;
        let mut ky = 0_u32;
        let mut kx_base = 0_u32;
        let mut cand_y = 0_i32;

        if team_id < total_stage_a_groups {
            ky = team_id % coarse_side;
            let gx = team_id / coarse_side;
            kx_base = gx * 6;
            let min_kx = if gx == 0 { 0_u32 } else { 7_u32 };
            cand_y = window_y + (ky as i32) * 2 - reach;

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

            if active_mask != 0 {
                ssds = stage_a_7wide_odd::<UNITS>(samples, tile, kx_base, ky, team_lane, params.loop_base);
            }
        }

        unroll!(K in 0..7 => {
            let p1 = plane_shuffle_xor(ssds[K as usize], 1);
            ssds[K as usize] += p1;
            let p2 = plane_shuffle_xor(ssds[K as usize], 2);
            ssds[K as usize] += p2;
            if UNITS == 256 {
                let p4 = plane_shuffle_xor(ssds[K as usize], 4);
                ssds[K as usize] += p4;
            }
        });

        if (team_id < total_stage_a_groups) & (team_lane == 0) {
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

        start += 1;
    }

    sync_cube();
    reduce_top4_w32::<UNITS, TILE_F32_WORDS>(unit, plane_lane, local_top, tile);

    let (mut peak_x, mut peak_y) = ([0_i32; TOP_K], [0_i32; TOP_K]);
    let mut peak_count = 0_u32;
    unroll!(PEAK in 0..4 => {
        let peak_word = read_unchecked(tile, PEAK);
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

    sync_cube();

    let mut stage_b_top = [empty; TOP_K];
    let full_side = 2 * SEARCH_RADIUS + 1;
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
                stage_stride2_tile_odd::<false, UNITS>(unit, neighbour, tile, rect, dims);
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
                let rounds = total_slots.div_ceil(STAGE_TEAMS);
                let mut round = 0_u32;
                while round < rounds {
                    let cand_id = round * STAGE_TEAMS + team_id;
                    let (mut partial, mut valid) = (0.0_f32, false);
                    let (mut cand_x, mut cand_y, mut win_idx) = (0_i32, 0_i32, UNSEARCHED_INDEX);

                    if cand_id < total_slots {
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
                                partial = stage_b_ssd_odd::<UNITS>(
                                    samples,
                                    tile,
                                    tx,
                                    ty,
                                    team_lane,
                                    params.loop_base,
                                );
                            }
                        }
                    }

                    let p1 = plane_shuffle_xor(partial, 1);
                    partial += p1;
                    let p2 = plane_shuffle_xor(partial, 2);
                    partial += p2;
                    if UNITS == 256 {
                        let p4 = plane_shuffle_xor(partial, 4);
                        partial += p4;
                    }

                    if (team_lane == 0) & valid {
                        let ssd = partial * 4.0;
                        let entry = make_entry(ssd, cand_x, cand_y, predictor, weight, win_idx);
                        if entry.cost < UNSEARCHED_COST {
                            insert_top4(&mut stage_b_top, entry);
                        }
                    }

                    round += 1;
                }

                sync_cube();
                parity += 1;
            }

            group += 1;
        }
    }

    reduce_top4_w32::<UNITS, TILE_F32_WORDS>(unit, plane_lane, stage_b_top, tile);

    let mut final_idxs = [UNSEARCHED_INDEX; TOP_K];
    let (mut cand_xs, mut cand_ys) = ([0_i32; TOP_K], [0_i32; TOP_K]);
    let mut final_count = 0_u32;
    unroll!(SLOT in 0..4 => {
        let idx_word = read_unchecked(tile, SLOT);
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

    sync_cube();

    let (mut out_dx, mut out_dy, mut out_cost) = (predictor.dx, predictor.dy, NO_MATCH_COST);

    if final_count > 0 {
        let batch = CandBatch {
            xs: cand_xs,
            ys: cand_ys,
            count: final_count,
        };
        let local_ssds =
            exact_full_ssd_fused_w32::<UNITS>(unit, centre, neighbour, origin_x, origin_y, &batch, dims);
        reduce_fused_ssds_w32::<TILE_F32_WORDS>(unit, plane_lane, &local_ssds, final_count, tile);

        if unit == 0 {
            let mut best_entry = empty;
            let mut slot = 0_u32;

            while slot < final_count {
                let exact_ssd = sum_tile_planes_w32::<TILE_F32_WORDS>(tile, slot, planes);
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

/// Stages the 32x32 stride-2 centre grid into odd-padded `samples` (stride 33) and returns the lane sum.
#[inline(always)]
fn stage_samples_odd<const UNITS: u32>(
    unit: u32,
    centre: &[f32],
    samples: &mut [f32; SAMPLES_F32_WORDS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    let total_pixels = SAMPLE_PIXELS as u32;
    let mut total = 0.0_f32;
    let mut pixel = unit;
    while pixel < total_pixels {
        let px = pixel & (SAMPLE_SIDE - 1);
        let py = pixel >> 5;
        let sample_x = clamp_position(origin_x + (px as i32) * 2, width);
        let sample_y = clamp_position(origin_y + (py as i32) * 2, height);
        let sample = read_unchecked(centre, sample_y * width + sample_x);
        write_unchecked(samples, py * SAMPLES_STRIDE + px, sample);
        total += sample;
        pixel += UNITS;
    }

    total
}

/// Computes the deviation penalty weight from odd-padded `samples` across `UNITS` threads.
#[expect(
    clippy::too_many_arguments,
    reason = "takes lane state, staged samples, noise stats and scratch"
)]
#[inline(always)]
fn deviation_weight_odd<const UNITS: u32>(
    unit: u32,
    plane_lane: u32,
    local_total: f32,
    samples: &[f32; SAMPLES_F32_WORDS],
    v: f32,
    area: f32,
    params: &LevelSearchParams,
    total_scratch: &mut [f32; MAX_PLANES],
    energy_scratch: &mut [f32; MAX_PLANES],
) -> f32 {
    let sample_pixels = SAMPLE_PIXELS as u32;
    let inverse_samples = const { 1.0 / SAMPLE_PIXELS as f32 };
    let block_pixels = const { (BLOCK_SIDE * BLOCK_SIDE) as f32 };
    let spread_factor = const { 8.0 * (BLOCK_SIDE * BLOCK_SIDE) as f32 };
    let plane = unit >> 5;
    let planes = UNITS / WARP_LANES;

    let sub_total = plane_sum(local_total);
    if plane_lane == 0 {
        write_unchecked(total_scratch, plane, sub_total);
    }

    sync_cube();

    let total = sum_warp_scratch(total_scratch, planes);
    let negative_mean = (-total) * inverse_samples;
    let mut local_energy = 0.0_f32;
    let mut pixel = unit;
    while pixel < sample_pixels {
        let px = pixel & (SAMPLE_SIDE - 1);
        let py = pixel >> 5;
        let sample = read_unchecked(samples, py * SAMPLES_STRIDE + px);
        let deviation = fadd_unfused(sample, negative_mean);
        local_energy = ffma(deviation, deviation, local_energy);
        pixel += UNITS;
    }

    let sub_energy = plane_sum(local_energy);
    if plane_lane == 0 {
        write_unchecked(energy_scratch, plane, sub_energy);
    }

    sync_cube();

    let raw_energy = sum_warp_scratch(energy_scratch, planes);
    let energy = raw_energy * 4.0;
    let noise_energy = fmax(v * block_pixels, MIN_NOISE_ENERGY);
    let spread = fsqrt(spread_factor * area);
    let damping = 1.0 + (energy / noise_energy) / params.ratio_knee;
    let lambda = fmax(params.lambda_flat / damping, params.lambda_min);

    lambda * v * spread
}

/// Stages a `tw x th` stride-2 neighbour tile into odd-padded `tile` (stride 45).
#[inline(always)]
fn stage_stride2_tile_odd<const FULL_TILE: bool, const UNITS: u32>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_F32_WORDS],
    rect: TileRect,
    dims: PlaneDims,
) {
    let total_pixels = if FULL_TILE {
        STRIDE2_TILE_SIDE * STRIDE2_TILE_SIDE
    } else {
        rect.th * STRIDE2_TILE_SIDE
    };
    let max_x = rect.ox + ((rect.tw - 1) as i32) * 2;
    let max_y = rect.oy + ((rect.th - 1) as i32) * 2;
    let inside = (rect.ox >= 0) & (rect.oy >= 0) & (max_x < dims.width as i32) & (max_y < dims.height as i32);
    let mut pixel = unit;

    if inside {
        let (base_x, base_y) = (rect.ox as u32, rect.oy as u32);
        while pixel < total_pixels {
            let tx = pixel % STRIDE2_TILE_SIDE;
            let ty = pixel / STRIDE2_TILE_SIDE;
            if FULL_TILE | (tx < rect.tw) {
                let sample = read_unchecked(neighbour, (base_y + ty * 2) * dims.width + base_x + tx * 2);
                write_unchecked(tile, ty * TILE_STRIDE + tx, sample);
            }

            pixel += UNITS;
        }
    } else {
        while pixel < total_pixels {
            let tx = pixel % STRIDE2_TILE_SIDE;
            let ty = pixel / STRIDE2_TILE_SIDE;
            if FULL_TILE | (tx < rect.tw) {
                let sx = clamp_position(rect.ox + (tx as i32) * 2, dims.width);
                let sy = clamp_position(rect.oy + (ty as i32) * 2, dims.height);
                let sample = read_unchecked(neighbour, sy * dims.width + sx);
                write_unchecked(tile, ty * TILE_STRIDE + tx, sample);
            }

            pixel += UNITS;
        }
    }
}

/// Computes one team lane's interleaved slice of seven adjacent stride-2 `f32` SSDs.
#[inline(always)]
fn stage_a_7wide_odd<const UNITS: u32>(
    samples: &[f32; SAMPLES_F32_WORDS],
    tile: &[f32; TILE_F32_WORDS],
    kx_base: u32,
    ky: u32,
    team_lane: u32,
    loop_base: u32,
) -> [f32; 7] {
    let team_size = UNITS / STAGE_TEAMS;
    let end_row = loop_base + SAMPLE_SIDE / team_size;
    let mut acc = [0.0_f32; 7];
    let mut row = loop_base;
    let mut staged_row = team_lane * SAMPLES_STRIDE;
    let mut tile_row = (ky + team_lane) * TILE_STRIDE + kx_base;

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

        staged_row += SAMPLES_STRIDE * team_size;
        tile_row += TILE_STRIDE * team_size;
        row += 1;
    }

    acc
}

/// Computes one team lane's interleaved slice of a Stage-B stride-2 `f32` SSD.
#[inline(always)]
fn stage_b_ssd_odd<const UNITS: u32>(
    samples: &[f32; SAMPLES_F32_WORDS],
    tile: &[f32; TILE_F32_WORDS],
    tx: u32,
    ty: u32,
    team_lane: u32,
    loop_base: u32,
) -> f32 {
    let team_size = UNITS / STAGE_TEAMS;
    let end_row = loop_base + SAMPLE_SIDE / team_size;
    let mut acc = 0.0_f32;
    let mut row = loop_base;
    let mut staged_row = team_lane * SAMPLES_STRIDE;
    let mut tile_row = (ty + team_lane) * TILE_STRIDE + tx;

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

        staged_row += SAMPLES_STRIDE * team_size;
        tile_row += TILE_STRIDE * team_size;
        row += 1;
    }

    acc
}
