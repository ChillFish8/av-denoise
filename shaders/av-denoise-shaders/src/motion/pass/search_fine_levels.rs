use spirv_std::glam::UVec3;

use super::common::{
    MAX_STARTS,
    NO_MATCH_COST,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    clamp_position,
    scaled_camera_vector,
    sum_planes,
};
use super::search::{LevelSearchParams, deduplicate_starts, parent_median};
use super::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::helpers::{
    ffma,
    fmax,
    fsqrt,
    plane_min_f32,
    plane_min_u32,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};

/// Floor on a block's expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;
const RADIUS: u32 = 2;
const REACH: i32 = RADIUS as i32;
const SIDE: u32 = 2 * RADIUS + 1;
const WINDOW: u32 = SIDE * SIDE;

/// Maximum subgroups one fine workgroup can span across 16-wide Intel and 32/64-wide GPUs.
pub(super) const MAX_PLANES: usize = 8;

/// Shared subgroup reduction slots reused for deviation weight and winner combination.
pub(super) struct FineScratch<'a> {
    /// Each subgroup's lowest cost or partial sum.
    pub costs: &'a mut [f32; MAX_PLANES],
    /// Each subgroup winner's L1 distance from the predictor.
    pub deviations: &'a mut [u32; MAX_PLANES],
    /// Each subgroup winner's candidate index.
    pub indices: &'a mut [u32; MAX_PLANES],
    /// Each subgroup winner's SSD.
    pub ssds: &'a mut [f32; MAX_PLANES],
}

/// Thread-local running winner across search starts.
#[derive(Copy, Clone)]
struct FineBest {
    cost: f32,
    deviation: u32,
    index: u32,
    ssd: f32,
}

/// Searches a fine radius-2 level using an odd-padded LDS neighbour tile and 5-wide horizontal blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
pub(super) fn pass_level_search_fine<
    const BLOCK: u32,
    const STEP: u32,
    const SAMPLE_SLOTS: usize,
    const TILE_SLOTS: usize,
    const UNITS: u32,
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
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    samples: &mut [f32; SAMPLE_SLOTS],
    tile: &mut [f32; TILE_SLOTS],
    scratch: FineScratch<'_>,
) {
    const {
        assert!(
            BLOCK == 16 || BLOCK == 32,
            "fine search supports 16 px and 32 px blocks"
        );
        assert!(SAMPLE_SLOTS == (BLOCK * (BLOCK + 1)) as usize);
        assert!(TILE_SLOTS == ((BLOCK + 4) * (BLOCK + 5)) as usize);
        assert!(UNITS == 64 || UNITS == 128);
    };

    let team_lanes: u32 = const { if UNITS >= 80 { 16 } else { 8 } };
    let team_shift: u32 = const { if UNITS >= 80 { 4 } else { 3 } };
    let active_units: u32 = SIDE * team_lanes;

    let width = params.width;
    let height = params.height;
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_id.x * STEP) as i32 - margin;
    let origin_y = (block_id.y * STEP) as i32 - margin;
    let parent_blocks_x = grid.x.div_ceil(2);
    let parent_blocks_y = grid.y.div_ceil(2);
    let block_index = block_id.y * grid.x + block_id.x;
    let plane = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(UNITS + plane_dim - 1, plane_dim);

    let parent_x = block_id.x / 2;
    let parent_y = block_id.y / 2;
    let own_index = (parent_y * parent_blocks_x + parent_x) * 2;
    let own_x = read_unchecked(parent, own_index);
    let own_y = read_unchecked(parent, own_index + 1);

    let (local_total, local_sq) = stage_centre_and_moments::<BLOCK, SAMPLE_SLOTS, UNITS>(
        unit, centre, samples, origin_x, origin_y, width, height,
    );
    let subgroup_total = plane_sum(local_total);
    let subgroup_sq = plane_sum(local_sq);
    if (planes > 1) & (plane_lane == 0) {
        write_unchecked(scratch.costs, plane, subgroup_total);
        write_unchecked(scratch.ssds, plane, subgroup_sq);
    }

    stage_tile::<BLOCK, TILE_SLOTS, UNITS>(
        unit,
        neighbour,
        tile,
        origin_x + own_x - REACH,
        origin_y + own_y - REACH,
        width,
        height,
    );
    sync_cube();

    let total = if planes > 1 {
        sum_planes(scratch.costs, planes)
    } else {
        subgroup_total
    };
    let total_sq = if planes > 1 {
        sum_planes(scratch.ssds, planes)
    } else {
        subgroup_sq
    };
    sync_cube();

    let mean = total * const { 1.0 / (BLOCK * BLOCK) as f32 };
    let energy = fmax(ffma(-total, mean, total_sq), 0.0);
    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let weight = compute_weight::<BLOCK>(energy, quick_v, quick_area, params);

    let camera_start =
        scaled_camera_vector::<STEP, 1>(camera, params.camera_index, block_id.x, block_id.y, width, height);
    let predictor = parent_median(parent, parent_x, parent_y, parent_blocks_x, parent_blocks_y);

    let start_x = [own_x, predictor.dx, 0, camera_start.dx];
    let start_y = [own_y, predictor.dy, 0, camera_start.dy];
    let mut distinct_x = [0_i32; MAX_STARTS];
    let mut distinct_y = [0_i32; MAX_STARTS];
    let distinct = deduplicate_starts::<MAX_STARTS>(&start_x, &start_y, &mut distinct_x, &mut distinct_y);
    let candidates = distinct * WINDOW;

    let dy_idx = unit >> team_shift;
    let team_lane = unit & (team_lanes - 1);
    let in_window = unit < active_units;
    let mut best = FineBest {
        cost: UNSEARCHED_COST,
        deviation: UNSEARCHED_INDEX,
        index: UNSEARCHED_INDEX,
        ssd: 0.0_f32,
    };
    let mut start = 0_u32;

    while start < distinct {
        let window_x = read_unchecked(&distinct_x, start);
        let window_y = read_unchecked(&distinct_y, start);
        if start > 0 {
            sync_cube();
            stage_tile::<BLOCK, TILE_SLOTS, UNITS>(
                unit,
                neighbour,
                tile,
                origin_x + window_x - REACH,
                origin_y + window_y - REACH,
                width,
                height,
            );
            sync_cube();
        }

        let candidate_y = window_y + dy_idx as i32 - REACH;
        let active_mask = if !in_window {
            0_u32
        } else if start == 0 {
            0x1f_u32
        } else {
            row_active_mask(start, &distinct_x, &distinct_y, window_x, candidate_y)
        };

        if active_mask != 0 {
            let partials = row_five_partial_ssds::<BLOCK, SAMPLE_SLOTS, TILE_SLOTS, UNITS>(
                samples,
                tile,
                dy_idx,
                team_lane,
                params.loop_base,
            );
            let (ssd_lane, ssd_4) = reduce_five_scatter::<UNITS>(partials, team_lane);

            if team_lane < 4 {
                let abs_dy = (candidate_y - predictor.dy).abs();
                let base_idx = start * WINDOW + dy_idx * SIDE;
                if ((active_mask >> team_lane) & 1) != 0 {
                    let dx = window_x + team_lane as i32 - REACH - predictor.dx;
                    let dev = (dx.abs() + abs_dy) as u32;
                    update_best(&mut best, ssd_lane, dev, weight, base_idx + team_lane);
                }
                if (team_lane == 0) & (((active_mask >> 4) & 1) != 0) {
                    let dx = window_x + 4 - REACH - predictor.dx;
                    let dev = (dx.abs() + abs_dy) as u32;
                    update_best(&mut best, ssd_4, dev, weight, base_idx + 4);
                }
            }
        }
        start += 1;
    }

    let plane_cost = plane_min_f32(best.cost);
    let tied_cost = best.cost == plane_cost;
    let cand_deviation = if tied_cost {
        best.deviation
    } else {
        UNSEARCHED_INDEX
    };
    let plane_deviation = plane_min_u32(cand_deviation);
    let tied_deviation = tied_cost & (best.deviation == plane_deviation);
    let cand_index = if tied_deviation {
        best.index
    } else {
        UNSEARCHED_INDEX
    };
    let plane_index = plane_min_u32(cand_index);

    let has_winner = plane_index != UNSEARCHED_INDEX;
    let is_winner = has_winner & (best.index == plane_index);
    let write_empty = !has_winner & (plane_lane == 0);
    if is_winner | write_empty {
        write_unchecked(scratch.costs, plane, plane_cost);
        write_unchecked(scratch.deviations, plane, plane_deviation);
        write_unchecked(scratch.indices, plane, plane_index);
        write_unchecked(scratch.ssds, plane, best.ssd);
    }
    sync_cube();

    if unit == 0 {
        let mut win_cost = read_unchecked(scratch.costs, 0);
        let mut win_deviation = read_unchecked(scratch.deviations, 0);
        let mut win_index = read_unchecked(scratch.indices, 0);
        let mut win_ssd = read_unchecked(scratch.ssds, 0);
        let mut other = 1_u32;

        while other < planes {
            let other_cost = read_unchecked(scratch.costs, other);
            let other_deviation = read_unchecked(scratch.deviations, other);
            let other_index = read_unchecked(scratch.indices, other);
            let breaks_tie = (other_deviation < win_deviation)
                | ((other_deviation == win_deviation) & (other_index < win_index));
            if (other_cost < win_cost) | ((other_cost == win_cost) & breaks_tie) {
                win_cost = other_cost;
                win_deviation = other_deviation;
                win_index = other_index;
                win_ssd = read_unchecked(scratch.ssds, other);
            }
            other += 1;
        }

        let found = win_index < candidates;
        let safe_winner = if found { win_index } else { 0 };
        let win_start = safe_winner / WINDOW;
        let win_offset = safe_winner % WINDOW;
        let win_window_x = read_unchecked(&distinct_x, win_start);
        let win_window_y = read_unchecked(&distinct_y, win_start);
        let found_x = win_window_x + (win_offset % SIDE) as i32 - REACH;
        let found_y = win_window_y + (win_offset / SIDE) as i32 - REACH;
        let dx = if found { found_x } else { predictor.dx };
        let dy = if found { found_y } else { predictor.dy };
        let cost = if found { win_ssd } else { NO_MATCH_COST };
        let vector_index = block_index * 2;
        write_unchecked(out_vectors, vector_index, dx);
        write_unchecked(out_vectors, vector_index + 1, dy);
        write_unchecked(out_costs, block_index, cost);
    }
}

/// Scores one candidate against `best`, preserving exact cost/deviation/index tie-breaking.
#[inline(always)]
fn update_best(best: &mut FineBest, ssd: f32, deviation: u32, weight: f32, index: u32) {
    let cost = ffma(weight, deviation as f32, ssd);
    if (cost < best.cost) | ((cost == best.cost) & (deviation < best.deviation)) {
        best.cost = cost;
        best.deviation = deviation;
        best.index = index;
        best.ssd = ssd;
    }
}

/// Loads the `BLOCK` square into odd-padded `samples` in 4-row batches and returns `(sum, sum_sq)`.
#[inline(always)]
fn stage_centre_and_moments<const BLOCK: u32, const SAMPLE_SLOTS: usize, const UNITS: u32>(
    unit: u32,
    centre: &[f32],
    samples: &mut [f32; SAMPLE_SLOTS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> (f32, f32) {
    let sample_stride = BLOCK + 1;
    let row_step = UNITS / BLOCK;
    let px = unit % BLOCK;
    let mut py = unit / BLOCK;
    let sample_x = clamp_position(origin_x + px as i32, width);
    let mut total = 0.0_f32;
    let mut total_sq = 0.0_f32;

    while py < BLOCK {
        let mut loaded = [0.0_f32; 4];
        unroll!(K in 0..4 => {
            let row_y = py + K * row_step;
            let sample_y = clamp_position(origin_y + row_y as i32, height);
            loaded[K as usize] = read_unchecked(centre, sample_y * width + sample_x);
        });
        unroll!(K in 0..4 => {
            let row_y = py + K * row_step;
            let sample = loaded[K as usize];
            write_unchecked(samples, row_y * sample_stride + px, sample);
            total += sample;
            total_sq = ffma(sample, sample, total_sq);
        });
        py += 4 * row_step;
    }
    (total, total_sq)
}

/// Computes the deviation penalty weight from the block's texture energy and noise stats.
#[inline(always)]
fn compute_weight<const BLOCK: u32>(energy: f32, v: f32, area: f32, params: &LevelSearchParams) -> f32 {
    let pixels = const { (BLOCK * BLOCK) as f32 };
    let noise_energy = fmax(v * pixels, MIN_NOISE_ENERGY);
    let spread = fsqrt(const { 8.0 * (BLOCK * BLOCK) as f32 } * area);
    let damping = 1.0 + (energy / noise_energy) / params.ratio_knee;
    let lambda = fmax(params.lambda_flat / damping, params.lambda_min);
    lambda * v * spread
}

/// Advances `(lx, ly)` by `(step_x, step_y)` with wrap at `tile_side`.
#[inline(always)]
fn step_tile_coord(lx: u32, ly: u32, step_x: u32, step_y: u32, tile_side: u32) -> (u32, u32) {
    let nx = lx + step_x;
    let ny = ly + step_y;
    if nx >= tile_side {
        (nx - tile_side, ny + 1)
    } else {
        (nx, ny)
    }
}

/// Stages the `(BLOCK + 4)` square neighbour tile into odd-padded `tile`.
#[inline(always)]
fn stage_tile<const BLOCK: u32, const TILE_SLOTS: usize, const UNITS: u32>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_SLOTS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let tile_side = BLOCK + 4;
    let tile_stride = tile_side + 1;
    let tile_pixels = tile_side * tile_side;
    let step_y = UNITS / tile_side;
    let step_x = UNITS % tile_side;
    let side_i32 = tile_side as i32;
    let inside = (tile_origin_x >= 0)
        & (tile_origin_y >= 0)
        & (tile_origin_x + side_i32 <= width as i32)
        & (tile_origin_y + side_i32 <= height as i32);
    let mut pixel = unit;
    let mut lx = unit % tile_side;
    let mut ly = unit / tile_side;

    if inside {
        let base_x = tile_origin_x as u32;
        let base_y = tile_origin_y as u32;
        while pixel + 3 * UNITS < tile_pixels {
            let mut vals = [0.0_f32; 4];
            let mut dsts = [0_u32; 4];
            unroll!(I in 0..4 => {
                vals[I as usize] = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
                dsts[I as usize] = ly * tile_stride + lx;
                let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y, tile_side);
                lx = nx;
                ly = ny;
            });
            unroll!(I in 0..4 => {
                write_unchecked(tile, dsts[I as usize], vals[I as usize]);
            });
            pixel += 4 * UNITS;
        }
        while pixel + UNITS < tile_pixels {
            let (lx1, ly1) = step_tile_coord(lx, ly, step_x, step_y, tile_side);
            let s0 = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            let s1 = read_unchecked(neighbour, (base_y + ly1) * width + base_x + lx1);
            write_unchecked(tile, ly * tile_stride + lx, s0);
            write_unchecked(tile, ly1 * tile_stride + lx1, s1);
            let (lx2, ly2) = step_tile_coord(lx1, ly1, step_x, step_y, tile_side);
            lx = lx2;
            ly = ly2;
            pixel += 2 * UNITS;
        }
        if pixel < tile_pixels {
            let sample = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            write_unchecked(tile, ly * tile_stride + lx, sample);
        }
    } else {
        while pixel < tile_pixels {
            let sample_x = clamp_position(tile_origin_x + lx as i32, width);
            let sample_y = clamp_position(tile_origin_y + ly as i32, height);
            let sample = read_unchecked(neighbour, sample_y * width + sample_x);
            write_unchecked(tile, ly * tile_stride + lx, sample);
            let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y, tile_side);
            lx = nx;
            ly = ny;
            pixel += UNITS;
        }
    }
}

/// Computes one team member's partial SSDs for all 5 horizontal offsets at `dy_idx`.
#[inline(always)]
fn row_five_partial_ssds<
    const BLOCK: u32,
    const SAMPLE_SLOTS: usize,
    const TILE_SLOTS: usize,
    const UNITS: u32,
>(
    samples: &[f32; SAMPLE_SLOTS],
    tile: &[f32; TILE_SLOTS],
    dy_idx: u32,
    team_lane: u32,
    loop_base: u32,
) -> [f32; 5] {
    let team_lanes: u32 = const { if UNITS >= 80 { 16 } else { 8 } };
    let sample_stride = BLOCK + 1;
    let tile_stride = BLOCK + 5;
    let end_iter = loop_base + BLOCK / team_lanes;
    let mut p = [0.0_f32; 5];
    let mut iter = loop_base;
    let mut row = team_lane;

    loop {
        let sample_row = row * sample_stride;
        let tile_row = (dy_idx + row) * tile_stride;
        let mut t0 = read_unchecked(tile, tile_row);
        let mut t1 = read_unchecked(tile, tile_row + 1);
        let mut t2 = read_unchecked(tile, tile_row + 2);
        let mut t3 = read_unchecked(tile, tile_row + 3);

        let mut col_base = 0_u32;
        loop {
            let smp = [
                read_unchecked(samples, sample_row + col_base),
                read_unchecked(samples, sample_row + col_base + 1),
                read_unchecked(samples, sample_row + col_base + 2),
                read_unchecked(samples, sample_row + col_base + 3),
            ];
            let t4 = read_unchecked(tile, tile_row + col_base + 4);
            let t5 = read_unchecked(tile, tile_row + col_base + 5);
            let t6 = read_unchecked(tile, tile_row + col_base + 6);
            let t7 = read_unchecked(tile, tile_row + col_base + 7);
            let win = [t0, t1, t2, t3, t4, t5, t6, t7];

            unroll!(STEP in 0..4 => {
                let s = smp[STEP as usize];
                unroll!(K in 0..5 => {
                    let diff = win[(STEP + K) as usize] - s;
                    p[K as usize] = ffma(diff, diff, p[K as usize]);
                });
            });
            t0 = t4;
            t1 = t5;
            t2 = t6;
            t3 = t7;
            col_base += 4;
            if col_base >= BLOCK {
                break;
            }
        }
        row += team_lanes;
        iter += 1;
        if iter >= end_iter {
            break;
        }
    }
    p
}

/// Reduces five partial SSDs across an 8- or 16-lane team, scattering `dx = 0..4` to `team_lane & 3`.
#[inline(always)]
fn reduce_five_scatter<const UNITS: u32>(mut v: [f32; 5], team_lane: u32) -> (f32, f32) {
    unroll!(STAGE in 0..2 => {
        let mask = 1_u32 << STAGE;
        unroll!(K in 0..5 => {
            let x = plane_shuffle_xor(v[K as usize], mask);
            v[K as usize] += x;
        });
    });

    let q_lane = team_lane & 3;
    let mut picked = if q_lane == 0 {
        v[0]
    } else if q_lane == 1 {
        v[1]
    } else if q_lane == 2 {
        v[2]
    } else {
        v[3]
    };
    let mut p4 = v[4];

    let a4 = plane_shuffle_xor(picked, 4);
    let b4 = plane_shuffle_xor(p4, 4);
    picked += a4;
    p4 += b4;

    if UNITS >= 80 {
        let a8 = plane_shuffle_xor(picked, 8);
        let b8 = plane_shuffle_xor(p4, 8);
        picked += a8;
        p4 += b8;
    }
    (picked, p4)
}

/// Returns a 5-bit mask of horizontal offsets `dx_idx in 0..5` not covered by earlier starts.
#[inline(always)]
fn row_active_mask(
    start: u32,
    distinct_x: &[i32; MAX_STARTS],
    distinct_y: &[i32; MAX_STARTS],
    window_x: i32,
    candidate_y: i32,
) -> u32 {
    let mut seen_mask = 0_u32;
    unroll!(EARLIER in 0..3 => {
        if EARLIER < start {
            let earlier_y = read_unchecked(distinct_y, EARLIER);
            if ((candidate_y - earlier_y + REACH) as u32) <= 2 * RADIUS {
                let earlier_x = read_unchecked(distinct_x, EARLIER);
                let delta = window_x - earlier_x;
                if (delta as u32) <= 4 {
                    seen_mask |= 0x1f_u32 >> (delta as u32);
                } else if ((-delta) as u32) <= 4 {
                    seen_mask |= (0x1f_u32 << ((-delta) as u32)) & 0x1f_u32;
                }
            }
        }
    });
    (!seen_mask) & 0x1f_u32
}
