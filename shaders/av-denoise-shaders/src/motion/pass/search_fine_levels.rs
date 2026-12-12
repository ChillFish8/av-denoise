use spirv_std::glam::UVec3;

use super::common::{
    MAX_STARTS,
    NO_MATCH_COST,
    SEARCH_UNITS,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    scaled_camera_vector,
};
use super::search::{LevelSearchParams, parent_median};
use super::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::helpers::{
    fadd_unfused,
    ffma,
    fmax,
    fsqrt,
    plane_min_f32,
    plane_min_u32,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sclamp,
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
const ACTIVE_UNITS: u32 = WINDOW * 4;

/// Maximum subgroups one workgroup can span across 16-wide Intel and 32/64-wide AMD, NVIDIA, Apple.
pub(super) const MAX_PLANES: usize = (SEARCH_UNITS / 16) as usize;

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

/// Searches a fine radius-2 level using an LDS neighbour tile and 4-lane cooperative SSD.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
pub(super) fn pass_level_search_fine<
    const BLOCK: u32,
    const STEP: u32,
    const PIXELS: usize,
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
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    samples: &mut [f32; PIXELS],
    tile: &mut [f32; TILE_PIXELS],
    scratch: FineScratch<'_>,
) {
    const {
        assert!(
            BLOCK == 16 || BLOCK == 32,
            "fine search supports 16 px and 32 px blocks"
        );
        assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel");
        assert!(
            TILE_PIXELS == ((BLOCK + 4) * (BLOCK + 4)) as usize,
            "one tile slot per halo pixel"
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
    let parent_blocks_x = blocks_x.div_ceil(2);
    let parent_blocks_y = blocks_y.div_ceil(2);
    let block_index = block_y * blocks_x + block_x;
    let plane = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(SEARCH_UNITS, plane_dim);

    let local_total =
        stage_centre_and_sum::<BLOCK, PIXELS>(unit, centre, samples, origin_x, origin_y, width, height);
    let subgroup_total = plane_sum(local_total);
    if plane_lane == 0 {
        write_unchecked(scratch.costs, plane, subgroup_total);
    }
    sync_cube();

    let total = sum_planes(scratch.costs, planes);
    let negative_mean = (-total) * const { 1.0 / PIXELS as f32 };
    let local_energy = sum_local_energy::<PIXELS>(unit, samples, negative_mean);
    let subgroup_energy = plane_sum(local_energy);
    if plane_lane == 0 {
        write_unchecked(scratch.costs, plane, subgroup_energy);
    }
    sync_cube();

    let energy = sum_planes(scratch.costs, planes);
    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let weight = compute_weight::<PIXELS>(energy, quick_v, quick_area, params);

    let parent_x = block_x / 2;
    let parent_y = block_y / 2;
    let camera_start =
        scaled_camera_vector::<STEP, 1>(camera, params.camera_index, block_x, block_y, width, height);
    let predictor = parent_median(parent, parent_x, parent_y, parent_blocks_x, parent_blocks_y);
    let own_index = (parent_y * parent_blocks_x + parent_x) * 2;
    let own_x = read_unchecked(parent, own_index);
    let own_y = read_unchecked(parent, own_index + 1);

    let start_x = [own_x, predictor.dx, 0, camera_start.dx];
    let start_y = [own_y, predictor.dy, 0, camera_start.dy];
    let mut distinct_x = [0_i32; MAX_STARTS];
    let mut distinct_y = [0_i32; MAX_STARTS];
    let distinct = deduplicate_starts(&start_x, &start_y, &mut distinct_x, &mut distinct_y);
    let candidates = distinct * WINDOW;

    let offset = unit >> 2;
    let sub_lane = unit & 3;
    let dx_idx = offset % SIDE;
    let dy_idx = offset / SIDE;
    let in_window = unit < ACTIVE_UNITS;

    let mut best_cost = UNSEARCHED_COST;
    let mut best_deviation = UNSEARCHED_INDEX;
    let mut best_index = UNSEARCHED_INDEX;
    let mut best_ssd = 0.0_f32;
    let mut start = 0_u32;

    while start < distinct {
        if start > 0 {
            sync_cube();
        }
        let window_x = read_unchecked(&distinct_x, start);
        let window_y = read_unchecked(&distinct_y, start);
        stage_tile::<BLOCK, TILE_PIXELS>(
            unit,
            neighbour,
            tile,
            origin_x + window_x - REACH,
            origin_y + window_y - REACH,
            width,
            height,
        );
        sync_cube();

        let candidate_x = window_x + dx_idx as i32 - REACH;
        let candidate_y = window_y + dy_idx as i32 - REACH;
        let seen = covered_by_earlier(start, &distinct_x, &distinct_y, candidate_x, candidate_y);
        let active = in_window & !seen;
        let partial_ssd = if active {
            candidate_partial_ssd::<BLOCK, PIXELS, TILE_PIXELS>(
                samples,
                tile,
                dx_idx,
                dy_idx,
                sub_lane,
                params.loop_base,
            )
        } else {
            0.0_f32
        };

        let xor1 = plane_shuffle_xor(partial_ssd, 1);
        let pair_sum = partial_ssd + xor1;
        let xor2 = plane_shuffle_xor(pair_sum, 2);
        let ssd = pair_sum + xor2;

        if active & (sub_lane == 0) {
            let delta_x = candidate_x - predictor.dx;
            let delta_y = candidate_y - predictor.dy;
            let deviation = (delta_x.abs() + delta_y.abs()) as u32;
            let cost = ffma(weight, deviation as f32, ssd);
            let cheaper = cost < best_cost;
            let tied = cost == best_cost;
            let closer = deviation < best_deviation;
            if cheaper | (tied & closer) {
                best_cost = cost;
                best_deviation = deviation;
                best_index = start * WINDOW + offset;
                best_ssd = ssd;
            }
        }
        start += 1;
    }

    let plane_cost = plane_min_f32(best_cost);
    let tied_cost = best_cost == plane_cost;
    let cand_deviation = if tied_cost {
        best_deviation
    } else {
        UNSEARCHED_INDEX
    };
    let plane_deviation = plane_min_u32(cand_deviation);
    let tied_deviation = tied_cost & (best_deviation == plane_deviation);
    let cand_index = if tied_deviation {
        best_index
    } else {
        UNSEARCHED_INDEX
    };
    let plane_index = plane_min_u32(cand_index);

    let has_winner = plane_index != UNSEARCHED_INDEX;
    let is_winner = has_winner & (best_index == plane_index);
    let write_empty = !has_winner & (plane_lane == 0);
    if is_winner | write_empty {
        write_unchecked(scratch.costs, plane, plane_cost);
        write_unchecked(scratch.deviations, plane, plane_deviation);
        write_unchecked(scratch.indices, plane, plane_index);
        write_unchecked(scratch.ssds, plane, best_ssd);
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
            let cheaper = other_cost < win_cost;
            let same_cost = other_cost == win_cost;
            let closer = other_deviation < win_deviation;
            let same_deviation = other_deviation == win_deviation;
            let earlier = other_index < win_index;
            let breaks_tie = closer | (same_deviation & earlier);

            if cheaper | (same_cost & breaks_tie) {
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

/// Clamps `value` between `0` and `limit - 1` using signed clamp.
#[inline(always)]
fn clamp_pos(value: i32, limit: u32) -> u32 {
    sclamp(value, 0, limit as i32 - 1) as u32
}

/// Loads the `BLOCK` square from `centre` into `samples` and returns this thread's sample sum.
#[inline(always)]
fn stage_centre_and_sum<const BLOCK: u32, const PIXELS: usize>(
    unit: u32,
    centre: &[f32],
    samples: &mut [f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    let block_pixels = BLOCK * BLOCK;
    let mut total = 0.0_f32;
    let mut pixel = unit;
    while pixel < block_pixels {
        let sample_x = clamp_pos(origin_x + (pixel % BLOCK) as i32, width);
        let sample_y = clamp_pos(origin_y + (pixel / BLOCK) as i32, height);
        let sample = read_unchecked(centre, sample_y * width + sample_x);
        write_unchecked(samples, pixel, sample);
        total += sample;
        pixel += SEARCH_UNITS;
    }
    total
}

/// Accumulates this thread's squared deviation from the block mean over `samples`.
#[inline(always)]
fn sum_local_energy<const PIXELS: usize>(unit: u32, samples: &[f32; PIXELS], negative_mean: f32) -> f32 {
    let block_pixels = PIXELS as u32;
    let mut energy = 0.0_f32;
    let mut pixel = unit;
    while pixel < block_pixels {
        let sample = read_unchecked(samples, pixel);
        let deviation = fadd_unfused(sample, negative_mean);
        energy = ffma(deviation, deviation, energy);
        pixel += SEARCH_UNITS;
    }
    energy
}

/// Sums the first `planes` subgroup partial values in shared memory.
#[inline(always)]
fn sum_planes(values: &[f32; MAX_PLANES], planes: u32) -> f32 {
    let mut sum = read_unchecked(values, 0);
    let mut plane = 1_u32;
    while plane < planes {
        let value = read_unchecked(values, plane);
        sum += value;
        plane += 1;
    }
    sum
}

/// Computes the deviation penalty weight from the block's texture energy and noise stats.
#[inline(always)]
fn compute_weight<const PIXELS: usize>(energy: f32, v: f32, area: f32, params: &LevelSearchParams) -> f32 {
    let noise_energy = fmax(v * const { PIXELS as f32 }, MIN_NOISE_ENERGY);
    let spread = fsqrt(const { 8.0 * PIXELS as f32 } * area);
    let damping = 1.0 + (energy / noise_energy) / params.ratio_knee;
    let lambda = fmax(params.lambda_flat / damping, params.lambda_min);
    lambda * v * spread
}

/// Stages the `(BLOCK + 4)` square neighbour tile at `(tile_origin_x, tile_origin_y)` into `tile`.
#[inline(always)]
fn stage_tile<const BLOCK: u32, const TILE_PIXELS: usize>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let tile_side = BLOCK + 4;
    let tile_pixels = tile_side * tile_side;
    let mut pixel = unit;
    while pixel < tile_pixels {
        let sample_x = clamp_pos(tile_origin_x + (pixel % tile_side) as i32, width);
        let sample_y = clamp_pos(tile_origin_y + (pixel / tile_side) as i32, height);
        let sample = read_unchecked(neighbour, sample_y * width + sample_x);
        write_unchecked(tile, pixel, sample);
        pixel += SEARCH_UNITS;
    }
}

/// Computes one lane's quarter of a candidate's SSD from the staged centre block and neighbour tile.
#[inline(always)]
fn candidate_partial_ssd<const BLOCK: u32, const PIXELS: usize, const TILE_PIXELS: usize>(
    samples: &[f32; PIXELS],
    tile: &[f32; TILE_PIXELS],
    dx_idx: u32,
    dy_idx: u32,
    sub_lane: u32,
    loop_base: u32,
) -> f32 {
    let tile_side = BLOCK + 4;
    let end_row = loop_base + BLOCK;
    let mut partial = 0.0_f32;
    let mut row = loop_base;
    let mut staged_base = sub_lane;
    let mut tile_base = dy_idx * tile_side + dx_idx + sub_lane;
    loop {
        unroll!(COL_GROUP in 0..8 => {
            if COL_GROUP * 4 < BLOCK {
                let offset = COL_GROUP * 4;
                let moved = read_unchecked(tile, tile_base + offset);
                let staged = read_unchecked(samples, staged_base + offset);
                let difference = moved - staged;
                partial = ffma(difference, difference, partial);
            }
        });
        staged_base += BLOCK;
        tile_base += tile_side;
        row += 1;
        if row >= end_row {
            break;
        }
    }
    partial
}

/// Collects unique starts in order and returns their count.
#[inline(always)]
fn deduplicate_starts(
    start_x: &[i32; MAX_STARTS],
    start_y: &[i32; MAX_STARTS],
    distinct_x: &mut [i32; MAX_STARTS],
    distinct_y: &mut [i32; MAX_STARTS],
) -> u32 {
    let first_x = read_unchecked(start_x, 0);
    let first_y = read_unchecked(start_y, 0);
    write_unchecked(distinct_x, 0, first_x);
    write_unchecked(distinct_y, 0, first_y);
    let mut distinct = 1_u32;

    unroll!(START in 1..4 => {
        let current_x = read_unchecked(start_x, START);
        let current_y = read_unchecked(start_y, START);
        let mut repeated = false;
        unroll!(EARLIER in 0..3 => {
            if EARLIER < START {
                let same_x = read_unchecked(start_x, EARLIER) == current_x;
                let same_y = read_unchecked(start_y, EARLIER) == current_y;
                repeated |= same_x & same_y;
            }
        });
        if !repeated {
            write_unchecked(distinct_x, distinct, current_x);
            write_unchecked(distinct_y, distinct, current_y);
            distinct += 1;
        }
    });
    distinct
}

/// Reports whether `(candidate_x, candidate_y)` lies inside any earlier distinct start's 5x5 window.
#[inline(always)]
fn covered_by_earlier(
    start: u32,
    distinct_x: &[i32; MAX_STARTS],
    distinct_y: &[i32; MAX_STARTS],
    candidate_x: i32,
    candidate_y: i32,
) -> bool {
    let mut covered = false;
    unroll!(EARLIER in 0..3 => {
        if EARLIER < start {
            let earlier_x = read_unchecked(distinct_x, EARLIER);
            let earlier_y = read_unchecked(distinct_y, EARLIER);
            let diff_x = (candidate_x - earlier_x).abs();
            let diff_y = (candidate_y - earlier_y).abs();
            covered |= (diff_x <= REACH) & (diff_y <= REACH);
        }
    });
    covered
}
