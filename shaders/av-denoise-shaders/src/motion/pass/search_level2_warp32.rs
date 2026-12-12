use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    MAX_STARTS,
    NO_MATCH_COST,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    clamp_position,
    scaled_camera_vector,
};
use super::search::{LevelSearchParams, deduplicate_starts, parent_median};
use super::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::helpers::{
    ffma,
    fmax,
    fsqrt,
    plane_min_f32,
    plane_min_u32,
    plane_sum,
    read_unchecked,
    sync_cube,
    sync_plane,
    unroll,
    write_unchecked,
};

/// Floor on a block's expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// Side of a level-2 block in pixels.
const BLOCK: u32 = 32;

/// Pixels between adjacent level-2 blocks.
const STEP: u32 = 16;

/// Search radius around each start in pixels.
const RADIUS: u32 = 2;

/// Signed search radius around each start in pixels.
const REACH: i32 = RADIUS as i32;

/// Search window side for a radius-2 search.
const SIDE: u32 = 2 * RADIUS + 1;

/// Candidates evaluated per distinct start.
const WINDOW: u32 = SIDE * SIDE;

/// Odd-padded row stride for a 32-pixel centre block in shared memory.
const SAMPLE_STRIDE: u32 = BLOCK + 1;

/// Shared floats reserved for one block's odd-padded centre samples.
const SAMPLE_SLOTS: u32 = BLOCK * SAMPLE_STRIDE;

/// Side of the staged neighbour tile for a 32-pixel radius-2 search.
const TILE_SIDE: u32 = BLOCK + 4;

/// Odd-padded row stride for the staged neighbour tile in shared memory.
const TILE_STRIDE: u32 = TILE_SIDE + 1;

/// Total pixels in one neighbour tile.
const TILE_PIXELS: u32 = TILE_SIDE * TILE_SIDE;

/// Shared floats reserved for one block's odd-padded neighbour tile.
const TILE_SLOTS: u32 = TILE_SIDE * TILE_STRIDE;

/// Subgroup width required by every entry point in this module.
const WARP_SIZE: u32 = 32;

/// Shift for dividing a local invocation index by [WARP_SIZE].
const WARP_SHIFT: u32 = WARP_SIZE.trailing_zeros();

/// Shared centre elements for 1 block per workgroup.
const SAMPLES_1BLK: usize = SAMPLE_SLOTS as usize;

/// Shared neighbour tile elements for 1 block per workgroup.
const TILE_1BLK: usize = TILE_SLOTS as usize;

/// Shared centre elements for 2 blocks per workgroup.
const SAMPLES_2BLK: usize = (2 * SAMPLE_SLOTS) as usize;

/// Shared neighbour tile elements for 2 blocks per workgroup.
const TILE_2BLK: usize = (2 * TILE_SLOTS) as usize;

/// Shared partial SSD slots for the 2-warp cooperative single-block kernel.
const WARP_SSDS_SLOTS: usize = (2 * WINDOW) as usize;

/// Shared moment slots `(total_0, total_1, sq_0, sq_1)` for the 2-warp cooperative kernel.
const MOMENT_SCRATCH_SLOTS: usize = 4;

const _: () = assert!(SAMPLE_SLOTS == 1056, "32x33 centre tile uses 1,056 floats");
const _: () = assert!(TILE_SLOTS == 1332, "36x37 neighbour tile uses 1,332 floats");
const _: () = assert!(SAMPLES_1BLK + TILE_1BLK == 2388, "1blk t32 LDS uses 9,552 B");
const _: () = assert!(
    SAMPLES_1BLK + TILE_1BLK + WARP_SSDS_SLOTS + MOMENT_SCRATCH_SLOTS == 2442,
    "1blk t64 LDS uses 9,768 B"
);
const _: () = assert!(SAMPLES_2BLK + TILE_2BLK == 4776, "2blk t64 LDS uses 19,104 B");

/// Running best candidate across search starts.
#[derive(Copy, Clone)]
struct FineBest {
    cost: f32,
    deviation: u32,
    index: u32,
    ssd: f32,
}

/// Level-2 Warp32 search with 1 block per 32-thread workgroup and 5-wide horizontal blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(32)))]
pub fn pass_level_search_level2_w32_1blk_t32_5wide(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &LevelSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLES_1BLK],
    #[spirv(workgroup)] tile: &mut [f32; TILE_1BLK],
) {
    pass_level_search_level2_w32_warp_per_blk::<1, SAMPLES_1BLK, TILE_1BLK>(
        block_id,
        unit,
        plane_lane,
        params,
        centre,
        neighbour,
        parent,
        camera,
        guide_stats,
        out_vectors,
        out_costs,
        samples,
        tile,
    );
}

/// Level-2 Warp32 search with 1 block per 64-thread workgroup and 5-wide horizontal blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(64)))]
pub fn pass_level_search_level2_w32_1blk_t64_5wide(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &LevelSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLES_1BLK],
    #[spirv(workgroup)] tile: &mut [f32; TILE_1BLK],
    #[spirv(workgroup)] warp_ssds: &mut [f32; WARP_SSDS_SLOTS],
    #[spirv(workgroup)] moment_scratch: &mut [f32; MOMENT_SCRATCH_SLOTS],
) {
    let width = params.width;
    let height = params.height;
    let blocks_x = width.div_ceil(STEP).max(1);
    let blocks_y = height.div_ceil(STEP).max(1);
    let block_x = block_id.x;
    let block_y = block_id.y;

    if (block_x >= blocks_x) | (block_y >= blocks_y) {
        return;
    }

    let warp_id = unit >> WARP_SHIFT;
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;
    let parent_blocks_x = blocks_x.div_ceil(2);
    let parent_blocks_y = blocks_y.div_ceil(2);
    let block_index = block_y * blocks_x + block_x;

    let parent_x = block_x / 2;
    let parent_y = block_y / 2;
    let own_index = (parent_y * parent_blocks_x + parent_x) * 2;
    let own_x = read_unchecked(parent, own_index);
    let own_y = read_unchecked(parent, own_index + 1);

    let (local_total, local_sq) =
        stage_centre_and_moments_t64(unit, centre, samples, origin_x, origin_y, width, height);
    let warp_total = plane_sum(local_total);
    let warp_sq = plane_sum(local_sq);

    if plane_lane == 0 {
        write_unchecked(moment_scratch, warp_id, warp_total);
        write_unchecked(moment_scratch, 2 + warp_id, warp_sq);
    }

    stage_tile_t64(
        unit,
        neighbour,
        tile,
        origin_x + own_x - REACH,
        origin_y + own_y - REACH,
        width,
        height,
    );
    sync_cube();

    let total = read_unchecked(moment_scratch, 0) + read_unchecked(moment_scratch, 1);
    let total_sq = read_unchecked(moment_scratch, 2) + read_unchecked(moment_scratch, 3);
    let mean = total * const { 1.0 / (BLOCK * BLOCK) as f32 };
    let energy = fmax(ffma(-total, mean, total_sq), 0.0);
    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let weight = compute_weight(energy, quick_v, quick_area, params);

    let camera_start =
        scaled_camera_vector::<STEP, 1>(camera, params.camera_index, block_x, block_y, width, height);
    let predictor = parent_median(parent, parent_x, parent_y, parent_blocks_x, parent_blocks_y);

    let start_x = [own_x, predictor.dx, 0, camera_start.dx];
    let start_y = [own_y, predictor.dy, 0, camera_start.dy];
    let mut distinct_x = [0_i32; MAX_STARTS];
    let mut distinct_y = [0_i32; MAX_STARTS];
    let distinct = deduplicate_starts::<MAX_STARTS>(&start_x, &start_y, &mut distinct_x, &mut distinct_y);
    let candidates = distinct * WINDOW;

    let row = warp_id * 16 + (plane_lane >> 1);
    let x_base = (plane_lane & 1) * 16;
    let sample_row = row * SAMPLE_STRIDE + x_base;
    let warp_ssd_base = warp_id * WINDOW;

    let in_window = plane_lane < WINDOW;
    let cand_dy_idx = if in_window { plane_lane / SIDE } else { 0 };
    let cand_dx_idx = if in_window { plane_lane % SIDE } else { 0 };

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
            stage_tile_t64(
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

        let mut dy_idx = 0_u32;

        while dy_idx < SIDE {
            let candidate_y = window_y + dy_idx as i32 - REACH;
            let active_mask = if start == 0 {
                0x1f_u32
            } else {
                row_active_mask(start, &distinct_x, &distinct_y, window_x, candidate_y)
            };

            if active_mask != 0 {
                let tile_row = (dy_idx + row) * TILE_STRIDE + x_base;
                let partials = half_row_five_ssds(samples, tile, sample_row, tile_row);
                let mut ssds = [0.0_f32; 5];
                unroll!(K in 0..5 => {
                    ssds[K as usize] = plane_sum(partials[K as usize]);
                });

                if plane_lane == 0 {
                    let row_slot = warp_ssd_base + dy_idx * SIDE;
                    unroll!(K in 0..5 => {
                        write_unchecked(warp_ssds, row_slot + K, ssds[K as usize]);
                    });
                }
            }

            dy_idx += 1;
        }

        sync_cube();

        if warp_id == 0 {
            let candidate_y = window_y + cand_dy_idx as i32 - REACH;
            let active_mask = if !in_window {
                0_u32
            } else if start == 0 {
                0x1f_u32
            } else {
                row_active_mask(start, &distinct_x, &distinct_y, window_x, candidate_y)
            };

            if ((active_mask >> cand_dx_idx) & 1) != 0 {
                let ssd =
                    read_unchecked(warp_ssds, plane_lane) + read_unchecked(warp_ssds, WINDOW + plane_lane);
                let dx = window_x + cand_dx_idx as i32 - REACH - predictor.dx;
                let abs_dy = (candidate_y - predictor.dy).abs();
                let dev = (dx.abs() + abs_dy) as u32;
                update_best(&mut best, ssd, dev, weight, start * WINDOW + plane_lane);
            }
        }

        start += 1;
    }

    if warp_id == 0 {
        let win_cost = plane_min_f32(best.cost);
        let tied_cost = best.cost == win_cost;
        let cand_deviation = if tied_cost {
            best.deviation
        } else {
            UNSEARCHED_INDEX
        };
        let win_deviation = plane_min_u32(cand_deviation);
        let tied_deviation = tied_cost & (best.deviation == win_deviation);
        let cand_index = if tied_deviation {
            best.index
        } else {
            UNSEARCHED_INDEX
        };
        let win_index = plane_min_u32(cand_index);
        let is_winner = (win_index != UNSEARCHED_INDEX) & (best.index == win_index);
        let win_ssd = plane_sum(if is_winner { best.ssd } else { 0.0_f32 });

        if plane_lane == 0 {
            write_block_result(
                out_vectors,
                out_costs,
                block_index,
                win_index,
                win_ssd,
                candidates,
                &distinct_x,
                &distinct_y,
                predictor.dx,
                predictor.dy,
            );
        }
    }
}

/// Level-2 Warp32 search with 2 independent blocks per 64-thread workgroup and 5-wide blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(64)))]
pub fn pass_level_search_level2_w32_2blk_t64_5wide(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &LevelSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLES_2BLK],
    #[spirv(workgroup)] tile: &mut [f32; TILE_2BLK],
) {
    pass_level_search_level2_w32_warp_per_blk::<2, SAMPLES_2BLK, TILE_2BLK>(
        block_id,
        unit,
        plane_lane,
        params,
        centre,
        neighbour,
        parent,
        camera,
        guide_stats,
        out_vectors,
        out_costs,
        samples,
        tile,
    );
}

/// Searches one level-2 block per 32-lane warp using 100%-active 5-wide horizontal blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_level_search_level2_w32_warp_per_blk<
    const BLOCKS_PER_WG: u32,
    const SAMPLE_ARR: usize,
    const TILE_ARR: usize,
>(
    block_id: UVec3,
    unit: u32,
    plane_lane: u32,
    params: &LevelSearchParams,
    centre: &[f32],
    neighbour: &[f32],
    parent: &[i32],
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    samples: &mut [f32; SAMPLE_ARR],
    tile: &mut [f32; TILE_ARR],
) {
    let width = params.width;
    let height = params.height;
    let blocks_x = width.div_ceil(STEP).max(1);
    let blocks_y = height.div_ceil(STEP).max(1);
    let warp_id = unit >> WARP_SHIFT;
    let block_x = block_id.x * BLOCKS_PER_WG + warp_id;
    let block_y = block_id.y;

    if (block_x >= blocks_x) | (block_y >= blocks_y) {
        return;
    }

    let sample_base = warp_id * SAMPLE_SLOTS;
    let tile_base = warp_id * TILE_SLOTS;
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;
    let parent_blocks_x = blocks_x.div_ceil(2);
    let parent_blocks_y = blocks_y.div_ceil(2);
    let block_index = block_y * blocks_x + block_x;

    let parent_x = block_x / 2;
    let parent_y = block_y / 2;
    let own_index = (parent_y * parent_blocks_x + parent_x) * 2;
    let own_x = read_unchecked(parent, own_index);
    let own_y = read_unchecked(parent, own_index + 1);

    let (local_total, local_sq) = stage_centre_and_moments_w32(
        plane_lane,
        centre,
        samples,
        sample_base,
        origin_x,
        origin_y,
        width,
        height,
    );
    let total = plane_sum(local_total);
    let total_sq = plane_sum(local_sq);

    stage_tile_w32(
        plane_lane,
        neighbour,
        tile,
        tile_base,
        origin_x + own_x - REACH,
        origin_y + own_y - REACH,
        width,
        height,
    );
    sync_plane();

    let mean = total * const { 1.0 / (BLOCK * BLOCK) as f32 };
    let energy = fmax(ffma(-total, mean, total_sq), 0.0);
    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let weight = compute_weight(energy, quick_v, quick_area, params);

    let camera_start =
        scaled_camera_vector::<STEP, 1>(camera, params.camera_index, block_x, block_y, width, height);
    let predictor = parent_median(parent, parent_x, parent_y, parent_blocks_x, parent_blocks_y);

    let start_x = [own_x, predictor.dx, 0, camera_start.dx];
    let start_y = [own_y, predictor.dy, 0, camera_start.dy];
    let mut distinct_x = [0_i32; MAX_STARTS];
    let mut distinct_y = [0_i32; MAX_STARTS];
    let distinct = deduplicate_starts::<MAX_STARTS>(&start_x, &start_y, &mut distinct_x, &mut distinct_y);
    let candidates = distinct * WINDOW;

    let row = plane_lane;
    let sample_row = sample_base + row * SAMPLE_STRIDE;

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
            sync_plane();
            stage_tile_w32(
                plane_lane,
                neighbour,
                tile,
                tile_base,
                origin_x + window_x - REACH,
                origin_y + window_y - REACH,
                width,
                height,
            );
            sync_plane();
        }

        let mut dy_idx = 0_u32;

        while dy_idx < SIDE {
            let candidate_y = window_y + dy_idx as i32 - REACH;
            let active_mask = if start == 0 {
                0x1f_u32
            } else {
                row_active_mask(start, &distinct_x, &distinct_y, window_x, candidate_y)
            };

            if active_mask != 0 {
                let tile_row = tile_base + (dy_idx + row) * TILE_STRIDE;
                let partials = full_row_five_ssds(samples, tile, sample_row, tile_row);
                let mut ssds = [0.0_f32; 5];
                unroll!(K in 0..5 => {
                    ssds[K as usize] = plane_sum(partials[K as usize]);
                });

                if plane_lane == 0 {
                    let abs_dy = (candidate_y - predictor.dy).abs();
                    let base_idx = start * WINDOW + dy_idx * SIDE;
                    unroll!(K in 0..5 => {
                        if ((active_mask >> K) & 1) != 0 {
                            let dx = window_x + K as i32 - REACH - predictor.dx;
                            let dev = (dx.abs() + abs_dy) as u32;
                            update_best(&mut best, ssds[K as usize], dev, weight, base_idx + K);
                        }
                    });
                }
            }

            dy_idx += 1;
        }

        start += 1;
    }

    if plane_lane == 0 {
        write_block_result(
            out_vectors,
            out_costs,
            block_index,
            best.index,
            best.ssd,
            candidates,
            &distinct_x,
            &distinct_y,
            predictor.dx,
            predictor.dy,
        );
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

/// Decodes the winning candidate index and writes the block's output vector and raw SSD.
#[expect(
    clippy::too_many_arguments,
    reason = "writes the decoded motion vector and raw SSD from the search state"
)]
#[inline(always)]
fn write_block_result(
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    block_index: u32,
    win_index: u32,
    win_ssd: f32,
    candidates: u32,
    distinct_x: &[i32; MAX_STARTS],
    distinct_y: &[i32; MAX_STARTS],
    predictor_dx: i32,
    predictor_dy: i32,
) {
    let found = win_index < candidates;
    let safe_winner = if found { win_index } else { 0 };
    let win_start = safe_winner / WINDOW;
    let win_offset = safe_winner % WINDOW;
    let win_window_x = read_unchecked(distinct_x, win_start);
    let win_window_y = read_unchecked(distinct_y, win_start);
    let found_x = win_window_x + (win_offset % SIDE) as i32 - REACH;
    let found_y = win_window_y + (win_offset / SIDE) as i32 - REACH;
    let dx = if found { found_x } else { predictor_dx };
    let dy = if found { found_y } else { predictor_dy };
    let cost = if found { win_ssd } else { NO_MATCH_COST };
    let vector_index = block_index * 2;
    write_unchecked(out_vectors, vector_index, dx);
    write_unchecked(out_vectors, vector_index + 1, dy);
    write_unchecked(out_costs, block_index, cost);
}

/// Loads one 32x32 centre block across 32 lanes into odd-padded `samples` and returns `(sum, sum_sq)`.
#[expect(
    clippy::too_many_arguments,
    reason = "stages one warp slice from global guide plane into shared memory"
)]
#[inline(always)]
fn stage_centre_and_moments_w32<const SAMPLE_ARR: usize>(
    plane_lane: u32,
    centre: &[f32],
    samples: &mut [f32; SAMPLE_ARR],
    sample_base: u32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> (f32, f32) {
    let px = plane_lane;
    let mut py = 0_u32;
    let sample_x = clamp_position(origin_x + px as i32, width);
    let mut total = 0.0_f32;
    let mut total_sq = 0.0_f32;

    while py < BLOCK {
        let mut loaded = [0.0_f32; 4];
        unroll!(K in 0..4 => {
            let row_y = py + K;
            let sample_y = clamp_position(origin_y + row_y as i32, height);
            loaded[K as usize] = read_unchecked(centre, sample_y * width + sample_x);
        });
        unroll!(K in 0..4 => {
            let row_y = py + K;
            let sample = loaded[K as usize];
            write_unchecked(samples, sample_base + row_y * SAMPLE_STRIDE + px, sample);
            total += sample;
            total_sq = ffma(sample, sample, total_sq);
        });
        py += 4;
    }

    (total, total_sq)
}

/// Loads one 32x32 centre block across 64 lanes into odd-padded `samples` and returns `(sum, sum_sq)`.
#[inline(always)]
fn stage_centre_and_moments_t64(
    unit: u32,
    centre: &[f32],
    samples: &mut [f32; SAMPLES_1BLK],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> (f32, f32) {
    let row_step = 2_u32;
    let px = unit & (BLOCK - 1);
    let mut py = unit >> 5;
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
            write_unchecked(samples, row_y * SAMPLE_STRIDE + px, sample);
            total += sample;
            total_sq = ffma(sample, sample, total_sq);
        });
        py += 4 * row_step;
    }

    (total, total_sq)
}

/// Computes the deviation penalty weight from the block's texture energy and noise stats.
#[inline(always)]
fn compute_weight(energy: f32, v: f32, area: f32, params: &LevelSearchParams) -> f32 {
    let pixels = const { (BLOCK * BLOCK) as f32 };
    let noise_energy = fmax(v * pixels, MIN_NOISE_ENERGY);
    let spread = fsqrt(const { 8.0 * (BLOCK * BLOCK) as f32 } * area);
    let damping = 1.0 + (energy / noise_energy) / params.ratio_knee;
    let lambda = fmax(params.lambda_flat / damping, params.lambda_min);
    lambda * v * spread
}

/// Advances `(lx, ly)` by `(step_x, step_y)` with wrap at [TILE_SIDE].
#[inline(always)]
fn step_tile_coord(lx: u32, ly: u32, step_x: u32, step_y: u32) -> (u32, u32) {
    let nx = lx + step_x;
    let ny = ly + step_y;
    if nx >= TILE_SIDE {
        (nx - TILE_SIDE, ny + 1)
    } else {
        (nx, ny)
    }
}

/// Stages one 36x36 neighbour tile across 32 lanes into odd-padded `tile`.
#[expect(
    clippy::too_many_arguments,
    reason = "stages one warp neighbour tile from global guide plane into shared memory"
)]
#[inline(always)]
fn stage_tile_w32<const TILE_ARR: usize>(
    plane_lane: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_ARR],
    tile_base: u32,
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let step_y = WARP_SIZE / TILE_SIDE;
    let step_x = WARP_SIZE % TILE_SIDE;
    let side_i32 = TILE_SIDE as i32;
    let inside = (tile_origin_x >= 0)
        & (tile_origin_y >= 0)
        & (tile_origin_x + side_i32 <= width as i32)
        & (tile_origin_y + side_i32 <= height as i32);
    let mut pixel = plane_lane;
    let mut lx = plane_lane % TILE_SIDE;
    let mut ly = plane_lane / TILE_SIDE;

    if inside {
        let base_x = tile_origin_x as u32;
        let base_y = tile_origin_y as u32;

        while pixel + 3 * WARP_SIZE < TILE_PIXELS {
            let mut vals = [0.0_f32; 4];
            let mut dsts = [0_u32; 4];
            unroll!(I in 0..4 => {
                vals[I as usize] = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
                dsts[I as usize] = tile_base + ly * TILE_STRIDE + lx;
                let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
                lx = nx;
                ly = ny;
            });
            unroll!(I in 0..4 => {
                write_unchecked(tile, dsts[I as usize], vals[I as usize]);
            });
            pixel += 4 * WARP_SIZE;
        }

        while pixel < TILE_PIXELS {
            let sample = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            write_unchecked(tile, tile_base + ly * TILE_STRIDE + lx, sample);
            let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
            lx = nx;
            ly = ny;
            pixel += WARP_SIZE;
        }
    } else {
        while pixel < TILE_PIXELS {
            let sample_x = clamp_position(tile_origin_x + lx as i32, width);
            let sample_y = clamp_position(tile_origin_y + ly as i32, height);
            let sample = read_unchecked(neighbour, sample_y * width + sample_x);
            write_unchecked(tile, tile_base + ly * TILE_STRIDE + lx, sample);
            let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
            lx = nx;
            ly = ny;
            pixel += WARP_SIZE;
        }
    }
}

/// Stages one 36x36 neighbour tile across 64 lanes into odd-padded `tile`.
#[inline(always)]
fn stage_tile_t64(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_1BLK],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let units = 64_u32;
    let step_y = units / TILE_SIDE;
    let step_x = units % TILE_SIDE;
    let side_i32 = TILE_SIDE as i32;
    let inside = (tile_origin_x >= 0)
        & (tile_origin_y >= 0)
        & (tile_origin_x + side_i32 <= width as i32)
        & (tile_origin_y + side_i32 <= height as i32);
    let mut pixel = unit;
    let mut lx = unit % TILE_SIDE;
    let mut ly = unit / TILE_SIDE;

    if inside {
        let base_x = tile_origin_x as u32;
        let base_y = tile_origin_y as u32;

        while pixel + 3 * units < TILE_PIXELS {
            let mut vals = [0.0_f32; 4];
            let mut dsts = [0_u32; 4];
            unroll!(I in 0..4 => {
                vals[I as usize] = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
                dsts[I as usize] = ly * TILE_STRIDE + lx;
                let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
                lx = nx;
                ly = ny;
            });
            unroll!(I in 0..4 => {
                write_unchecked(tile, dsts[I as usize], vals[I as usize]);
            });
            pixel += 4 * units;
        }

        while pixel < TILE_PIXELS {
            let sample = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            write_unchecked(tile, ly * TILE_STRIDE + lx, sample);
            let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
            lx = nx;
            ly = ny;
            pixel += units;
        }
    } else {
        while pixel < TILE_PIXELS {
            let sample_x = clamp_position(tile_origin_x + lx as i32, width);
            let sample_y = clamp_position(tile_origin_y + ly as i32, height);
            let sample = read_unchecked(neighbour, sample_y * width + sample_x);
            write_unchecked(tile, ly * TILE_STRIDE + lx, sample);
            let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
            lx = nx;
            ly = ny;
            pixel += units;
        }
    }
}

/// Accumulates 5 horizontal offsets across all 32 contiguous pixels of one centre row.
#[inline(always)]
fn full_row_five_ssds<const SAMPLE_ARR: usize, const TILE_ARR: usize>(
    samples: &[f32; SAMPLE_ARR],
    tile: &[f32; TILE_ARR],
    sample_row: u32,
    tile_row: u32,
) -> [f32; 5] {
    let mut t0 = read_unchecked(tile, tile_row);
    let mut t1 = read_unchecked(tile, tile_row + 1);
    let mut t2 = read_unchecked(tile, tile_row + 2);
    let mut t3 = read_unchecked(tile, tile_row + 3);
    let mut acc = [0.0_f32; 5];
    let mut col_base = 0_u32;

    while col_base < BLOCK {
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
            let sample = smp[STEP as usize];
            unroll!(K in 0..5 => {
                let diff = win[(STEP + K) as usize] - sample;
                acc[K as usize] = ffma(diff, diff, acc[K as usize]);
            });
        });

        t0 = t4;
        t1 = t5;
        t2 = t6;
        t3 = t7;
        col_base += 4;
    }

    acc
}

/// Accumulates 5 horizontal offsets across 16 contiguous pixels of one half-row.
#[inline(always)]
fn half_row_five_ssds(
    samples: &[f32; SAMPLES_1BLK],
    tile: &[f32; TILE_1BLK],
    sample_row: u32,
    tile_row: u32,
) -> [f32; 5] {
    let mut t0 = read_unchecked(tile, tile_row);
    let mut t1 = read_unchecked(tile, tile_row + 1);
    let mut t2 = read_unchecked(tile, tile_row + 2);
    let mut t3 = read_unchecked(tile, tile_row + 3);
    let mut acc = [0.0_f32; 5];
    let mut col_base = 0_u32;

    while col_base < 16 {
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
            let sample = smp[STEP as usize];
            unroll!(K in 0..5 => {
                let diff = win[(STEP + K) as usize] - sample;
                acc[K as usize] = ffma(diff, diff, acc[K as usize]);
            });
        });

        t0 = t4;
        t1 = t5;
        t2 = t6;
        t3 = t7;
        col_base += 4;
    }

    acc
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
