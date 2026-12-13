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
use crate::helpers::{ffma, fmax, fsqrt, plane_sum, read_unchecked, sync_plane, unroll, write_unchecked};

/// Floor on a block's expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// Side of a level-3 block in pixels.
const BLOCK: u32 = 16;

/// Pixels between adjacent level-3 blocks.
const STEP: u32 = 8;

/// Search radius around each start in pixels.
const RADIUS: u32 = 2;

/// Signed search radius around each start in pixels.
const REACH: i32 = RADIUS as i32;

/// Search window side for a radius-2 search.
const SIDE: u32 = 2 * RADIUS + 1;

/// Even-padded row stride (`2 mod 4`) for staging a 16-pixel centre block into `tile`.
const CENTRE_STRIDE: u32 = BLOCK + 2;

/// Shared floats used while staging one warp's 16x16 centre block into `tile`.
const CENTRE_SLOTS: u32 = BLOCK * CENTRE_STRIDE;

/// Side of the staged neighbour tile for a 16-pixel radius-2 search.
const TILE_SIDE: u32 = BLOCK + 4;

/// Even-padded row stride (`2 mod 4`) for the staged neighbour tile in shared memory.
const TILE_STRIDE: u32 = TILE_SIDE + 2;

/// Total pixels in one neighbour tile.
const TILE_PIXELS: u32 = TILE_SIDE * TILE_SIDE;

/// Shared floats reserved for one warp's neighbour tile.
const TILE_SLOTS: u32 = TILE_SIDE * TILE_STRIDE;

/// Subgroup width required by every entry point in this module.
const WARP_SIZE: u32 = 32;

/// Shift for dividing a local invocation index by [WARP_SIZE].
const WARP_SHIFT: u32 = WARP_SIZE.trailing_zeros();

/// Shared tile elements for 4 blocks per workgroup.
const TILE_4BLK: usize = (4 * TILE_SLOTS) as usize;

const _: () = assert!(MAX_STARTS == 4, "start loop unrolls over four starts");
const _: () = assert!(CENTRE_STRIDE % 4 == 2, "centre stride must be 2 mod 4");
const _: () = assert!(TILE_STRIDE % 4 == 2, "tile stride must be 2 mod 4");
const _: () = assert!(CENTRE_SLOTS == 288, "16x18 centre staging uses 288 floats");
const _: () = assert!(CENTRE_SLOTS <= TILE_SLOTS, "centre staging must fit in tile");
const _: () = assert!(TILE_SLOTS == 440, "20x22 neighbour tile uses 440 floats");
const _: () = assert!(TILE_4BLK * 4 == 7_040, "4blk LDS uses 7,040 B");

/// Running best candidate across search starts.
#[derive(Copy, Clone)]
struct FineBest {
    cost: f32,
    deviation: u32,
    dx: i32,
    dy: i32,
    ssd: f32,
}

/// Level-3 multi-block Warp32 search with 4 blocks per workgroup and 5-wide horizontal blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(128)))]
pub fn pass_level_search_level3_w32_4blk_5wide(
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
    #[spirv(workgroup)] tile: &mut [f32; TILE_4BLK],
) {
    pass_level_search_level3_w32_5wide::<4, TILE_4BLK>(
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
        tile,
    );
}

/// Searches one level-3 block per 32-lane warp using 100%-active 5-wide horizontal blocking.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_level_search_level3_w32_5wide<const BLOCKS_PER_WG: u32, const TILE_ARR: usize>(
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
        plane_lane, centre, tile, tile_base, origin_x, origin_y, width, height,
    );
    sync_plane();

    let row = plane_lane >> 1;
    let half = plane_lane & 1;
    let x_base = half * 8;
    let centre_row = tile_base + row * CENTRE_STRIDE + x_base;
    let smp = load_centre_samples(tile, centre_row, half);
    sync_plane();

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

    let mut best = FineBest {
        cost: UNSEARCHED_COST,
        deviation: UNSEARCHED_INDEX,
        dx: predictor.dx,
        dy: predictor.dy,
        ssd: NO_MATCH_COST,
    };

    unroll!(START in 0..4 => {
        if START < distinct {
            let window_x = distinct_x[START as usize];
            let window_y = distinct_y[START as usize];

            if START != 0 {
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
                let active_mask = if START == 0 {
                    0x1f_u32
                } else {
                    row_active_mask::<START>(&distinct_x, &distinct_y, window_x, candidate_y)
                };

                if active_mask != 0 {
                    let tile_row = tile_base + (dy_idx + row) * TILE_STRIDE + x_base;
                    let partials = half_row_five_ssds(&smp, tile, tile_row, half);
                    let mut ssds = [0.0_f32; 5];
                    unroll!(K in 0..5 => {
                        if ((active_mask >> K) & 1) != 0 {
                            ssds[K as usize] = plane_sum(partials[K as usize]);
                        }
                    });

                    if plane_lane == 0 {
                        let abs_dy = (candidate_y - predictor.dy).abs();
                        unroll!(K in 0..5 => {
                            if ((active_mask >> K) & 1) != 0 {
                                let candidate_x = window_x + K as i32 - REACH;
                                let dev_x = (candidate_x - predictor.dx).abs();
                                let dev = (dev_x + abs_dy) as u32;
                                update_best(
                                    &mut best,
                                    ssds[K as usize],
                                    dev,
                                    weight,
                                    candidate_x,
                                    candidate_y,
                                );
                            }
                        });
                    }
                }

                dy_idx += 1;
            }
        }
    });

    if plane_lane == 0 {
        write_block_result(out_vectors, out_costs, block_index, best);
    }
}

/// Scores one candidate against `best`, preserving exact cost and deviation tie-breaking.
#[inline(always)]
fn update_best(best: &mut FineBest, ssd: f32, deviation: u32, weight: f32, dx: i32, dy: i32) {
    let cost = ffma(weight, deviation as f32, ssd);
    if (cost < best.cost) | ((cost == best.cost) & (deviation < best.deviation)) {
        best.cost = cost;
        best.deviation = deviation;
        best.dx = dx;
        best.dy = dy;
        best.ssd = ssd;
    }
}

/// Writes the block's winning motion vector and raw SSD.
#[inline(always)]
fn write_block_result(out_vectors: &mut [i32], out_costs: &mut [f32], block_index: u32, best: FineBest) {
    let vector_index = block_index * 2;
    write_unchecked(out_vectors, vector_index, best.dx);
    write_unchecked(out_vectors, vector_index + 1, best.dy);
    write_unchecked(out_costs, block_index, best.ssd);
}

/// Loads an adjacent pair from `tile` with staggered half-warp order to avoid LDS bank conflicts.
#[inline(always)]
fn load_tile_pair<const TILE_ARR: usize>(
    tile: &[f32; TILE_ARR],
    addr_even: u32,
    addr_odd: u32,
    half: u32,
) -> (f32, f32) {
    let first = read_unchecked(tile, addr_even);
    let second = read_unchecked(tile, addr_odd);
    if half == 0 {
        (first, second)
    } else {
        (second, first)
    }
}

/// Loads one lane's 8 centre pixels from `tile` into registers without LDS bank conflicts.
#[inline(always)]
fn load_centre_samples<const TILE_ARR: usize>(
    tile: &[f32; TILE_ARR],
    centre_row: u32,
    half: u32,
) -> [f32; 8] {
    let addr_even = centre_row + half;
    let addr_odd = centre_row + (1 - half);
    let (s0, s1) = load_tile_pair(tile, addr_even, addr_odd, half);
    let (s2, s3) = load_tile_pair(tile, addr_even + 2, addr_odd + 2, half);
    let (s4, s5) = load_tile_pair(tile, addr_even + 4, addr_odd + 4, half);
    let (s6, s7) = load_tile_pair(tile, addr_even + 6, addr_odd + 6, half);
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Loads one 16x16 centre block across 32 lanes into `tile` and returns `(sum, sum_sq)`.
#[expect(
    clippy::too_many_arguments,
    reason = "stages one warp slice from global guide plane into shared memory"
)]
#[inline(always)]
fn stage_centre_and_moments_w32<const TILE_ARR: usize>(
    plane_lane: u32,
    centre: &[f32],
    tile: &mut [f32; TILE_ARR],
    tile_base: u32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> (f32, f32) {
    let row_step = WARP_SIZE / BLOCK;
    let px = plane_lane & (BLOCK - 1);
    let mut py = plane_lane / BLOCK;
    let side_i32 = BLOCK as i32;
    let inside = (origin_x >= 0)
        & (origin_y >= 0)
        & (origin_x + side_i32 <= width as i32)
        & (origin_y + side_i32 <= height as i32);
    let mut total = 0.0_f32;
    let mut total_sq = 0.0_f32;

    if inside {
        let base_x = origin_x as u32 + px;
        let base_y = origin_y as u32;

        while py < BLOCK {
            let mut loaded = [0.0_f32; 4];
            unroll!(K in 0..4 => {
                let row_y = py + K * row_step;
                loaded[K as usize] = read_unchecked(centre, (base_y + row_y) * width + base_x);
            });
            unroll!(K in 0..4 => {
                let row_y = py + K * row_step;
                let sample = loaded[K as usize];
                write_unchecked(tile, tile_base + row_y * CENTRE_STRIDE + px, sample);
                total += sample;
                total_sq = ffma(sample, sample, total_sq);
            });
            py += 4 * row_step;
        }
    } else {
        let sample_x = clamp_position(origin_x + px as i32, width);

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
                write_unchecked(tile, tile_base + row_y * CENTRE_STRIDE + px, sample);
                total += sample;
                total_sq = ffma(sample, sample, total_sq);
            });
            py += 4 * row_step;
        }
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

/// Stages one 20x20 neighbour tile across 32 lanes into `tile`.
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

        if pixel < TILE_PIXELS {
            let sample = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            write_unchecked(tile, tile_base + ly * TILE_STRIDE + lx, sample);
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

/// Accumulates 5 horizontal offsets across 8 contiguous pixels of one centre row.
#[inline(always)]
fn half_row_five_ssds<const TILE_ARR: usize>(
    smp: &[f32; 8],
    tile: &[f32; TILE_ARR],
    tile_row: u32,
    half: u32,
) -> [f32; 5] {
    let tile_even = tile_row + half;
    let tile_odd = tile_row + (1 - half);

    let (t0, t1) = load_tile_pair(tile, tile_even, tile_odd, half);
    let (t2, t3) = load_tile_pair(tile, tile_even + 2, tile_odd + 2, half);
    let (t4, t5) = load_tile_pair(tile, tile_even + 4, tile_odd + 4, half);
    let (t6, t7) = load_tile_pair(tile, tile_even + 6, tile_odd + 6, half);
    let win0 = [t0, t1, t2, t3, t4, t5, t6, t7];
    let mut acc = [0.0_f32; 5];

    unroll!(STEP in 0..4 => {
        let sample = smp[STEP as usize];
        unroll!(K in 0..5 => {
            let diff = win0[(STEP + K) as usize] - sample;
            acc[K as usize] = ffma(diff, diff, acc[K as usize]);
        });
    });

    let (t8, t9) = load_tile_pair(tile, tile_even + 8, tile_odd + 8, half);
    let (t10, t11) = load_tile_pair(tile, tile_even + 10, tile_odd + 10, half);
    let win1 = [t4, t5, t6, t7, t8, t9, t10, t11];

    unroll!(STEP in 0..4 => {
        let sample = smp[(STEP + 4) as usize];
        unroll!(K in 0..5 => {
            let diff = win1[(STEP + K) as usize] - sample;
            acc[K as usize] = ffma(diff, diff, acc[K as usize]);
        });
    });

    acc
}

/// Returns a 5-bit mask of horizontal offsets `dx_idx` in `0..5` not covered by earlier starts.
#[inline(always)]
fn row_active_mask<const START: u32>(
    distinct_x: &[i32; MAX_STARTS],
    distinct_y: &[i32; MAX_STARTS],
    window_x: i32,
    candidate_y: i32,
) -> u32 {
    let mut seen_mask = 0_u32;
    unroll!(EARLIER in 0..3 => {
        if EARLIER < START {
            let earlier_y = distinct_y[EARLIER as usize];
            if ((candidate_y - earlier_y + REACH) as u32) <= 2 * RADIUS {
                let earlier_x = distinct_x[EARLIER as usize];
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
