use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{UNSEARCHED_COST, camera_vector, clamp_position};
use super::stats::StatsFrameParams;
use crate::helpers::{
    ffma,
    fmin,
    plane_min_f32,
    plane_sum,
    read_unchecked,
    sync_cube,
    sync_plane,
    unroll,
    write_unchecked,
};

/// Side of one quick search block in pixels.
const QUICK_BLOCK: u32 = 16;

/// Pixels in one quick search block.
const QUICK_PIXELS: u32 = QUICK_BLOCK * QUICK_BLOCK;

/// Search radius around the camera motion in pixels.
const QUICK_RADIUS: u32 = 3;

/// Signed search radius around the camera motion in pixels.
const QUICK_REACH: i32 = QUICK_RADIUS as i32;

/// Side of the quick search candidate square.
const QUICK_SIDE: u32 = 2 * QUICK_RADIUS + 1;

/// Total candidates per quick search block.
const QUICK_CANDIDATES: u32 = QUICK_SIDE * QUICK_SIDE;

/// `1 / QUICK_PIXELS`, a power of two.
const QUICK_INVERSE_PIXELS: f32 = 1.0 / QUICK_PIXELS as f32;

/// Odd-padded row stride for a 16-pixel centre block in shared memory.
const SAMPLE_STRIDE: u32 = QUICK_BLOCK + 1;

/// Shared floats reserved for one odd-padded centre block.
const SAMPLE_SLOTS: u32 = QUICK_BLOCK * SAMPLE_STRIDE;

/// Side of the staged neighbour tile for a 16-pixel radius-3 search.
const TILE_SIDE: u32 = QUICK_BLOCK + 2 * QUICK_RADIUS;

/// Odd-padded row stride for the staged neighbour tile in shared memory.
const TILE_STRIDE: u32 = TILE_SIDE + 1;

/// Total pixels in one neighbour tile.
const TILE_PIXELS: u32 = TILE_SIDE * TILE_SIDE;

/// Shared floats reserved for one odd-padded neighbour tile.
const TILE_SLOTS: u32 = TILE_SIDE * TILE_STRIDE;

/// Subgroup width required by every entry point in this module.
const WARP_SIZE: u32 = 32;

/// Shift for dividing a local invocation index by [WARP_SIZE].
const WARP_SHIFT: u32 = WARP_SIZE.trailing_zeros();

/// Shared centre elements for 1 block per workgroup.
const SAMPLES_1BLK: usize = SAMPLE_SLOTS as usize;

/// Shared neighbour tile elements for 1 block per workgroup.
const TILE_1BLK: usize = TILE_SLOTS as usize;

/// Shared centre elements for 4 blocks per workgroup.
const SAMPLES_4BLK: usize = (4 * SAMPLE_SLOTS) as usize;

/// Shared neighbour tile elements for 4 blocks per workgroup.
const TILE_4BLK: usize = (4 * TILE_SLOTS) as usize;

const _: () = assert!(SAMPLE_SLOTS == 272, "16x17 centre tile uses 272 floats");
const _: () = assert!(TILE_SLOTS == 506, "22x23 neighbour tile uses 506 floats");
const _: () = assert!(
    (SAMPLES_1BLK + TILE_1BLK) * 4 == 3_112,
    "1blk 7-wide LDS uses 3,112 B"
);
const _: () = assert!(
    (SAMPLES_4BLK + TILE_4BLK) * 4 == 12_448,
    "4blk 7-wide LDS uses 12,448 B"
);
const _: () = assert!(
    (SAMPLES_1BLK + TILE_1BLK + 2) * 4 == 3_120,
    "1blk c49 LDS uses 3,120 B"
);

/// Single-block 32-thread Warp32 quick search using a 7-wide horizontal sliding window.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(32)))]
pub fn pass_quick_search_w32_1blk_t32_7wide(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &StatsFrameParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pooled: &[f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLES_1BLK],
    #[spirv(workgroup)] tile: &mut [f32; TILE_1BLK],
) {
    pass_quick_search_w32_7wide::<1, SAMPLES_1BLK, TILE_1BLK>(
        block_id, unit, plane_lane, params, centre, neighbour, camera, out_values, pooled, samples, tile,
    );
}

/// Multi-block 128-thread Warp32 quick search packing 4 blocks per workgroup with 7-wide sliding window.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(128)))]
pub fn pass_quick_search_w32_4blk_t128_7wide(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &StatsFrameParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pooled: &[f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLES_4BLK],
    #[spirv(workgroup)] tile: &mut [f32; TILE_4BLK],
) {
    pass_quick_search_w32_7wide::<4, SAMPLES_4BLK, TILE_4BLK>(
        block_id, unit, plane_lane, params, centre, neighbour, camera, out_values, pooled, samples, tile,
    );
}

/// Single-block 64-thread Warp32 quick search with one candidate per lane over odd-padded LDS.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[spirv(compute(threads(64)))]
pub fn pass_quick_search_w32_1blk_t64_c49(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &StatsFrameParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pooled: &[f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLES_1BLK],
    #[spirv(workgroup)] tile: &mut [f32; TILE_1BLK],
    #[spirv(workgroup)] min_planes: &mut [f32; 2],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let width = params.width;
    let height = params.height;
    let blocks_x = width.div_ceil(QUICK_BLOCK).max(1);
    let blocks_y = height.div_ceil(QUICK_BLOCK).max(1);
    let block_x = block_id.x;
    let block_y = block_id.y;

    if block_x >= blocks_x || block_y >= blocks_y {
        return;
    }

    let origin_x = (block_x * QUICK_BLOCK) as i32;
    let origin_y = (block_y * QUICK_BLOCK) as i32;
    let start = camera_vector::<QUICK_BLOCK>(camera, params.camera_index, block_x, block_y, width, height);
    let tile_origin_x = origin_x + start.dx - QUICK_REACH;
    let tile_origin_y = origin_y + start.dy - QUICK_REACH;

    stage_centre_cooperative::<64, SAMPLES_1BLK>(unit, centre, samples, 0, origin_x, origin_y, width, height);
    stage_tile_cooperative::<64, TILE_1BLK>(
        unit,
        neighbour,
        tile,
        0,
        tile_origin_x,
        tile_origin_y,
        width,
        height,
    );

    sync_cube();

    let mut cand_cost = UNSEARCHED_COST;

    if unit < QUICK_CANDIDATES {
        let dy_idx = unit / QUICK_SIDE;
        let dx_idx = unit - dy_idx * QUICK_SIDE;
        let mut ssd = 0.0_f32;
        let mut row = 0_u32;

        while row < QUICK_BLOCK {
            let sample_row = row * SAMPLE_STRIDE;
            let tile_row = (row + dy_idx) * TILE_STRIDE + dx_idx;

            unroll!(COL in 0..16 => {
                let sample = read_unchecked(samples, sample_row + COL);
                let neighbour_sample = read_unchecked(tile, tile_row + COL);
                let diff = sample - neighbour_sample;
                ssd = ffma(diff, diff, ssd);
            });

            row += 1;
        }

        cand_cost = ssd;
    }

    let warp_min = plane_min_f32(cand_cost);
    let warp_id = unit >> WARP_SHIFT;

    if plane_lane == 0 {
        write_unchecked(min_planes, warp_id, warp_min);
    }

    sync_cube();

    if unit == 0 {
        let min0 = read_unchecked(min_planes, 0);
        let min1 = read_unchecked(min_planes, 1);
        let lowest = fmin(min0, min1);
        let block_index = block_y * blocks_x + block_x;
        let per_pixel = lowest * QUICK_INVERSE_PIXELS;
        let variance = per_pixel * 0.5;
        write_unchecked(out_values, block_index, variance);
    }
}

/// Shared 1-warp-per-block 7-wide sliding window quick search implementation.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_quick_search_w32_7wide<const BLOCKS: u32, const SAMPLE_LEN: usize, const TILE_LEN: usize>(
    block_id: UVec3,
    unit: u32,
    plane_lane: u32,
    params: &StatsFrameParams,
    centre: &[f32],
    neighbour: &[f32],
    camera: &[f32],
    out_values: &mut [f32],
    pooled: &[f32],
    samples: &mut [f32; SAMPLE_LEN],
    tile: &mut [f32; TILE_LEN],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let width = params.width;
    let height = params.height;
    let blocks_x = width.div_ceil(QUICK_BLOCK).max(1);
    let blocks_y = height.div_ceil(QUICK_BLOCK).max(1);
    let warp_id = if BLOCKS == 1 { 0 } else { unit >> WARP_SHIFT };
    let block_x = block_id.x * BLOCKS + warp_id;
    let block_y = block_id.y;

    if block_x >= blocks_x || block_y >= blocks_y {
        return;
    }

    let origin_x = (block_x * QUICK_BLOCK) as i32;
    let origin_y = (block_y * QUICK_BLOCK) as i32;
    let start = camera_vector::<QUICK_BLOCK>(camera, params.camera_index, block_x, block_y, width, height);
    let tile_origin_x = origin_x + start.dx - QUICK_REACH;
    let tile_origin_y = origin_y + start.dy - QUICK_REACH;

    let sample_base = warp_id * SAMPLE_SLOTS;
    let tile_base = warp_id * TILE_SLOTS;

    stage_centre_cooperative::<WARP_SIZE, SAMPLE_LEN>(
        plane_lane,
        centre,
        samples,
        sample_base,
        origin_x,
        origin_y,
        width,
        height,
    );
    stage_tile_cooperative::<WARP_SIZE, TILE_LEN>(
        plane_lane,
        neighbour,
        tile,
        tile_base,
        tile_origin_x,
        tile_origin_y,
        width,
        height,
    );

    sync_plane();

    let row = plane_lane >> 1;
    let x_base = (plane_lane & 1) * 8;
    let sample_row = sample_base + row * SAMPLE_STRIDE + x_base;
    let mut lowest = UNSEARCHED_COST;
    let mut dy_idx = 0_u32;

    while dy_idx < QUICK_SIDE {
        let tile_row = tile_base + (row + dy_idx) * TILE_STRIDE + x_base;
        let mut n0 = read_unchecked(tile, tile_row);
        let mut n1 = read_unchecked(tile, tile_row + 1);
        let mut n2 = read_unchecked(tile, tile_row + 2);
        let mut n3 = read_unchecked(tile, tile_row + 3);
        let mut n4 = read_unchecked(tile, tile_row + 4);
        let mut n5 = read_unchecked(tile, tile_row + 5);

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut acc4 = 0.0_f32;
        let mut acc5 = 0.0_f32;
        let mut acc6 = 0.0_f32;

        unroll!(COL in 0..8 => {
            let sample = read_unchecked(samples, sample_row + COL);
            let n6 = read_unchecked(tile, tile_row + COL + 6);

            let diff0 = sample - n0;
            let diff1 = sample - n1;
            let diff2 = sample - n2;
            let diff3 = sample - n3;
            let diff4 = sample - n4;
            let diff5 = sample - n5;
            let diff6 = sample - n6;

            acc0 = ffma(diff0, diff0, acc0);
            acc1 = ffma(diff1, diff1, acc1);
            acc2 = ffma(diff2, diff2, acc2);
            acc3 = ffma(diff3, diff3, acc3);
            acc4 = ffma(diff4, diff4, acc4);
            acc5 = ffma(diff5, diff5, acc5);
            acc6 = ffma(diff6, diff6, acc6);

            n0 = n1;
            n1 = n2;
            n2 = n3;
            n3 = n4;
            n4 = n5;
            n5 = n6;
        });

        let ssd0 = plane_sum(acc0);
        let ssd1 = plane_sum(acc1);
        let ssd2 = plane_sum(acc2);
        let ssd3 = plane_sum(acc3);
        let ssd4 = plane_sum(acc4);
        let ssd5 = plane_sum(acc5);
        let ssd6 = plane_sum(acc6);

        lowest = fmin(lowest, ssd0);
        lowest = fmin(lowest, ssd1);
        lowest = fmin(lowest, ssd2);
        lowest = fmin(lowest, ssd3);
        lowest = fmin(lowest, ssd4);
        lowest = fmin(lowest, ssd5);
        lowest = fmin(lowest, ssd6);

        dy_idx += 1;
    }

    if plane_lane == 0 {
        let block_index = block_y * blocks_x + block_x;
        let per_pixel = lowest * QUICK_INVERSE_PIXELS;
        let variance = per_pixel * 0.5;
        write_unchecked(out_values, block_index, variance);
    }
}

/// Stages a 16x16 centre block into an odd-padded shared array with `THREADS` cooperative lanes.
#[expect(clippy::too_many_arguments, reason = "tile staging parameters")]
#[inline(always)]
fn stage_centre_cooperative<const THREADS: u32, const SAMPLE_LEN: usize>(
    lane: u32,
    centre: &[f32],
    samples: &mut [f32; SAMPLE_LEN],
    sample_base: u32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) {
    let mut pixel = lane;

    while pixel < QUICK_PIXELS {
        let local_x = pixel & (QUICK_BLOCK - 1);
        let local_y = pixel >> 4;
        let sample_x = clamp_position(origin_x + local_x as i32, width);
        let sample_y = clamp_position(origin_y + local_y as i32, height);
        let value = read_unchecked(centre, sample_y * width + sample_x);
        let dst = sample_base + local_y * SAMPLE_STRIDE + local_x;
        write_unchecked(samples, dst, value);

        pixel += THREADS;
    }
}

/// Stages a 22x22 neighbour tile into an odd-padded shared array with `THREADS` cooperative lanes.
#[expect(clippy::too_many_arguments, reason = "tile staging parameters")]
#[inline(always)]
fn stage_tile_cooperative<const THREADS: u32, const TILE_LEN: usize>(
    lane: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_LEN],
    tile_base: u32,
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let mut pixel = lane;

    while pixel < TILE_PIXELS {
        let local_y = pixel / TILE_SIDE;
        let local_x = pixel - local_y * TILE_SIDE;
        let sample_x = clamp_position(tile_origin_x + local_x as i32, width);
        let sample_y = clamp_position(tile_origin_y + local_y as i32, height);
        let value = read_unchecked(neighbour, sample_y * width + sample_x);
        let dst = tile_base + local_y * TILE_STRIDE + local_x;
        write_unchecked(tile, dst, value);

        pixel += THREADS;
    }
}
