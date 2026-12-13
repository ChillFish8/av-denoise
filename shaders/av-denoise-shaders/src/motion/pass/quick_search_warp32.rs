use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{UNSEARCHED_COST, camera_vector, clamp_position};
use super::stats::StatsFrameParams;
use crate::helpers::{ffma, fmin, plane_sum, read_unchecked, sync_plane, unroll, write_unchecked};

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

/// `1 / QUICK_PIXELS`, a power of two.
const QUICK_INVERSE_PIXELS: f32 = 1.0 / QUICK_PIXELS as f32;

/// Even-padded row stride (`2 mod 4`) for staging a 16-pixel centre block into `tile`.
const CENTRE_STRIDE: u32 = QUICK_BLOCK + 2;

/// Shared floats used while staging one 16x16 centre block into `tile`.
const CENTRE_SLOTS: u32 = QUICK_BLOCK * CENTRE_STRIDE;

/// Side of the staged neighbour tile for a 16-pixel radius-3 search.
const TILE_SIDE: u32 = QUICK_BLOCK + 2 * QUICK_RADIUS;

/// Row stride (`2 mod 4`) for the staged neighbour tile in shared memory.
const TILE_STRIDE: u32 = TILE_SIDE;

/// Total pixels in one neighbour tile.
const TILE_PIXELS: u32 = TILE_SIDE * TILE_SIDE;

/// Shared floats reserved for one neighbour tile.
const TILE_SLOTS: u32 = TILE_SIDE * TILE_STRIDE;

/// Subgroup width required by every entry point in this module.
const WARP_SIZE: u32 = 32;

/// Shift for dividing a local invocation index by [WARP_SIZE].
const WARP_SHIFT: u32 = WARP_SIZE.trailing_zeros();

/// Shared tile elements for 4 blocks per workgroup.
const TILE_4BLK: usize = (4 * TILE_SLOTS) as usize;

const _: () = assert!(CENTRE_STRIDE % 4 == 2, "centre stride must be 2 mod 4");
const _: () = assert!(TILE_STRIDE % 4 == 2, "tile stride must be 2 mod 4");
const _: () = assert!(TILE_STRIDE == TILE_SIDE, "22x22 tile needs no row padding");
const _: () = assert!(CENTRE_SLOTS == 288, "16x18 centre staging uses 288 floats");
const _: () = assert!(CENTRE_SLOTS <= TILE_SLOTS, "centre staging must fit in tile");
const _: () = assert!(TILE_SLOTS == 484, "22x22 neighbour tile uses 484 floats");
const _: () = assert!(TILE_4BLK * 4 == 7_744, "4blk 7-wide LDS uses 7,744 B");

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
    #[spirv(workgroup)] tile: &mut [f32; TILE_4BLK],
) {
    pass_quick_search_w32_7wide::<4, TILE_4BLK>(
        block_id, unit, plane_lane, params, centre, neighbour, camera, out_values, pooled, tile,
    );
}

/// Shared 1-warp-per-block 7-wide sliding window quick search implementation.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_quick_search_w32_7wide<const BLOCKS: u32, const TILE_LEN: usize>(
    block_id: UVec3,
    unit: u32,
    plane_lane: u32,
    params: &StatsFrameParams,
    centre: &[f32],
    neighbour: &[f32],
    camera: &[f32],
    out_values: &mut [f32],
    pooled: &[f32],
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

    let tile_base = warp_id * TILE_SLOTS;
    let row = plane_lane >> 1;
    let half = plane_lane & 1;
    let x_base = half * 8;

    stage_centre_cooperative::<TILE_LEN>(
        plane_lane, centre, tile, tile_base, origin_x, origin_y, width, height,
    );
    sync_plane();

    let centre_row = tile_base + row * CENTRE_STRIDE + x_base;
    let smp = load_centre_samples(tile, centre_row, half);
    sync_plane();

    stage_tile_cooperative::<TILE_LEN>(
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

    let mut lowest = UNSEARCHED_COST;
    let mut dy_idx = 0_u32;

    while dy_idx < QUICK_SIDE {
        let tile_row = tile_base + (row + dy_idx) * TILE_STRIDE + x_base;
        let tile_even = tile_row + half;
        let tile_odd = tile_row + (1 - half);

        let (t0, t1) = load_tile_pair(tile, tile_even, tile_odd, half);
        let (t2, t3) = load_tile_pair(tile, tile_even + 2, tile_odd + 2, half);
        let (t4, t5) = load_tile_pair(tile, tile_even + 4, tile_odd + 4, half);
        let (t6, t7) = load_tile_pair(tile, tile_even + 6, tile_odd + 6, half);
        let (t8, t9) = load_tile_pair(tile, tile_even + 8, tile_odd + 8, half);
        let win0 = [t0, t1, t2, t3, t4, t5, t6, t7, t8, t9];

        let mut acc = [0.0_f32; 7];

        unroll!(STEP in 0..4 => {
            let sample = smp[STEP as usize];
            unroll!(K in 0..7 => {
                let diff = sample - win0[(STEP + K) as usize];
                acc[K as usize] = ffma(diff, diff, acc[K as usize]);
            });
        });

        let (t10, t11) = load_tile_pair(tile, tile_even + 10, tile_odd + 10, half);
        let (t12, t13) = load_tile_pair(tile, tile_even + 12, tile_odd + 12, half);
        let win1 = [t4, t5, t6, t7, t8, t9, t10, t11, t12, t13];

        unroll!(STEP in 0..4 => {
            let sample = smp[(STEP + 4) as usize];
            unroll!(K in 0..7 => {
                let diff = sample - win1[(STEP + K) as usize];
                acc[K as usize] = ffma(diff, diff, acc[K as usize]);
            });
        });

        unroll!(K in 0..7 => {
            let ssd = plane_sum(acc[K as usize]);
            lowest = fmin(lowest, ssd);
        });

        dy_idx += 1;
    }

    if plane_lane == 0 {
        let block_index = block_y * blocks_x + block_x;
        let per_pixel = lowest * QUICK_INVERSE_PIXELS;
        let variance = per_pixel * 0.5;
        write_unchecked(out_values, block_index, variance);
    }
}

/// Loads an adjacent pair from `tile` with staggered half-warp order to avoid LDS bank conflicts.
#[inline(always)]
fn load_tile_pair<const TILE_LEN: usize>(
    tile: &[f32; TILE_LEN],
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
fn load_centre_samples<const TILE_LEN: usize>(
    tile: &[f32; TILE_LEN],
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

/// Stages a 16x16 centre block into `tile` with 32 cooperative lanes and 4x batched loads.
#[expect(clippy::too_many_arguments, reason = "tile staging parameters")]
#[inline(always)]
fn stage_centre_cooperative<const TILE_LEN: usize>(
    lane: u32,
    centre: &[f32],
    tile: &mut [f32; TILE_LEN],
    tile_base: u32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) {
    let row_step = WARP_SIZE / QUICK_BLOCK;
    let px = lane & (QUICK_BLOCK - 1);
    let mut py = lane >> 4;
    let side_i32 = QUICK_BLOCK as i32;
    let inside = (origin_x >= 0)
        & (origin_y >= 0)
        & (origin_x + side_i32 <= width as i32)
        & (origin_y + side_i32 <= height as i32);

    if inside {
        let base_x = origin_x as u32 + px;
        let base_y = origin_y as u32;

        while py < QUICK_BLOCK {
            let mut loaded = [0.0_f32; 4];
            unroll!(K in 0..4 => {
                let row_y = py + K * row_step;
                loaded[K as usize] = read_unchecked(centre, (base_y + row_y) * width + base_x);
            });
            unroll!(K in 0..4 => {
                let row_y = py + K * row_step;
                write_unchecked(tile, tile_base + row_y * CENTRE_STRIDE + px, loaded[K as usize]);
            });
            py += 4 * row_step;
        }
    } else {
        let sample_x = clamp_position(origin_x + px as i32, width);

        while py < QUICK_BLOCK {
            let mut loaded = [0.0_f32; 4];
            unroll!(K in 0..4 => {
                let row_y = py + K * row_step;
                let sample_y = clamp_position(origin_y + row_y as i32, height);
                loaded[K as usize] = read_unchecked(centre, sample_y * width + sample_x);
            });
            unroll!(K in 0..4 => {
                let row_y = py + K * row_step;
                write_unchecked(tile, tile_base + row_y * CENTRE_STRIDE + px, loaded[K as usize]);
            });
            py += 4 * row_step;
        }
    }
}

/// Stages a 22x22 neighbour tile into `tile` with 32 cooperative lanes and 4x batched loads.
#[expect(clippy::too_many_arguments, reason = "tile staging parameters")]
#[inline(always)]
fn stage_tile_cooperative<const TILE_LEN: usize>(
    lane: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_LEN],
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
    let mut pixel = lane;
    let mut lx = lane % TILE_SIDE;
    let mut ly = lane / TILE_SIDE;

    if inside {
        let base_x = tile_origin_x as u32;
        let base_y = tile_origin_y as u32;

        while pixel + 3 * WARP_SIZE < TILE_PIXELS {
            let mut vals = [0.0_f32; 4];
            unroll!(I in 0..4 => {
                vals[I as usize] = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
                let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
                lx = nx;
                ly = ny;
            });
            unroll!(I in 0..4 => {
                write_unchecked(tile, tile_base + pixel + I * WARP_SIZE, vals[I as usize]);
            });
            pixel += 4 * WARP_SIZE;
        }

        while pixel < TILE_PIXELS {
            let sample = read_unchecked(neighbour, (base_y + ly) * width + base_x + lx);
            write_unchecked(tile, tile_base + pixel, sample);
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
            write_unchecked(tile, tile_base + pixel, sample);
            let (nx, ny) = step_tile_coord(lx, ly, step_x, step_y);
            lx = nx;
            ly = ny;
            pixel += WARP_SIZE;
        }
    }
}
