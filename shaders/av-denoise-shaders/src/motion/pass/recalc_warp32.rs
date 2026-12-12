use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{LevelVector, NO_MATCH_COST, UNSEARCHED_COST, UNSEARCHED_INDEX, clamp_position};
use super::recalc::RecalculateSearchParams;
use super::{STATS_AREA, STATS_V};
use crate::helpers::{
    clamp_fast,
    fadd_unfused,
    ffloor,
    ffma,
    fmax,
    fsqrt,
    plane_min_f32,
    plane_min_u32,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_plane,
    to_i32_fast,
    to_u32_fast,
    udiv_unchecked,
    unroll,
    urem_unchecked,
    write_unchecked,
};

/// The side of a fine block in pixels.
const BLOCK: u32 = 8;

/// The pixels between neighbouring fine blocks.
const STEP: u32 = 4;

/// The side of a level-3 block in pixels.
const PARENT_BLOCK: u32 = 16;

/// The pixels between neighbouring level-3 blocks.
const PARENT_STEP: u32 = 8;

/// How far the search reaches either side of each start, in pixels.
const RADIUS: u32 = 2;

/// The search radius as a signed offset.
const REACH: i32 = RADIUS as i32;

/// Candidates along one axis of a search window.
const SIDE: u32 = 2 * RADIUS + 1;

/// Candidates in one search window.
const WINDOW: u32 = SIDE * SIDE;

/// The pixels of one fine block.
const PIXELS: u32 = BLOCK * BLOCK;

/// The pixels of one fine block, as a float.
const PIXEL_COUNT: f32 = PIXELS as f32;

/// Odd-padded row stride for the staged 8x8 centre block.
const SAMPLE_STRIDE: u32 = BLOCK + 1;

/// Shared floats reserved for the odd-padded 8x8 centre block.
const SAMPLE_SLOTS: usize = (BLOCK * SAMPLE_STRIDE) as usize;

/// The side of a staged neighbour tile in pixels.
const TILE_SIDE: u32 = BLOCK + 2 * RADIUS;

/// Odd-padded row stride for the staged 12x12 neighbour tile.
const TILE_STRIDE: u32 = TILE_SIDE + 1;

/// The pixels of one staged neighbour tile.
const TILE_PIXELS: u32 = TILE_SIDE * TILE_SIDE;

/// Shared floats reserved for one odd-padded 12x12 neighbour tile.
const TILE_SLOTS: usize = (TILE_SIDE * TILE_STRIDE) as usize;

/// Subgroup width required by every entry point in this module.
const WARP_SIZE: u32 = 32;

/// The grain spread of a block is `sqrt(SPREAD_FACTOR * area)`.
const SPREAD_FACTOR: f32 = 8.0 * PIXEL_COUNT;

/// Floor on a block's expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

const _: () = assert!(SAMPLE_SLOTS == 72, "odd-padded 8x9 centre block uses 72 floats");
const _: () = assert!(TILE_SLOTS == 156, "odd-padded 12x13 neighbour tile uses 156 floats");
const _: () = assert!(
    SAMPLE_SLOTS + TILE_SLOTS == 228,
    "single-tile warp32 recalculate uses 912 B LDS"
);
const _: () = assert!(
    SAMPLE_SLOTS + 2 * TILE_SLOTS == 384,
    "dual-tile warp32 recalculate uses 1,536 B LDS"
);

/// Where a fine block sits on its grid, and the shape of the level-3 grid.
#[derive(Copy, Clone)]
struct InheritPlace {
    block_x: u32,
    block_y: u32,
    parent_blocks_x: u32,
    parent_blocks_y: u32,
}

/// The first words of the four level-3 vectors around a fine block's centre.
#[derive(Copy, Clone)]
struct ParentCorners {
    top_left: u32,
    top_right: u32,
    bottom_left: u32,
    bottom_right: u32,
}

/// Decoded block geometry and start vectors for one failing fine block.
#[derive(Copy, Clone)]
struct RecalcBlock {
    block_index: u32,
    origin_x: i32,
    origin_y: i32,
    inherited: LevelVector,
    parent_dx: i32,
    parent_dy: i32,
    distinct: u32,
    candidates: u32,
}

/// Running best candidate across search starts.
#[derive(Copy, Clone)]
struct RecalcBest {
    cost: f32,
    deviation: u32,
    index: u32,
    ssd: f32,
}

impl RecalcBest {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            cost: UNSEARCHED_COST,
            deviation: UNSEARCHED_INDEX,
            index: UNSEARCHED_INDEX,
            ssd: 0.0_f32,
        }
    }

    #[inline(always)]
    fn update(&mut self, cost: f32, deviation: u32, index: u32, ssd: f32) {
        let cheaper = cost < self.cost;
        let tied = cost == self.cost;
        let closer = deviation < self.deviation;
        if cheaper | (tied & closer) {
            self.cost = cost;
            self.deviation = deviation;
            self.index = index;
            self.ssd = ssd;
        }
    }
}

/// Searches failing fine blocks with 1 warp per block and 5-wide horizontal blocking.
#[spirv(compute(threads(32)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_recalculate_search_w32_5wide(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &RecalculateSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] worklist: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLE_SLOTS],
    #[spirv(workgroup)] tile: &mut [f32; TILE_SLOTS],
) {
    let block = decode_recalc_block(group_id.x, params, parent, worklist);
    let width = params.width;
    let height = params.height;
    let weight = stage_samples_and_weight(
        plane_lane,
        block.origin_x,
        block.origin_y,
        width,
        height,
        centre,
        guide_stats,
        params,
        samples,
    );

    let tile0_x = block.origin_x + block.inherited.dx - REACH;
    let tile0_y = block.origin_y + block.inherited.dy - REACH;
    stage_recalc_tile_padded(plane_lane, neighbour, tile, tile0_x, tile0_y, width, height);
    sync_plane();

    let row = plane_lane >> 2;
    let x_base = (plane_lane & 3) * 2;
    let sample_row_base = row * SAMPLE_STRIDE;

    let mut best = RecalcBest::empty();
    let mut start = 0_u32;

    while start < block.distinct {
        if start > 0 {
            sync_plane();
            let tile1_x = block.origin_x + block.parent_dx - REACH;
            let tile1_y = block.origin_y + block.parent_dy - REACH;
            stage_recalc_tile_padded(plane_lane, neighbour, tile, tile1_x, tile1_y, width, height);
            sync_plane();
        }

        let window_x = if start == 0 { block.inherited.dx } else { block.parent_dx };
        let window_y = if start == 0 { block.inherited.dy } else { block.parent_dy };
        let start_base = start * WINDOW;

        let mut dy_idx = 0_u32;
        while dy_idx < SIDE {
            let cand_y = window_y + dy_idx as i32 - REACH;
            let mask = row_active_mask(start, window_x, cand_y, block.inherited);

            if mask != 0 {
                let c0 = read_unchecked(samples, sample_row_base + x_base);
                let c1 = read_unchecked(samples, sample_row_base + x_base + 1);
                let tile_row_base = (row + dy_idx) * TILE_STRIDE + x_base;
                let n0 = read_unchecked(tile, tile_row_base);
                let n1 = read_unchecked(tile, tile_row_base + 1);
                let n2 = read_unchecked(tile, tile_row_base + 2);
                let n3 = read_unchecked(tile, tile_row_base + 3);
                let n4 = read_unchecked(tile, tile_row_base + 4);
                let n5 = read_unchecked(tile, tile_row_base + 5);

                let d00 = n0 - c0;
                let d01 = n1 - c1;
                let acc0 = ffma(d00, d00, d01 * d01);

                let d10 = n1 - c0;
                let d11 = n2 - c1;
                let acc1 = ffma(d10, d10, d11 * d11);

                let d20 = n2 - c0;
                let d21 = n3 - c1;
                let acc2 = ffma(d20, d20, d21 * d21);

                let d30 = n3 - c0;
                let d31 = n4 - c1;
                let acc3 = ffma(d30, d30, d31 * d31);

                let d40 = n4 - c0;
                let d41 = n5 - c1;
                let acc4 = ffma(d40, d40, d41 * d41);

                let ssds = [
                    plane_sum(acc0),
                    plane_sum(acc1),
                    plane_sum(acc2),
                    plane_sum(acc3),
                    plane_sum(acc4),
                ];

                if plane_lane == 0 {
                    let row_offset = start_base + dy_idx * SIDE;
                    let delta_y = (cand_y - block.inherited.dy).abs();

                    unroll!(DX in 0..5 => {
                        let bit = 1_u32 << DX;
                        if (mask & bit) != 0 {
                            let cand_x = window_x + DX as i32 - REACH;
                            let delta_x = (cand_x - block.inherited.dx).abs();
                            let cand_dev = (delta_x + delta_y) as u32;
                            let ssd = ssds[DX as usize];
                            let cost = ffma(weight, cand_dev as f32, ssd);
                            best.update(cost, cand_dev, row_offset + DX, ssd);
                        }
                    });
                }
            }

            dy_idx += 1;
        }

        start += 1;
    }

    if plane_lane == 0 {
        write_recalc_winner(block, best.index, best.ssd, out_vectors, out_costs);
    }
}

/// Searches failing fine blocks with 1 warp per block and one candidate per lane.
#[spirv(compute(threads(32)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_recalculate_search_w32_c25(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &RecalculateSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] worklist: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLE_SLOTS],
    #[spirv(workgroup)] tile: &mut [f32; TILE_SLOTS],
) {
    let block = decode_recalc_block(group_id.x, params, parent, worklist);
    let width = params.width;
    let height = params.height;
    let weight = stage_samples_and_weight(
        plane_lane,
        block.origin_x,
        block.origin_y,
        width,
        height,
        centre,
        guide_stats,
        params,
        samples,
    );

    let tile0_x = block.origin_x + block.inherited.dx - REACH;
    let tile0_y = block.origin_y + block.inherited.dy - REACH;
    stage_recalc_tile_padded(plane_lane, neighbour, tile, tile0_x, tile0_y, width, height);
    sync_plane();

    let in_window = plane_lane < WINDOW;
    let dx_idx = urem_unchecked(plane_lane, SIDE);
    let dy_idx = udiv_unchecked(plane_lane, SIDE);

    let mut best = RecalcBest::empty();
    let mut start = 0_u32;

    while start < block.distinct {
        if start > 0 {
            sync_plane();
            let tile1_x = block.origin_x + block.parent_dx - REACH;
            let tile1_y = block.origin_y + block.parent_dy - REACH;
            stage_recalc_tile_padded(plane_lane, neighbour, tile, tile1_x, tile1_y, width, height);
            sync_plane();
        }

        eval_c25_start(
            &mut best,
            block,
            start,
            in_window,
            plane_lane,
            dx_idx,
            dy_idx,
            weight,
            params.loop_base,
            samples,
            tile,
        );
        start += 1;
    }

    reduce_and_write_c25(plane_lane, block, best, out_vectors, out_costs);
}

/// Searches failing fine blocks with 1 warp per block, one candidate per lane, and dual-staged tiles.
#[spirv(compute(threads(32)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_recalculate_search_w32_c25_dual(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &RecalculateSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] worklist: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; SAMPLE_SLOTS],
    #[spirv(workgroup)] tile0: &mut [f32; TILE_SLOTS],
    #[spirv(workgroup)] tile1: &mut [f32; TILE_SLOTS],
) {
    let block = decode_recalc_block(group_id.x, params, parent, worklist);
    let width = params.width;
    let height = params.height;
    let weight = stage_samples_and_weight(
        plane_lane,
        block.origin_x,
        block.origin_y,
        width,
        height,
        centre,
        guide_stats,
        params,
        samples,
    );

    let tile0_x = block.origin_x + block.inherited.dx - REACH;
    let tile0_y = block.origin_y + block.inherited.dy - REACH;
    stage_recalc_tile_padded(plane_lane, neighbour, tile0, tile0_x, tile0_y, width, height);

    if block.distinct > 1 {
        let tile1_x = block.origin_x + block.parent_dx - REACH;
        let tile1_y = block.origin_y + block.parent_dy - REACH;
        stage_recalc_tile_padded(plane_lane, neighbour, tile1, tile1_x, tile1_y, width, height);
    }

    sync_plane();

    let in_window = plane_lane < WINDOW;
    let dx_idx = urem_unchecked(plane_lane, SIDE);
    let dy_idx = udiv_unchecked(plane_lane, SIDE);

    let mut best = RecalcBest::empty();
    eval_c25_start(
        &mut best,
        block,
        0,
        in_window,
        plane_lane,
        dx_idx,
        dy_idx,
        weight,
        params.loop_base,
        samples,
        tile0,
    );

    if block.distinct > 1 {
        eval_c25_start(
            &mut best,
            block,
            1,
            in_window,
            plane_lane,
            dx_idx,
            dy_idx,
            weight,
            params.loop_base,
            samples,
            tile1,
        );
    }

    reduce_and_write_c25(plane_lane, block, best, out_vectors, out_costs);
}

#[inline(always)]
fn decode_recalc_block(
    worklist_slot: u32,
    params: &RecalculateSearchParams,
    parent: &[i32],
    worklist: &[u32],
) -> RecalcBlock {
    let block_index = read_unchecked(worklist, worklist_slot);
    let blocks_x = params.blocks_x;
    let blocks_y = params.blocks_y;
    let block_x = urem_unchecked(block_index, blocks_x);
    let block_y = udiv_unchecked(block_index, blocks_x);
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;
    let parent_blocks_x = blocks_x.div_ceil(2);
    let parent_blocks_y = blocks_y.div_ceil(2);

    let place = InheritPlace {
        block_x,
        block_y,
        parent_blocks_x,
        parent_blocks_y,
    };
    let inherited = inherited_vector(parent, place);
    let parent_row = (block_y / 2) * parent_blocks_x;
    let parent_index = (parent_row + block_x / 2) * 2;
    let parent_dx = read_unchecked(parent, parent_index);
    let parent_dy = read_unchecked(parent, parent_index + 1);
    let same_start = (parent_dx == inherited.dx) & (parent_dy == inherited.dy);
    let distinct = if same_start { 1_u32 } else { 2_u32 };
    let candidates = distinct * WINDOW;

    RecalcBlock {
        block_index,
        origin_x,
        origin_y,
        inherited,
        parent_dx,
        parent_dy,
        distinct,
        candidates,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "stages centre block and computes penalty weight from guide inputs"
)]
#[inline(always)]
fn stage_samples_and_weight(
    plane_lane: u32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    centre: &[f32],
    guide_stats: &[f32],
    params: &RecalculateSearchParams,
    samples: &mut [f32; SAMPLE_SLOTS],
) -> f32 {
    let row = plane_lane >> 2;
    let x_base = (plane_lane & 3) * 2;
    let sample_y = clamp_pos(origin_y + row as i32, height);
    let sample_x0 = clamp_pos(origin_x + x_base as i32, width);
    let sample_x1 = clamp_pos(origin_x + x_base as i32 + 1, width);
    let row_base = sample_y * width;
    let c0 = read_unchecked(centre, row_base + sample_x0);
    let c1 = read_unchecked(centre, row_base + sample_x1);

    let staged_base = row * SAMPLE_STRIDE + x_base;
    write_unchecked(samples, staged_base, c0);
    write_unchecked(samples, staged_base + 1, c1);

    let total = plane_sum(c0 + c1);
    let negative_total = -total;
    let inverse_pixels = const { 1.0 / PIXELS as f32 };
    let negative_mean = negative_total * inverse_pixels;
    let dev0 = fadd_unfused(c0, negative_mean);
    let dev1 = fadd_unfused(c1, negative_mean);
    let local_energy = ffma(dev0, dev0, dev1 * dev1);
    let energy = plane_sum(local_energy);

    let v = read_unchecked(guide_stats, STATS_V);
    let area = read_unchecked(guide_stats, STATS_AREA);

    compute_recalc_weight(energy, v, area, params)
}

#[inline(always)]
fn stage_recalc_tile_padded(
    plane_lane: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_SLOTS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let mut pixel = plane_lane;

    while pixel < TILE_PIXELS {
        let pixel_x = urem_unchecked(pixel, TILE_SIDE);
        let pixel_y = udiv_unchecked(pixel, TILE_SIDE);
        let sample_x = clamp_pos(tile_origin_x + pixel_x as i32, width);
        let sample_y = clamp_pos(tile_origin_y + pixel_y as i32, height);
        let sample_idx = sample_y * width + sample_x;
        let sample = read_unchecked(neighbour, sample_idx);
        write_unchecked(tile, pixel_y * TILE_STRIDE + pixel_x, sample);
        pixel += WARP_SIZE;
    }
}

#[inline(always)]
fn row_active_mask(start: u32, window_x: i32, cand_y: i32, inherited: LevelVector) -> u32 {
    if start == 0 {
        return 0x1f_u32;
    }

    let in_y = (cand_y - inherited.dy).abs() <= REACH;
    let mut mask = 0_u32;

    unroll!(DX in 0..5 => {
        let cand_x = window_x + DX as i32 - REACH;
        let seen = in_y & ((cand_x - inherited.dx).abs() <= REACH);
        if !seen {
            mask |= 1_u32 << DX;
        }
    });

    mask
}

#[expect(
    clippy::too_many_arguments,
    reason = "evaluates one candidate-per-lane search window against a staged tile"
)]
#[inline(always)]
fn eval_c25_start(
    best: &mut RecalcBest,
    block: RecalcBlock,
    start: u32,
    in_window: bool,
    offset: u32,
    dx_idx: u32,
    dy_idx: u32,
    weight: f32,
    loop_base: u32,
    samples: &[f32; SAMPLE_SLOTS],
    tile: &[f32; TILE_SLOTS],
) {
    let window_x = if start == 0 { block.inherited.dx } else { block.parent_dx };
    let window_y = if start == 0 { block.inherited.dy } else { block.parent_dy };
    let cand_x = window_x + dx_idx as i32 - REACH;
    let cand_y = window_y + dy_idx as i32 - REACH;
    let seen = if start > 0 {
        let diff_x = (cand_x - block.inherited.dx).abs();
        let diff_y = (cand_y - block.inherited.dy).abs();
        (diff_x <= REACH) & (diff_y <= REACH)
    } else {
        false
    };

    if in_window & !seen {
        let ssd = recalc_full_ssd(samples, tile, dx_idx, dy_idx, loop_base);
        let delta_x = (cand_x - block.inherited.dx).abs();
        let delta_y = (cand_y - block.inherited.dy).abs();
        let cand_dev = (delta_x + delta_y) as u32;
        let cost = ffma(weight, cand_dev as f32, ssd);
        best.update(cost, cand_dev, start * WINDOW + offset, ssd);
    }
}

#[inline(always)]
fn recalc_full_ssd(
    samples: &[f32; SAMPLE_SLOTS],
    tile: &[f32; TILE_SLOTS],
    dx_idx: u32,
    dy_idx: u32,
    loop_base: u32,
) -> f32 {
    let end_row = loop_base + BLOCK;
    let mut sum = 0.0_f32;
    let mut row = loop_base;
    let mut staged_base = 0_u32;
    let mut tile_base = dy_idx * TILE_STRIDE + dx_idx;

    loop {
        unroll!(COL in 0..8 => {
            let moved = read_unchecked(tile, tile_base + COL);
            let staged = read_unchecked(samples, staged_base + COL);
            let diff = moved - staged;
            sum = ffma(diff, diff, sum);
        });

        staged_base += SAMPLE_STRIDE;
        tile_base += TILE_STRIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    sum
}

#[inline(always)]
fn reduce_and_write_c25(
    plane_lane: u32,
    block: RecalcBlock,
    best: RecalcBest,
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
) {
    let win_cost = plane_min_f32(best.cost);
    let tied_cost = best.cost == win_cost;
    let cand_dev = if tied_cost {
        best.deviation
    } else {
        UNSEARCHED_INDEX
    };
    let win_dev = plane_min_u32(cand_dev);
    let tied_dev = tied_cost & (best.deviation == win_dev);
    let cand_idx = if tied_dev {
        best.index
    } else {
        UNSEARCHED_INDEX
    };
    let win_idx = plane_min_u32(cand_idx);

    let has_winner = win_idx != UNSEARCHED_INDEX;
    let is_winner = has_winner & (best.index == win_idx);
    let win_ssd = plane_sum(if is_winner { best.ssd } else { 0.0_f32 });

    if plane_lane == 0 {
        write_recalc_winner(block, win_idx, win_ssd, out_vectors, out_costs);
    }
}

#[inline(always)]
fn write_recalc_winner(
    block: RecalcBlock,
    win_index: u32,
    win_ssd: f32,
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
) {
    let found = win_index < block.candidates;
    let safe_winner = if found { win_index } else { 0 };
    let win_start = safe_winner / WINDOW;
    let win_offset = safe_winner % WINDOW;
    let win_window_x = if win_start == 0 { block.inherited.dx } else { block.parent_dx };
    let win_window_y = if win_start == 0 { block.inherited.dy } else { block.parent_dy };
    let found_x = win_window_x + (win_offset % SIDE) as i32 - REACH;
    let found_y = win_window_y + (win_offset / SIDE) as i32 - REACH;
    let dx = if found { found_x } else { block.inherited.dx };
    let dy = if found { found_y } else { block.inherited.dy };
    let cost = if found { win_ssd } else { NO_MATCH_COST };
    let vector_index = block.block_index * 2;

    write_unchecked(out_vectors, vector_index, dx);
    write_unchecked(out_vectors, vector_index + 1, dy);
    write_unchecked(out_costs, block.block_index, cost);
}

#[inline(always)]
fn clamp_pos(value: i32, limit: u32) -> u32 {
    sclamp(value, 0, limit as i32 - 1) as u32
}

#[inline(always)]
fn compute_recalc_weight(energy: f32, v: f32, area: f32, params: &RecalculateSearchParams) -> f32 {
    let grain_energy = v * PIXEL_COUNT;
    let noise_energy = fmax(grain_energy, MIN_NOISE_ENERGY);
    let spread_squared = SPREAD_FACTOR * area;
    let spread = fsqrt(spread_squared);
    let ratio = energy / noise_energy;
    let relative = ratio / params.ratio_knee;
    let damping = 1.0 + relative;
    let raw_lambda = params.lambda_flat / damping;
    let lambda = fmax(raw_lambda, params.lambda_min);
    let scaled = lambda * v;

    scaled * spread
}

#[inline(always)]
fn inherited_vector(parent: &[i32], place: InheritPlace) -> LevelVector {
    let lead = (BLOCK / 2) as i32 - ((BLOCK - STEP) / 2) as i32;
    let parent_lead = (PARENT_BLOCK / 2) as i32 - ((PARENT_BLOCK - PARENT_STEP) / 2) as i32;
    let inverse_step = const { 1.0 / PARENT_STEP as f32 };
    let distance_x = (place.block_x * STEP) as i32 + lead - parent_lead;
    let distance_y = (place.block_y * STEP) as i32 + lead - parent_lead;
    let last_x = (place.parent_blocks_x - 1) as f32;
    let last_y = (place.parent_blocks_y - 1) as f32;
    let scaled_x = distance_x as f32 * inverse_step;
    let scaled_y = distance_y as f32 * inverse_step;
    let position_x = clamp_fast(scaled_x, 0.0, last_x);
    let position_y = clamp_fast(scaled_y, 0.0, last_y);
    let low_x = ffloor(position_x);
    let low_y = ffloor(position_y);
    let blend_x = position_x - low_x;
    let blend_y = position_y - low_y;

    let left = to_u32_fast(low_x);
    let top = to_u32_fast(low_y);
    let right = clamp_position(left as i32 + 1, place.parent_blocks_x);
    let bottom = clamp_position(top as i32 + 1, place.parent_blocks_y);
    let top_row = top * place.parent_blocks_x;
    let bottom_row = bottom * place.parent_blocks_x;
    let corners = ParentCorners {
        top_left: (top_row + left) * 2,
        top_right: (top_row + right) * 2,
        bottom_left: (bottom_row + left) * 2,
        bottom_right: (bottom_row + right) * 2,
    };

    let dx = blend_component(parent, corners, 0, blend_x, blend_y);
    let dy = blend_component(parent, corners, 1, blend_x, blend_y);

    LevelVector { dx, dy }
}

#[inline(always)]
fn blend_component(parent: &[i32], corners: ParentCorners, axis: u32, blend_x: f32, blend_y: f32) -> i32 {
    let upper_left_word = read_unchecked(parent, corners.top_left + axis);
    let upper_right_word = read_unchecked(parent, corners.top_right + axis);
    let lower_left_word = read_unchecked(parent, corners.bottom_left + axis);
    let lower_right_word = read_unchecked(parent, corners.bottom_right + axis);
    let upper_left = upper_left_word as f32;
    let upper_right = upper_right_word as f32;
    let lower_left = lower_left_word as f32;
    let lower_right = lower_right_word as f32;

    let upper_span = upper_right - upper_left;
    let upper = ffma(upper_span, blend_x, upper_left);
    let lower_span = lower_right - lower_left;
    let lower = ffma(lower_span, blend_x, lower_left);
    let vertical_span = lower - upper;
    let value = ffma(vertical_span, blend_y, upper);

    let half_up = value + 0.5;
    let rounded = ffloor(half_up);

    to_i32_fast(rounded)
}
