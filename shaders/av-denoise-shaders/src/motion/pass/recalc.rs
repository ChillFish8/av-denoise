use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{LevelVector, NO_MATCH_COST, UNSEARCHED_COST, UNSEARCHED_INDEX, clamp_position};
use super::{STATS_AREA, STATS_V, V_FLOOR};
use crate::helpers::{
    atomic_add_relaxed_u32,
    clamp_fast,
    fadd_unfused,
    ffloor,
    ffma,
    fmax,
    fsqrt,
    plane_ballot,
    plane_ballot_count,
    plane_ballot_exclusive_count,
    plane_broadcast_u32,
    plane_min_f32,
    plane_min_u32,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    to_i32_fast,
    to_u32_fast,
    udiv_unchecked,
    unroll,
    urem_unchecked,
    write_unchecked,
};

/// The side of a fine block in pixels.
const BLOCK: u32 = 8;

/// Half the rows of a fine block, summed by one lane in the search pass.
const HALF_BLOCK: u32 = BLOCK / 2;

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
const PIXELS: usize = (BLOCK * BLOCK) as usize;

/// The pixels of one fine block, as a float.
const PIXEL_COUNT: f32 = PIXELS as f32;

/// The side of a staged neighbour tile in pixels.
const TILE_SIDE: u32 = BLOCK + 2 * RADIUS;

/// The pixels of one staged neighbour tile.
const TILE_PIXELS: usize = (TILE_SIDE * TILE_SIDE) as usize;

/// The grain spread of a block is `sqrt(SPREAD_FACTOR * area)`.
const SPREAD_FACTOR: f32 = 8.0 * PIXEL_COUNT;

/// Floor on a block's expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// Threads in one workgroup of [pass_recalculate_gate].
const GATE_UNITS: u32 = 256;

/// Lanes that evaluate one fine block in [pass_recalculate_gate].
const GATE_LANES_PER_BLOCK: u32 = 8;

/// Fine blocks evaluated by one workgroup of [pass_recalculate_gate].
const GATE_BLOCKS_PER_WG: u32 = GATE_UNITS / GATE_LANES_PER_BLOCK;

/// Threads in one workgroup of [pass_recalculate_search].
const SEARCH_WG_UNITS: u32 = 64;

/// Active lanes per search window in [pass_recalculate_search], two lanes per candidate.
const ACTIVE_SEARCH_UNITS: u32 = WINDOW * 2;

/// Maximum subgroups one search workgroup spans across 16-wide, 32-wide and 64-wide devices.
const MAX_SEARCH_PLANES: usize = (SEARCH_WG_UNITS / 16) as usize;

const _: () = assert!(
    PARENT_STEP.is_power_of_two(),
    "the inheritance multiplies by an exact reciprocal"
);
const _: () = assert!(
    GATE_UNITS == 256 && GATE_BLOCKS_PER_WG == 32,
    "the gate packs 32 eight-lane blocks per 256-thread workgroup"
);
const _: () = assert!(
    SEARCH_WG_UNITS == 64 && ACTIVE_SEARCH_UNITS == 50,
    "the search runs 64 threads with two lanes per candidate"
);
const _: () = assert!(
    TILE_SIDE == 12 && TILE_PIXELS == 144,
    "each neighbour tile is 12x12 pixels"
);

/// Push constants for [pass_recalculate_gate].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RecalculateGateParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The fine grid's columns.
    pub blocks_x: u32,
    /// The fine grid's rows.
    pub blocks_y: u32,
    /// The recalculation's margin in grain spreads.
    pub recalc_k: f32,
    /// The start of every SSD's row counter, always 0.
    pub loop_base: u32,
}

/// Push constants for [pass_recalculate_search].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RecalculateSearchParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The fine grid's columns.
    pub blocks_x: u32,
    /// The fine grid's rows.
    pub blocks_y: u32,
    /// The deviation penalty's scale on a flat block.
    pub lambda_flat: f32,
    /// The texture ratio at which the penalty's scale halves.
    pub ratio_knee: f32,
    /// The least scale of the deviation penalty.
    pub lambda_min: f32,
    /// The start of every SSD's row counter, always 0.
    pub loop_base: u32,
}

/// Where a fine block sits on its grid, and the shape of the level-3 grid.
#[derive(Copy, Clone)]
struct InheritPlace {
    /// The block's column on the fine grid.
    block_x: u32,
    /// The block's row on the fine grid.
    block_y: u32,
    /// The level-3 grid's columns.
    parent_blocks_x: u32,
    /// The level-3 grid's rows.
    parent_blocks_y: u32,
}

/// The first words of the four level-3 vectors around a fine block's centre.
#[derive(Copy, Clone)]
struct ParentCorners {
    /// The vector above and to the left.
    top_left: u32,
    /// The vector above and to the right.
    top_right: u32,
    /// The vector below and to the left.
    bottom_left: u32,
    /// The vector below and to the right.
    bottom_right: u32,
}

/// Gates fine blocks with 8 lanes per block and compacts failing block indices into a worklist.
///
/// Each 256-thread workgroup evaluates 32 fine blocks with zero workgroup barriers. Passing blocks
/// write their inherited vector and SSD directly. Failing blocks append their block index to
/// `worklist` and increment `indirect[0]` once per subgroup.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding or a builtin"
)]
pub fn pass_recalculate_gate(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &RecalculateGateParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_costs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] worklist: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] indirect: &mut [u32],
) {
    let group_in_wg = unit >> 3;
    let sub_lane = unit & 7;
    let block_index = group_id.x * GATE_BLOCKS_PER_WG + group_in_wg;
    let blocks_x = params.blocks_x;
    let blocks_y = params.blocks_y;
    let total_blocks = blocks_x * blocks_y;
    let in_bounds = block_index < total_blocks;

    let mut inherited = LevelVector { dx: 0, dy: 0 };
    let mut partial_ssd = 0.0_f32;
    if in_bounds {
        let width = params.width;
        let height = params.height;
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
        inherited = inherited_vector(parent, place);

        let lane_x = sub_lane as i32;
        let centre_x = clamp_pos(origin_x + lane_x, width);
        let moved_x = clamp_pos(origin_x + inherited.dx + lane_x, width);
        let moved_origin_y = origin_y + inherited.dy;
        let end_row = params.loop_base + BLOCK;
        let mut row = params.loop_base;
        let mut row_y = origin_y;
        let mut moved_y = moved_origin_y;
        loop {
            let sample_cy = clamp_pos(row_y, height);
            let sample_my = clamp_pos(moved_y, height);
            let centre_idx = sample_cy * width + centre_x;
            let moved_idx = sample_my * width + moved_x;
            let centre_sample = read_unchecked(centre, centre_idx);
            let moved_sample = read_unchecked(neighbour, moved_idx);
            let diff = moved_sample - centre_sample;
            partial_ssd = ffma(diff, diff, partial_ssd);

            row_y += 1;
            moved_y += 1;
            row += 1;
            if row >= end_row {
                break;
            }
        }
    }

    let xor1 = plane_shuffle_xor(partial_ssd, 1);
    let sum2 = partial_ssd + xor1;
    let xor2 = plane_shuffle_xor(sum2, 2);
    let sum4 = sum2 + xor2;
    let xor4 = plane_shuffle_xor(sum4, 4);
    let inherited_ssd = sum4 + xor4;

    let v = read_unchecked(guide_stats, STATS_V);
    let area = read_unchecked(guide_stats, STATS_AREA);
    let spread_squared = SPREAD_FACTOR * area;
    let spread = fsqrt(spread_squared);
    let floored_v = fmax(v, V_FLOOR);
    let doubled_v = 2.0 * floored_v;
    let scaled_v = params.recalc_k * floored_v;
    let spread_ssd = scaled_v * spread;
    let threshold = ffma(doubled_v, PIXEL_COUNT, spread_ssd);

    let is_leader = in_bounds & (sub_lane == 0);
    let failed = is_leader & (inherited_ssd > threshold);
    if is_leader & !failed {
        let vector_index = block_index * 2;
        write_unchecked(out_vectors, vector_index, inherited.dx);
        write_unchecked(out_vectors, vector_index + 1, inherited.dy);
        write_unchecked(out_costs, block_index, inherited_ssd);
    }

    let fail_mask = plane_ballot(failed);
    let sg_fail_count = plane_ballot_count(fail_mask);
    let sg_offset = plane_ballot_exclusive_count(fail_mask);
    let mut base = 0_u32;
    if (plane_lane == 0) & (sg_fail_count > 0) {
        // SAFETY: the host binds four indirect dispatch words.
        let counter = unsafe { indirect.index_unchecked_mut(0) };
        base = atomic_add_relaxed_u32(counter, sg_fail_count);
    }
    let worklist_base = plane_broadcast_u32(base, 0);
    if failed {
        write_unchecked(worklist, worklist_base + sg_offset, block_index);
    }
}

/// Searches only the failing fine blocks listed in `worklist` using staged LDS tiles.
///
/// Launched indirectly with one 64-thread workgroup per failing block. Each workgroup stages the
/// 8x8 centre block and a 12x12 neighbour tile per distinct start in shared memory, evaluates each
/// 5x5 window with two lanes per candidate, and reduces the winner via subgroup minimums.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_recalculate_search(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &RecalculateSearchParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] worklist: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; PIXELS],
    #[spirv(workgroup)] tile: &mut [f32; TILE_PIXELS],
    #[spirv(workgroup)] plane_costs: &mut [f32; MAX_SEARCH_PLANES],
    #[spirv(workgroup)] plane_deviations: &mut [u32; MAX_SEARCH_PLANES],
    #[spirv(workgroup)] plane_indices: &mut [u32; MAX_SEARCH_PLANES],
    #[spirv(workgroup)] plane_ssds: &mut [f32; MAX_SEARCH_PLANES],
) {
    let block_index = read_unchecked(worklist, group_id.x);
    let blocks_x = params.blocks_x;
    let blocks_y = params.blocks_y;
    let width = params.width;
    let height = params.height;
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

    let pixel_x = (unit & 7) as i32;
    let pixel_y = (unit >> 3) as i32;
    let sample_x = clamp_pos(origin_x + pixel_x, width);
    let sample_y = clamp_pos(origin_y + pixel_y, height);
    let sample_idx = sample_y * width + sample_x;
    let sample = read_unchecked(centre, sample_idx);
    write_unchecked(samples, unit, sample);

    let plane = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(SEARCH_WG_UNITS, plane_dim);
    let sg_total = plane_sum(sample);
    if plane_lane == 0 {
        write_unchecked(plane_costs, plane, sg_total);
    }

    let tile0_x = origin_x + inherited.dx - REACH;
    let tile0_y = origin_y + inherited.dy - REACH;
    stage_recalc_tile(unit, neighbour, tile, tile0_x, tile0_y, width, height);
    sync_cube();

    let total = sum_search_planes(plane_costs, planes);
    let negative_total = -total;
    let inverse_pixels = const { 1.0 / PIXELS as f32 };
    let negative_mean = negative_total * inverse_pixels;
    let deviation = fadd_unfused(sample, negative_mean);
    let local_energy = deviation * deviation;
    let sg_energy = plane_sum(local_energy);
    if plane_lane == 0 {
        write_unchecked(plane_ssds, plane, sg_energy);
    }
    sync_cube();

    let energy = sum_search_planes(plane_ssds, planes);
    sync_cube();

    let v = read_unchecked(guide_stats, STATS_V);
    let area = read_unchecked(guide_stats, STATS_AREA);
    let weight = compute_recalc_weight(energy, v, area, params);

    let offset = unit >> 1;
    let sub_lane = unit & 1;
    let dx_idx = offset % SIDE;
    let dy_idx = offset / SIDE;
    let in_window = unit < ACTIVE_SEARCH_UNITS;

    let mut best_cost = UNSEARCHED_COST;
    let mut best_deviation = UNSEARCHED_INDEX;
    let mut best_index = UNSEARCHED_INDEX;
    let mut best_ssd = 0.0_f32;
    let mut start = 0_u32;

    while start < distinct {
        if start > 0 {
            sync_cube();
            let tile1_x = origin_x + parent_dx - REACH;
            let tile1_y = origin_y + parent_dy - REACH;
            stage_recalc_tile(unit, neighbour, tile, tile1_x, tile1_y, width, height);
            sync_cube();
        }

        let window_x = if start == 0 { inherited.dx } else { parent_dx };
        let window_y = if start == 0 { inherited.dy } else { parent_dy };
        let candidate_x = window_x + dx_idx as i32 - REACH;
        let candidate_y = window_y + dy_idx as i32 - REACH;
        let seen = if start > 0 {
            let diff_x = (candidate_x - inherited.dx).abs();
            let diff_y = (candidate_y - inherited.dy).abs();
            (diff_x <= REACH) & (diff_y <= REACH)
        } else {
            false
        };
        let active = in_window & !seen;
        let partial_ssd = if active {
            recalc_half_ssd(samples, tile, dx_idx, dy_idx, sub_lane, params.loop_base)
        } else {
            0.0_f32
        };

        let partner_ssd = plane_shuffle_xor(partial_ssd, 1);
        let ssd = partial_ssd + partner_ssd;

        if active & (sub_lane == 0) {
            let delta_x = candidate_x - inherited.dx;
            let delta_y = candidate_y - inherited.dy;
            let cand_dev = (delta_x.abs() + delta_y.abs()) as u32;
            let cost = ffma(weight, cand_dev as f32, ssd);
            let cheaper = cost < best_cost;
            let tied = cost == best_cost;
            let closer = cand_dev < best_deviation;
            if cheaper | (tied & closer) {
                best_cost = cost;
                best_deviation = cand_dev;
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
        write_unchecked(plane_costs, plane, plane_cost);
        write_unchecked(plane_deviations, plane, plane_deviation);
        write_unchecked(plane_indices, plane, plane_index);
        write_unchecked(plane_ssds, plane, best_ssd);
    }
    sync_cube();

    if unit == 0 {
        let mut win_cost = read_unchecked(plane_costs, 0);
        let mut win_deviation = read_unchecked(plane_deviations, 0);
        let mut win_index = read_unchecked(plane_indices, 0);
        let mut win_ssd = read_unchecked(plane_ssds, 0);
        let mut other = 1_u32;

        while other < planes {
            let other_cost = read_unchecked(plane_costs, other);
            let other_deviation = read_unchecked(plane_deviations, other);
            let other_index = read_unchecked(plane_indices, other);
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
                win_ssd = read_unchecked(plane_ssds, other);
            }
            other += 1;
        }

        let found = win_index < candidates;
        let safe_winner = if found { win_index } else { 0 };
        let win_start = safe_winner / WINDOW;
        let win_offset = safe_winner % WINDOW;
        let win_window_x = if win_start == 0 { inherited.dx } else { parent_dx };
        let win_window_y = if win_start == 0 { inherited.dy } else { parent_dy };
        let found_x = win_window_x + (win_offset % SIDE) as i32 - REACH;
        let found_y = win_window_y + (win_offset / SIDE) as i32 - REACH;
        let dx = if found { found_x } else { inherited.dx };
        let dy = if found { found_y } else { inherited.dy };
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

/// Sums the first `planes` subgroup partial values in shared memory.
#[inline(always)]
fn sum_search_planes(values: &[f32; MAX_SEARCH_PLANES], planes: u32) -> f32 {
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

/// Stages a 12x12 neighbour tile at `(tile_origin_x, tile_origin_y)` into `tile`.
#[inline(always)]
fn stage_recalc_tile(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let tile_pixels = TILE_PIXELS as u32;
    let mut pixel = unit;
    while pixel < tile_pixels {
        let pixel_x = (pixel % TILE_SIDE) as i32;
        let pixel_y = (pixel / TILE_SIDE) as i32;
        let sample_x = clamp_pos(tile_origin_x + pixel_x, width);
        let sample_y = clamp_pos(tile_origin_y + pixel_y, height);
        let sample_idx = sample_y * width + sample_x;
        let sample = read_unchecked(neighbour, sample_idx);
        write_unchecked(tile, pixel, sample);
        pixel += SEARCH_WG_UNITS;
    }
}

/// Computes half of an 8x8 candidate SSD from staged centre samples and a 12x12 neighbour tile.
#[inline(always)]
fn recalc_half_ssd(
    samples: &[f32; PIXELS],
    tile: &[f32; TILE_PIXELS],
    dx_idx: u32,
    dy_idx: u32,
    sub_lane: u32,
    loop_base: u32,
) -> f32 {
    let row_start = sub_lane * HALF_BLOCK;
    let end_row = loop_base + HALF_BLOCK;
    let mut partial = 0.0_f32;
    let mut row = loop_base;
    let mut staged_base = row_start * BLOCK;
    let mut tile_base = (dy_idx + row_start) * TILE_SIDE + dx_idx;
    loop {
        unroll!(COL in 0..8 => {
            let moved = read_unchecked(tile, tile_base + COL);
            let staged = read_unchecked(samples, staged_base + COL);
            let difference = moved - staged;
            partial = ffma(difference, difference, partial);
        });
        staged_base += BLOCK;
        tile_base += TILE_SIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }
    partial
}

/// The level-3 field's bilinear value at the fine block's centre, rounded half up.
#[inline(always)]
fn inherited_vector(parent: &[i32], place: InheritPlace) -> LevelVector {
    // The fine block's centre less the first level-3 block's centre, both from the grids' origins.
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

/// One component of the four corner vectors blended bilinearly, rounded half up.
///
/// `axis` is 0 for x and 1 for y.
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

    // `floor(x + 0.5)` rounds halves the same way on every backend.
    let half_up = value + 0.5;
    let rounded = ffloor(half_up);

    to_i32_fast(rounded)
}
