use cubecl::prelude::*;

use super::search::{
    LevelVector,
    NO_MATCH_COST,
    block_ssd,
    clamp_position,
    deviation_weight,
    search_windows,
    stage_block,
};
use super::stats::{STATS_AREA, STATS_V};
use crate::motion::pass::params::V_FLOOR;

/// The starts of a recalculation search, the inherited vector and the level-3 vector.
const RECALC_STARTS: u32 = 2;

/// Recalculates the level-3 field on the fine grid.
///
/// One cube of [SEARCH_UNITS](crate::motion::pass::kernels::SEARCH_UNITS) units runs per fine
/// block. Each block inherits the level-3 field's bilinear value at its centre, rounded half up.
/// Positions past the outer level-3 block centres take the edge block's vector.
///
/// A block whose inherited SSD exceeds `2 * v * n + recalc_k * v * sqrt(8 * n * area)`, with `v` no
/// lower than [V_FLOOR], searches `radius` samples around the inherited vector and around the
/// level-3 vector at its centre, with the inherited vector as predictor. The search costs
/// candidates as the level search does. Each block writes its vector and that vector's SSD. A
/// searched block with no comparable candidate writes the inherited vector and [NO_MATCH_COST].
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the recalculation binds both guides, the level-3 field, the grain stats and both grids"
)]
pub fn pass_recalculate(
    centre: &[f32],
    neighbour: &[f32],
    parent: &[i32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    width: u32,
    height: u32,
    lambda_flat: f32,
    ratio_knee: f32,
    lambda_min: f32,
    recalc_k: f32,
    #[comptime] block: u32,
    #[comptime] step: u32,
    #[comptime] parent_block: u32,
    #[comptime] parent_step: u32,
    #[comptime] radius: u32,
) {
    let block_x = CUBE_POS_X;
    let block_y = CUBE_POS_Y;
    let blocks_x = CUBE_COUNT_X;
    let unit = UNIT_POS_X;

    let block_pixels = comptime!(block * block);
    let margin = comptime!(((block - step) / 2) as i32);
    let origin_x = (block_x * step) as i32 - margin;
    let origin_y = (block_y * step) as i32 - margin;

    let mut samples = Shared::<[f32]>::new_slice(block_pixels as usize);
    stage_block(centre, &mut samples, origin_x, origin_y, width, height, block);

    let parent_blocks_x = blocks_x.div_ceil(2);
    let parent_blocks_y = CUBE_COUNT_Y.div_ceil(2);
    let inherited = inherited_vector(
        parent,
        block_x,
        block_y,
        parent_blocks_x,
        parent_blocks_y,
        block,
        step,
        parent_block,
        parent_step,
    );

    sync_cube();

    let v = guide_stats[STATS_V as usize];
    let area = guide_stats[STATS_AREA as usize];
    let mut shared_choice = Shared::<[f32]>::new_slice(2usize);
    if unit == 0 {
        let moved_x = origin_x + inherited.dx;
        let moved_y = origin_y + inherited.dy;
        let inherited_ssd = block_ssd(neighbour, &samples, moved_x, moved_y, width, height, block);
        shared_choice[0] = inherited_ssd;
        shared_choice[1] = deviation_weight(&samples, v, area, lambda_flat, ratio_knee, lambda_min, block);
    }

    sync_cube();

    let inherited_ssd = shared_choice[0];
    let weight = shared_choice[1];
    let pixel_count = comptime!((block * block) as f32);
    let spread = f32::sqrt(8.0f32 * pixel_count * area);
    let floored_v = f32::max(v, V_FLOOR);
    let threshold = 2.0f32 * floored_v * pixel_count + recalc_k * floored_v * spread;
    let block_index = block_y * blocks_x + block_x;
    let vector_index = (block_index * 2) as usize;

    if inherited_ssd > threshold {
        let parent_index = (((block_y / 2) * parent_blocks_x + block_x / 2) * 2) as usize;
        let mut start_x = Array::<i32>::new(RECALC_STARTS as usize);
        let mut start_y = Array::<i32>::new(RECALC_STARTS as usize);
        start_x[0] = inherited.dx;
        start_y[0] = inherited.dy;
        start_x[1] = parent[parent_index];
        start_y[1] = parent[parent_index + 1];

        let winner = search_windows(
            neighbour,
            &samples,
            &start_x,
            &start_y,
            inherited.dx,
            inherited.dy,
            weight,
            origin_x,
            origin_y,
            width,
            height,
            block,
            radius,
            RECALC_STARTS,
        );

        if unit == 0 {
            let winner_x = select(winner.found, winner.vector.dx, inherited.dx);
            let winner_y = select(winner.found, winner.vector.dy, inherited.dy);
            let winner_cost = select(winner.found, winner.ssd, NO_MATCH_COST);

            out_vectors[vector_index] = winner_x;
            out_vectors[vector_index + 1] = winner_y;
            out_costs[block_index as usize] = winner_cost;
        }
    } else if unit == 0 {
        out_vectors[vector_index] = inherited.dx;
        out_vectors[vector_index + 1] = inherited.dy;
        out_costs[block_index as usize] = inherited_ssd;
    }
}

/// The level-3 field's bilinear value at the fine block's centre, rounded half up.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "the inheritance reads the block's place and the shapes of both grids"
)]
fn inherited_vector(
    parent: &[i32],
    block_x: u32,
    block_y: u32,
    parent_blocks_x: u32,
    parent_blocks_y: u32,
    #[comptime] block: u32,
    #[comptime] step: u32,
    #[comptime] parent_block: u32,
    #[comptime] parent_step: u32,
) -> LevelVector {
    // The fine block's centre less the first level-3 block's centre, both from the grids' origins.
    let lead = comptime!((block / 2) as i32 - ((block - step) / 2) as i32);
    let parent_lead = comptime!((parent_block / 2) as i32 - ((parent_block - parent_step) / 2) as i32);
    let inverse_step = comptime!(1.0f32 / parent_step as f32);
    let distance_x = (block_x * step) as i32 + lead - parent_lead;
    let distance_y = (block_y * step) as i32 + lead - parent_lead;
    let last_x = (parent_blocks_x - 1) as f32;
    let last_y = (parent_blocks_y - 1) as f32;
    let position_x = f32::clamp(distance_x as f32 * inverse_step, 0.0f32, last_x);
    let position_y = f32::clamp(distance_y as f32 * inverse_step, 0.0f32, last_y);
    let low_x = f32::floor(position_x);
    let low_y = f32::floor(position_y);
    let blend_x = position_x - low_x;
    let blend_y = position_y - low_y;

    let left = low_x as u32;
    let top = low_y as u32;
    let right = clamp_position(left as i32 + 1, parent_blocks_x);
    let bottom = clamp_position(top as i32 + 1, parent_blocks_y);
    let top_left = ((top * parent_blocks_x + left) * 2) as usize;
    let top_right = ((top * parent_blocks_x + right) * 2) as usize;
    let bottom_left = ((bottom * parent_blocks_x + left) * 2) as usize;
    let bottom_right = ((bottom * parent_blocks_x + right) * 2) as usize;

    let dx = blend_component(
        parent,
        top_left,
        top_right,
        bottom_left,
        bottom_right,
        blend_x,
        blend_y,
    );
    let dy = blend_component(
        parent,
        top_left + 1,
        top_right + 1,
        bottom_left + 1,
        bottom_right + 1,
        blend_x,
        blend_y,
    );

    LevelVector { dx, dy }
}

/// One component of four field words blended bilinearly, rounded half up.
#[cube]
fn blend_component(
    parent: &[i32],
    top_left: usize,
    top_right: usize,
    bottom_left: usize,
    bottom_right: usize,
    blend_x: f32,
    blend_y: f32,
) -> i32 {
    let upper_left = parent[top_left] as f32;
    let upper_right = parent[top_right] as f32;
    let lower_left = parent[bottom_left] as f32;
    let lower_right = parent[bottom_right] as f32;
    let upper = upper_left + (upper_right - upper_left) * blend_x;
    let lower = lower_left + (lower_right - lower_left) * blend_x;
    let value = upper + (lower - upper) * blend_y;

    // `floor(x + 0.5)` rounds halves the same way on every backend.
    let rounded = f32::floor(value + 0.5f32);

    rounded as i32
}
