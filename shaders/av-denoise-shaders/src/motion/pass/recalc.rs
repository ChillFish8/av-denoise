use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    LevelVector,
    NO_MATCH_COST,
    PenaltyInputs,
    SEARCH_UNITS,
    WindowSearch,
    WinnerLanes,
    block_ssd,
    clamp_position,
    deviation_weight,
    search_windows,
    stage_block,
};
use super::{STATS_AREA, STATS_V, V_FLOOR};
use crate::helpers::{
    clamp_fast,
    ffloor,
    ffma,
    fmax,
    fsqrt,
    read_unchecked,
    sync_cube,
    to_i32_fast,
    to_u32_fast,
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

/// The pixels of one fine block.
const PIXELS: usize = (BLOCK * BLOCK) as usize;

/// The pixels of one fine block, as a float.
const PIXEL_COUNT: f32 = PIXELS as f32;

/// The grain spread of a block is `sqrt(SPREAD_FACTOR * area)`.
const SPREAD_FACTOR: f32 = 8.0 * PIXEL_COUNT;

/// The starts of a recalculation search, the inherited vector and the level-3 vector.
const RECALC_STARTS: usize = 2;

const _: () = assert!(SEARCH_UNITS == 128, "the entry runs the block searches' units");
const _: () = assert!(
    PARENT_STEP.is_power_of_two(),
    "the inheritance multiplies by an exact reciprocal"
);

/// Push constants for [pass_recalculate].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct RecalculateParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The deviation penalty's scale on a flat block.
    pub lambda_flat: f32,
    /// The texture ratio at which the penalty's scale halves.
    pub ratio_knee: f32,
    /// The least scale of the deviation penalty.
    pub lambda_min: f32,
    /// The recalculation's margin in grain spreads.
    pub recalc_k: f32,
    /// The start of every SSD's row counter, always 0.
    ///
    /// A value within the block size less one of `u32::MAX` stops each SSD after one row.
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

/// Recalculates the level-3 field on the fine grid.
///
/// One workgroup runs per fine block. Each block inherits the level-3 field's bilinear value at its
/// centre, rounded half up. Positions past the outer level-3 block centres take the edge block's
/// vector.
///
/// A block whose inherited SSD exceeds `2 * v * n + recalc_k * v * sqrt(8 * n * area)`, with `v`
/// no lower than [V_FLOOR], searches [RADIUS] samples around the inherited vector and around the
/// level-3 vector at its centre, with the inherited vector as predictor. The search costs
/// candidates as the level search does. Each block writes its vector and that vector's SSD. A
/// searched block with no comparable candidate writes the inherited vector and [NO_MATCH_COST].
#[spirv(compute(threads(128)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_recalculate(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(num_workgroups)] grid: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(push_constant)] params: &RecalculateParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] guide_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_costs: &mut [f32],
    #[spirv(workgroup)] samples: &mut [f32; 64],
    #[spirv(workgroup)] shared_choice: &mut [f32; 2],
    #[spirv(workgroup)] costs: &mut [f32; 128],
    #[spirv(workgroup)] deviations: &mut [u32; 128],
    #[spirv(workgroup)] indices: &mut [u32; 128],
    #[spirv(workgroup)] ssds: &mut [f32; 128],
) {
    let block_x = block_id.x;
    let block_y = block_id.y;
    let blocks_x = grid.x;
    let width = params.width;
    let height = params.height;
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;
    let parent_blocks_x = blocks_x.div_ceil(2);
    let parent_blocks_y = grid.y.div_ceil(2);
    let block_index = block_y * blocks_x + block_x;
    let vector_index = block_index * 2;
    let parent_row = (block_y / 2) * parent_blocks_x;
    let parent_index = (parent_row + block_x / 2) * 2;

    stage_block::<BLOCK, PIXELS>(unit, centre, samples, origin_x, origin_y, width, height);

    let place = InheritPlace {
        block_x,
        block_y,
        parent_blocks_x,
        parent_blocks_y,
    };
    let inherited = inherited_vector(parent, place);

    sync_cube();

    let v = read_unchecked(guide_stats, STATS_V);
    let area = read_unchecked(guide_stats, STATS_AREA);
    if unit == 0 {
        let moved_x = origin_x + inherited.dx;
        let moved_y = origin_y + inherited.dy;
        let inherited_ssd = block_ssd::<BLOCK, PIXELS, true>(
            neighbour,
            samples,
            moved_x,
            moved_y,
            width,
            height,
            params.loop_base,
        );
        let penalty = PenaltyInputs {
            v,
            area,
            lambda_flat: params.lambda_flat,
            ratio_knee: params.ratio_knee,
            lambda_min: params.lambda_min,
        };
        let weight = deviation_weight::<PIXELS>(samples, penalty);

        write_unchecked(shared_choice, 0, inherited_ssd);
        write_unchecked(shared_choice, 1, weight);
    }

    sync_cube();

    let inherited_ssd = read_unchecked(shared_choice, 0);
    let weight = read_unchecked(shared_choice, 1);
    let spread_squared = SPREAD_FACTOR * area;
    let spread = fsqrt(spread_squared);
    let floored_v = fmax(v, V_FLOOR);
    let doubled_v = 2.0 * floored_v;
    let scaled_v = params.recalc_k * floored_v;
    let spread_ssd = scaled_v * spread;
    let threshold = ffma(doubled_v, PIXEL_COUNT, spread_ssd);

    // Unit 0 wrote `inherited_ssd` before the barrier and the threshold reads only uniform words,
    // so every unit takes the same branch and the search's barriers stay uniform.
    if inherited_ssd > threshold {
        let parent_x = read_unchecked(parent, parent_index);
        let parent_y = read_unchecked(parent, parent_index + 1);
        let start_x = [inherited.dx, parent_x];
        let start_y = [inherited.dy, parent_y];
        let search = WindowSearch {
            origin_x,
            origin_y,
            width,
            height,
            loop_base: params.loop_base,
            predictor: inherited,
            weight,
        };
        let lanes = WinnerLanes {
            costs,
            deviations,
            indices,
            ssds,
        };
        let winner = search_windows::<BLOCK, PIXELS, RADIUS, RECALC_STARTS>(
            unit, neighbour, samples, &start_x, &start_y, search, lanes,
        );

        if unit == 0 {
            let vector = if winner.found { winner.vector } else { inherited };
            let cost = if winner.found { winner.ssd } else { NO_MATCH_COST };

            write_unchecked(out_vectors, vector_index, vector.dx);
            write_unchecked(out_vectors, vector_index + 1, vector.dy);
            write_unchecked(out_costs, block_index, cost);
        }
    } else if unit == 0 {
        write_unchecked(out_vectors, vector_index, inherited.dx);
        write_unchecked(out_vectors, vector_index + 1, inherited.dy);
        write_unchecked(out_costs, block_index, inherited_ssd);
    }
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
