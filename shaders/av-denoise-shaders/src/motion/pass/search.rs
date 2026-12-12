use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    LevelVector,
    MAX_PLANES,
    NO_MATCH_COST,
    PenaltyInputs,
    SEARCH_UNITS,
    SubgroupInfo,
    WindowSearch,
    WinnerLanes,
    clamp_position,
    parallel_deviation_weight,
    scaled_camera_vector,
    search_windows,
    stage_block_and_sum,
    sum_planes,
};
use super::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::helpers::{ffma, plane_sum, read_unchecked, sync_cube, udiv_unchecked, unroll, write_unchecked};
use crate::sized::sized_entries;

/// The share of `quick_v` the coarse guide's grain keeps after its blur and 4x4 average.
const COARSE_V_SHARE: f32 = 0.2;

/// The share of `quick_area` the coarse guide's grain keeps, since its pixels span most of the
/// grain's clumps.
const COARSE_AREA_SHARE: f32 = 0.05;

/// The parent vectors a level-1 block chooses its parent start from, a 3x3 neighbourhood.
const PARENT_CHOICES: u32 = 9;

/// Push constants for the `pass_level_search` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct LevelSearchParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The model within the camera models that maps the centre to the neighbour.
    pub camera_index: u32,
    /// The deviation penalty's scale on a flat block.
    pub lambda_flat: f32,
    /// The texture ratio at which the penalty's scale halves.
    pub ratio_knee: f32,
    /// The least scale of the deviation penalty.
    pub lambda_min: f32,
    /// The start of every SSD's row counter, always 0.
    ///
    /// A value within the block size less one of `u32::MAX` stops each SSD after one row.
    pub loop_base: u32,
}

/// Where a block and its parent sit on their grids.
#[derive(Copy, Clone)]
struct ParentPlace {
    /// The parent's column on the parent grid.
    parent_x: u32,
    /// The parent's row on the parent grid.
    parent_y: u32,
    /// The parent grid's columns.
    parent_blocks_x: u32,
    /// The parent grid's rows.
    parent_blocks_y: u32,
    /// The x of the block's top-left pixel.
    origin_x: i32,
    /// The y of the block's top-left pixel.
    origin_y: i32,
}

/// The shared arrays a level-1 block chooses its parent start through, one slot per choice.
struct ParentLanes<'a> {
    /// Each choice's vector along x.
    vectors_x: &'a mut [i32; PARENT_CHOICES as usize],
    /// Each choice's vector along y.
    vectors_y: &'a mut [i32; PARENT_CHOICES as usize],
    /// Subgroup reduction scratch for cooperative parent SSDs.
    plane_scratch: &'a mut [f32; MAX_PLANES],
}

/// Searches one level's guide for each block's motion toward the neighbour.
///
/// One workgroup runs per block of the level's grid, whose `BLOCK` px blocks sit `STEP` px apart,
/// and its units stride over the deduplicated candidates. The candidates are windows `RADIUS`
/// samples either side of each of the block's `STARTS` starts.
///
/// A `CAMERA_LED` level starts at the camera's motion at the block centre and at zero, with the
/// camera as predictor. When `SEEDED` it also starts at the block's entry in `seeds`. When
/// `PARENTED` it also starts at the vector of its parent's 3x3 neighbourhood, times
/// `PARENT_SCALE`, that matches the block best. A level on a guide `SCALE` times coarser than the
/// frame reads the camera in its own pixels.
///
/// Any other level starts at the parent's vector, the median of the parent's 3x3 neighbourhood
/// (the predictor), zero and the camera.
///
/// A candidate costs its SSD plus `lambda * v * sqrt(8 * n * area)` per pixel of L1 distance
/// from the predictor, where `lambda` falls as the block's texture rises above the grain. A level
/// with `SCALE` above 1 scales `v` and `area` by [COARSE_V_SHARE] and [COARSE_AREA_SHARE]. Each
/// block writes its winner and the winner's SSD. A block with no comparable candidate writes the
/// predictor and [NO_MATCH_COST]. Samples past the guide's edges repeat the edge.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_level_search<
    const BLOCK: u32,
    const STEP: u32,
    const RADIUS: u32,
    const CAMERA_LED: bool,
    const SEEDED: bool,
    const PARENTED: bool,
    const SCALE: u32,
    const PARENT_SCALE: u32,
    const PIXELS: usize,
    const STARTS: usize,
    const EXTRA_CANDIDATES: usize,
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
    seeds: &[i32],
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    samples: &mut [f32; PIXELS],
    unique_indices: &mut [u32; EXTRA_CANDIDATES],
    unique_count: &mut [u32; 1],
    parent_vectors_x: &mut [i32; PARENT_CHOICES as usize],
    parent_vectors_y: &mut [i32; PARENT_CHOICES as usize],
    costs: &mut [f32; MAX_PLANES],
    deviations: &mut [u32; MAX_PLANES],
    indices: &mut [u32; MAX_PLANES],
    ssds: &mut [f32; MAX_PLANES],
) {
    const {
        let seed_starts = SEEDED as usize;
        let parent_starts = PARENTED as usize;
        let camera_starts = 2 + seed_starts + parent_starts;
        let start_count = if CAMERA_LED { camera_starts } else { 4 };
        assert!(STARTS == start_count, "one start slot per start the level takes");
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
    let parent_x = block_x / 2;
    let parent_y = block_y / 2;
    let block_index = block_y * blocks_x + block_x;
    let plane = udiv_unchecked(unit, plane_dim);
    let planes = udiv_unchecked(SEARCH_UNITS, plane_dim);
    let subgroup = SubgroupInfo {
        unit,
        plane,
        plane_lane,
        planes,
    };

    let local_total =
        stage_block_and_sum::<BLOCK, PIXELS>(unit, centre, samples, origin_x, origin_y, width, height);

    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let mut v = quick_v;
    let mut area = quick_area;
    if SCALE > 1 {
        v = quick_v * COARSE_V_SHARE;
        area = quick_area * COARSE_AREA_SHARE;
    }

    let penalty = PenaltyInputs {
        v,
        area,
        lambda_flat: params.lambda_flat,
        ratio_knee: params.ratio_knee,
        lambda_min: params.lambda_min,
    };
    let weight = parallel_deviation_weight::<PIXELS>(subgroup, local_total, samples, penalty, costs, ssds);

    let camera_start =
        scaled_camera_vector::<STEP, SCALE>(camera, params.camera_index, block_x, block_y, width, height);

    let mut start_x = [0_i32; STARTS];
    let mut start_y = [0_i32; STARTS];
    let mut predictor = camera_start;

    if CAMERA_LED {
        write_unchecked(&mut start_x, 0, camera_start.dx);
        write_unchecked(&mut start_y, 0, camera_start.dy);
        write_unchecked(&mut start_x, 1, 0);
        write_unchecked(&mut start_y, 1, 0);

        if SEEDED {
            let seed_index = block_index * 2;
            let seed_x = read_unchecked(seeds, seed_index);
            let seed_y = read_unchecked(seeds, seed_index + 1);
            write_unchecked(&mut start_x, 2, seed_x);
            write_unchecked(&mut start_y, 2, seed_y);
        }

        if PARENTED {
            let parent_slot = 2 + SEEDED as u32;
            let place = ParentPlace {
                parent_x,
                parent_y,
                parent_blocks_x,
                parent_blocks_y,
                origin_x,
                origin_y,
            };
            let parent_lanes = ParentLanes {
                vectors_x: parent_vectors_x,
                vectors_y: parent_vectors_y,
                plane_scratch: costs,
            };
            let closest = closest_parent::<BLOCK, PIXELS, PARENT_SCALE>(
                subgroup,
                neighbour,
                samples,
                parent,
                place,
                width,
                height,
                parent_lanes,
            );
            write_unchecked(&mut start_x, parent_slot, closest.dx);
            write_unchecked(&mut start_y, parent_slot, closest.dy);
        }
    } else {
        let median = parent_median(parent, parent_x, parent_y, parent_blocks_x, parent_blocks_y);
        let own_index = (parent_y * parent_blocks_x + parent_x) * 2;
        let own_x = read_unchecked(parent, own_index);
        let own_y = read_unchecked(parent, own_index + 1);

        write_unchecked(&mut start_x, 0, own_x);
        write_unchecked(&mut start_y, 0, own_y);
        write_unchecked(&mut start_x, 1, median.dx);
        write_unchecked(&mut start_y, 1, median.dy);
        write_unchecked(&mut start_x, 2, 0);
        write_unchecked(&mut start_y, 2, 0);
        write_unchecked(&mut start_x, 3, camera_start.dx);
        write_unchecked(&mut start_y, 3, camera_start.dy);
        predictor = median;
    }

    let search = WindowSearch {
        origin_x,
        origin_y,
        width,
        height,
        loop_base: params.loop_base,
        predictor,
        weight,
    };
    let lanes = WinnerLanes {
        costs,
        deviations,
        indices,
        ssds,
    };
    let winner = search_windows::<BLOCK, PIXELS, RADIUS, STARTS, EXTRA_CANDIDATES>(
        subgroup,
        neighbour,
        samples,
        &start_x,
        &start_y,
        search,
        unique_indices,
        unique_count,
        lanes,
    );

    if unit == 0 {
        let vector = if winner.found { winner.vector } else { predictor };
        let cost = if winner.found { winner.ssd } else { NO_MATCH_COST };
        let vector_index = block_index * 2;

        write_unchecked(out_vectors, vector_index, vector.dx);
        write_unchecked(out_vectors, vector_index + 1, vector.dy);
        write_unchecked(out_costs, block_index, cost);
    }
}

/// The vector of the parent's 3x3 neighbourhood, times `PARENT_SCALE`, whose SSD on the staged
/// block is lowest.
///
/// All [SEARCH_UNITS] threads cooperate on each distinct parent choice's SSD. Ties and
/// incomparable SSDs keep the earlier vector. Every unit returns the same vector.
#[expect(
    clippy::too_many_arguments,
    reason = "the choice binds the neighbour, the staged block, the parent field and the guide's shape"
)]
#[inline(always)]
fn closest_parent<const BLOCK: u32, const PIXELS: usize, const PARENT_SCALE: u32>(
    subgroup: SubgroupInfo,
    neighbour: &[f32],
    samples: &[f32; PIXELS],
    parent: &[i32],
    place: ParentPlace,
    width: u32,
    height: u32,
    lanes: ParentLanes<'_>,
) -> LevelVector {
    let factor = PARENT_SCALE as i32;

    if subgroup.unit < PARENT_CHOICES {
        // Choice 0 is the parent itself, the centre of the row-order neighbourhood.
        let neighbour_index = (subgroup.unit + 4) % PARENT_CHOICES;
        let column = place.parent_x as i32 + (neighbour_index % 3) as i32 - 1;
        let row = place.parent_y as i32 + (neighbour_index / 3) as i32 - 1;
        let clamped_column = clamp_position(column, place.parent_blocks_x);
        let clamped_row = clamp_position(row, place.parent_blocks_y);
        let index = (clamped_row * place.parent_blocks_x + clamped_column) * 2;
        let vector_x = read_unchecked(parent, index) * factor;
        let vector_y = read_unchecked(parent, index + 1) * factor;

        write_unchecked(lanes.vectors_x, subgroup.unit, vector_x);
        write_unchecked(lanes.vectors_y, subgroup.unit, vector_y);
    }

    sync_cube();

    let mut best_x = read_unchecked(lanes.vectors_x, 0);
    let mut best_y = read_unchecked(lanes.vectors_y, 0);
    let mut best_ssd = 0.0_f32;
    let mut choice = 0_u32;

    while choice < PARENT_CHOICES {
        let vector_x = read_unchecked(lanes.vectors_x, choice);
        let vector_y = read_unchecked(lanes.vectors_y, choice);
        let mut duplicate = false;
        let mut prev = 0_u32;
        while prev < choice {
            let prev_x = read_unchecked(lanes.vectors_x, prev);
            let prev_y = read_unchecked(lanes.vectors_y, prev);
            let same_x = prev_x == vector_x;
            let same_y = prev_y == vector_y;
            duplicate |= same_x & same_y;
            prev += 1;
        }

        if !duplicate {
            let moved_x = place.origin_x + vector_x;
            let moved_y = place.origin_y + vector_y;
            let local_ssd = parallel_block_ssd::<BLOCK, PIXELS>(
                subgroup.unit,
                neighbour,
                samples,
                moved_x,
                moved_y,
                width,
                height,
            );
            let sub_ssd = plane_sum(local_ssd);
            if choice > 0 {
                sync_cube();
            }
            if subgroup.plane_lane == 0 {
                write_unchecked(lanes.plane_scratch, subgroup.plane, sub_ssd);
            }

            sync_cube();

            let ssd = sum_planes(lanes.plane_scratch, subgroup.planes);
            if (choice == 0) | (ssd < best_ssd) {
                best_ssd = ssd;
                best_x = vector_x;
                best_y = vector_y;
            }
        }

        choice += 1;
    }

    sync_cube();

    LevelVector {
        dx: best_x,
        dy: best_y,
    }
}

/// Computes this thread's strided partial SSD between the staged block and `plane` at
/// `(moved_x, moved_y)`.
#[inline(always)]
fn parallel_block_ssd<const BLOCK: u32, const PIXELS: usize>(
    unit: u32,
    plane: &[f32],
    samples: &[f32; PIXELS],
    moved_x: i32,
    moved_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    let block_pixels = BLOCK * BLOCK;
    let fits_left = moved_x >= 0;
    let fits_top = moved_y >= 0;
    let fits_right = moved_x + BLOCK as i32 <= width as i32;
    let fits_bottom = moved_y + BLOCK as i32 <= height as i32;
    let inside = fits_left & fits_top & fits_right & fits_bottom;
    let mut local_ssd = 0.0_f32;
    let mut pixel = unit;

    if inside {
        let base_x = moved_x as u32;
        let base_y = moved_y as u32;
        while pixel < block_pixels {
            let pixel_x = pixel % BLOCK;
            let pixel_y = pixel / BLOCK;
            let moved = read_unchecked(plane, (base_y + pixel_y) * width + base_x + pixel_x);
            let staged = read_unchecked(samples, pixel);
            let diff = moved - staged;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += SEARCH_UNITS;
        }
    } else {
        while pixel < block_pixels {
            let pixel_x = (pixel % BLOCK) as i32;
            let pixel_y = (pixel / BLOCK) as i32;
            let sample_x = clamp_position(moved_x + pixel_x, width);
            let sample_y = clamp_position(moved_y + pixel_y, height);
            let moved = read_unchecked(plane, sample_y * width + sample_x);
            let staged = read_unchecked(samples, pixel);
            let diff = moved - staged;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += SEARCH_UNITS;
        }
    }

    local_ssd
}

/// The per-component median of the parent's 3x3 neighbourhood, clamped to the parent grid.
#[inline(always)]
pub(super) fn parent_median(
    parent: &[i32],
    parent_x: u32,
    parent_y: u32,
    parent_blocks_x: u32,
    parent_blocks_y: u32,
) -> LevelVector {
    let mut values_x = [0_i32; 9];
    let mut values_y = [0_i32; 9];

    unroll!(NEIGHBOUR in 0..9 => {
        let column = parent_x as i32 + (NEIGHBOUR % 3) as i32 - 1;
        let row = parent_y as i32 + (NEIGHBOUR / 3) as i32 - 1;
        let clamped_column = clamp_position(column, parent_blocks_x);
        let clamped_row = clamp_position(row, parent_blocks_y);
        let index = (clamped_row * parent_blocks_x + clamped_column) * 2;
        let value_x = read_unchecked(parent, index);
        let value_y = read_unchecked(parent, index + 1);
        write_unchecked(&mut values_x, NEIGHBOUR, value_x);
        write_unchecked(&mut values_y, NEIGHBOUR, value_y);
    });

    let median_x = median_of_nine(&values_x);
    let median_y = median_of_nine(&values_y);

    LevelVector {
        dx: median_x,
        dy: median_y,
    }
}

/// How many of nine values lie below one value, and how many at or below it.
#[derive(Copy, Clone)]
struct Rank {
    /// The values below.
    below: u32,
    /// The values at or below.
    up_to: u32,
}

/// The rank of `value` among `values`.
#[inline(always)]
fn rank_of(values: &[i32; 9], value: i32) -> Rank {
    let mut below = 0_u32;
    let mut up_to = 0_u32;

    unroll!(OTHER in 0..9 => {
        let other = read_unchecked(values, OTHER);
        below += u32::from(other < value);
        up_to += u32::from(other <= value);
    });

    Rank { below, up_to }
}

/// The fifth smallest of nine values.
#[inline(always)]
fn median_of_nine(values: &[i32; 9]) -> i32 {
    let mut median = read_unchecked(values, 0);

    unroll!(CANDIDATE in 0..9 => {
        let value = read_unchecked(values, CANDIDATE);
        let rank = rank_of(values, value);

        if (rank.below <= 4) & (4 < rank.up_to) {
            median = value;
        }
    });

    median
}

/// Emits one `pass_level_search` entry per row, with its sample and candidate arrays sized to
/// `pixels` and `extra_candidates`.
///
/// Each row is `(suffix, pixels, extra_candidates, block, step, radius, camera_led, seeded,
/// parented, scale, parent_scale, starts)`.
macro_rules! search_entries {
    ($((
        $suffix:ident,
        $pixels:literal,
        $extra_candidates:literal,
        $block:literal,
        $step:literal,
        $radius:literal,
        $camera_led:literal,
        $seeded:literal,
        $parented:literal,
        $scale:literal,
        $parent_scale:literal,
        $starts:literal
    )),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin or a shared array"
                )]
                pass_level_search(
                    #[spirv(workgroup_id)] block_id: UVec3,
                    #[spirv(num_workgroups)] grid: UVec3,
                    #[spirv(local_invocation_index)] unit: u32,
                    #[spirv(subgroup_size)] plane_dim: u32,
                    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                    #[spirv(push_constant)] params: &LevelSearchParams,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] seeds: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
                    #[spirv(workgroup)] samples: &mut [f32; $pixels],
                    #[spirv(workgroup)] unique_indices: &mut [u32; $extra_candidates],
                    #[spirv(workgroup)] unique_count: &mut [u32; 1],
                    #[spirv(workgroup)] parent_vectors_x: &mut [i32; 9],
                    #[spirv(workgroup)] parent_vectors_y: &mut [i32; 9],
                    #[spirv(workgroup)] costs: &mut [f32; MAX_PLANES],
                    #[spirv(workgroup)] deviations: &mut [u32; MAX_PLANES],
                    #[spirv(workgroup)] indices: &mut [u32; MAX_PLANES],
                    #[spirv(workgroup)] ssds: &mut [f32; MAX_PLANES],
                ),
                [(
                    $suffix,
                    128,
                    $block,
                    $step,
                    $radius,
                    $camera_led,
                    $seeded,
                    $parented,
                    $scale,
                    $parent_scale,
                    $pixels,
                    $starts,
                    $extra_candidates
                )],
            );
        )*
    };
}

search_entries!(
    (coarse, 1024, 2401, 32, 16, 24, true, false, false, 4, 1, 2),
    (coarse_step, 1024, 625, 32, 16, 12, true, false, false, 4, 1, 2),
    (level1, 4096, 1250, 64, 32, 12, true, false, true, 1, 4, 3),
    (level1_seeded, 4096, 1875, 64, 32, 12, true, true, true, 1, 4, 4),
);

/// Emits one fine radius-2 `pass_level_search` entry per row, delegating to `search_fine_levels`.
macro_rules! fine_search_entries {
    ($(($suffix:ident, $block:literal, $step:literal, $pixels:literal, $tile_pixels:literal)),* $(,)?) => {
        $(
            #[expect(
                clippy::too_many_arguments,
                reason = "every argument is a binding, a builtin or a shared array"
            )]
            #[spirv(compute(threads(128)))]
            pub fn ${concat(pass_level_search_, $suffix)}(
                #[spirv(workgroup_id)] block_id: UVec3,
                #[spirv(num_workgroups)] grid: UVec3,
                #[spirv(local_invocation_index)] unit: u32,
                #[spirv(subgroup_size)] plane_dim: u32,
                #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                #[spirv(push_constant)] params: &LevelSearchParams,
                #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] parent: &[i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
                #[spirv(workgroup)] samples: &mut [f32; $pixels],
                #[spirv(workgroup)] tile: &mut [f32; $tile_pixels],
                #[spirv(workgroup)] plane_costs: &mut [f32; super::search_fine_levels::MAX_PLANES],
                #[spirv(workgroup)] plane_deviations: &mut [u32; super::search_fine_levels::MAX_PLANES],
                #[spirv(workgroup)] plane_indices: &mut [u32; super::search_fine_levels::MAX_PLANES],
                #[spirv(workgroup)] plane_ssds: &mut [f32; super::search_fine_levels::MAX_PLANES],
            ) {
                let scratch = super::search_fine_levels::FineScratch {
                    costs: plane_costs,
                    deviations: plane_deviations,
                    indices: plane_indices,
                    ssds: plane_ssds,
                };
                super::search_fine_levels::pass_level_search_fine::<$block, $step, $pixels, $tile_pixels>(
                    block_id,
                    grid,
                    unit,
                    plane_dim,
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
                    scratch,
                );
            }
        )*
    };
}

fine_search_entries!((level2, 32, 16, 1024, 1296), (level3, 16, 8, 256, 400),);
