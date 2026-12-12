use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    LevelVector,
    MAX_PLANES,
    MAX_STARTS,
    NO_MATCH_COST,
    PenaltyInputs,
    SEARCH_UNITS,
    SubgroupInfo,
    UNSEARCHED_INDEX,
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
use crate::helpers::{
    fadd_unfused,
    ffma,
    fmax,
    fsqrt,
    plane_sum,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};

/// Floor on expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// Parent vectors a level-1 block evaluates for its parent start.
pub(super) const PARENT_CHOICES: usize = 9;

/// Staged centre block side for both 32x32 full and 64x64 stride-2 searches.
pub(super) const SAMPLE_SIDE: u32 = 32;

/// Staged centre block pixel count.
pub(super) const SAMPLE_PIXELS: usize = (SAMPLE_SIDE * SAMPLE_SIDE) as usize;

/// Side of the parity-matched neighbour tile for level-1 Stage-A search.
pub(super) const STRIDE2_TILE_SIDE: u32 = 44;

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

/// Grid placement for level-1 parent selection.
#[derive(Copy, Clone)]
pub(super) struct ParentPlace {
    pub parent_x: u32,
    pub parent_y: u32,
    pub parent_blocks_x: u32,
    pub parent_blocks_y: u32,
    pub origin_x: i32,
    pub origin_y: i32,
}

/// Stages the 32x32 sample grid from `centre` and returns this thread's sample sum.
#[inline(always)]
pub(super) fn stage_samples_and_sum<const STRIDE2: bool>(
    unit: u32,
    centre: &[f32],
    samples: &mut [f32; SAMPLE_PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    let total_pixels = SAMPLE_PIXELS as u32;
    let step = if STRIDE2 { 2_i32 } else { 1_i32 };
    let mut total = 0.0_f32;
    let mut pixel = unit;
    while pixel < total_pixels {
        let px = (pixel % SAMPLE_SIDE) as i32;
        let py = (pixel / SAMPLE_SIDE) as i32;
        let sample_x = clamp_position(origin_x + px * step, width);
        let sample_y = clamp_position(origin_y + py * step, height);
        let sample = read_unchecked(centre, sample_y * width + sample_x);
        write_unchecked(samples, pixel, sample);
        total += sample;
        pixel += SEARCH_UNITS;
    }

    total
}

/// Computes the deviation penalty weight across all workgroup threads.
#[expect(
    clippy::too_many_arguments,
    reason = "takes subgroup state, staged samples, noise stats and scratch"
)]
#[inline(always)]
pub(super) fn wide_deviation_weight<const BLOCK: u32, const STRIDE2: bool>(
    subgroup: SubgroupInfo,
    local_total: f32,
    samples: &[f32; SAMPLE_PIXELS],
    v: f32,
    area: f32,
    params: &LevelSearchParams,
    total_scratch: &mut [f32; MAX_PLANES],
    energy_scratch: &mut [f32; MAX_PLANES],
) -> f32 {
    let sample_pixels = SAMPLE_PIXELS as u32;
    let inverse_samples = const { 1.0 / SAMPLE_PIXELS as f32 };
    let block_pixels = const { (BLOCK * BLOCK) as f32 };
    let energy_scale = const { if STRIDE2 { 4.0_f32 } else { 1.0_f32 } };
    let spread_factor = const { 8.0 * (BLOCK * BLOCK) as f32 };

    let sub_total = plane_sum(local_total);
    if subgroup.plane_lane == 0 {
        write_unchecked(total_scratch, subgroup.plane, sub_total);
    }

    sync_cube();

    let total = sum_planes(total_scratch, subgroup.planes);
    let negative_mean = (-total) * inverse_samples;
    let mut local_energy = 0.0_f32;
    let mut pixel = subgroup.unit;
    while pixel < sample_pixels {
        let sample = read_unchecked(samples, pixel);
        let deviation = fadd_unfused(sample, negative_mean);
        local_energy = ffma(deviation, deviation, local_energy);
        pixel += SEARCH_UNITS;
    }

    let sub_energy = plane_sum(local_energy);
    if subgroup.plane_lane == 0 {
        write_unchecked(energy_scratch, subgroup.plane, sub_energy);
    }

    sync_cube();

    let raw_energy = sum_planes(energy_scratch, subgroup.planes);
    let energy = raw_energy * energy_scale;
    let noise_energy = fmax(v * block_pixels, MIN_NOISE_ENERGY);
    let spread = fsqrt(spread_factor * area);
    let damping = 1.0 + (energy / noise_energy) / params.ratio_knee;
    let lambda = fmax(params.lambda_flat / damping, params.lambda_min);

    lambda * v * spread
}

/// Chooses the lowest-SSD scaled vector from the 3x3 parent neighbourhood using exact full SSD.
#[expect(
    clippy::too_many_arguments,
    reason = "binds centre, neighbour, parent field, placement and scratch"
)]
#[inline(always)]
pub(super) fn closest_parent_exact<const BLOCK: u32, const PARENT_SCALE: u32>(
    subgroup: SubgroupInfo,
    centre: &[f32],
    neighbour: &[f32],
    parent: &[i32],
    place: ParentPlace,
    width: u32,
    height: u32,
    vectors_x: &mut [i32; PARENT_CHOICES],
    vectors_y: &mut [i32; PARENT_CHOICES],
    plane_scratch: &mut [f32; MAX_PLANES],
) -> LevelVector {
    let factor = PARENT_SCALE as i32;
    if subgroup.unit < PARENT_CHOICES as u32 {
        let neighbour_index = (subgroup.unit + 4) % (PARENT_CHOICES as u32);
        let column = place.parent_x as i32 + (neighbour_index % 3) as i32 - 1;
        let row = place.parent_y as i32 + (neighbour_index / 3) as i32 - 1;
        let clamped_col = clamp_position(column, place.parent_blocks_x);
        let clamped_row = clamp_position(row, place.parent_blocks_y);
        let index = (clamped_row * place.parent_blocks_x + clamped_col) * 2;
        let vx = read_unchecked(parent, index) * factor;
        let vy = read_unchecked(parent, index + 1) * factor;
        write_unchecked(vectors_x, subgroup.unit, vx);
        write_unchecked(vectors_y, subgroup.unit, vy);
    }

    sync_cube();

    let mut best_x = read_unchecked(vectors_x, 0);
    let mut best_y = read_unchecked(vectors_y, 0);
    let mut best_ssd = 0.0_f32;
    let mut choice = 0_u32;

    while choice < PARENT_CHOICES as u32 {
        let vx = read_unchecked(vectors_x, choice);
        let vy = read_unchecked(vectors_y, choice);
        let mut duplicate = false;
        let mut prev = 0_u32;
        while prev < choice {
            let prev_x = read_unchecked(vectors_x, prev);
            let prev_y = read_unchecked(vectors_y, prev);
            duplicate |= (prev_x == vx) & (prev_y == vy);
            prev += 1;
        }

        if !duplicate {
            let local_ssd = exact_full_ssd::<BLOCK>(
                subgroup.unit,
                centre,
                neighbour,
                place.origin_x,
                place.origin_y,
                place.origin_x + vx,
                place.origin_y + vy,
                width,
                height,
            );
            let sub_ssd = plane_sum(local_ssd);
            if choice > 0 {
                sync_cube();
            }

            if subgroup.plane_lane == 0 {
                write_unchecked(plane_scratch, subgroup.plane, sub_ssd);
            }

            sync_cube();

            let ssd = sum_planes(plane_scratch, subgroup.planes);
            if (choice == 0) | (ssd < best_ssd) {
                best_ssd = ssd;
                best_x = vx;
                best_y = vy;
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

/// Computes this thread's partial exact full-resolution SSD between `centre` and `neighbour`.
#[expect(
    clippy::too_many_arguments,
    reason = "takes both planes, both origins and plane dimensions"
)]
#[inline(always)]
pub(super) fn exact_full_ssd<const BLOCK: u32>(
    unit: u32,
    centre: &[f32],
    neighbour: &[f32],
    origin_x: i32,
    origin_y: i32,
    moved_x: i32,
    moved_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    let block_pixels = BLOCK * BLOCK;
    let block_i32 = BLOCK as i32;
    let width_i32 = width as i32;
    let height_i32 = height as i32;
    let centre_inside = (origin_x >= 0)
        & (origin_y >= 0)
        & (origin_x + block_i32 <= width_i32)
        & (origin_y + block_i32 <= height_i32);
    let moved_inside = (moved_x >= 0)
        & (moved_y >= 0)
        & (moved_x + block_i32 <= width_i32)
        & (moved_y + block_i32 <= height_i32);
    let inside = centre_inside & moved_inside;
    let mut local_ssd = 0.0_f32;
    let mut pixel = unit;

    if inside {
        let base_cx = origin_x as u32;
        let base_cy = origin_y as u32;
        let base_mx = moved_x as u32;
        let base_my = moved_y as u32;
        while pixel < block_pixels {
            let px = pixel % BLOCK;
            let py = pixel / BLOCK;
            let c = read_unchecked(centre, (base_cy + py) * width + base_cx + px);
            let m = read_unchecked(neighbour, (base_my + py) * width + base_mx + px);
            let diff = m - c;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += SEARCH_UNITS;
        }
    } else {
        while pixel < block_pixels {
            let px = (pixel % BLOCK) as i32;
            let py = (pixel / BLOCK) as i32;
            let cx = clamp_position(origin_x + px, width);
            let cy = clamp_position(origin_y + py, height);
            let mx = clamp_position(moved_x + px, width);
            let my = clamp_position(moved_y + py, height);
            let c = read_unchecked(centre, cy * width + cx);
            let m = read_unchecked(neighbour, my * width + mx);
            let diff = m - c;
            local_ssd = ffma(diff, diff, local_ssd);
            pixel += SEARCH_UNITS;
        }
    }

    local_ssd
}

/// Stages a parity-matched 44x44 stride-2 neighbour tile into `tile`.
#[inline(always)]
pub(super) fn stage_stride2_tile<const TILE_PIXELS: usize>(
    unit: u32,
    neighbour: &[f32],
    tile: &mut [f32; TILE_PIXELS],
    tile_origin_x: i32,
    tile_origin_y: i32,
    width: u32,
    height: u32,
) {
    let tile_pixels = STRIDE2_TILE_SIDE * STRIDE2_TILE_SIDE;
    let mut pixel = unit;
    while pixel < tile_pixels {
        let tx = (pixel % STRIDE2_TILE_SIDE) as i32;
        let ty = (pixel / STRIDE2_TILE_SIDE) as i32;
        let sample_x = clamp_position(tile_origin_x + tx * 2, width);
        let sample_y = clamp_position(tile_origin_y + ty * 2, height);
        let sample = read_unchecked(neighbour, sample_y * width + sample_x);
        write_unchecked(tile, pixel, sample);
        pixel += SEARCH_UNITS;
    }
}

/// Computes the stride-2 SSD scaled by 4 from `samples` and the staged 44x44 `tile`.
#[inline(always)]
pub(super) fn stride2_tile_ssd<const TILE_PIXELS: usize>(
    samples: &[f32; SAMPLE_PIXELS],
    tile: &[f32; TILE_PIXELS],
    kx: u32,
    ky: u32,
    loop_base: u32,
) -> f32 {
    let end_row = loop_base + SAMPLE_SIDE;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut staged_row = 0_u32;
    let mut tile_row = ky * STRIDE2_TILE_SIDE + kx;

    loop {
        let mut col = 0_u32;
        loop {
            unroll!(LANE in 0..4 => {
                let moved = read_unchecked(tile, tile_row + col + LANE);
                let staged = read_unchecked(samples, staged_row + col + LANE);
                let diff = moved - staged;
                ssd = ffma(diff, diff, ssd);
            });
            col += 4;
            if col >= SAMPLE_SIDE {
                break;
            }
        }

        staged_row += SAMPLE_SIDE;
        tile_row += STRIDE2_TILE_SIDE;
        row += 1;
        if row >= end_row {
            break;
        }
    }

    ssd * 4.0
}

/// Computes the stride-2 SSD scaled by 4 directly from `neighbour` with an interior fast path.
#[inline(always)]
pub(super) fn stride2_plane_ssd(
    neighbour: &[f32],
    samples: &[f32; SAMPLE_PIXELS],
    moved_x: i32,
    moved_y: i32,
    width: u32,
    height: u32,
    loop_base: u32,
) -> f32 {
    let max_offset = (SAMPLE_SIDE * 2 - 2) as i32;
    let inside = (moved_x >= 0)
        & (moved_y >= 0)
        & (moved_x + max_offset < width as i32)
        & (moved_y + max_offset < height as i32);
    let end_row = loop_base + SAMPLE_SIDE;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut staged_row = 0_u32;

    if inside {
        let stride_y = width * 2;
        let mut plane_row = (moved_y as u32) * width + (moved_x as u32);
        loop {
            let mut col = 0_u32;
            loop {
                unroll!(LANE in 0..4 => {
                    let moved = read_unchecked(neighbour, plane_row + (col + LANE) * 2);
                    let staged = read_unchecked(samples, staged_row + col + LANE);
                    let diff = moved - staged;
                    ssd = ffma(diff, diff, ssd);
                });
                col += 4;
                if col >= SAMPLE_SIDE {
                    break;
                }
            }

            plane_row += stride_y;
            staged_row += SAMPLE_SIDE;
            row += 1;
            if row >= end_row {
                break;
            }
        }
    } else {
        let mut row_y = moved_y;
        loop {
            let sample_y = clamp_position(row_y, height);
            let row_base = sample_y * width;
            let mut col = 0_u32;
            loop {
                let sample_x = clamp_position(moved_x + (col as i32) * 2, width);
                let moved = read_unchecked(neighbour, row_base + sample_x);
                let staged = read_unchecked(samples, staged_row + col);
                let diff = moved - staged;
                ssd = ffma(diff, diff, ssd);
                col += 1;
                if col >= SAMPLE_SIDE {
                    break;
                }
            }

            row_y += 2;
            staged_row += SAMPLE_SIDE;
            row += 1;
            if row >= end_row {
                break;
            }
        }
    }

    ssd * 4.0
}

/// Collects unique starts in order and returns their count.
#[inline(always)]
pub(super) fn deduplicate_starts<const STARTS: usize>(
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
        if (START as usize) < STARTS {
            let current_x = read_unchecked(start_x, START);
            let current_y = read_unchecked(start_y, START);
            let mut repeated = false;
            unroll!(EARLIER in 0..3 => {
                if EARLIER < START {
                    let prev_x = read_unchecked(start_x, EARLIER);
                    let prev_y = read_unchecked(start_y, EARLIER);
                    repeated |= (prev_x == current_x) & (prev_y == current_y);
                }
            });
            if !repeated {
                write_unchecked(distinct_x, distinct, current_x);
                write_unchecked(distinct_y, distinct, current_y);
                distinct += 1;
            }
        }
    });

    distinct
}

/// Returns the earliest full-window candidate index for `(cand_x, cand_y)`, or `UNSEARCHED_INDEX`.
#[expect(
    clippy::too_many_arguments,
    reason = "takes start windows, candidate coordinates and window geometry"
)]
#[inline(always)]
pub(super) fn find_window_index(
    distinct: u32,
    distinct_x: &[i32; MAX_STARTS],
    distinct_y: &[i32; MAX_STARTS],
    cand_x: i32,
    cand_y: i32,
    reach: i32,
    full_side: u32,
    full_window: u32,
) -> u32 {
    let mut found_idx = UNSEARCHED_INDEX;
    unroll!(START in 0..4 => {
        if (START < distinct) & (found_idx == UNSEARCHED_INDEX) {
            let wx = read_unchecked(distinct_x, START);
            let wy = read_unchecked(distinct_y, START);
            let ox = cand_x - wx;
            let oy = cand_y - wy;
            if (ox.abs() <= reach) & (oy.abs() <= reach) {
                let col = (ox + reach) as u32;
                let row = (oy + reach) as u32;
                found_idx = START * full_window + row * full_side + col;
            }
        }
    });

    found_idx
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
    below: u32,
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

/// Emits one wide-level `pass_level_search` entry per row, delegating to `search_wide_levels`.
macro_rules! wide_search_entries {
    ($((
        $suffix:ident,
        $block:literal,
        $step:literal,
        $radius:literal,
        $seeded:literal,
        $parented:literal,
        $scale:literal,
        $parent_scale:literal,
        $starts:literal,
        $tile_pixels:literal
    )),* $(,)?) => {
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
                #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] seeds: &[i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
                #[spirv(workgroup)] samples: &mut [f32; SAMPLE_PIXELS],
                #[spirv(workgroup)] tile: &mut [f32; $tile_pixels],
                #[spirv(workgroup)] parent_x: &mut [i32; PARENT_CHOICES],
                #[spirv(workgroup)] parent_y: &mut [i32; PARENT_CHOICES],
                #[spirv(workgroup)] plane_costs: &mut [f32; MAX_PLANES],
                #[spirv(workgroup)] plane_ssds: &mut [f32; MAX_PLANES],
            ) {
                let scratch = super::search_wide_levels::WideScratch {
                    parent_x,
                    parent_y,
                    plane_costs,
                    plane_ssds,
                };
                super::search_wide_levels::pass_level_search_wide::<
                    $block,
                    $step,
                    $radius,
                    $seeded,
                    $parented,
                    $scale,
                    $parent_scale,
                    $starts,
                    $tile_pixels,
                >(
                    block_id,
                    grid,
                    unit,
                    plane_dim,
                    plane_lane,
                    params,
                    centre,
                    neighbour,
                    parent,
                    seeds,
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

/// Exact 1-px coarse search for diagnosing coarse vs level1 accuracy.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_level_search_coarse_exact<const RADIUS: u32, const EXTRA_CANDIDATES: usize>(
    block_id: UVec3,
    grid: UVec3,
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &LevelSearchParams,
    centre: &[f32],
    neighbour: &[f32],
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    samples: &mut [f32; SAMPLE_PIXELS],
    unique_indices: &mut [u32; EXTRA_CANDIDATES],
    unique_count: &mut [u32; 1],
    costs: &mut [f32; MAX_PLANES],
    deviations: &mut [u32; MAX_PLANES],
    indices: &mut [u32; MAX_PLANES],
    ssds: &mut [f32; MAX_PLANES],
) {
    let block_x = block_id.x;
    let block_y = block_id.y;
    let blocks_x = grid.x;
    let width = params.width;
    let height = params.height;
    let origin_x = (block_x * 16) as i32 - 8;
    let origin_y = (block_y * 16) as i32 - 8;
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
        stage_block_and_sum::<32, SAMPLE_PIXELS>(unit, centre, samples, origin_x, origin_y, width, height);
    let quick_v = read_unchecked(guide_stats, STATS_QUICK_V);
    let quick_area = read_unchecked(guide_stats, STATS_QUICK_AREA);
    let penalty = PenaltyInputs {
        v: quick_v * 0.2,
        area: quick_area * 0.05,
        lambda_flat: params.lambda_flat,
        ratio_knee: params.ratio_knee,
        lambda_min: params.lambda_min,
    };
    let weight =
        parallel_deviation_weight::<SAMPLE_PIXELS>(subgroup, local_total, samples, penalty, costs, ssds);
    let camera_start =
        scaled_camera_vector::<16, 4>(camera, params.camera_index, block_x, block_y, width, height);
    let start_x = [camera_start.dx, 0];
    let start_y = [camera_start.dy, 0];
    let search = WindowSearch {
        origin_x,
        origin_y,
        width,
        height,
        loop_base: params.loop_base,
        predictor: camera_start,
        weight,
    };
    let lanes = WinnerLanes {
        costs,
        deviations,
        indices,
        ssds,
    };
    let winner = search_windows::<32, SAMPLE_PIXELS, RADIUS, 2, EXTRA_CANDIDATES>(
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
        let vector = if winner.found { winner.vector } else { camera_start };
        let cost = if winner.found { winner.ssd } else { NO_MATCH_COST };
        let vector_index = block_index * 2;
        write_unchecked(out_vectors, vector_index, vector.dx);
        write_unchecked(out_vectors, vector_index + 1, vector.dy);
        write_unchecked(out_costs, block_index, cost);
    }
}

macro_rules! coarse_exact_entries {
    ($(($suffix:ident, $radius:literal, $extra:literal)),* $(,)?) => {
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
                #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] camera: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] guide_stats: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_vectors: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] out_costs: &mut [f32],
                #[spirv(workgroup)] samples: &mut [f32; SAMPLE_PIXELS],
                #[spirv(workgroup)] unique_indices: &mut [u32; $extra],
                #[spirv(workgroup)] unique_count: &mut [u32; 1],
                #[spirv(workgroup)] costs: &mut [f32; MAX_PLANES],
                #[spirv(workgroup)] deviations: &mut [u32; MAX_PLANES],
                #[spirv(workgroup)] indices: &mut [u32; MAX_PLANES],
                #[spirv(workgroup)] ssds: &mut [f32; MAX_PLANES],
            ) {
                pass_level_search_coarse_exact::<$radius, $extra>(
                    block_id,
                    grid,
                    unit,
                    plane_dim,
                    plane_lane,
                    params,
                    centre,
                    neighbour,
                    camera,
                    guide_stats,
                    out_vectors,
                    out_costs,
                    samples,
                    unique_indices,
                    unique_count,
                    costs,
                    deviations,
                    indices,
                    ssds,
                );
            }
        )*
    };
}

coarse_exact_entries!((coarse, 24, 2401), (coarse_step, 12, 625));

wide_search_entries!(
    (level1, 64, 32, 12, false, true, 1, 4, 3, 1936),
    (level1_seeded, 64, 32, 12, true, true, 1, 4, 4, 1936),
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
