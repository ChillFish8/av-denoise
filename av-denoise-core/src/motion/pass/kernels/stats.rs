use cubecl::prelude::*;

use super::quantile::{RADIX_BINS, count_at_or_below, linear_quantile};
use super::search::{
    LevelVector,
    SEARCH_UNITS,
    STATS_QUICK_AREA,
    STATS_QUICK_V,
    block_ssd,
    camera_vector,
    clamp_position,
    stage_block,
};

/// The [PAIR_STATS_WORDS](crate::motion::pass::ring::PAIR_STATS_WORDS) word holding the level-3 `v`.
pub const STATS_V: u32 = 2;

/// The [PAIR_STATS_WORDS](crate::motion::pass::ring::PAIR_STATS_WORDS) word holding the level-3 `area`.
pub const STATS_AREA: u32 = 3;

/// The highest lag-1 autocorrelation the grain area uses.
pub const MAX_RHO: f32 = 0.95;

/// The gate of a block whose footprint leaves the frame.
pub const OUTSIDE_GATE: f32 = f32::MAX;

/// The highest gate of a block whose footprint stays inside the frame.
pub const INSIDE_LIMIT: f32 = 1.0e30;

/// Halving rounds that reduce [SEARCH_UNITS] partial winners to one.
const QUICK_ROUNDS: u32 = SEARCH_UNITS.trailing_zeros();

/// Writes each block's per-pixel grain variance, `mean(diff^2) / 2` of its best match.
///
/// One cube of [SEARCH_UNITS] units runs per block of a grid whose blocks touch without
/// overlapping. The units stride over the candidates `radius` pixels either side of the camera's
/// motion at the block centre, and the lowest SSD wins with ties to the earlier candidate.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the search binds both guides, the camera and the block shape"
)]
pub fn pass_quick_search(
    centre: &[f32],
    neighbour: &[f32],
    camera: &[f32],
    out_values: &mut [f32],
    width: u32,
    height: u32,
    camera_index: u32,
    #[comptime] block: u32,
    #[comptime] radius: u32,
) {
    let block_x = CUBE_POS_X;
    let block_y = CUBE_POS_Y;
    let blocks_x = CUBE_COUNT_X;
    let unit = UNIT_POS_X;

    let block_pixels = comptime!(block * block);
    let inverse_pixels = comptime!(1.0f32 / (block * block) as f32);
    let origin_x = (block_x * block) as i32;
    let origin_y = (block_y * block) as i32;

    let mut samples = Shared::<[f32]>::new_slice(block_pixels as usize);
    stage_block(centre, &mut samples, origin_x, origin_y, width, height, block);

    sync_cube();

    let start = camera_vector(camera, camera_index, block_x, block_y, width, height, block);
    let side = comptime!(2 * radius + 1);
    let candidates = comptime!(side * side);
    let reach = comptime!(radius as i32);

    // Huge starts rather than constants, which cubecl's macro does not lift into variables.
    let mut best_cost = 1.0e30f32;
    let mut best_index = 0xFFFF_FFFFu32;
    let mut index = unit;

    while index < candidates {
        let candidate_x = start.dx + (index % side) as i32 - reach;
        let candidate_y = start.dy + (index / side) as i32 - reach;
        let moved_x = origin_x + candidate_x;
        let moved_y = origin_y + candidate_y;
        let ssd = block_ssd(neighbour, &samples, moved_x, moved_y, width, height, block);

        if ssd < best_cost {
            best_cost = ssd;
            best_index = index;
        }

        index += SEARCH_UNITS;
    }

    let mut costs = Shared::<[f32]>::new_slice(SEARCH_UNITS as usize);
    let mut indices = Shared::<[u32]>::new_slice(SEARCH_UNITS as usize);
    let slot = unit as usize;
    costs[slot] = best_cost;
    indices[slot] = best_index;

    sync_cube();

    #[unroll]
    for round in 0..QUICK_ROUNDS {
        let stride = comptime!(SEARCH_UNITS >> (round + 1));
        if unit < stride {
            let partner = slot + stride as usize;
            let partner_cost = costs[partner];
            let partner_index = indices[partner];
            let cheaper = partner_cost < costs[slot];
            let same_cost = partner_cost == costs[slot];
            let earlier = partner_index < indices[slot];

            if cheaper || (same_cost && earlier) {
                costs[slot] = partner_cost;
                indices[slot] = partner_index;
            }
        }

        sync_cube();
    }

    if unit == 0 {
        let block_index = block_y * blocks_x + block_x;
        out_values[block_index as usize] = costs[0] * inverse_pixels * 0.5f32;
    }
}

/// Writes each block's residual energy and lag-1 autocorrelation, with the residual's mean removed.
///
/// One cube of `block * block` units runs per block of the grid, one unit per pixel. The residual
/// is the neighbour's block moved by the block's vector less the centre's block. The vector is the
/// camera's rounded motion at the block centre when `from_camera`, and the block's entry in
/// `vectors` otherwise. The autocorrelation is the average over x and y of the mean lag-1 product
/// over the energy, and 0 when the energy is 0. Samples past the guide's edges repeat the edge.
///
/// Each block's gate is its energy when the centre block and the moved block both lie inside the
/// frame, and [OUTSIDE_GATE] otherwise.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the kernel binds both guides, both vector sources and the block shape"
)]
pub fn pass_residual_stats(
    centre: &[f32],
    neighbour: &[f32],
    camera: &[f32],
    vectors: &[i32],
    out_energies: &mut [f32],
    out_rhos: &mut [f32],
    out_gates: &mut [f32],
    width: u32,
    height: u32,
    camera_index: u32,
    #[comptime] block: u32,
    #[comptime] step: u32,
    #[comptime] from_camera: bool,
) {
    let block_x = CUBE_POS_X;
    let block_y = CUBE_POS_Y;
    let blocks_x = CUBE_COUNT_X;
    let unit = UNIT_POS_X;
    let block_index = block_y * blocks_x + block_x;

    let units = comptime!(block * block);
    let rounds = comptime!((block * block).trailing_zeros());
    let inverse_pixels = comptime!(1.0f32 / (block * block) as f32);
    let inverse_pairs = comptime!(1.0f32 / (block * (block - 1)) as f32);
    let margin = comptime!(((block - step) / 2) as i32);
    let origin_x = (block_x * step) as i32 - margin;
    let origin_y = (block_y * step) as i32 - margin;

    let vector = if from_camera {
        camera_vector(camera, camera_index, block_x, block_y, width, height, step)
    } else {
        let vector_index = (block_index * 2) as usize;

        LevelVector {
            dx: vectors[vector_index],
            dy: vectors[vector_index + 1],
        }
    };

    let pixel_x = unit % block;
    let pixel_y = unit / block;
    let centre_x = clamp_position(origin_x + pixel_x as i32, width);
    let centre_y = clamp_position(origin_y + pixel_y as i32, height);
    let moved_x = clamp_position(origin_x + vector.dx + pixel_x as i32, width);
    let moved_y = clamp_position(origin_y + vector.dy + pixel_y as i32, height);
    let reference = centre[(centre_y * width + centre_x) as usize];
    let moved = neighbour[(moved_y * width + moved_x) as usize];
    let residual = moved - reference;

    let slot = unit as usize;
    let mut sums = Shared::<[f32]>::new_slice(units as usize);
    let mut centred = Shared::<[f32]>::new_slice(units as usize);
    let mut squares = Shared::<[f32]>::new_slice(units as usize);
    let mut along_x = Shared::<[f32]>::new_slice(units as usize);
    let mut along_y = Shared::<[f32]>::new_slice(units as usize);
    sums[slot] = residual;

    sync_cube();

    #[unroll]
    for round in 0..rounds {
        let stride = comptime!(units >> (round + 1));
        if unit < stride {
            sums[slot] += sums[slot + stride as usize];
        }

        sync_cube();
    }

    let mean = sums[0] * inverse_pixels;
    let value = residual - mean;
    centred[slot] = value;

    sync_cube();

    let mut right = 0.0f32;
    if pixel_x + 1 < block {
        right = value * centred[slot + 1];
    }

    let mut below = 0.0f32;
    if pixel_y + 1 < block {
        below = value * centred[slot + block as usize];
    }

    squares[slot] = value * value;
    along_x[slot] = right;
    along_y[slot] = below;

    sync_cube();

    #[unroll]
    for round in 0..rounds {
        let stride = comptime!(units >> (round + 1));
        if unit < stride {
            let partner = slot + stride as usize;
            squares[slot] += squares[partner];
            along_x[slot] += along_x[partner];
            along_y[slot] += along_y[partner];
        }

        sync_cube();
    }

    if unit == 0 {
        let energy = squares[0] * inverse_pixels;
        let mean_x = along_x[0] * inverse_pairs;
        let mean_y = along_y[0] * inverse_pairs;
        let raw_rho = (mean_x / energy + mean_y / energy) * 0.5f32;
        let rho = select(energy > 0.0f32, raw_rho, 0.0f32);

        let side = block as i32;
        let moved_origin_x = origin_x + vector.dx;
        let moved_origin_y = origin_y + vector.dy;
        let centre_inside = footprint_inside(origin_x, origin_y, side, width, height);
        let moved_inside = footprint_inside(moved_origin_x, moved_origin_y, side, width, height);
        let inside = centre_inside && moved_inside;
        let gate = select(inside, energy, OUTSIDE_GATE);

        out_energies[block_index as usize] = energy;
        out_rhos[block_index as usize] = rho;
        out_gates[block_index as usize] = gate;
    }
}

/// Whether the `side` square at `(origin_x, origin_y)` lies inside the frame.
#[cube]
fn footprint_inside(origin_x: i32, origin_y: i32, side: i32, width: u32, height: u32) -> bool {
    let fits_x = origin_x >= 0 && origin_x + side <= width as i32;
    let fits_y = origin_y >= 0 && origin_y + side <= height as i32;

    fits_x && fits_y
}

/// Puts every block in scope when no block's footprint lies inside the frame.
///
/// One cube of `units` units counts the gates at most [INSIDE_LIMIT]. When there are none it
/// overwrites `gates` with `energies`.
#[cube(launch_unchecked)]
pub fn pass_stats_scope(energies: &[f32], gates: &mut [f32], count: u32, #[comptime] units: u32) {
    let unit = UNIT_POS_X;
    let counter = Shared::<[Atomic<u32>]>::new_slice(1usize);

    if unit == 0 {
        counter[0].store(0u32);
    }

    sync_cube();

    let mut own = 0u32;
    let mut index = unit;
    while index < count {
        own += select(gates[index as usize] <= INSIDE_LIMIT, 1u32, 0u32);
        index += units;
    }

    counter[0].fetch_add(own);

    sync_cube();

    let inside_count = counter[0].load();

    if inside_count == 0 {
        let mut rewrite = unit;
        while rewrite < count {
            gates[rewrite as usize] = energies[rewrite as usize];
            rewrite += units;
        }
    }
}

/// Writes one pair's grain stats from the per-block values, in a single cube of `units` units.
///
/// The blocks in scope are those whose gate is at most [INSIDE_LIMIT]. The calm half is the
/// blocks in scope whose energy is at or below their median energy. The area is
/// `((1 + rho) / (1 - rho))^2` with `rho` the calm half's median autocorrelation, held between 0
/// and [MAX_RHO]. When `quick` it writes the `quantile` of `block_values` and the area to the
/// quick words. Otherwise it writes half the calm half's median energy and the area to the
/// level-3 words. Medians and quantiles interpolate linearly between the two nearest ranks.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the kernel binds every per-block array and its count"
)]
pub fn pass_stats_finish(
    block_values: &[f32],
    block_count: u32,
    energies: &[f32],
    rhos: &[f32],
    gates: &[f32],
    count: u32,
    quantile: f32,
    stats: &mut [f32],
    #[comptime] units: u32,
    #[comptime] quick: bool,
) {
    let unit = UNIT_POS_X;
    let low_bins = Shared::<[Atomic<u32>]>::new_slice(RADIX_BINS as usize);
    let high_bins = Shared::<[Atomic<u32>]>::new_slice(RADIX_BINS as usize);
    let mut scan = Shared::<[u32]>::new_slice(units as usize);
    let mut state = Shared::<[u32]>::new_slice(4usize);

    let mut quick_v = 0.0f32;
    if quick {
        quick_v = linear_quantile(
            block_values,
            block_values,
            0.0f32,
            block_count,
            block_count,
            quantile,
            &low_bins,
            &high_bins,
            &mut scan,
            &mut state,
            units,
            false,
        );
    }

    let scope_count = count_at_or_below(gates, count, INSIDE_LIMIT, &low_bins, units);
    let threshold = linear_quantile(
        energies,
        gates,
        INSIDE_LIMIT,
        count,
        scope_count,
        0.5f32,
        &low_bins,
        &high_bins,
        &mut scan,
        &mut state,
        units,
        true,
    );
    let calm_blocks = count_at_or_below(gates, count, threshold, &low_bins, units);
    let median_rho = linear_quantile(
        rhos,
        gates,
        threshold,
        count,
        calm_blocks,
        0.5f32,
        &low_bins,
        &high_bins,
        &mut scan,
        &mut state,
        units,
        true,
    );
    let rho = f32::clamp(median_rho, 0.0f32, MAX_RHO);
    let ratio = (1.0f32 + rho) / (1.0f32 - rho);
    let area = ratio * ratio;

    if quick {
        if unit == 0 {
            stats[STATS_QUICK_V as usize] = quick_v;
            stats[STATS_QUICK_AREA as usize] = area;
        }
    } else {
        let calm_energy = linear_quantile(
            energies,
            gates,
            threshold,
            count,
            calm_blocks,
            0.5f32,
            &low_bins,
            &high_bins,
            &mut scan,
            &mut state,
            units,
            true,
        );

        if unit == 0 {
            stats[STATS_V as usize] = calm_energy * 0.5f32;
            stats[STATS_AREA as usize] = area;
        }
    }
}
