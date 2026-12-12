use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::{
    LevelVector,
    SEARCH_UNITS,
    UNSEARCHED_COST,
    UNSEARCHED_INDEX,
    block_ssd,
    camera_vector,
    clamp_position,
    stage_block,
};
use super::quantile::{QUANTILE_STATE_WORDS, RADIX_BINS, SCAN_SUBGROUPS, linear_quantile};
use super::{STATS_AREA, STATS_QUICK_AREA, STATS_QUICK_V, STATS_V};
use crate::helpers::{
    clamp_fast,
    ffma,
    plane_inclusive_add,
    plane_sum,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    workgroup_atomic_add_u32,
    workgroup_atomic_load_u32,
    workgroup_atomic_store_u32,
    write_unchecked,
};
use crate::sized::sized_entries;

/// The highest lag-1 autocorrelation the grain area uses.
const MAX_RHO: f32 = 0.95;

/// The gate of a block whose footprint leaves the frame.
const OUTSIDE_GATE: f32 = f32::MAX;

/// The highest gate of a block whose footprint stays inside the frame.
const INSIDE_LIMIT: f32 = 1.0e30;

/// The side of one quick search block, which touches its neighbours without overlap.
const QUICK_BLOCK: u32 = 16;

/// The pixels of one quick search block.
const QUICK_PIXELS: usize = (QUICK_BLOCK * QUICK_BLOCK) as usize;

/// How far the quick search looks either side of the camera's motion.
const QUICK_RADIUS: u32 = 3;

/// The side of the quick search's candidate square.
const QUICK_SIDE: u32 = 2 * QUICK_RADIUS + 1;

/// The candidates of one quick search block.
const QUICK_CANDIDATES: u32 = QUICK_SIDE * QUICK_SIDE;

/// `1 / QUICK_PIXELS`, a power of two.
const QUICK_INVERSE_PIXELS: f32 = 1.0 / QUICK_PIXELS as f32;

/// Push constants for [pass_quick_search] and the `pass_residual_stats` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StatsFrameParams {
    /// The guides' width in pixels.
    pub width: u32,
    /// The guides' height in pixels.
    pub height: u32,
    /// The model within the camera models that maps the centre to the neighbour.
    pub camera_index: u32,
}

/// Writes each block's per-pixel grain variance, `mean(diff^2) / 2` of its best match.
///
/// One workgroup of [SEARCH_UNITS] units runs per block of a grid whose 16 px blocks touch without
/// overlapping. The units stride over the candidates 3 px either side of the camera's motion at the
/// block centre, and the lowest SSD wins with ties to the earlier candidate.
#[spirv(compute(threads(128)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_quick_search(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(num_workgroups)] grid: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(push_constant)] params: &StatsFrameParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] camera: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pooled: &[f32],
    #[spirv(workgroup)] samples: &mut [f32; QUICK_PIXELS],
    #[spirv(workgroup)] costs: &mut [f32; SEARCH_UNITS as usize],
    #[spirv(workgroup)] indices: &mut [u32; SEARCH_UNITS as usize],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let block_x = block_id.x;
    let block_y = block_id.y;
    let blocks_x = grid.x;
    let width = params.width;
    let height = params.height;
    let origin_x = (block_x * QUICK_BLOCK) as i32;
    let origin_y = (block_y * QUICK_BLOCK) as i32;

    stage_block::<QUICK_BLOCK, QUICK_PIXELS>(unit, centre, samples, origin_x, origin_y, width, height);

    sync_cube();

    let start = camera_vector::<QUICK_BLOCK>(camera, params.camera_index, block_x, block_y, width, height);
    let reach = QUICK_RADIUS as i32;

    let mut best_cost = UNSEARCHED_COST;
    let mut best_index = UNSEARCHED_INDEX;
    let mut index = unit;
    if index < QUICK_CANDIDATES {
        loop {
            let candidate_x = start.dx + (index % QUICK_SIDE) as i32 - reach;
            let candidate_y = start.dy + (index / QUICK_SIDE) as i32 - reach;
            let moved_x = origin_x + candidate_x;
            let moved_y = origin_y + candidate_y;
            let ssd = block_ssd::<QUICK_BLOCK, QUICK_PIXELS, false>(
                neighbour, samples, moved_x, moved_y, width, height, 0,
            );

            if ssd < best_cost {
                best_cost = ssd;
                best_index = index;
            }

            index += SEARCH_UNITS;

            if index >= QUICK_CANDIDATES {
                break;
            }
        }
    }

    write_unchecked(costs, unit, best_cost);
    write_unchecked(indices, unit, best_index);

    sync_cube();

    unroll!(ROUND in 0..7 => {
        const STRIDE: u32 = SEARCH_UNITS >> (ROUND + 1);

        if unit < STRIDE {
            let partner = unit + STRIDE;
            let partner_cost = read_unchecked(costs, partner);
            let partner_index = read_unchecked(indices, partner);
            let own_cost = read_unchecked(costs, unit);
            let own_index = read_unchecked(indices, unit);
            let cheaper = partner_cost < own_cost;
            let same_cost = partner_cost == own_cost;
            let earlier = partner_index < own_index;

            if cheaper | (same_cost & earlier) {
                write_unchecked(costs, unit, partner_cost);
                write_unchecked(indices, unit, partner_index);
            }
        }

        sync_cube();
    });

    if unit == 0 {
        let block_index = block_y * blocks_x + block_x;
        let lowest = read_unchecked(costs, 0);
        let per_pixel = lowest * QUICK_INVERSE_PIXELS;
        let variance = per_pixel * 0.5;
        write_unchecked(out_values, block_index, variance);
    }
}

/// Writes each block's residual energy and lag-1 autocorrelation, with the residual's mean removed.
///
/// One workgroup of `BLOCK * BLOCK` units runs per block of a grid `STEP` pixels apart, one unit
/// per pixel. The residual is the neighbour's block moved by the block's vector less the centre's
/// block. The vector is the camera's rounded motion at the block centre when `FROM_CAMERA`, and the
/// block's entry in `vectors` otherwise. The autocorrelation is the average over x and y of the
/// mean lag-1 product over the energy, and 0 when the energy is 0. Samples past the guide's edges
/// repeat the edge. `inverse_pairs_bits` holds the bits of `1 / (BLOCK * (BLOCK - 1))`.
///
/// Each block's gate is its energy when the centre block and the moved block both lie inside the
/// frame, and [OUTSIDE_GATE] otherwise.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
fn pass_residual_stats<const BLOCK: u32, const STEP: u32, const FROM_CAMERA: bool, const UNITS: usize>(
    block_id: UVec3,
    grid: UVec3,
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &StatsFrameParams,
    inverse_pairs_bits: u32,
    centre: &[f32],
    neighbour: &[f32],
    camera: &[f32],
    vectors: &[i32],
    out_energies: &mut [f32],
    out_rhos: &mut [f32],
    out_gates: &mut [f32],
    pooled: &[f32],
    centred: &mut [f32; UNITS],
    partial_a: &mut [f32; SCAN_SUBGROUPS],
    partial_b: &mut [f32; SCAN_SUBGROUPS],
    partial_c: &mut [f32; SCAN_SUBGROUPS],
) {
    const {
        assert!(UNITS == (BLOCK * BLOCK) as usize, "one unit per block pixel");
        assert!(BLOCK.is_power_of_two(), "block side is a power of two");
        assert!(
            UNITS <= SCAN_SUBGROUPS * 16,
            "subgroup partial sums fit in SCAN_SUBGROUPS at 16-wide subgroups"
        );
    };

    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let block_x = block_id.x;
    let block_y = block_id.y;
    let blocks_x = grid.x;
    let block_index = block_y * blocks_x + block_x;
    let width = params.width;
    let height = params.height;

    let inverse_pixels = const { 1.0 / UNITS as f32 };
    let inverse_pairs = f32::from_bits(inverse_pairs_bits);
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;

    let vector = if FROM_CAMERA {
        camera_vector::<STEP>(camera, params.camera_index, block_x, block_y, width, height)
    } else {
        let vector_index = block_index * 2;
        LevelVector {
            dx: read_unchecked(vectors, vector_index),
            dy: read_unchecked(vectors, vector_index + 1),
        }
    };

    let pixel_x = unit & (BLOCK - 1);
    let pixel_y = unit >> const { BLOCK.trailing_zeros() };
    let centre_x = clamp_position(origin_x + pixel_x as i32, width);
    let centre_y = clamp_position(origin_y + pixel_y as i32, height);
    let moved_x = clamp_position(origin_x + vector.dx + pixel_x as i32, width);
    let moved_y = clamp_position(origin_y + vector.dy + pixel_y as i32, height);
    let reference = read_unchecked(centre, centre_y * width + centre_x);
    let moved = read_unchecked(neighbour, moved_y * width + moved_x);
    let residual = moved - reference;

    let planes = udiv_unchecked(UNITS as u32, plane_dim).max(1);
    let subgroup = udiv_unchecked(unit, plane_dim);
    let residual_plane = plane_sum(residual);
    if plane_lane == 0 {
        write_unchecked(partial_a, subgroup, residual_plane);
    }

    sync_cube();

    let mut total = 0.0_f32;
    let mut plane_index = 0_u32;
    loop {
        total += read_unchecked(partial_a, plane_index);
        plane_index += 1;

        if plane_index >= planes {
            break;
        }
    }

    let negated = -total;
    let value = ffma(negated, inverse_pixels, residual);
    write_unchecked(centred, unit, value);

    sync_cube();

    let mut right = 0.0_f32;
    if pixel_x + 1 < BLOCK {
        let next = read_unchecked(centred, unit + 1);
        right = value * next;
    }

    let mut below = 0.0_f32;
    if pixel_y + 1 < BLOCK {
        let under = read_unchecked(centred, unit + BLOCK);
        below = value * under;
    }

    let square_plane = plane_sum(value * value);
    let right_plane = plane_sum(right);
    let below_plane = plane_sum(below);
    if plane_lane == 0 {
        write_unchecked(partial_a, subgroup, square_plane);
        write_unchecked(partial_b, subgroup, right_plane);
        write_unchecked(partial_c, subgroup, below_plane);
    }

    sync_cube();

    if unit < plane_dim {
        let active = unit < planes;
        let slot = if active { unit } else { 0 };
        let raw_sq = read_unchecked(partial_a, slot);
        let raw_x = read_unchecked(partial_b, slot);
        let raw_y = read_unchecked(partial_c, slot);
        let sq_part = if active { raw_sq } else { 0.0 };
        let x_part = if active { raw_x } else { 0.0 };
        let y_part = if active { raw_y } else { 0.0 };
        let squared = plane_sum(sq_part);
        let lagged_x = plane_sum(x_part);
        let lagged_y = plane_sum(y_part);

        if unit == 0 {
            let energy = squared * inverse_pixels;
            let mean_x = lagged_x * inverse_pairs;
            let mean_y = lagged_y * inverse_pairs;
            let rho_x = mean_x / energy;
            let rho_y = mean_y / energy;
            let raw_rho = (rho_x + rho_y) * 0.5;
            let rho = if energy > 0.0 { raw_rho } else { 0.0 };

            let side = BLOCK as i32;
            let moved_origin_x = origin_x + vector.dx;
            let moved_origin_y = origin_y + vector.dy;
            let centre_inside = footprint_inside(origin_x, origin_y, side, width, height);
            let moved_inside = footprint_inside(moved_origin_x, moved_origin_y, side, width, height);
            let inside = centre_inside & moved_inside;
            let gate = if inside { energy } else { OUTSIDE_GATE };

            write_unchecked(out_energies, block_index, energy);
            write_unchecked(out_rhos, block_index, rho);
            write_unchecked(out_gates, block_index, gate);
        }
    }
}

/// Whether the `side` square at `(origin_x, origin_y)` lies inside the frame.
#[inline(always)]
fn footprint_inside(origin_x: i32, origin_y: i32, side: i32, width: u32, height: u32) -> bool {
    let fits_x = (origin_x >= 0) & (origin_x + side <= width as i32);
    let fits_y = (origin_y >= 0) & (origin_y + side <= height as i32);

    fits_x & fits_y
}

/// Emits one `pass_residual_stats` entry per `(suffix, block, step, from_camera)` row, with its
/// shared arrays sized to `block * block` units.
macro_rules! residual_entries {
    ($(($suffix:ident, $units:literal, $block:literal, $step:literal, $from_camera:literal)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                pass_residual_stats(
                    #[spirv(workgroup_id)] block_id: UVec3,
                    #[spirv(num_workgroups)] grid: UVec3,
                    #[spirv(local_invocation_index)] unit: u32,
                    #[spirv(subgroup_size)] plane_dim: u32,
                    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                    #[spirv(push_constant)] params: &StatsFrameParams,
                    #[spirv(spec_constant(id = 0))] inverse_pairs_bits: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] camera: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] vectors: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_energies: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_rhos: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] out_gates: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] pooled: &[f32],
                    #[spirv(workgroup)] centred: &mut [f32; $units],
                    #[spirv(workgroup)] partial_a: &mut [f32; SCAN_SUBGROUPS],
                    #[spirv(workgroup)] partial_b: &mut [f32; SCAN_SUBGROUPS],
                    #[spirv(workgroup)] partial_c: &mut [f32; SCAN_SUBGROUPS],
                ),
                [($suffix, $units, $block, $step, $from_camera, $units)],
            );
        )*
    };
}

residual_entries!((area, 64, 8, 8, true), (level3, 256, 16, 8, false));

/// Push constants for the `pass_stats_scope` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StatsScopeParams {
    /// The blocks the gates cover.
    pub count: u32,
}

/// Puts every block in scope when no block's footprint lies inside the frame.
///
/// One workgroup of `UNITS` units counts the gates at most [INSIDE_LIMIT]. When there are none it
/// overwrites `gates` with `energies`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_stats_scope<const UNITS: usize>(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &StatsScopeParams,
    energies: &[f32],
    gates: &mut [f32],
    pooled: &[f32],
    counter: &mut [u32; 1],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let stride = UNITS as u32;
    let count = params.count;
    let last = count.max(1) - 1;
    let first = unit.min(last);
    // SAFETY: the counter holds one word.
    let shared_count = unsafe { counter.index_unchecked_mut(0) };

    if unit == 0 {
        workgroup_atomic_store_u32(shared_count, 0);
    }

    sync_cube();

    let mut gate = read_unchecked(gates, first);
    let mut own = 0_u32;
    let mut index = unit;
    if index < count {
        loop {
            own += u32::from(gate <= INSIDE_LIMIT);
            index += stride;

            if index >= count {
                break;
            }

            gate = read_unchecked(gates, index);
        }
    }

    let subgroup_own = plane_inclusive_add(own);
    if plane_lane + 1 == plane_dim {
        workgroup_atomic_add_u32(shared_count, subgroup_own);
    }

    sync_cube();

    let inside_count = workgroup_atomic_load_u32(shared_count);
    let mut rewrite = unit;
    if (inside_count == 0) & (rewrite < count) {
        let mut energy = read_unchecked(energies, first);
        loop {
            write_unchecked(gates, rewrite, energy);
            rewrite += stride;

            if rewrite >= count {
                break;
            }

            energy = read_unchecked(energies, rewrite);
        }
    }
}

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a shared array"
    )]
    pass_stats_scope(
        #[spirv(local_invocation_index)] unit: u32,
        #[spirv(subgroup_size)] plane_dim: u32,
        #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
        #[spirv(push_constant)] params: &StatsScopeParams,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] energies: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gates: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] pooled: &[f32],
        #[spirv(workgroup)] counter: &mut [u32; 1],
    ),
    [(256, 256, 256), (1024, 1024, 1024)],
);

/// Push constants for the `pass_stats_finish` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StatsFinishParams {
    /// The quick blocks `block_values` covers.
    pub block_count: u32,
    /// The blocks `energies`, `rhos` and `gates` cover.
    pub count: u32,
    /// The quantile of `block_values` that becomes `quick_v`.
    pub quantile: f32,
}

/// Writes one pair's grain stats from the per-block values, in a single workgroup of `UNITS` units.
///
/// The blocks in scope are those whose gate is at most [INSIDE_LIMIT]. The calm half is the blocks
/// in scope whose energy is at or below their median energy. The area is `((1 + rho) / (1 - rho))^2`
/// with `rho` the calm half's median autocorrelation, held between 0 and [MAX_RHO]. When `QUICK` it
/// writes the `quantile` of `block_values` and the area to the quick words. Otherwise it writes half
/// the calm half's median energy and the area to the level-3 words, and never reads
/// `block_values`. Medians and quantiles interpolate linearly between the two nearest ranks.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
#[inline(always)]
fn pass_stats_finish<const UNITS: usize, const QUICK: bool>(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    params: &StatsFinishParams,
    block_values: &[f32],
    energies: &[f32],
    rhos: &[f32],
    gates: &[f32],
    stats: &mut [f32],
    pooled: &[f32],
    low_bins: &mut [u32; RADIX_BINS as usize],
    high_bins: &mut [u32; RADIX_BINS as usize],
    scan_low: &mut [u32; SCAN_SUBGROUPS],
    scan_high: &mut [u32; SCAN_SUBGROUPS],
    state: &mut [u32; QUANTILE_STATE_WORDS],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let block_count = params.block_count;
    let count = params.count;

    let mut quick_v = 0.0_f32;
    if QUICK {
        quick_v = linear_quantile::<UNITS, false>(
            unit,
            plane_dim,
            plane_lane,
            block_values,
            block_values,
            0.0,
            block_count,
            params.quantile,
            low_bins,
            high_bins,
            scan_low,
            scan_high,
            state,
        );
    }

    let threshold = linear_quantile::<UNITS, true>(
        unit,
        plane_dim,
        plane_lane,
        energies,
        gates,
        INSIDE_LIMIT,
        count,
        0.5,
        low_bins,
        high_bins,
        scan_low,
        scan_high,
        state,
    );
    let median_rho = linear_quantile::<UNITS, true>(
        unit, plane_dim, plane_lane, rhos, gates, threshold, count, 0.5, low_bins, high_bins, scan_low,
        scan_high, state,
    );
    let rho = clamp_fast(median_rho, 0.0, MAX_RHO);
    let ratio = (1.0 + rho) / (1.0 - rho);
    let area = ratio * ratio;

    if QUICK {
        if unit == 0 {
            write_unchecked(stats, STATS_QUICK_V, quick_v);
            write_unchecked(stats, STATS_QUICK_AREA, area);
        }
    } else {
        let calm_energy = linear_quantile::<UNITS, true>(
            unit, plane_dim, plane_lane, energies, gates, threshold, count, 0.5, low_bins, high_bins,
            scan_low, scan_high, state,
        );

        if unit == 0 {
            write_unchecked(stats, STATS_V, calm_energy * 0.5);
            write_unchecked(stats, STATS_AREA, area);
        }
    }
}

/// Emits one `pass_stats_finish` entry per `(suffix, units, quick)` row.
macro_rules! finish_entries {
    ($(($suffix:ident, $units:literal, $quick:literal)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin or a shared array"
                )]
                pass_stats_finish(
                    #[spirv(local_invocation_index)] unit: u32,
                    #[spirv(subgroup_size)] plane_dim: u32,
                    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
                    #[spirv(push_constant)] params: &StatsFinishParams,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] block_values: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] energies: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rhos: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gates: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] stats: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] pooled: &[f32],
                    #[spirv(workgroup)] low_bins: &mut [u32; RADIX_BINS as usize],
                    #[spirv(workgroup)] high_bins: &mut [u32; RADIX_BINS as usize],
                    #[spirv(workgroup)] scan_low: &mut [u32; SCAN_SUBGROUPS],
                    #[spirv(workgroup)] scan_high: &mut [u32; SCAN_SUBGROUPS],
                    #[spirv(workgroup)] state: &mut [u32; QUANTILE_STATE_WORDS],
                ),
                [($suffix, $units, $units, $quick)],
            );
        )*
    };
}

finish_entries!(
    (quick_256, 256, true),
    (quick_1024, 1024, true),
    (level3_256, 256, false),
    (level3_1024, 1024, false),
);
