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
use super::quantile::{
    DIGIT_MASK,
    NO_DIGIT,
    RADIX_BINS,
    RADIX_BITS,
    SCAN_SUBGROUPS,
    add_to_bin,
    interpolate_keys,
    resolve_stream_pass,
    wave_increment_bin,
};
use super::{STATS_AREA, STATS_QUICK_AREA, STATS_QUICK_V, STATS_V};
use crate::helpers::{
    atomic_add_relaxed_u32,
    clamp_fast,
    ffma,
    plane_ballot,
    plane_ballot_count,
    plane_ballot_exclusive_count,
    plane_inclusive_add,
    plane_min_u32,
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
use crate::noise::select::order_key;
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

/// Threads in one `pass_stats_hist` workgroup.
const HIST_UNITS: u32 = 256;

/// Word offset of the gated energy pass-0 histogram inside `hist`.
const HIST_GATED_OFFSET: u32 = 1;

/// Word offset of the ungated energy pass-0 histogram inside `hist`.
const HIST_UNGATED_OFFSET: u32 = 1 + RADIX_BINS;

/// Word offset of the quick block values pass-0 histogram inside `hist`.
const HIST_VALUES_OFFSET: u32 = 1 + 2 * RADIX_BINS;

/// Bit shift isolating the pass-0 radix digit of a 32-bit order key.
const PASS0_SHIFT: u32 = 24;

/// Push constants for [pass_stats_hist].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StatsHistParams {
    /// The quick blocks `block_values` covers.
    pub block_count: u32,
    /// The blocks `energies` and `gates` cover.
    pub count: u32,
    /// Non-zero when `block_values` is also histogrammed.
    pub quick: u32,
}

/// Builds the pass-0 histograms and inside-frame block count across workgroups.
///
/// Each workgroup accumulates local histograms in workgroup memory and flushes non-zero bins once
/// into `hist` using relaxed device-scope atomics.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_stats_hist(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(num_workgroups)] grid: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &StatsHistParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] block_values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] energies: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gates: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] pooled: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] hist: &mut [u32],
    #[spirv(workgroup)] gated_bins: &mut [u32; RADIX_BINS as usize],
    #[spirv(workgroup)] ungated_bins: &mut [u32; RADIX_BINS as usize],
    #[spirv(workgroup)] value_bins: &mut [u32; RADIX_BINS as usize],
    #[spirv(workgroup)] inside_counter: &mut [u32; 1],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let is_quick = params.quick != 0;
    // SAFETY: `HIST_UNITS == RADIX_BINS`, so `unit` indexes a bin.
    let gated_slot = unsafe { gated_bins.index_unchecked_mut(unit as usize) };
    workgroup_atomic_store_u32(gated_slot, 0);
    // SAFETY: as above.
    let ungated_slot = unsafe { ungated_bins.index_unchecked_mut(unit as usize) };
    workgroup_atomic_store_u32(ungated_slot, 0);

    if is_quick {
        // SAFETY: as above.
        let value_slot = unsafe { value_bins.index_unchecked_mut(unit as usize) };
        workgroup_atomic_store_u32(value_slot, 0);
    }

    if unit == 0 {
        // SAFETY: the counter holds one word.
        let counter = unsafe { inside_counter.index_unchecked_mut(0) };
        workgroup_atomic_store_u32(counter, 0);
    }

    sync_cube();

    let count = params.count;
    let total_threads = grid.x * HIST_UNITS;
    let lane_base = group_id.x * HIST_UNITS + unit;
    let rounds = count.div_ceil(total_threads);
    let mut own_inside = 0_u32;

    if rounds > 0 {
        let mut round = 0_u32;
        loop {
            let index = round * total_threads + lane_base;
            let in_range = index < count;
            let safe_index = if in_range { index } else { 0 };
            let energy = read_unchecked(energies, safe_index);
            let gate = read_unchecked(gates, safe_index);
            let inside = in_range & (gate <= INSIDE_LIMIT);
            own_inside += u32::from(inside);

            let key = order_key(energy);
            let digit = key >> PASS0_SHIFT;
            let mut pending = in_range;
            loop {
                let candidate = if pending { digit } else { NO_DIGIT };
                let target = plane_min_u32(candidate);
                if target == NO_DIGIT {
                    break;
                }

                let matches = pending & (digit == target);
                let ungated_mask = plane_ballot(matches);
                let gated_mask = plane_ballot(matches & inside);
                let leader = plane_ballot_exclusive_count(ungated_mask) == 0;
                if matches & leader {
                    let ungated_total = plane_ballot_count(ungated_mask);
                    add_to_bin(ungated_bins, target, ungated_total);
                    let gated_total = plane_ballot_count(gated_mask);
                    if gated_total > 0 {
                        add_to_bin(gated_bins, target, gated_total);
                    }
                }

                pending &= !matches;
            }

            round += 1;

            if round >= rounds {
                break;
            }
        }
    }

    if is_quick {
        let block_count = params.block_count;
        let value_rounds = block_count.div_ceil(total_threads);
        if value_rounds > 0 {
            let mut round = 0_u32;
            loop {
                let index = round * total_threads + lane_base;
                let in_range = index < block_count;
                let safe_index = if in_range { index } else { 0 };
                let value = read_unchecked(block_values, safe_index);
                let key = order_key(value);
                let digit = key >> PASS0_SHIFT;
                let mut pending = in_range;
                loop {
                    let candidate = if pending { digit } else { NO_DIGIT };
                    let target = plane_min_u32(candidate);
                    if target == NO_DIGIT {
                        break;
                    }

                    let matches = pending & (digit == target);
                    let mask = plane_ballot(matches);
                    let leader = plane_ballot_exclusive_count(mask) == 0;
                    if matches & leader {
                        let total = plane_ballot_count(mask);
                        add_to_bin(value_bins, target, total);
                    }

                    pending &= !matches;
                }

                round += 1;

                if round >= value_rounds {
                    break;
                }
            }
        }
    }

    let subgroup_inside = plane_inclusive_add(own_inside);
    if plane_lane + 1 == plane_dim {
        // SAFETY: the counter holds one word.
        let counter = unsafe { inside_counter.index_unchecked_mut(0) };
        workgroup_atomic_add_u32(counter, subgroup_inside);
    }

    sync_cube();

    if unit == 0 {
        // SAFETY: the counter holds one word.
        let counter = unsafe { inside_counter.index_unchecked(0) };
        let wg_inside = workgroup_atomic_load_u32(counter);
        if wg_inside > 0 {
            // SAFETY: `hist[0]` holds `inside_count`.
            let dst = unsafe { hist.index_unchecked_mut(0) };
            atomic_add_relaxed_u32(dst, wg_inside);
        }
    }

    // SAFETY: `unit < RADIX_BINS`.
    let gated_bin = unsafe { gated_bins.index_unchecked(unit as usize) };
    let gated_count = workgroup_atomic_load_u32(gated_bin);
    if gated_count > 0 {
        let dst_index = (HIST_GATED_OFFSET + unit) as usize;
        // SAFETY: `hist` holds 769 words.
        let dst = unsafe { hist.index_unchecked_mut(dst_index) };
        atomic_add_relaxed_u32(dst, gated_count);
    }

    // SAFETY: `unit < RADIX_BINS`.
    let ungated_bin = unsafe { ungated_bins.index_unchecked(unit as usize) };
    let ungated_count = workgroup_atomic_load_u32(ungated_bin);
    if ungated_count > 0 {
        let dst_index = (HIST_UNGATED_OFFSET + unit) as usize;
        // SAFETY: `hist` holds 769 words.
        let dst = unsafe { hist.index_unchecked_mut(dst_index) };
        atomic_add_relaxed_u32(dst, ungated_count);
    }

    if is_quick {
        // SAFETY: `unit < RADIX_BINS`.
        let value_bin = unsafe { value_bins.index_unchecked(unit as usize) };
        let value_count = workgroup_atomic_load_u32(value_bin);
        if value_count > 0 {
            let dst_index = (HIST_VALUES_OFFSET + unit) as usize;
            // SAFETY: `hist` holds 769 words.
            let dst = unsafe { hist.index_unchecked_mut(dst_index) };
            atomic_add_relaxed_u32(dst, value_count);
        }
    }
}

/// Push constants for [pass_stats_radix_hist].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StatsRadixParams {
    /// The quick blocks `block_values` covers.
    pub block_count: u32,
    /// The blocks `energies`, `rhos` and `gates` cover.
    pub count: u32,
    /// Stage index in `1..=3` for phase 1 and `4..=7` for phase 2.
    pub stage: u32,
    /// Non-zero for the quick estimate, zero for level-3 stats.
    pub quick: u32,
}

/// Flushes one workgroup histogram bin to `finish_hist` at `offset + unit` when non-zero.
#[inline(always)]
fn flush_hist_bin(bins: &[u32; RADIX_BINS as usize], finish_hist: &mut [u32], offset: u32, unit: u32) {
    // SAFETY: `unit < RADIX_BINS`.
    let slot = unsafe { bins.index_unchecked(unit as usize) };
    let count = workgroup_atomic_load_u32(slot);
    if count > 0 {
        let dst_index = (offset + unit) as usize;
        // SAFETY: `finish_hist` holds four 256-bin histograms.
        let dst = unsafe { finish_hist.index_unchecked_mut(dst_index) };
        atomic_add_relaxed_u32(dst, count);
    }
}

/// Builds multi-workgroup radix histograms for one stage of `pass_stats_finish`.
///
/// Phase 1 (`stage` 1..=3) histograms `threshold` (and `quick_v` when `quick` is non-zero). Phase
/// 2 (`stage` 4..=7) histograms `median_rho` (and `calm_energy` when `quick` is zero) over blocks
/// with `gate <= threshold`.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_stats_radix_hist(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(num_workgroups)] grid: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(push_constant)] params: &StatsRadixParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] block_values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] energies: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rhos: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] gates: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pooled: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] finish_state: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] finish_hist: &mut [u32],
    #[spirv(workgroup)] low_bins_a: &mut [u32; RADIX_BINS as usize],
    #[spirv(workgroup)] high_bins_a: &mut [u32; RADIX_BINS as usize],
    #[spirv(workgroup)] low_bins_b: &mut [u32; RADIX_BINS as usize],
    #[spirv(workgroup)] high_bins_b: &mut [u32; RADIX_BINS as usize],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let phase2 = params.stage >= 4;
    let pass = if phase2 { params.stage - 4 } else { params.stage };
    let first = pass == 0;
    let shift = 32 - RADIX_BITS * (pass + 1);
    let mask_shift = if first { 0 } else { shift + RADIX_BITS };
    let high_mask = if first { 0 } else { u32::MAX << mask_shift };
    let is_quick = params.quick != 0;
    let has_b = if phase2 { !is_quick } else { is_quick };
    let all_outside = read_unchecked(finish_state, 12) != 0;

    let low_prefix_a = if first { 0 } else { read_unchecked(finish_state, 0) };
    let high_prefix_a = if first { 0 } else { read_unchecked(finish_state, 2) };
    let same_prefix_a = first || (low_prefix_a == high_prefix_a);

    let low_prefix_b = if first { 0 } else { read_unchecked(finish_state, 5) };
    let high_prefix_b = if first { 0 } else { read_unchecked(finish_state, 7) };
    let same_prefix_b = first || (low_prefix_b == high_prefix_b);

    // SAFETY: `HIST_UNITS == RADIX_BINS`, so `unit` indexes a bin.
    let slot_la = unsafe { low_bins_a.index_unchecked_mut(unit as usize) };
    workgroup_atomic_store_u32(slot_la, 0);
    if !same_prefix_a {
        // SAFETY: as above.
        let slot_ha = unsafe { high_bins_a.index_unchecked_mut(unit as usize) };
        workgroup_atomic_store_u32(slot_ha, 0);
    }

    if has_b {
        // SAFETY: as above.
        let slot_lb = unsafe { low_bins_b.index_unchecked_mut(unit as usize) };
        workgroup_atomic_store_u32(slot_lb, 0);
        if !same_prefix_b {
            // SAFETY: as above.
            let slot_hb = unsafe { high_bins_b.index_unchecked_mut(unit as usize) };
            workgroup_atomic_store_u32(slot_hb, 0);
        }
    }

    sync_cube();

    let count = params.count;
    let total_threads = grid.x * HIST_UNITS;
    let lane_base = group_id.x * HIST_UNITS + unit;
    let rounds = count.div_ceil(total_threads);

    if !phase2 {
        if rounds > 0 {
            let mut round = 0_u32;
            loop {
                let index = round * total_threads + lane_base;
                let in_range = index < count;
                let safe_index = if in_range { index } else { 0 };
                let gate = if all_outside {
                    read_unchecked(energies, safe_index)
                } else {
                    read_unchecked(gates, safe_index)
                };
                let included = in_range & (all_outside | (gate <= INSIDE_LIMIT));
                let key = order_key(gate);
                let digit = (key >> shift) & DIGIT_MASK;
                let high_bits = key & high_mask;

                wave_increment_bin(low_bins_a, included & (high_bits == low_prefix_a), digit);
                if !same_prefix_a {
                    wave_increment_bin(high_bins_a, included & (high_bits == high_prefix_a), digit);
                }

                round += 1;

                if round >= rounds {
                    break;
                }
            }
        }

        if has_b {
            let block_count = params.block_count;
            let value_rounds = block_count.div_ceil(total_threads);
            if value_rounds > 0 {
                let mut round = 0_u32;
                loop {
                    let index = round * total_threads + lane_base;
                    let in_range = index < block_count;
                    let safe_index = if in_range { index } else { 0 };
                    let value = read_unchecked(block_values, safe_index);
                    let key = order_key(value);
                    let digit = (key >> shift) & DIGIT_MASK;
                    let high_bits = key & high_mask;

                    wave_increment_bin(low_bins_b, in_range & (high_bits == low_prefix_b), digit);
                    if !same_prefix_b {
                        wave_increment_bin(high_bins_b, in_range & (high_bits == high_prefix_b), digit);
                    }

                    round += 1;

                    if round >= value_rounds {
                        break;
                    }
                }
            }
        }
    } else {
        let threshold_bits = read_unchecked(finish_state, 10);
        let threshold = f32::from_bits(threshold_bits);

        if rounds > 0 {
            let mut round = 0_u32;
            loop {
                let index = round * total_threads + lane_base;
                let in_range = index < count;
                let safe_index = if in_range { index } else { 0 };
                let gate = if all_outside {
                    read_unchecked(energies, safe_index)
                } else {
                    read_unchecked(gates, safe_index)
                };
                let rho = read_unchecked(rhos, safe_index);
                let included = in_range & (gate <= threshold);

                let key_a = order_key(rho);
                let digit_a = (key_a >> shift) & DIGIT_MASK;
                let high_bits_a = key_a & high_mask;
                let match_la = included & (first | (high_bits_a == low_prefix_a));
                wave_increment_bin(low_bins_a, match_la, digit_a);
                if !same_prefix_a {
                    let match_ha = included & (high_bits_a == high_prefix_a);
                    wave_increment_bin(high_bins_a, match_ha, digit_a);
                }

                if has_b {
                    let key_b = order_key(gate);
                    let digit_b = (key_b >> shift) & DIGIT_MASK;
                    let high_bits_b = key_b & high_mask;
                    let match_lb = included & (first | (high_bits_b == low_prefix_b));
                    wave_increment_bin(low_bins_b, match_lb, digit_b);
                    if !same_prefix_b {
                        let match_hb = included & (high_bits_b == high_prefix_b);
                        wave_increment_bin(high_bins_b, match_hb, digit_b);
                    }
                }

                round += 1;

                if round >= rounds {
                    break;
                }
            }
        }
    }

    sync_cube();

    flush_hist_bin(low_bins_a, finish_hist, 0, unit);
    if !same_prefix_a {
        flush_hist_bin(high_bins_a, finish_hist, RADIX_BINS, unit);
    }

    if has_b {
        flush_hist_bin(low_bins_b, finish_hist, 2 * RADIX_BINS, unit);
        if !same_prefix_b {
            flush_hist_bin(high_bins_b, finish_hist, 3 * RADIX_BINS, unit);
        }
    }
}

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
    /// Stage index in `0..=3` for phase 1 and `4..=7` for phase 2.
    pub stage: u32,
}

/// Resolves one radix stage from the global histograms and writes the final pair stats on stage 7.
///
/// Reads `hist` with plain non-atomic loads on stage 0 and never mutates it. Clears `finish_hist`
/// after every stage before stage 7 so the next multi-workgroup histogram starts from zero.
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
    hist: &[u32],
    finish_hist: &mut [u32],
    finish_state: &mut [u32],
    stats: &mut [f32],
    pooled: &[f32],
    scan_low: &mut [u32; SCAN_SUBGROUPS],
    scan_high: &mut [u32; SCAN_SUBGROUPS],
    shared_total: &mut [u32; 1],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        return;
    }

    let stage = params.stage;
    let phase2 = stage >= 4;
    let pass = if phase2 { stage - 4 } else { stage };
    let first = pass == 0;
    let shift = 32 - RADIX_BITS * (pass + 1);

    if stage == 0 {
        let inside_count = read_unchecked(hist, 0);
        let all_outside = inside_count == 0;
        let energy_offset = if all_outside {
            HIST_UNGATED_OFFSET
        } else {
            HIST_GATED_OFFSET
        };

        if unit == 0 {
            let outside_flag = u32::from(all_outside);
            write_unchecked(finish_state, 12, outside_flag);
        }

        resolve_stream_pass(
            unit,
            plane_dim,
            plane_lane,
            true,
            shift,
            0.5,
            hist,
            energy_offset,
            energy_offset,
            finish_state,
            0,
            scan_low,
            scan_high,
            shared_total,
        );

        if QUICK {
            resolve_stream_pass(
                unit,
                plane_dim,
                plane_lane,
                true,
                shift,
                params.quantile,
                hist,
                HIST_VALUES_OFFSET,
                HIST_VALUES_OFFSET,
                finish_state,
                5,
                scan_low,
                scan_high,
                shared_total,
            );
        }
    } else {
        resolve_stream_pass(
            unit,
            plane_dim,
            plane_lane,
            first,
            shift,
            0.5,
            finish_hist,
            0,
            RADIX_BINS,
            finish_state,
            0,
            scan_low,
            scan_high,
            shared_total,
        );

        let has_b = if phase2 { !QUICK } else { QUICK };
        if has_b {
            resolve_stream_pass(
                unit,
                plane_dim,
                plane_lane,
                first,
                shift,
                0.5,
                finish_hist,
                2 * RADIX_BINS,
                3 * RADIX_BINS,
                finish_state,
                5,
                scan_low,
                scan_high,
                shared_total,
            );
        }
    }

    if (stage < 7) & (unit < RADIX_BINS) {
        write_unchecked(finish_hist, unit, 0);
        write_unchecked(finish_hist, unit + RADIX_BINS, 0);
        write_unchecked(finish_hist, unit + 2 * RADIX_BINS, 0);
        write_unchecked(finish_hist, unit + 3 * RADIX_BINS, 0);
    }

    if (stage == 3) & (unit == 0) {
        let low_key = read_unchecked(finish_state, 0);
        let high_key = read_unchecked(finish_state, 2);
        let frac_bits = read_unchecked(finish_state, 4);
        let fraction = f32::from_bits(frac_bits);
        let threshold = interpolate_keys(low_key, high_key, fraction);
        let threshold_bits = threshold.to_bits();
        write_unchecked(finish_state, 10, threshold_bits);

        if QUICK {
            let low_v = read_unchecked(finish_state, 5);
            let high_v = read_unchecked(finish_state, 7);
            let v_frac_bits = read_unchecked(finish_state, 9);
            let v_fraction = f32::from_bits(v_frac_bits);
            let quick_v = interpolate_keys(low_v, high_v, v_fraction);
            let quick_v_bits = quick_v.to_bits();
            write_unchecked(finish_state, 11, quick_v_bits);
        }
    }

    if (stage == 7) & (unit == 0) {
        let low_rho = read_unchecked(finish_state, 0);
        let high_rho = read_unchecked(finish_state, 2);
        let rho_frac_bits = read_unchecked(finish_state, 4);
        let rho_fraction = f32::from_bits(rho_frac_bits);
        let median_rho = interpolate_keys(low_rho, high_rho, rho_fraction);
        let rho = clamp_fast(median_rho, 0.0, MAX_RHO);
        let ratio = (1.0 + rho) / (1.0 - rho);
        let area = ratio * ratio;

        if QUICK {
            let quick_v_bits = read_unchecked(finish_state, 11);
            let quick_v = f32::from_bits(quick_v_bits);
            write_unchecked(stats, STATS_QUICK_V, quick_v);
            write_unchecked(stats, STATS_QUICK_AREA, area);
        } else {
            let low_e = read_unchecked(finish_state, 5);
            let high_e = read_unchecked(finish_state, 7);
            let e_frac_bits = read_unchecked(finish_state, 9);
            let e_fraction = f32::from_bits(e_frac_bits);
            let calm_energy = interpolate_keys(low_e, high_e, e_fraction);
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
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hist: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] finish_hist: &mut [u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] finish_state: &mut [u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] stats: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] pooled: &[f32],
                    #[spirv(workgroup)] scan_low: &mut [u32; SCAN_SUBGROUPS],
                    #[spirv(workgroup)] scan_high: &mut [u32; SCAN_SUBGROUPS],
                    #[spirv(workgroup)] shared_total: &mut [u32; 1],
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
