use spirv_std::arch::IndexUnchecked;

use crate::helpers::{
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
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    to_i32_fast,
    unroll,
    workgroup_atomic_add_u32,
    workgroup_atomic_load_u32,
    workgroup_atomic_store_u32,
    write_unchecked,
};
use crate::motion::AFFINE_WORDS;

/// Units in one workgroup of the block searches, a power of two.
pub(super) const SEARCH_UNITS: u32 = 128;

/// Maximum subgroups one workgroup can span across 16-wide Intel and 32/64-wide AMD, NVIDIA, Apple.
pub(super) const MAX_PLANES: usize = (SEARCH_UNITS / 16) as usize;

const _: () = assert!(SEARCH_UNITS.is_power_of_two());

/// The cost every unit's search starts from, above any SSD.
pub(super) const UNSEARCHED_COST: f32 = 1.0e30;

/// The candidate index every unit's search starts from, after every candidate.
pub(super) const UNSEARCHED_INDEX: u32 = u32::MAX;

/// The SSD a block writes when no candidate has a comparable cost, such as on NaN input.
pub(super) const NO_MATCH_COST: f32 = f32::MAX;

/// The floor on a block's expected grain energy, so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// The most starts one window search takes.
pub(super) const MAX_STARTS: usize = 4;

const _: () = assert!(MAX_STARTS == 4, "the start dedupe unrolls over four starts");

/// A whole-pixel motion vector.
#[derive(Copy, Clone)]
pub(super) struct LevelVector {
    /// The motion along x.
    pub dx: i32,
    /// The motion along y.
    pub dy: i32,
}

/// Subgroup geometry for one workgroup thread.
#[derive(Copy, Clone)]
pub(super) struct SubgroupInfo {
    /// The thread's index within the workgroup.
    pub unit: u32,
    /// The subgroup index within the workgroup.
    pub plane: u32,
    /// The lane index within the subgroup.
    pub plane_lane: u32,
    /// The number of subgroups in the workgroup.
    pub planes: u32,
}

/// Clamps `value` to a position between 0 and `limit - 1`.
#[inline(always)]
pub(super) fn clamp_position(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let clamped = sclamp(value, 0, last);

    clamped as u32
}

/// Loads the `BLOCK` square at `(origin_x, origin_y)` of `plane` into `samples` in row order,
/// clamped to the plane.
///
/// The [SEARCH_UNITS] units of the workgroup stride over the samples from their own `unit`.
#[inline(always)]
pub(super) fn stage_block<const BLOCK: u32, const PIXELS: usize>(
    unit: u32,
    plane: &[f32],
    samples: &mut [f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) {
    let _ = stage_block_and_sum::<BLOCK, PIXELS>(unit, plane, samples, origin_x, origin_y, width, height);
}

/// Loads the `BLOCK` square at `(origin_x, origin_y)` of `plane` into `samples` and returns this
/// thread's sample sum.
#[inline(always)]
pub(super) fn stage_block_and_sum<const BLOCK: u32, const PIXELS: usize>(
    unit: u32,
    plane: &[f32],
    samples: &mut [f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    const { assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel") };

    let block_pixels = BLOCK * BLOCK;
    let mut total = 0.0_f32;
    let mut pixel = unit;
    if pixel < block_pixels {
        loop {
            let pixel_x = (pixel % BLOCK) as i32;
            let pixel_y = (pixel / BLOCK) as i32;
            let sample_x = clamp_position(origin_x + pixel_x, width);
            let sample_y = clamp_position(origin_y + pixel_y, height);
            let sample = read_unchecked(plane, sample_y * width + sample_x);
            write_unchecked(samples, pixel, sample);
            total += sample;
            pixel += SEARCH_UNITS;

            if pixel >= block_pixels {
                break;
            }
        }
    }

    total
}

/// Sums the first `planes` subgroup partial values in shared memory.
#[inline(always)]
pub(super) fn sum_planes(values: &[f32; MAX_PLANES], planes: u32) -> f32 {
    let mut sum = read_unchecked(values, 0);
    let mut plane = 1_u32;
    while plane < planes {
        let value = read_unchecked(values, plane);
        sum += value;
        plane += 1;
    }

    sum
}

/// The SSD between the staged `BLOCK` square and the `plane` block at `(origin_x, origin_y)`,
/// clamped to the plane and summed in row order.
///
/// With `ROW_BASED` the row loop counts from `loop_base`, a host word that is always 0, and
/// otherwise it counts from `origin_y` and ignores `loop_base`. A `loop_base` within `BLOCK - 1`
/// of `u32::MAX` wraps the counter's end and stops the sum after one row.
#[inline(always)]
pub(super) fn block_ssd<const BLOCK: u32, const PIXELS: usize, const ROW_BASED: bool>(
    plane: &[f32],
    samples: &[f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    loop_base: u32,
) -> f32 {
    const {
        assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel");
        assert!(BLOCK.is_multiple_of(4), "block width is a multiple of four");
    };

    let fits_left = origin_x >= 0;
    let fits_top = origin_y >= 0;
    let fits_right = origin_x + BLOCK as i32 <= width as i32;
    let fits_bottom = origin_y + BLOCK as i32 <= height as i32;
    let inside = fits_left & fits_top & fits_right & fits_bottom;

    if inside {
        block_ssd_interior::<BLOCK, PIXELS, ROW_BASED>(
            plane,
            samples,
            origin_x as u32,
            origin_y as u32,
            width,
            loop_base,
        )
    } else {
        block_ssd_clamped::<BLOCK, PIXELS, ROW_BASED>(
            plane, samples, origin_x, origin_y, width, height, loop_base,
        )
    }
}

/// Computes the SSD of an interior block without border clamping, unrolled four pixels wide.
#[inline(always)]
fn block_ssd_interior<const BLOCK: u32, const PIXELS: usize, const ROW_BASED: bool>(
    plane: &[f32],
    samples: &[f32; PIXELS],
    origin_x: u32,
    origin_y: u32,
    width: u32,
    loop_base: u32,
) -> f32 {
    let end_y = origin_y + BLOCK;
    let end_row = loop_base + BLOCK;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut row_y = origin_y;
    let mut plane_row = origin_y * width + origin_x;
    let mut staged_row = 0_u32;
    loop {
        let mut pixel_x = 0_u32;
        loop {
            let moved0 = read_unchecked(plane, plane_row + pixel_x);
            let moved1 = read_unchecked(plane, plane_row + pixel_x + 1);
            let moved2 = read_unchecked(plane, plane_row + pixel_x + 2);
            let moved3 = read_unchecked(plane, plane_row + pixel_x + 3);
            let staged0 = read_unchecked(samples, staged_row + pixel_x);
            let staged1 = read_unchecked(samples, staged_row + pixel_x + 1);
            let staged2 = read_unchecked(samples, staged_row + pixel_x + 2);
            let staged3 = read_unchecked(samples, staged_row + pixel_x + 3);
            let diff0 = moved0 - staged0;
            let diff1 = moved1 - staged1;
            let diff2 = moved2 - staged2;
            let diff3 = moved3 - staged3;
            ssd = ffma(diff0, diff0, ssd);
            ssd = ffma(diff1, diff1, ssd);
            ssd = ffma(diff2, diff2, ssd);
            ssd = ffma(diff3, diff3, ssd);
            pixel_x += 4;

            if pixel_x >= BLOCK {
                break;
            }
        }

        plane_row += width;
        staged_row += BLOCK;
        row_y += 1;

        if ROW_BASED {
            row += 1;
        }

        let finished = if ROW_BASED { row >= end_row } else { row_y >= end_y };
        if finished {
            break;
        }
    }

    ssd
}

/// Computes the SSD of a block that touches or crosses the plane border, repeating edge samples.
#[inline(always)]
fn block_ssd_clamped<const BLOCK: u32, const PIXELS: usize, const ROW_BASED: bool>(
    plane: &[f32],
    samples: &[f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    loop_base: u32,
) -> f32 {
    let end_y = origin_y + BLOCK as i32;
    let end_row = loop_base + BLOCK;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut row_y = origin_y;
    let mut staged_row = 0_u32;
    loop {
        let sample_y = clamp_position(row_y, height);
        let row_base = sample_y * width;

        let mut pixel_x = 0_u32;
        loop {
            let sample_x = clamp_position(origin_x + pixel_x as i32, width);
            let moved = read_unchecked(plane, row_base + sample_x);
            let staged = read_unchecked(samples, staged_row + pixel_x);
            let difference = moved - staged;
            ssd = ffma(difference, difference, ssd);
            pixel_x += 1;

            if pixel_x >= BLOCK {
                break;
            }
        }

        row_y += 1;
        staged_row += BLOCK;

        if ROW_BASED {
            row += 1;
        }

        let finished = if ROW_BASED { row >= end_row } else { row_y >= end_y };
        if finished {
            break;
        }
    }

    ssd
}

/// The camera's motion at the centre of block `(block_x, block_y)` of a grid `STEP` pixels apart,
/// rounded and capped to the frame.
#[inline(always)]
pub(super) fn camera_vector<const STEP: u32>(
    camera: &[f32],
    camera_index: u32,
    block_x: u32,
    block_y: u32,
    width: u32,
    height: u32,
) -> LevelVector {
    scaled_camera_vector::<STEP, 1>(camera, camera_index, block_x, block_y, width, height)
}

/// The camera's motion at the centre of block `(block_x, block_y)` of a guide `SCALE` times
/// coarser than the frame, in the guide's pixels, rounded and capped to the guide.
///
/// The grid's blocks sit `STEP` guide pixels apart.
#[inline(always)]
pub(super) fn scaled_camera_vector<const STEP: u32, const SCALE: u32>(
    camera: &[f32],
    camera_index: u32,
    block_x: u32,
    block_y: u32,
    width: u32,
    height: u32,
) -> LevelVector {
    const {
        assert!(
            SCALE.is_power_of_two(),
            "the guide's motion multiplies by an exact reciprocal"
        )
    };

    let base = camera_index * AFFINE_WORDS;
    let m00 = read_unchecked(camera, base);
    let m01 = read_unchecked(camera, base + 1);
    let m10 = read_unchecked(camera, base + 2);
    let m11 = read_unchecked(camera, base + 3);
    let tx = read_unchecked(camera, base + 4);
    let ty = read_unchecked(camera, base + 5);

    let half_step = STEP / 2;
    let mut centre_x = (block_x * STEP + half_step) as f32;
    let mut centre_y = (block_y * STEP + half_step) as f32;
    if SCALE > 1 {
        centre_x *= SCALE as f32;
        centre_y *= SCALE as f32;
    }

    let across_x = m01 * centre_y;
    let along_x = ffma(m00, centre_x, across_x);
    let mapped_x = along_x + tx;
    let across_y = m11 * centre_y;
    let along_y = ffma(m10, centre_x, across_y);
    let mapped_y = along_y + ty;

    let mut level_dx = mapped_x - centre_x;
    let mut level_dy = mapped_y - centre_y;
    if SCALE > 1 {
        let inverse_scale = const { 1.0 / SCALE as f32 };
        level_dx *= inverse_scale;
        level_dy *= inverse_scale;
    }

    let limit_x = width as f32;
    let limit_y = height as f32;
    let capped_dx = clamp_fast(level_dx, -limit_x, limit_x);
    let capped_dy = clamp_fast(level_dy, -limit_y, limit_y);

    // `floor(x + 0.5)` rounds halves the same way on every backend.
    let rounded_dx = ffloor(capped_dx + 0.5);
    let rounded_dy = ffloor(capped_dy + 0.5);

    LevelVector {
        dx: to_i32_fast(rounded_dx),
        dy: to_i32_fast(rounded_dy),
    }
}

/// What the deviation penalty of a block search reads besides the block.
#[derive(Copy, Clone)]
pub(super) struct PenaltyInputs {
    /// The grain variance per pixel.
    pub v: f32,
    /// The grain area, how many pixels one grain clump spans.
    pub area: f32,
    /// The penalty's scale on a flat block.
    pub lambda_flat: f32,
    /// The texture ratio at which the scale halves.
    pub ratio_knee: f32,
    /// The least scale.
    pub lambda_min: f32,
}

/// Computes the deviation penalty weight in parallel across all workgroup threads.
///
/// Reduces `local_total` across subgroups, then accumulates squared deviation from the block mean
/// across all [SEARCH_UNITS] threads. Every thread returns the same weight.
#[inline(always)]
pub(super) fn parallel_deviation_weight<const PIXELS: usize>(
    subgroup: SubgroupInfo,
    local_total: f32,
    samples: &[f32; PIXELS],
    inputs: PenaltyInputs,
    total_scratch: &mut [f32; MAX_PLANES],
    energy_scratch: &mut [f32; MAX_PLANES],
) -> f32 {
    const {
        assert!(
            PIXELS.is_power_of_two(),
            "the mean is an exact product with a power of two reciprocal"
        )
    };

    let pixels = PIXELS as u32;
    let pixel_count = const { PIXELS as f32 };
    let inverse_pixels = const { 1.0 / PIXELS as f32 };
    let spread_factor = const { 8.0 * PIXELS as f32 };

    let subgroup_total = plane_sum(local_total);
    if subgroup.plane_lane == 0 {
        write_unchecked(total_scratch, subgroup.plane, subgroup_total);
    }

    sync_cube();

    let total = sum_planes(total_scratch, subgroup.planes);
    let negative_total = -total;
    let negative_mean = negative_total * inverse_pixels;

    let mut local_energy = 0.0_f32;
    let mut pixel = subgroup.unit;
    while pixel < pixels {
        let sample = read_unchecked(samples, pixel);
        let deviation = fadd_unfused(sample, negative_mean);
        local_energy = ffma(deviation, deviation, local_energy);
        pixel += SEARCH_UNITS;
    }

    let subgroup_energy = plane_sum(local_energy);
    if subgroup.plane_lane == 0 {
        write_unchecked(energy_scratch, subgroup.plane, subgroup_energy);
    }

    sync_cube();

    let energy = sum_planes(energy_scratch, subgroup.planes);
    let grain_energy = inputs.v * pixel_count;
    let noise_energy = fmax(grain_energy, MIN_NOISE_ENERGY);
    let spread_squared = spread_factor * inputs.area;
    let spread = fsqrt(spread_squared);

    let ratio = energy / noise_energy;
    let relative = ratio / inputs.ratio_knee;
    let damping = 1.0 + relative;
    let raw_lambda = inputs.lambda_flat / damping;
    let lambda = fmax(raw_lambda, inputs.lambda_min);
    let scaled = lambda * inputs.v;

    scaled * spread
}

/// The cheapest candidate of a window search, and whether any candidate had a comparable cost.
#[derive(Copy, Clone)]
pub(super) struct SearchWinner {
    /// Whether any candidate had a comparable cost.
    pub found: bool,
    /// The winning vector, meaningful only when `found`.
    pub vector: LevelVector,
    /// The winner's SSD.
    pub ssd: f32,
}

/// Where a window search's staged block sits on its guide, and how it prices distance.
#[derive(Copy, Clone)]
pub(super) struct WindowSearch {
    /// The x of the block's top-left pixel, which may lie left of the guide.
    pub origin_x: i32,
    /// The y of the block's top-left pixel, which may lie above the guide.
    pub origin_y: i32,
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The start of every SSD's row counter, always 0.
    pub loop_base: u32,
    /// The vector distance is measured from.
    pub predictor: LevelVector,
    /// The cost of one pixel of L1 distance from the predictor.
    pub weight: f32,
}

/// The shared arrays a window search reduces its subgroup winners through, one slot per subgroup.
pub(super) struct WinnerLanes<'a> {
    /// Each subgroup's lowest cost.
    pub costs: &'a mut [f32; MAX_PLANES],
    /// The distance from the predictor of each subgroup's winner.
    pub deviations: &'a mut [u32; MAX_PLANES],
    /// The candidate index of each subgroup's winner.
    pub indices: &'a mut [u32; MAX_PLANES],
    /// The SSD of each subgroup's winner.
    pub ssds: &'a mut [f32; MAX_PLANES],
}

/// Searches windows `RADIUS` samples either side of each start for the staged `BLOCK` square's
/// motion.
///
/// Deduplicates overlapping window candidates into shared memory before evaluating SSDs, keeping
/// the earliest candidate index so tie-breaking matches an uncompacted scan. Reduces winners with
/// subgroup minimum operations and returns the winning result on unit 0.
#[expect(
    clippy::too_many_arguments,
    reason = "carries subgroup info, staged block, candidate compaction scratch and winner lanes"
)]
#[inline(always)]
pub(super) fn search_windows<
    const BLOCK: u32,
    const PIXELS: usize,
    const RADIUS: u32,
    const STARTS: usize,
    const EXTRA_CANDIDATES: usize,
>(
    subgroup: SubgroupInfo,
    neighbour: &[f32],
    samples: &[f32; PIXELS],
    start_x: &[i32; STARTS],
    start_y: &[i32; STARTS],
    search: WindowSearch,
    unique_indices: &mut [u32; EXTRA_CANDIDATES],
    unique_count: &mut [u32; 1],
    lanes: WinnerLanes<'_>,
) -> SearchWinner {
    const {
        assert!(
            STARTS <= MAX_STARTS,
            "the start dedupe unrolls over at most four starts"
        );
        let side = 2 * RADIUS + 1;
        let window = (side * side) as usize;
        assert!(
            EXTRA_CANDIDATES == (STARTS - 1) * window,
            "one extra candidate slot per candidate after the first start"
        );
    };

    let side = 2 * RADIUS + 1;
    let window = side * side;
    let reach = RADIUS as i32;
    let predictor = search.predictor;

    let mut distinct_x = [0_i32; STARTS];
    let mut distinct_y = [0_i32; STARTS];
    let mut distinct = 0_u32;
    unroll!(START in 0..4 => {
        if (START as usize) < STARTS {
            let current_x = read_unchecked(start_x, START);
            let current_y = read_unchecked(start_y, START);
            let repeated = repeats_earlier::<START, STARTS>(start_x, start_y, current_x, current_y);

            if !repeated {
                write_unchecked(&mut distinct_x, distinct, current_x);
                write_unchecked(&mut distinct_y, distinct, current_y);
                distinct += 1;
            }
        }
    });

    let candidates = distinct * window;
    let mut extra_count = 0_u32;

    if distinct > 1 {
        let shared_count = unsafe { unique_count.index_unchecked_mut(0) };
        if subgroup.unit == 0 {
            workgroup_atomic_store_u32(shared_count, 0);
        }

        sync_cube();

        let mut base = window;
        while base < candidates {
            let index = base + subgroup.unit;
            let in_range = index < candidates;
            let mut keep = false;
            if in_range {
                let start = index / window;
                let offset = index % window;
                let window_x = read_unchecked(&distinct_x, start);
                let window_y = read_unchecked(&distinct_y, start);
                let candidate_x = window_x + (offset % side) as i32 - reach;
                let candidate_y = window_y + (offset / side) as i32 - reach;
                let covered = covered_by_earlier::<STARTS>(
                    start,
                    &distinct_x,
                    &distinct_y,
                    candidate_x,
                    candidate_y,
                    reach,
                );
                keep = !covered;
            }

            let mask = plane_ballot(keep);
            let count = plane_ballot_count(mask);
            let mut plane_base = 0_u32;
            if (count > 0) & (subgroup.plane_lane == 0) {
                plane_base = workgroup_atomic_add_u32(shared_count, count);
            }
            let shared_base = plane_broadcast_u32(plane_base, 0);
            if keep {
                let lane_offset = plane_ballot_exclusive_count(mask);
                write_unchecked(unique_indices, shared_base + lane_offset, index);
            }

            base += SEARCH_UNITS;
        }

        sync_cube();
        extra_count = workgroup_atomic_load_u32(shared_count);
    }

    let total_unique = window + extra_count;
    let mut best_cost = UNSEARCHED_COST;
    let mut best_deviation = UNSEARCHED_INDEX;
    let mut best_index = UNSEARCHED_INDEX;
    let mut best_ssd = 0.0_f32;
    let mut slot = subgroup.unit;
    if slot < total_unique {
        loop {
            let orig_index = if slot < window {
                slot
            } else {
                read_unchecked(unique_indices, slot - window)
            };
            let start = orig_index / window;
            let offset = orig_index % window;
            let window_x = read_unchecked(&distinct_x, start);
            let window_y = read_unchecked(&distinct_y, start);
            let candidate_x = window_x + (offset % side) as i32 - reach;
            let candidate_y = window_y + (offset / side) as i32 - reach;
            let moved_x = search.origin_x + candidate_x;
            let moved_y = search.origin_y + candidate_y;

            let delta_x = candidate_x - predictor.dx;
            let delta_y = candidate_y - predictor.dy;
            let deviation_x = delta_x.abs();
            let deviation_y = delta_y.abs();
            let deviation = (deviation_x + deviation_y) as u32;
            let distance = deviation as f32;

            let ssd = block_ssd::<BLOCK, PIXELS, true>(
                neighbour,
                samples,
                moved_x,
                moved_y,
                search.width,
                search.height,
                search.loop_base,
            );
            let cost = ffma(search.weight, distance, ssd);
            let cheaper = cost < best_cost;
            let same_cost = cost == best_cost;
            let closer = deviation < best_deviation;
            let same_deviation = deviation == best_deviation;
            let earlier = orig_index < best_index;
            let breaks_tie = closer | (same_deviation & earlier);

            if cheaper | (same_cost & breaks_tie) {
                best_cost = cost;
                best_deviation = deviation;
                best_index = orig_index;
                best_ssd = ssd;
            }

            slot += SEARCH_UNITS;

            if slot >= total_unique {
                break;
            }
        }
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
    let write_empty = !has_winner & (subgroup.plane_lane == 0);
    if is_winner | write_empty {
        write_unchecked(lanes.costs, subgroup.plane, plane_cost);
        write_unchecked(lanes.deviations, subgroup.plane, plane_deviation);
        write_unchecked(lanes.indices, subgroup.plane, plane_index);
        write_unchecked(lanes.ssds, subgroup.plane, best_ssd);
    }

    sync_cube();

    let mut found = false;
    let mut found_x = 0_i32;
    let mut found_y = 0_i32;
    let mut winner_ssd = 0.0_f32;

    if subgroup.unit == 0 {
        let mut win_cost = read_unchecked(lanes.costs, 0);
        let mut win_deviation = read_unchecked(lanes.deviations, 0);
        let mut win_index = read_unchecked(lanes.indices, 0);
        let mut win_ssd = read_unchecked(lanes.ssds, 0);
        let mut other = 1_u32;

        while other < subgroup.planes {
            let other_cost = read_unchecked(lanes.costs, other);
            let other_deviation = read_unchecked(lanes.deviations, other);
            let other_index = read_unchecked(lanes.indices, other);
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
                win_ssd = read_unchecked(lanes.ssds, other);
            }

            other += 1;
        }

        found = win_index < candidates;
        let safe_winner = if found { win_index } else { 0 };
        let start = safe_winner / window;
        let offset = safe_winner % window;
        let window_x = read_unchecked(&distinct_x, start);
        let window_y = read_unchecked(&distinct_y, start);
        found_x = window_x + (offset % side) as i32 - reach;
        found_y = window_y + (offset / side) as i32 - reach;
        winner_ssd = win_ssd;
    }

    SearchWinner {
        found,
        vector: LevelVector {
            dx: found_x,
            dy: found_y,
        },
        ssd: winner_ssd,
    }
}

/// Whether start `START` repeats any start before it.
#[inline(always)]
fn repeats_earlier<const START: u32, const STARTS: usize>(
    start_x: &[i32; STARTS],
    start_y: &[i32; STARTS],
    current_x: i32,
    current_y: i32,
) -> bool {
    let mut repeated = false;
    unroll!(EARLIER in 0..3 => {
        if EARLIER < START {
            let same_x = read_unchecked(start_x, EARLIER) == current_x;
            let same_y = read_unchecked(start_y, EARLIER) == current_y;
            repeated |= same_x & same_y;
        }
    });

    repeated
}

/// Reports whether `(candidate_x, candidate_y)` lies inside any earlier distinct start's window.
#[inline(always)]
fn covered_by_earlier<const STARTS: usize>(
    start: u32,
    distinct_x: &[i32; STARTS],
    distinct_y: &[i32; STARTS],
    candidate_x: i32,
    candidate_y: i32,
    reach: i32,
) -> bool {
    let mut covered = false;
    unroll!(EARLIER in 0..3 => {
        if ((EARLIER as usize) < STARTS) & (EARLIER < start) {
            let earlier_x = read_unchecked(distinct_x, EARLIER);
            let earlier_y = read_unchecked(distinct_y, EARLIER);
            let diff_x = (candidate_x - earlier_x).abs();
            let diff_y = (candidate_y - earlier_y).abs();
            covered |= (diff_x <= reach) & (diff_y <= reach);
        }
    });

    covered
}
