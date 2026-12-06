use cubecl::prelude::*;

use crate::motion::AFFINE_WORDS;

/// Units in one cube of [pass_level_search], a power of two.
pub const SEARCH_UNITS: u32 = 128;

/// Halving rounds that reduce [SEARCH_UNITS] partial winners to one.
const SEARCH_ROUNDS: u32 = SEARCH_UNITS.trailing_zeros();

const _: () = assert!(SEARCH_UNITS.is_power_of_two());

/// The SSD a block writes when no candidate has a comparable cost, such as on NaN input.
pub const NO_MATCH_COST: f32 = f32::MAX;

/// The floor on a block's expected grain energy, so a zero noise reading never divides by zero.
pub const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// The [PAIR_STATS_WORDS](crate::motion::pass::ring::PAIR_STATS_WORDS) word holding `quick_v`.
pub const STATS_QUICK_V: u32 = 0;

/// The [PAIR_STATS_WORDS](crate::motion::pass::ring::PAIR_STATS_WORDS) word holding `quick_area`.
pub const STATS_QUICK_AREA: u32 = 1;

/// The share of `quick_v` the coarse guide's grain keeps after its blur and 4x4 average.
pub const COARSE_V_SHARE: f32 = 0.2;

/// The share of `quick_area` the coarse guide's grain keeps, since its pixels span most of the
/// grain's clumps.
pub const COARSE_AREA_SHARE: f32 = 0.05;

/// The most search starts one block has.
const MAX_STARTS: u32 = 4;

/// The parent vectors a block led by the camera chooses its parent start from, a 3x3
/// neighbourhood.
const PARENT_CHOICES: u32 = 9;

/// A whole-pixel motion vector.
#[derive(CubeType, Clone, Copy)]
pub(crate) struct LevelVector {
    pub dx: i32,
    pub dy: i32,
}

/// Searches one level's guide for each block's motion toward the neighbour.
///
/// One cube runs per block of the level's grid, and its units stride over the candidates. The
/// candidates are windows of `radius` samples around each of the block's starts.
///
/// A `camera_led` level starts at the camera's motion at the block centre and at zero, with the
/// camera as predictor. When `seeded` it also starts at the block's entry in `seeds`. When
/// `parented` it also starts at the vector of its parent's 3x3 neighbourhood, times `parent_scale`,
/// that matches the block best. The parent's vector then wins only where it beats the camera on
/// this level's cost. A level of a guide `scale` times coarser than the frame reads the camera in
/// its own pixels.
///
/// Any other level starts at the parent's vector, the median of the parent's 3x3 neighbourhood
/// (the predictor), zero and the camera.
///
/// A candidate costs its SSD plus `lambda * v * sqrt(8 * n * area)` per pixel of L1 distance
/// from the predictor, where `lambda` falls as the block's texture rises above the grain. The
/// coarse level scales `v` and `area` by [COARSE_V_SHARE] and [COARSE_AREA_SHARE] to read its own
/// guide's grain. Ties go
/// to the lower distance, then to the earlier candidate. Each block writes its winner and the
/// winner's SSD. A block with no comparable candidate writes the predictor and [NO_MATCH_COST].
/// Samples past the guide's edges repeat the edge.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the search binds both guides, its starts, the grain stats and the level's shape"
)]
pub fn pass_level_search(
    centre: &[f32],
    neighbour: &[f32],
    parent: &[i32],
    seeds: &[i32],
    camera: &[f32],
    guide_stats: &[f32],
    out_vectors: &mut [i32],
    out_costs: &mut [f32],
    width: u32,
    height: u32,
    camera_index: u32,
    lambda_flat: f32,
    ratio_knee: f32,
    lambda_min: f32,
    #[comptime] block: u32,
    #[comptime] step: u32,
    #[comptime] radius: u32,
    #[comptime] camera_led: bool,
    #[comptime] seeded: bool,
    #[comptime] parented: bool,
    #[comptime] scale: u32,
    #[comptime] parent_scale: u32,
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

    sync_cube();

    let mut shared_weight = Shared::<[f32]>::new_slice(1usize);
    if unit == 0 {
        let v_share = comptime!(if scale > 1 { COARSE_V_SHARE } else { 1.0f32 });
        let area_share = comptime!(if scale > 1 { COARSE_AREA_SHARE } else { 1.0f32 });
        let v = guide_stats[STATS_QUICK_V as usize] * v_share;
        let area = guide_stats[STATS_QUICK_AREA as usize] * area_share;
        shared_weight[0] = deviation_weight(&samples, v, area, lambda_flat, ratio_knee, lambda_min, block);
    }

    sync_cube();

    let weight = shared_weight[0];

    let camera_start =
        scaled_camera_vector(camera, camera_index, block_x, block_y, width, height, step, scale);

    let mut start_x = Array::<i32>::new(MAX_STARTS as usize);
    let mut start_y = Array::<i32>::new(MAX_STARTS as usize);
    let mut predictor_x = camera_start.dx;
    let mut predictor_y = camera_start.dy;
    let seed_starts = comptime!(if seeded { 1u32 } else { 0u32 });
    let parent_starts = comptime!(if parented { 1u32 } else { 0u32 });
    let camera_starts = comptime!(2u32 + seed_starts + parent_starts);
    let start_count = comptime!(if camera_led { camera_starts } else { MAX_STARTS });

    let parent_blocks_x = blocks_x.div_ceil(2);
    let parent_blocks_y = CUBE_COUNT_Y.div_ceil(2);
    let parent_x = block_x / 2;
    let parent_y = block_y / 2;
    let own_index = ((parent_y * parent_blocks_x + parent_x) * 2) as usize;

    if camera_led {
        start_x[0] = camera_start.dx;
        start_y[0] = camera_start.dy;
        start_x[1] = 0i32;
        start_y[1] = 0i32;

        if seeded {
            let seed_index = ((block_y * blocks_x + block_x) * 2) as usize;
            start_x[2] = seeds[seed_index];
            start_y[2] = seeds[seed_index + 1];
        }

        if parented {
            let parent_slot = comptime!((2u32 + seed_starts) as usize);
            let place = ParentPlace {
                parent_x,
                parent_y,
                parent_blocks_x,
                parent_blocks_y,
                origin_x,
                origin_y,
            };
            let closest = closest_parent(
                neighbour,
                &samples,
                parent,
                place,
                width,
                height,
                block,
                parent_scale,
            );
            start_x[parent_slot] = closest.dx;
            start_y[parent_slot] = closest.dy;
        }
    } else {
        let median = parent_median(parent, parent_x, parent_y, parent_blocks_x, parent_blocks_y);

        start_x[0] = parent[own_index];
        start_y[0] = parent[own_index + 1];
        start_x[1] = median.dx;
        start_y[1] = median.dy;
        start_x[2] = 0i32;
        start_y[2] = 0i32;
        start_x[3] = camera_start.dx;
        start_y[3] = camera_start.dy;
        predictor_x = start_x[1];
        predictor_y = start_y[1];
    }

    let winner = search_windows(
        neighbour,
        &samples,
        &start_x,
        &start_y,
        predictor_x,
        predictor_y,
        weight,
        origin_x,
        origin_y,
        width,
        height,
        block,
        radius,
        start_count,
    );

    if unit == 0 {
        let winner_x = select(winner.found, winner.vector.dx, predictor_x);
        let winner_y = select(winner.found, winner.vector.dy, predictor_y);
        let winner_cost = select(winner.found, winner.ssd, NO_MATCH_COST);
        let block_index = block_y * blocks_x + block_x;
        let vector_index = (block_index * 2) as usize;

        out_vectors[vector_index] = winner_x;
        out_vectors[vector_index + 1] = winner_y;
        out_costs[block_index as usize] = winner_cost;
    }
}

/// Where a block and its parent sit on their grids.
#[derive(CubeType, Clone, Copy)]
struct ParentPlace {
    parent_x: u32,
    parent_y: u32,
    parent_blocks_x: u32,
    parent_blocks_y: u32,
    origin_x: i32,
    origin_y: i32,
}

/// The vector of the parent's 3x3 neighbourhood, times `parent_scale`, whose SSD on the staged
/// block is lowest.
///
/// The parent's own block comes first, then its neighbours in row order from the one after it,
/// clamped to the parent grid. Ties and incomparable SSDs keep the earlier vector. Every unit
/// returns the same vector.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "the choice binds the neighbour, the staged block, the parent field and the guide's shape"
)]
fn closest_parent(
    neighbour: &[f32],
    samples: &Shared<[f32]>,
    parent: &[i32],
    place: ParentPlace,
    width: u32,
    height: u32,
    #[comptime] block: u32,
    #[comptime] parent_scale: u32,
) -> LevelVector {
    let unit = UNIT_POS_X;
    let factor = comptime!(parent_scale as i32);
    let mut vectors_x = Shared::<[i32]>::new_slice(PARENT_CHOICES as usize);
    let mut vectors_y = Shared::<[i32]>::new_slice(PARENT_CHOICES as usize);
    let mut ssds = Shared::<[f32]>::new_slice(PARENT_CHOICES as usize);

    if unit < PARENT_CHOICES {
        // Choice 0 is the parent itself, the centre of the row-order neighbourhood.
        let neighbour_index = (unit + 4) % PARENT_CHOICES;
        let column = place.parent_x as i32 + (neighbour_index % 3) as i32 - 1;
        let row = place.parent_y as i32 + (neighbour_index / 3) as i32 - 1;
        let clamped_column = clamp_position(column, place.parent_blocks_x);
        let clamped_row = clamp_position(row, place.parent_blocks_y);
        let index = ((clamped_row * place.parent_blocks_x + clamped_column) * 2) as usize;
        let vector_x = parent[index] * factor;
        let vector_y = parent[index + 1] * factor;
        let moved_x = place.origin_x + vector_x;
        let moved_y = place.origin_y + vector_y;

        vectors_x[unit as usize] = vector_x;
        vectors_y[unit as usize] = vector_y;
        ssds[unit as usize] = block_ssd(neighbour, samples, moved_x, moved_y, width, height, block);
    }

    sync_cube();

    let mut best = 0u32;
    let mut best_ssd = ssds[0];
    for choice in 1..PARENT_CHOICES {
        let ssd = ssds[choice as usize];
        if ssd < best_ssd {
            best = choice;
            best_ssd = ssd;
        }
    }

    LevelVector {
        dx: vectors_x[best as usize],
        dy: vectors_y[best as usize],
    }
}

/// The cheapest candidate of a window search, and whether any candidate had a comparable cost.
#[derive(CubeType, Clone, Copy)]
pub(crate) struct SearchWinner {
    pub found: bool,
    pub vector: LevelVector,
    pub ssd: f32,
}

/// Searches windows of `radius` samples around each start for the staged block's motion.
///
/// A candidate costs its SSD plus `weight` per pixel of L1 distance from the predictor. Ties go to
/// the lower distance, then to the earlier candidate. A start equal to an earlier one is searched
/// once, which leaves the winner unchanged. The cube's [SEARCH_UNITS] units stride over the
/// candidates and every unit returns the same winner.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "the search binds the neighbour, the staged block, its starts and the block's place"
)]
pub(crate) fn search_windows(
    neighbour: &[f32],
    samples: &Shared<[f32]>,
    start_x: &Array<i32>,
    start_y: &Array<i32>,
    predictor_x: i32,
    predictor_y: i32,
    weight: f32,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    #[comptime] block: u32,
    #[comptime] radius: u32,
    #[comptime] start_count: u32,
) -> SearchWinner {
    let unit = UNIT_POS_X;
    let side = comptime!(2 * radius + 1);
    let window = comptime!(side * side);
    let reach = comptime!(radius as i32);

    let mut distinct_x = Array::<i32>::new(start_count as usize);
    let mut distinct_y = Array::<i32>::new(start_count as usize);
    let mut distinct = 0u32;

    #[unroll]
    for start in 0..start_count {
        let current_x = start_x[start as usize];
        let current_y = start_y[start as usize];
        let mut repeated = false;

        #[unroll]
        for earlier in 0..start {
            let same_x = start_x[earlier as usize] == current_x;
            let same_y = start_y[earlier as usize] == current_y;
            repeated = repeated || (same_x && same_y);
        }

        if !repeated {
            distinct_x[distinct as usize] = current_x;
            distinct_y[distinct as usize] = current_y;
            distinct += 1;
        }
    }

    let candidates = distinct * window;

    // Huge starts rather than constants, which cubecl's macro does not lift into variables.
    let mut best_cost = 1.0e30f32;
    let mut best_deviation = 0xFFFF_FFFFu32;
    let mut best_index = 0xFFFF_FFFFu32;
    let mut best_ssd = 0.0f32;
    let mut index = unit;

    while index < candidates {
        let start = (index / window) as usize;
        let offset = index % window;
        let candidate_x = distinct_x[start] + (offset % side) as i32 - reach;
        let candidate_y = distinct_y[start] + (offset / side) as i32 - reach;
        let moved_x = origin_x + candidate_x;
        let moved_y = origin_y + candidate_y;
        let ssd = block_ssd(neighbour, samples, moved_x, moved_y, width, height, block);

        let deviation_x = i32::abs(candidate_x - predictor_x);
        let deviation_y = i32::abs(candidate_y - predictor_y);
        let deviation = (deviation_x + deviation_y) as u32;
        let cost = ssd + weight * deviation as f32;
        let improves = cost < best_cost || (cost == best_cost && deviation < best_deviation);

        if improves {
            best_cost = cost;
            best_deviation = deviation;
            best_index = index;
            best_ssd = ssd;
        }

        index += SEARCH_UNITS;
    }

    let mut costs = Shared::<[f32]>::new_slice(SEARCH_UNITS as usize);
    let mut deviations = Shared::<[u32]>::new_slice(SEARCH_UNITS as usize);
    let mut indices = Shared::<[u32]>::new_slice(SEARCH_UNITS as usize);
    let mut ssds = Shared::<[f32]>::new_slice(SEARCH_UNITS as usize);
    let slot = unit as usize;
    costs[slot] = best_cost;
    deviations[slot] = best_deviation;
    indices[slot] = best_index;
    ssds[slot] = best_ssd;

    sync_cube();

    #[unroll]
    for round in 0..SEARCH_ROUNDS {
        let stride = comptime!(SEARCH_UNITS >> (round + 1));
        if unit < stride {
            let partner = slot + stride as usize;
            let partner_cost = costs[partner];
            let partner_deviation = deviations[partner];
            let partner_index = indices[partner];
            let own_cost = costs[slot];
            let own_deviation = deviations[slot];
            let own_index = indices[slot];
            let cheaper = partner_cost < own_cost;
            let same_cost = partner_cost == own_cost;
            let closer = partner_deviation < own_deviation;
            let same_deviation = partner_deviation == own_deviation;
            let earlier = partner_index < own_index;
            let takes_partner = cheaper || (same_cost && (closer || (same_deviation && earlier)));

            if takes_partner {
                costs[slot] = partner_cost;
                deviations[slot] = partner_deviation;
                indices[slot] = partner_index;
                ssds[slot] = ssds[partner];
            }
        }

        sync_cube();
    }

    let winner = indices[0];
    let found = winner < candidates;
    let safe_winner = select(found, winner, 0u32);
    let start = (safe_winner / window) as usize;
    let offset = safe_winner % window;
    let found_x = distinct_x[start] + (offset % side) as i32 - reach;
    let found_y = distinct_y[start] + (offset / side) as i32 - reach;

    SearchWinner {
        found,
        vector: LevelVector {
            dx: found_x,
            dy: found_y,
        },
        ssd: ssds[0],
    }
}

/// Clamps `value` to a position between 0 and `limit - 1`.
#[cube]
pub(crate) fn clamp_position(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let capped = i32::min(value, last);
    let clamped = i32::max(capped, 0);

    clamped as u32
}

/// Loads the block at `(origin_x, origin_y)` of `plane` into `samples` in row order, clamped to
/// the plane.
#[cube]
pub(crate) fn stage_block(
    plane: &[f32],
    samples: &mut Shared<[f32]>,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    #[comptime] block: u32,
) {
    let block_pixels = comptime!(block * block);
    let mut pixel = UNIT_POS_X;

    while pixel < block_pixels {
        let pixel_x = (pixel % block) as i32;
        let pixel_y = (pixel / block) as i32;
        let sample_x = clamp_position(origin_x + pixel_x, width);
        let sample_y = clamp_position(origin_y + pixel_y, height);
        samples[pixel as usize] = plane[(sample_y * width + sample_x) as usize];
        pixel += SEARCH_UNITS;
    }
}

/// The penalty per pixel of distance from the predictor.
///
/// It is `lambda(ratio) * v * sqrt(8 * n * area)`, with `ratio` the block's squared deviation from
/// its mean over `v * n` and `lambda(ratio) = max(lambda_flat / (1 + ratio / ratio_knee),
/// lambda_min)`.
#[cube]
pub(crate) fn deviation_weight(
    samples: &Shared<[f32]>,
    v: f32,
    area: f32,
    lambda_flat: f32,
    ratio_knee: f32,
    lambda_min: f32,
    #[comptime] block: u32,
) -> f32 {
    let block_pixels = comptime!(block * block);
    let pixel_count = comptime!((block * block) as f32);
    let inverse_pixels = comptime!(1.0f32 / (block * block) as f32);

    let mut total = 0.0f32;
    for pixel in 0..block_pixels {
        total += samples[pixel as usize];
    }

    let mean = total * inverse_pixels;
    let mut energy = 0.0f32;
    for pixel in 0..block_pixels {
        let deviation = samples[pixel as usize] - mean;
        energy += deviation * deviation;
    }

    let noise_energy = f32::max(v * pixel_count, MIN_NOISE_ENERGY);
    let ratio = energy / noise_energy;
    let raw_lambda = lambda_flat / (1.0f32 + ratio / ratio_knee);
    let lambda = f32::max(raw_lambda, lambda_min);
    let spread = f32::sqrt(8.0f32 * pixel_count * area);

    lambda * v * spread
}

/// The camera's motion at the block centre, rounded and capped to the frame.
#[cube]
pub(crate) fn camera_vector(
    camera: &[f32],
    camera_index: u32,
    block_x: u32,
    block_y: u32,
    width: u32,
    height: u32,
    #[comptime] step: u32,
) -> LevelVector {
    scaled_camera_vector(camera, camera_index, block_x, block_y, width, height, step, 1u32)
}

/// The camera's motion at the block centre of a guide `scale` times coarser than the frame, in
/// the guide's pixels, rounded and capped to the guide.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "the vector binds the camera models, the block and the guide's shape"
)]
fn scaled_camera_vector(
    camera: &[f32],
    camera_index: u32,
    block_x: u32,
    block_y: u32,
    width: u32,
    height: u32,
    #[comptime] step: u32,
    #[comptime] scale: u32,
) -> LevelVector {
    let base = (camera_index * AFFINE_WORDS) as usize;
    let m00 = camera[base];
    let m01 = camera[base + 1];
    let m10 = camera[base + 2];
    let m11 = camera[base + 3];
    let tx = camera[base + 4];
    let ty = camera[base + 5];

    let half_step = comptime!(step / 2);
    let mut centre_x = (block_x * step + half_step) as f32;
    let mut centre_y = (block_y * step + half_step) as f32;
    if comptime!(scale > 1) {
        centre_x *= comptime!(scale as f32);
        centre_y *= comptime!(scale as f32);
    }

    let mapped_x = m00 * centre_x + m01 * centre_y + tx;
    let mapped_y = m10 * centre_x + m11 * centre_y + ty;
    let mut level_dx = mapped_x - centre_x;
    let mut level_dy = mapped_y - centre_y;
    if comptime!(scale > 1) {
        level_dx *= comptime!(1.0f32 / scale as f32);
        level_dy *= comptime!(1.0f32 / scale as f32);
    }

    let limit_x = width as f32;
    let limit_y = height as f32;
    let capped_dx = f32::clamp(level_dx, -limit_x, limit_x);
    let capped_dy = f32::clamp(level_dy, -limit_y, limit_y);

    // `floor(x + 0.5)` rounds halves the same way on every backend.
    let rounded_dx = f32::floor(capped_dx + 0.5f32);
    let rounded_dy = f32::floor(capped_dy + 0.5f32);

    LevelVector {
        dx: rounded_dx as i32,
        dy: rounded_dy as i32,
    }
}

/// The per-component median of the parent's 3x3 neighbourhood, clamped to the parent grid.
#[cube]
fn parent_median(
    parent: &[i32],
    parent_x: u32,
    parent_y: u32,
    parent_blocks_x: u32,
    parent_blocks_y: u32,
) -> LevelVector {
    let mut values_x = Array::<i32>::new(9usize);
    let mut values_y = Array::<i32>::new(9usize);

    #[unroll]
    for neighbour in 0..9u32 {
        let column = parent_x as i32 + (neighbour % 3) as i32 - 1;
        let row = parent_y as i32 + (neighbour / 3) as i32 - 1;
        let clamped_column = clamp_position(column, parent_blocks_x);
        let clamped_row = clamp_position(row, parent_blocks_y);
        let index = ((clamped_row * parent_blocks_x + clamped_column) * 2) as usize;
        values_x[neighbour as usize] = parent[index];
        values_y[neighbour as usize] = parent[index + 1];
    }

    let median_x = median_of_nine(&values_x);
    let median_y = median_of_nine(&values_y);

    LevelVector {
        dx: median_x,
        dy: median_y,
    }
}

/// The fifth smallest of nine values.
#[cube]
fn median_of_nine(values: &Array<i32>) -> i32 {
    let mut median = values[0];

    #[unroll]
    for candidate in 0..9u32 {
        let value = values[candidate as usize];
        let mut below = 0u32;
        let mut up_to = 0u32;

        #[unroll]
        for other in 0..9u32 {
            let other_value = values[other as usize];
            below += select(other_value < value, 1u32, 0u32);
            up_to += select(other_value <= value, 1u32, 0u32);
        }

        if below <= 4 && 4 < up_to {
            median = value;
        }
    }

    median
}

/// The SSD between the staged block and the `plane` block at `(origin_x, origin_y)`, clamped to
/// the plane and summed in row order.
#[cube]
pub(crate) fn block_ssd(
    plane: &[f32],
    samples: &Shared<[f32]>,
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    #[comptime] block: u32,
) -> f32 {
    let mut ssd = 0.0f32;

    for pixel_y in 0..block {
        let sample_y = clamp_position(origin_y + pixel_y as i32, height);
        let row_base = sample_y * width;

        for pixel_x in 0..block {
            let sample_x = clamp_position(origin_x + pixel_x as i32, width);
            let moved = plane[(row_base + sample_x) as usize];
            let difference = moved - samples[(pixel_y * block + pixel_x) as usize];
            ssd += difference * difference;
        }
    }

    ssd
}
