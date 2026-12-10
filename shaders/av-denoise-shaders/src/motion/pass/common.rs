use crate::helpers::{
    clamp_fast,
    fadd_unfused,
    ffloor,
    ffma,
    fmax,
    fsqrt,
    read_unchecked,
    sync_cube,
    to_i32_fast,
    unroll,
    write_unchecked,
};
use crate::motion::AFFINE_WORDS;

/// Units in one workgroup of the block searches, a power of two.
pub(super) const SEARCH_UNITS: u32 = 128;

const _: () = assert!(SEARCH_UNITS.is_power_of_two());
const _: () = assert!(
    SEARCH_UNITS.trailing_zeros() == 7,
    "the block searches halve their winners over 7 unrolled rounds"
);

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

/// Clamps `value` to a position between 0 and `limit - 1`.
#[inline(always)]
pub(super) fn clamp_position(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let capped = value.min(last);
    let clamped = capped.max(0);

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
    const { assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel") };

    let block_pixels = BLOCK * BLOCK;
    let mut pixel = unit;
    if pixel < block_pixels {
        loop {
            let pixel_x = (pixel % BLOCK) as i32;
            let pixel_y = (pixel / BLOCK) as i32;
            let sample_x = clamp_position(origin_x + pixel_x, width);
            let sample_y = clamp_position(origin_y + pixel_y, height);
            let sample = read_unchecked(plane, sample_y * width + sample_x);
            write_unchecked(samples, pixel, sample);
            pixel += SEARCH_UNITS;

            if pixel >= block_pixels {
                break;
            }
        }
    }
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
    const { assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel") };

    // Every square fuses onto the sum with one rounding, so the loop form never changes the bits and
    // is chosen for speed alone. Counting from `loop_base` measures faster on the level search than
    // a row count from a constant 0, which unrolls fully. `loop_base` is the same for every unit, so
    // the loop's exit is one scalar compare. The quick search measures faster counting from
    // `origin_y`.
    let end_y = origin_y + BLOCK as i32;
    let end_row = loop_base + BLOCK;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut row_y = origin_y;
    let mut staged_row = 0;
    loop {
        let sample_y = clamp_position(row_y, height);
        let row_base = sample_y * width;

        let mut pixel_x = 0;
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

/// The penalty per pixel of distance from the predictor of the staged block.
///
/// It is `lambda(ratio) * v * sqrt(8 * n * area)`, with `n` the block's pixels and `ratio` the
/// block's squared deviation from its mean over `v * n`. `lambda(ratio)` is
/// `max(lambda_flat / (1 + ratio / ratio_knee), lambda_min)`.
#[inline(always)]
pub(super) fn deviation_weight<const PIXELS: usize>(samples: &[f32; PIXELS], inputs: PenaltyInputs) -> f32 {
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

    let mut total = 0.0_f32;
    let mut pixel = 0;
    loop {
        let sample = read_unchecked(samples, pixel);
        total += sample;
        pixel += 1;

        if pixel >= pixels {
            break;
        }
    }

    // `inverse_pixels` is a power of two, so the mean is an exact product. Adding it rounds once,
    // which gives the same bits as one fused `sample - total / n`. The add stays unfused, so every
    // pixel shares the one product.
    let negative_total = -total;
    let negative_mean = negative_total * inverse_pixels;
    let mut energy = 0.0_f32;
    let mut pixel = 0;
    loop {
        let sample = read_unchecked(samples, pixel);
        let deviation = fadd_unfused(sample, negative_mean);
        energy = ffma(deviation, deviation, energy);
        pixel += 1;

        if pixel >= pixels {
            break;
        }
    }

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

/// The shared arrays a window search reduces its units' winners through, one slot per unit.
pub(super) struct WinnerLanes<'a> {
    /// Each unit's lowest cost.
    pub costs: &'a mut [f32; SEARCH_UNITS as usize],
    /// The distance from the predictor of each unit's winner.
    pub deviations: &'a mut [u32; SEARCH_UNITS as usize],
    /// The candidate index of each unit's winner.
    pub indices: &'a mut [u32; SEARCH_UNITS as usize],
    /// The SSD of each unit's winner.
    pub ssds: &'a mut [f32; SEARCH_UNITS as usize],
}

/// Searches windows `RADIUS` samples either side of each start for the staged `BLOCK` square's
/// motion.
///
/// A candidate costs its SSD plus `weight` per pixel of L1 distance from the predictor. Ties go to
/// the lower distance, then to the earlier candidate. A start equal to an earlier one is searched
/// once, which leaves the winner unchanged. The [SEARCH_UNITS] units stride over the candidates and
/// every unit returns the same winner.
#[inline(always)]
pub(super) fn search_windows<
    const BLOCK: u32,
    const PIXELS: usize,
    const RADIUS: u32,
    const STARTS: usize,
>(
    unit: u32,
    neighbour: &[f32],
    samples: &[f32; PIXELS],
    start_x: &[i32; STARTS],
    start_y: &[i32; STARTS],
    search: WindowSearch,
    lanes: WinnerLanes,
) -> SearchWinner {
    const {
        assert!(
            STARTS <= MAX_STARTS,
            "the start dedupe unrolls over at most four starts"
        )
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

    let mut best_cost = UNSEARCHED_COST;
    let mut best_deviation = UNSEARCHED_INDEX;
    let mut best_index = UNSEARCHED_INDEX;
    let mut best_ssd = 0.0_f32;
    let mut index = unit;
    if index < candidates {
        loop {
            let start = index / window;
            let offset = index % window;
            let window_x = read_unchecked(&distinct_x, start);
            let window_y = read_unchecked(&distinct_y, start);
            let candidate_x = window_x + (offset % side) as i32 - reach;
            let candidate_y = window_y + (offset / side) as i32 - reach;
            let moved_x = search.origin_x + candidate_x;
            let moved_y = search.origin_y + candidate_y;

            let deviation_x = (candidate_x - predictor.dx).abs();
            let deviation_y = (candidate_y - predictor.dy).abs();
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
            let tied = cost == best_cost;
            let closer = deviation < best_deviation;

            if cheaper | (tied & closer) {
                best_cost = cost;
                best_deviation = deviation;
                best_index = index;
                best_ssd = ssd;
            }

            index += SEARCH_UNITS;

            if index >= candidates {
                break;
            }
        }
    }

    write_unchecked(lanes.costs, unit, best_cost);
    write_unchecked(lanes.deviations, unit, best_deviation);
    write_unchecked(lanes.indices, unit, best_index);
    write_unchecked(lanes.ssds, unit, best_ssd);

    sync_cube();

    unroll!(ROUND in 0..7 => {
        const STRIDE: u32 = SEARCH_UNITS >> (ROUND + 1);

        if unit < STRIDE {
            let partner = unit + STRIDE;
            let partner_cost = read_unchecked(lanes.costs, partner);
            let partner_deviation = read_unchecked(lanes.deviations, partner);
            let partner_index = read_unchecked(lanes.indices, partner);
            let own_cost = read_unchecked(lanes.costs, unit);
            let own_deviation = read_unchecked(lanes.deviations, unit);
            let own_index = read_unchecked(lanes.indices, unit);
            let cheaper = partner_cost < own_cost;
            let same_cost = partner_cost == own_cost;
            let closer = partner_deviation < own_deviation;
            let same_deviation = partner_deviation == own_deviation;
            let earlier = partner_index < own_index;
            let breaks_tie = closer | (same_deviation & earlier);

            if cheaper | (same_cost & breaks_tie) {
                let partner_ssd = read_unchecked(lanes.ssds, partner);
                write_unchecked(lanes.costs, unit, partner_cost);
                write_unchecked(lanes.deviations, unit, partner_deviation);
                write_unchecked(lanes.indices, unit, partner_index);
                write_unchecked(lanes.ssds, unit, partner_ssd);
            }
        }

        sync_cube();
    });

    let winner = read_unchecked(lanes.indices, 0);
    let found = winner < candidates;
    let safe_winner = if found { winner } else { 0 };
    let start = safe_winner / window;
    let offset = safe_winner % window;
    let window_x = read_unchecked(&distinct_x, start);
    let window_y = read_unchecked(&distinct_y, start);
    let found_x = window_x + (offset % side) as i32 - reach;
    let found_y = window_y + (offset / side) as i32 - reach;
    let winner_ssd = read_unchecked(lanes.ssds, 0);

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
