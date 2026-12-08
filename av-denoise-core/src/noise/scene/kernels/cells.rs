use std::f32::consts::PI;

use cubecl::prelude::*;

use crate::collab::geometry::CELL_SIZE;
use crate::motion::pass::kernels::STATS_CUT;
use crate::noise::scene::cells::cell_fields::{
    CB,
    CR,
    DETAIL,
    FIELDS,
    GRADIENT,
    LAG1,
    LAG2,
    LEVEL,
    LOOKS,
    LUMA,
    LUMA_MAX,
    LUMA_MIN,
    MOTION,
};

/// Members of a cell stack besides its centre.
pub const STACK_MEMBERS: u32 = 4;

/// The words of one member's lag table entry.
///
/// They are the member's lag as an `i32`, the element offsets of its vectors and stats in the pass
/// ring, and 1 when the member is present.
pub const MEMBER_WORDS: u32 = 4;

/// Units in one cube of [scene_cell_readings], one per pixel of a cell.
pub const CELL_UNITS: u32 = CELL_SIZE * CELL_SIZE;

/// The expected residual of a repeated member, as a share of `2 * level`.
pub const REPEAT_FLOOR: f32 = 0.1;

/// Frames of a stack, its members then the centre.
const STACK_FRAMES: u32 = STACK_MEMBERS + 1;

/// The centre's index among the stack's frames.
const CENTRE: u32 = STACK_MEMBERS;

/// Pixels either side of a cell on its shift tile.
const SHIFT_MARGIN: u32 = 8;

/// The side of the shift tile, odd so the phase shift keeps the samples real.
const SHIFT_TILE: u32 = CELL_SIZE + 2 * SHIFT_MARGIN + 1;

const TILE_PIXELS: u32 = SHIFT_TILE * SHIFT_TILE;

/// Samples of the tile's rows once shifted along x, kept only in the cell's columns.
const ROW_PIXELS: u32 = SHIFT_TILE * CELL_SIZE;

/// Taps of the shift filter along one axis, one per distance from a tile pixel to a cell pixel.
const SHIFT_TAPS: u32 = SHIFT_TILE + CELL_SIZE - 1;

/// The tap whose distance is 0.
const TAP_CENTRE: u32 = SHIFT_TILE - 1 - SHIFT_MARGIN;

const _: () = assert!(2 * SHIFT_TAPS == CELL_UNITS);

/// Halving rounds that reduce [CELL_UNITS] partial values to one.
const REDUCE_ROUNDS: u32 = CELL_UNITS.trailing_zeros();

const _: () = assert!(CELL_UNITS.is_power_of_two());

/// Sums of the first reduction, each member's difference to the centre and to its neighbour
/// towards the centre, then the lag 1 and lag 2 energies.
const STACK_SUMS: u32 = 2 * STACK_MEMBERS + 2;

/// The first reduction's slot of the lag 1 energy, the lag 2 energy follows.
const LAG_SUMS: u32 = 2 * STACK_MEMBERS;

/// Sums of the second reduction.
const CELL_SUMS: u32 = 6;

/// The second reduction's minimum and maximum slots.
const CELL_MIN: u32 = CELL_SUMS;
const CELL_MAX: u32 = CELL_SUMS + 1;

// Slots of the second reduction's sums.
const SUM_LEVEL: u32 = 0;
const SUM_GRADIENT: u32 = 1;
const SUM_DETAIL: u32 = 2;
const SUM_LUMA: u32 = 3;
const SUM_CB: u32 = 4;
const SUM_CR: u32 = 5;

const REDUCE_SLOTS: u32 = STACK_SUMS;

const _: () = assert!(CELL_MAX < REDUCE_SLOTS);

/// The scale from a plane's values between 0 and 1 to 8-bit codes.
const CODE_SCALE: f32 = 255.0;

/// The chroma of a frame without chroma planes, in 8-bit codes.
const CHROMA_NEUTRAL: f32 = 128.0;

/// Distances below this read the shift filter's limit of 1 at 0.
const TAP_EPSILON: f32 = 1.0e-6;

/// A quiet NaN, which marks a field with no value.
const NAN_BITS: u32 = 0x7FC0_0000;

/// Reads each 8x8 cell's grain from its five frame stack, writing [FIELDS] values per cell.
///
/// Each member moves by the whole-pixel vector of the fine block at the cell's origin, then by its
/// sub-pixel offset through a DFT phase shift on a tile [SHIFT_MARGIN] pixels wider on each side.
/// The phase shift is a periodic sinc filter, separable along x and y. Samples past the plane's
/// edges repeat the edge.
///
/// A member repeats its neighbour towards the centre when their mean squared difference is at most
/// `2 * level * F * ln(1 / F) / (1 - F)`, with `F` the [REPEAT_FLOOR] and `level` half the median
/// member to centre difference. Repeats merge with the frame they repeat before the variance, and
/// members whose lag is cut are left out. Chroma comes from the centre frame alone.
///
/// One cube of [CELL_UNITS] units runs per cell, one unit per pixel.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the reading binds five frames, the centre's chroma, the pass ring and the geometry"
)]
pub fn scene_cell_readings(
    centre: &[f32],
    member_0: &[f32],
    member_1: &[f32],
    member_2: &[f32],
    member_3: &[f32],
    chroma: &[f32],
    vectors: &[i32],
    offsets: &[f32],
    stats: &[u32],
    table: &[u32],
    out: &mut [f32],
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
    chroma_width: u32,
    chroma_height: u32,
    #[comptime] chroma_shift_x: u32,
    #[comptime] chroma_shift_y: u32,
    #[comptime] has_chroma: bool,
) {
    let unit = UNIT_POS_X;
    let cell_x = CUBE_POS_X;
    let cell_y = CUBE_POS_Y;
    let cell = cell_y * CUBE_COUNT_X + cell_x;
    let origin_x = (cell_x * CELL_SIZE) as i32;
    let origin_y = (cell_y * CELL_SIZE) as i32;
    let pixel_x = clamp_to(origin_x + (unit % CELL_SIZE) as i32, width);
    let pixel_y = clamp_to(origin_y + (unit / CELL_SIZE) as i32, height);

    // The fine block whose step cell starts at the cell's origin.
    let block_x = u32::min(cell_x * 2u32, blocks_x - 1);
    let block_y = u32::min(cell_y * 2u32, blocks_y - 1);
    let block = block_y * blocks_x + block_x;

    let mut tile = Shared::<[f32]>::new_slice(TILE_PIXELS as usize);
    let mut rows = Shared::<[f32]>::new_slice(ROW_PIXELS as usize);
    let mut taps = Shared::<[f32]>::new_slice(CELL_UNITS as usize);
    let mut sums = Shared::<[f32]>::new_slice((REDUCE_SLOTS * CELL_UNITS) as usize);

    let mut lags = Array::<i32>::new(STACK_FRAMES as usize);
    let mut live = Array::<bool>::new(STACK_FRAMES as usize);
    let mut moves = Array::<f32>::new(2 * STACK_MEMBERS as usize);
    let mut tile_origins = Array::<i32>::new(2 * STACK_MEMBERS as usize);
    let mut speeds = Array::<f32>::new(STACK_MEMBERS as usize);
    let mut speed_count = 0u32;

    for member in 0..STACK_MEMBERS {
        let entry = member * MEMBER_WORDS;
        let lag = i32::reinterpret(table[entry as usize]);
        let vector_base = table[(entry + 1) as usize];
        let stats_base = table[(entry + 2) as usize];
        let present = table[(entry + 3) as usize] != 0u32;
        let mut cut = true;
        if present {
            cut = stats[(stats_base + STATS_CUT) as usize] != 0u32;
        }

        let index = member as usize;
        let pair = 2 * index;
        lags[index] = lag;
        live[index] = present && !cut;
        moves[pair] = 0.0f32;
        moves[pair + 1] = 0.0f32;
        tile_origins[pair] = 0i32;
        tile_origins[pair + 1] = 0i32;

        if live[index] {
            let source = (vector_base + block * 2u32) as usize;
            let vector_x = vectors[source];
            let vector_y = vectors[source + 1];
            let offset_x = offsets[source];
            let offset_y = offsets[source + 1];
            moves[pair] = offset_x;
            moves[pair + 1] = offset_y;
            tile_origins[pair] = origin_x + vector_x - SHIFT_MARGIN as i32;
            tile_origins[pair + 1] = origin_y + vector_y - SHIFT_MARGIN as i32;

            let moved_x = vector_x as f32 + offset_x;
            let moved_y = vector_y as f32 + offset_y;
            let distance = f32::sqrt(moved_x * moved_x + moved_y * moved_y);
            let lag_frames = i32::abs(lag) as f32;
            speeds[speed_count as usize] = distance / lag_frames;
            speed_count += 1u32;
        }
    }

    lags[CENTRE as usize] = 0i32;
    live[CENTRE as usize] = true;

    let mut aligned = Array::<f32>::new(STACK_FRAMES as usize);
    let centre_index = (pixel_y * width + pixel_x) as usize;
    aligned[CENTRE as usize] = centre[centre_index] * CODE_SCALE;

    aligned[0] = 0.0f32;
    if live[0] {
        let place = member_place(&tile_origins, &moves, 0u32);
        aligned[0] = shifted_sample(
            member_0, &mut tile, &mut rows, &mut taps, unit, place, width, height,
        );
    }

    aligned[1] = 0.0f32;
    if live[1] {
        let place = member_place(&tile_origins, &moves, 1u32);
        aligned[1] = shifted_sample(
            member_1, &mut tile, &mut rows, &mut taps, unit, place, width, height,
        );
    }

    aligned[2] = 0.0f32;
    if live[2] {
        let place = member_place(&tile_origins, &moves, 2u32);
        aligned[2] = shifted_sample(
            member_2, &mut tile, &mut rows, &mut taps, unit, place, width, height,
        );
    }

    aligned[3] = 0.0f32;
    if live[3] {
        let place = member_place(&tile_origins, &moves, 3u32);
        aligned[3] = shifted_sample(
            member_3, &mut tile, &mut rows, &mut taps, unit, place, width, height,
        );
    }

    let mut neighbours = Array::<u32>::new(STACK_MEMBERS as usize);
    for member in 0..STACK_MEMBERS {
        neighbours[member as usize] = towards_centre(&lags, &live, member);
    }

    // Each member's squared differences to the centre and to its neighbour, then the lag energies.
    let slot = unit as usize;
    let unit_stride = CELL_UNITS as usize;
    let centre_sample = aligned[CENTRE as usize];
    for member in 0..STACK_MEMBERS {
        let index = member as usize;
        let neighbour = neighbours[index] as usize;
        let to_centre = aligned[index] - centre_sample;
        let to_neighbour = aligned[index] - aligned[neighbour];
        let counted = select(live[index], 1.0f32, 0.0f32);
        sums[index * unit_stride + slot] = to_centre * to_centre * counted;
        sums[(index + STACK_MEMBERS as usize) * unit_stride + slot] = to_neighbour * to_neighbour * counted;
    }

    sums[LAG_SUMS as usize * unit_stride + slot] = lag_energy(&aligned, &lags, &live, 1i32);
    sums[(LAG_SUMS + 1) as usize * unit_stride + slot] = lag_energy(&aligned, &lags, &live, 2i32);

    sync_cube();

    reduce_sums(&mut sums, unit, STACK_SUMS);

    let pixel_count = CELL_UNITS as f32;
    let mut neighbour_differences = Array::<f32>::new(STACK_MEMBERS as usize);
    let mut live_differences = Array::<f32>::new(STACK_MEMBERS as usize);
    let mut live_count = 0u32;
    for member in 0..STACK_MEMBERS {
        let index = member as usize;
        let to_centre = sums[index * unit_stride] / pixel_count;
        let to_neighbour = sums[(index + STACK_MEMBERS as usize) * unit_stride] / pixel_count;
        neighbour_differences[index] = to_neighbour;
        if live[index] {
            live_differences[live_count as usize] = to_centre;
            live_count += 1u32;
        }
    }

    let lag1_total = sums[LAG_SUMS as usize * unit_stride];
    let lag2_total = sums[(LAG_SUMS + 1) as usize * unit_stride];
    let lag1_pairs = lag_pairs(&lags, &live, 1i32);
    let lag2_pairs = lag_pairs(&lags, &live, 2i32);
    let lag1 = lag_reading(lag1_total, lag1_pairs);
    let lag2 = lag_reading(lag2_total, lag2_pairs);

    // Every unit has read the totals before the second reduction reuses the slots.
    sync_cube();

    let level_guess = median_of(&mut live_differences, live_count) * 0.5f32;
    let repeat_share = REPEAT_FLOOR * f32::ln(1.0f32 / REPEAT_FLOOR) / (1.0f32 - REPEAT_FLOOR);
    let threshold = 2.0f32 * level_guess * repeat_share;
    let mut groups = Array::<u32>::new(STACK_FRAMES as usize);
    let looks = merge_repeats(
        &lags,
        &live,
        &neighbours,
        &neighbour_differences,
        threshold,
        &mut groups,
    );

    let pixel_level = group_variance(&aligned, &live, &groups, looks);

    let mut frame_total = 0.0f32;
    let mut frame_count = 0.0f32;
    for frame in 0..STACK_FRAMES {
        if live[frame as usize] {
            frame_total += aligned[frame as usize];
            frame_count += 1.0f32;
        }
    }

    let temporal_mean = frame_total / frame_count;
    rows[slot] = temporal_mean;

    sync_cube();

    let local_x = unit % CELL_SIZE;
    let local_y = unit / CELL_SIZE;
    let gradient_x = cell_gradient(&rows, local_x, local_y, 1u32, 0u32);
    let gradient_y = cell_gradient(&rows, local_x, local_y, 0u32, 1u32);
    let box_mean = cell_box_mean(&rows, local_x, local_y);
    let high_pass = temporal_mean - box_mean;

    let mut blue = CHROMA_NEUTRAL.runtime();
    let mut red = CHROMA_NEUTRAL.runtime();
    if has_chroma {
        let chroma_x = u32::min(pixel_x >> chroma_shift_x, chroma_width - 1);
        let chroma_y = u32::min(pixel_y >> chroma_shift_y, chroma_height - 1);
        let chroma_index = ((chroma_y * chroma_width + chroma_x) * 2u32) as usize;
        blue = chroma[chroma_index] * CODE_SCALE;
        red = chroma[chroma_index + 1] * CODE_SCALE;
    }

    sums[SUM_LEVEL as usize * unit_stride + slot] = pixel_level;
    sums[SUM_GRADIENT as usize * unit_stride + slot] = gradient_x * gradient_x + gradient_y * gradient_y;
    sums[SUM_DETAIL as usize * unit_stride + slot] = high_pass * high_pass;
    sums[SUM_LUMA as usize * unit_stride + slot] = temporal_mean;
    sums[SUM_CB as usize * unit_stride + slot] = blue;
    sums[SUM_CR as usize * unit_stride + slot] = red;
    sums[CELL_MIN as usize * unit_stride + slot] = temporal_mean;
    sums[CELL_MAX as usize * unit_stride + slot] = temporal_mean;

    sync_cube();

    reduce_sums(&mut sums, unit, CELL_SUMS);
    reduce_extremes(&mut sums, unit);

    if unit == 0u32 {
        let base = (cell * FIELDS) as usize;
        let mut level = sums[SUM_LEVEL as usize * unit_stride] / pixel_count;
        if looks < 2u32 {
            level = no_value();
        }

        out[base + LEVEL as usize] = level;
        out[base + GRADIENT as usize] = sums[SUM_GRADIENT as usize * unit_stride] / pixel_count;
        out[base + DETAIL as usize] = sums[SUM_DETAIL as usize * unit_stride] / pixel_count;
        out[base + MOTION as usize] = median_of(&mut speeds, speed_count);
        out[base + LAG1 as usize] = lag1;
        out[base + LAG2 as usize] = lag2;
        out[base + LUMA as usize] = sums[SUM_LUMA as usize * unit_stride] / pixel_count;
        out[base + LUMA_MIN as usize] = sums[CELL_MIN as usize * unit_stride];
        out[base + LUMA_MAX as usize] = sums[CELL_MAX as usize * unit_stride];
        out[base + CB as usize] = sums[SUM_CB as usize * unit_stride] / pixel_count;
        out[base + CR as usize] = sums[SUM_CR as usize * unit_stride] / pixel_count;
        out[base + LOOKS as usize] = looks as f32;
    }
}

/// Where a member's shift tile starts and the sub-pixel offset it is shifted by.
#[derive(CubeType)]
struct MemberPlace {
    tile_x: i32,
    tile_y: i32,
    offset_x: f32,
    offset_y: f32,
}

#[cube]
fn member_place(tile_origins: &Array<i32>, moves: &Array<f32>, member: u32) -> MemberPlace {
    let pair = (2u32 * member) as usize;

    MemberPlace {
        tile_x: tile_origins[pair],
        tile_y: tile_origins[pair + 1],
        offset_x: moves[pair],
        offset_y: moves[pair + 1],
    }
}

/// Clamps `value` to a position between 0 and `limit - 1`.
#[cube]
fn clamp_to(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let capped = i32::min(value, last);
    let clamped = i32::max(capped, 0);

    clamped as u32
}

#[cube]
fn no_value() -> f32 {
    f32::reinterpret(NAN_BITS)
}

/// The weight of a periodic sinc on a [SHIFT_TILE] tile at `distance`.
///
/// It is the inverse DFT of a phase shift, so it equals 1 at a distance of 0.
#[cube]
fn periodic_sinc(distance: f32) -> f32 {
    let tile = SHIFT_TILE as f32;
    let numerator = f32::sin(PI * distance);
    let denominator = tile * f32::sin(PI * distance / tile);
    let near_zero = f32::abs(distance) < TAP_EPSILON;
    let safe_denominator = select(near_zero, 1.0f32, denominator);

    select(near_zero, 1.0f32, numerator / safe_denominator)
}

/// The sample at this unit's pixel of a member's cell, moved to `place` and phase shifted.
///
/// Every unit of the cube must call it, since it syncs the cube.
#[cube]
fn shifted_sample(
    plane: &[f32],
    tile: &mut Shared<[f32]>,
    rows: &mut Shared<[f32]>,
    taps: &mut Shared<[f32]>,
    unit: u32,
    place: MemberPlace,
    width: u32,
    height: u32,
) -> f32 {
    let along_y = unit >= SHIFT_TAPS;
    let tap = unit % SHIFT_TAPS;
    let offset = select(along_y, place.offset_y, place.offset_x);
    let distance = tap as f32 - TAP_CENTRE as f32 + offset;
    taps[unit as usize] = periodic_sinc(distance);

    let mut pixel = unit;
    while pixel < TILE_PIXELS {
        let sample_x = clamp_to(place.tile_x + (pixel % SHIFT_TILE) as i32, width);
        let sample_y = clamp_to(place.tile_y + (pixel / SHIFT_TILE) as i32, height);
        let source = (sample_y * width + sample_x) as usize;
        tile[pixel as usize] = plane[source] * CODE_SCALE;
        pixel += CELL_UNITS;
    }

    sync_cube();

    let mut index = unit;
    while index < ROW_PIXELS {
        let row = index / CELL_SIZE;
        let column = index % CELL_SIZE;
        let row_start = row * SHIFT_TILE;
        let mut total = 0.0f32;

        #[unroll]
        for source in 0..SHIFT_TILE {
            let weight = taps[(column + SHIFT_TILE - 1 - source) as usize];
            total += tile[(row_start + source) as usize] * weight;
        }

        rows[index as usize] = total;
        index += CELL_UNITS;
    }

    sync_cube();

    let column = unit % CELL_SIZE;
    let row = unit / CELL_SIZE;
    let mut total = 0.0f32;

    #[unroll]
    for source in 0..SHIFT_TILE {
        let weight = taps[(SHIFT_TAPS + row + SHIFT_TILE - 1 - source) as usize];
        total += rows[(source * CELL_SIZE + column) as usize] * weight;
    }

    // Every unit has read the tile and taps before the next member overwrites them.
    sync_cube();

    total
}

/// The live frame next to `member` towards the centre, the centre when none sits between.
#[cube]
fn towards_centre(lags: &Array<i32>, live: &Array<bool>, member: u32) -> u32 {
    let lag = lags[member as usize];
    let mut nearest = CENTRE.runtime();
    let mut nearest_distance = 0i32;

    for other in 0..STACK_MEMBERS {
        let other_lag = lags[other as usize];
        let distance = i32::abs(other_lag);
        let same_side = other_lag * lag > 0i32;
        let between = distance < i32::abs(lag) && distance > nearest_distance;
        if live[other as usize] && same_side && between {
            nearest = other;
            nearest_distance = distance;
        }
    }

    nearest
}

/// Assigns each live frame a group, a repeat joining the group of the frame it repeats.
///
/// Members are placed outwards from the centre, so a neighbour's group is always set first. It
/// returns the group count.
#[cube]
fn merge_repeats(
    lags: &Array<i32>,
    live: &Array<bool>,
    neighbours: &Array<u32>,
    neighbour_differences: &Array<f32>,
    threshold: f32,
    groups: &mut Array<u32>,
) -> u32 {
    let mut furthest = 0u32;
    for frame in 0..STACK_FRAMES {
        groups[frame as usize] = 0u32;
        let distance = i32::abs(lags[frame as usize]) as u32;
        if live[frame as usize] {
            furthest = u32::max(furthest, distance);
        }
    }

    let mut looks = 1u32;
    for distance in 1..(furthest + 1) {
        for member in 0..STACK_MEMBERS {
            let index = member as usize;
            let at_distance = i32::abs(lags[index]) as u32 == distance;
            if live[index] && at_distance {
                let neighbour = neighbours[index] as usize;
                if neighbour_differences[index] <= threshold {
                    groups[index] = groups[neighbour];
                } else {
                    groups[index] = looks;
                    looks += 1u32;
                }
            }
        }
    }

    looks
}

/// This pixel's variance of the group means, `ddof = 1`, or 0 with fewer than 2 groups.
///
/// It sums squared deviations about the average group mean, which keeps faint grain on bright
/// content accurate in f32.
#[cube]
fn group_variance(aligned: &Array<f32>, live: &Array<bool>, groups: &Array<u32>, looks: u32) -> f32 {
    let mut group_sums = Array::<f32>::new(STACK_FRAMES as usize);
    let mut group_sizes = Array::<f32>::new(STACK_FRAMES as usize);
    for group in 0..STACK_FRAMES {
        group_sums[group as usize] = 0.0f32;
        group_sizes[group as usize] = 0.0f32;
    }

    for frame in 0..STACK_FRAMES {
        if live[frame as usize] {
            let group = groups[frame as usize] as usize;
            group_sums[group] += aligned[frame as usize];
            group_sizes[group] += 1.0f32;
        }
    }

    let mut mean_total = 0.0f32;
    for group in 0..looks {
        let mean = group_sums[group as usize] / group_sizes[group as usize];
        group_sums[group as usize] = mean;
        mean_total += mean;
    }

    let count = looks as f32;
    let average = mean_total / count;
    let mut spread = 0.0f32;
    for group in 0..looks {
        let deviation = group_sums[group as usize] - average;
        spread += deviation * deviation;
    }

    let degrees = f32::max(count - 1.0f32, 1.0f32);

    select(looks >= 2u32, spread / degrees, 0.0f32)
}

/// The gradient of the cell's temporal mean at `(x, y)` along `(step_x, step_y)`.
///
/// It takes central differences inside the cell and one-sided ones on its edges.
#[cube]
fn cell_gradient(mean: &Shared<[f32]>, x: u32, y: u32, step_x: u32, step_y: u32) -> f32 {
    let position = x * step_x + y * step_y;
    let last = CELL_SIZE - 1;
    let before = select(position == 0u32, position, position - 1u32);
    let after = select(position == last, position, position + 1u32);
    let span = (after - before) as f32;

    let before_x = select(step_x == 1u32, before, x);
    let before_y = select(step_y == 1u32, before, y);
    let after_x = select(step_x == 1u32, after, x);
    let after_y = select(step_y == 1u32, after, y);
    let lower = mean[(before_y * CELL_SIZE + before_x) as usize];
    let upper = mean[(after_y * CELL_SIZE + after_x) as usize];

    (upper - lower) / span
}

/// The 3x3 box mean of the cell's temporal mean at `(x, y)`, repeating the cell's edges.
#[cube]
fn cell_box_mean(mean: &Shared<[f32]>, x: u32, y: u32) -> f32 {
    let mut total = 0.0f32;

    #[unroll]
    for tap in 0..9u32 {
        let column = clamp_to(x as i32 + (tap % 3) as i32 - 1, CELL_SIZE);
        let row = clamp_to(y as i32 + (tap / 3) as i32 - 1, CELL_SIZE);
        total += mean[(row * CELL_SIZE + column) as usize];
    }

    total / 9.0f32
}

/// Sums the first `count` slots of `sums` over the cube's units into each slot's first value.
///
/// Every unit of the cube must call it, since it syncs the cube.
#[cube]
fn reduce_sums(sums: &mut Shared<[f32]>, unit: u32, #[comptime] count: u32) {
    let slot = unit as usize;

    #[unroll]
    for round in 0..REDUCE_ROUNDS {
        let stride = comptime!(CELL_UNITS >> (round + 1));
        if unit < stride {
            let partner = slot + stride as usize;

            #[unroll]
            for sum in 0..count {
                let base = (sum * CELL_UNITS) as usize;
                sums[base + slot] += sums[base + partner];
            }
        }

        sync_cube();
    }
}

/// Reduces the [CELL_MIN] slot to its minimum and the [CELL_MAX] slot to its maximum.
///
/// Every unit of the cube must call it, since it syncs the cube.
#[cube]
fn reduce_extremes(sums: &mut Shared<[f32]>, unit: u32) {
    let slot = unit as usize;
    let low_base = (CELL_MIN * CELL_UNITS) as usize;
    let high_base = (CELL_MAX * CELL_UNITS) as usize;

    #[unroll]
    for round in 0..REDUCE_ROUNDS {
        let stride = comptime!(CELL_UNITS >> (round + 1));
        if unit < stride {
            let partner = slot + stride as usize;
            let low = f32::min(sums[low_base + slot], sums[low_base + partner]);
            let high = f32::max(sums[high_base + slot], sums[high_base + partner]);
            sums[low_base + slot] = low;
            sums[high_base + slot] = high;
        }

        sync_cube();
    }
}

/// This pixel's half squared differences, summed over the live frame pairs `gap` frames apart.
#[cube]
fn lag_energy(aligned: &Array<f32>, lags: &Array<i32>, live: &Array<bool>, gap: i32) -> f32 {
    let mut energy = 0.0f32;
    for first in 0..STACK_FRAMES {
        for second in first + 1..STACK_FRAMES {
            let both = live[first as usize] && live[second as usize];
            let apart = i32::abs(lags[first as usize] - lags[second as usize]);
            let difference = aligned[first as usize] - aligned[second as usize];
            let half_square = difference * difference * 0.5f32;
            energy += select(both && apart == gap, half_square, 0.0f32);
        }
    }

    energy
}

/// The live frame pairs `gap` frames apart.
#[cube]
fn lag_pairs(lags: &Array<i32>, live: &Array<bool>, gap: i32) -> u32 {
    let mut pairs = 0u32;
    for first in 0..STACK_FRAMES {
        for second in first + 1..STACK_FRAMES {
            let both = live[first as usize] && live[second as usize];
            let apart = i32::abs(lags[first as usize] - lags[second as usize]);
            pairs += select(both && apart == gap, 1u32, 0u32);
        }
    }

    pairs
}

/// Half the mean squared difference per pixel of `pairs` frame pairs, NaN with no pair.
#[cube]
fn lag_reading(total: f32, pairs: u32) -> f32 {
    let mut reading = no_value();
    if pairs > 0u32 {
        let samples = (pairs * CELL_UNITS) as f32;
        reading = total / samples;
    }

    reading
}

/// The median of the first `count` values, sorting them in place, NaN when `count` is 0.
#[cube]
fn median_of(values: &mut Array<f32>, count: u32) -> f32 {
    for _ in 0..count {
        for index in 1..count {
            let lower = values[(index - 1) as usize];
            let upper = values[index as usize];
            if lower > upper {
                values[(index - 1) as usize] = upper;
                values[index as usize] = lower;
            }
        }
    }

    let mut median = no_value();
    if count > 0u32 {
        let half = count / 2u32;
        let odd = count & 1u32;
        let middle = values[half as usize];
        let below = values[(half + odd - 1u32) as usize];
        median = (middle + below) * 0.5f32;
    }

    median
}
