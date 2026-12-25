use core::f32::consts::PI;

use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{CB, CR, DETAIL, FIELDS, GRADIENT, LAG1, LAG2, LEVEL, LOOKS, LUMA, LUMA_MAX, LUMA_MIN, MOTION};
use crate::helpers::{
    ffma,
    fmax,
    fmin,
    fround,
    fsin,
    fsqrt,
    plane_max,
    plane_min_f32,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};
use crate::noise::{CELL_SIZE, STATS_CUT};

/// Members of a cell stack besides its centre.
const STACK_MEMBERS: u32 = 4;

/// Frames of a stack, its members then the centre.
const STACK_FRAMES: u32 = STACK_MEMBERS + 1;

/// The centre's index among the stack's frames.
const CENTRE: u32 = STACK_MEMBERS;

/// Threads in one [scene_cell_readings] workgroup, one per pixel of a cell.
const CELL_UNITS: u32 = CELL_SIZE * CELL_SIZE;

/// Pixels either side of a cell on its shift tile.
const SHIFT_MARGIN: u32 = 8;

/// The side of the shift tile, odd so the phase shift keeps the samples real.
const SHIFT_TILE: u32 = CELL_SIZE + 2 * SHIFT_MARGIN + 1;

/// The pixels of one shift tile.
const TILE_PIXELS: u32 = SHIFT_TILE * SHIFT_TILE;

/// Samples of the tile's rows once shifted along x, kept only in the cell's columns.
const ROW_PIXELS: u32 = SHIFT_TILE * CELL_SIZE;

/// The first word of the shift filter's taps, which follow the shifted rows in one array.
///
/// RADV turns a 64 word array that each thread writes at its own index into subgroup shuffles,
/// which run slower here than shared loads, so the taps have no array of their own.
const TAPS_BASE: u32 = ROW_PIXELS;

/// The shared words of the shifted rows and the taps.
const ROW_WORDS: usize = (ROW_PIXELS + CELL_UNITS) as usize;

/// Taps of the shift filter along one axis, one per distance from a tile pixel to a cell pixel.
const SHIFT_TAPS: u32 = SHIFT_TILE + CELL_SIZE - 1;

/// The distance of tap 0 below the tap whose distance is 0.
const TAP_CENTRE: f32 = (SHIFT_TILE - 1 - SHIFT_MARGIN) as f32;

const _: () = assert!(
    2 * SHIFT_TAPS == CELL_UNITS,
    "each thread computes one tap of one axis"
);

/// Maximum subgroups in one workgroup, sized for 16-wide subgroups.
const MAX_SUBGROUPS: u32 = CELL_UNITS / 16;

const _: () = assert!(
    CELL_UNITS.is_multiple_of(16) && MAX_SUBGROUPS == 4,
    "the reduction scratch fits 16-wide subgroups"
);

/// Sums of the first reduction.
///
/// These are each member's difference to the centre and to its neighbour towards the centre, then
/// the lag 1 and lag 2 energies.
const STACK_SUMS: u32 = 2 * STACK_MEMBERS + 2;

/// The first reduction's slot of the lag 1 energy, the lag 2 energy follows.
const LAG_SUMS: u32 = 2 * STACK_MEMBERS;

/// Sums of the second reduction.
const CELL_SUMS: u32 = 4;

/// The second reduction's minimum slot.
const CELL_MIN: u32 = CELL_SUMS;

/// The second reduction's maximum slot.
const CELL_MAX: u32 = CELL_SUMS + 1;

/// The second reduction's slot of the grain level.
const SUM_LEVEL: u32 = 0;

/// The second reduction's slot of the squared gradient.
const SUM_GRADIENT: u32 = 1;

/// The second reduction's slot of the squared high-pass.
const SUM_DETAIL: u32 = 2;

/// The second reduction's slot of the temporal mean.
const SUM_LUMA: u32 = 3;

/// The shared sums both reductions use, [MAX_SUBGROUPS] values per slot.
const REDUCE_SLOTS: u32 = STACK_SUMS;

const _: () = assert!(
    CELL_MAX < REDUCE_SLOTS,
    "the second reduction fits the first one's slots"
);

/// The shared words of the reduction slots.
const SUM_WORDS: usize = (REDUCE_SLOTS * MAX_SUBGROUPS) as usize;

const _: () = assert!(
    STACK_MEMBERS == 4 && STACK_FRAMES == 5 && SHIFT_TILE == 25,
    "the member, frame and tap loops unroll these counts"
);
const _: () = assert!(
    CELL_SIZE == 8 && SHIFT_TAPS == 32 && REDUCE_SLOTS == 10,
    "the bit shifts and reduction loops assume these sizes"
);

/// The words of the push constants' lag table, five per member.
const MEMBER_WORDS: u32 = 5;

/// Minimum noise-independent forward-backward confidence required for a member to join a cell stack.
const CONF_SCENE_MIN: f32 = 0.25;

/// The scale from a plane's values between 0 and 1 to 8-bit codes.
const CODE_SCALE: f32 = 255.0;

/// The Cb and Cr each reading holds, neutral grey in 8-bit codes.
const CHROMA_NEUTRAL: f32 = 128.0;

/// Distances below this read the shift filter's limit of 1 at 0.
const TAP_EPSILON: f32 = 1.0e-6;

/// A quiet NaN, which marks a field with no value.
const NAN_BITS: u32 = 0x7FC0_0000;

/// The share of `2 * level` a repeated member's residual reaches.
///
/// It is `F * ln(1 / F) / (1 - F)` for the repeat floor `F` of 0.1, rounded to `f32`.
const REPEAT_SHARE: f32 = 0.255_842_8;

/// One member's entry in the lag table.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct StackMemberEntry {
    /// The member's lag from the centre.
    pub lag: i32,
    /// The first word of the member's vectors and offsets in the pass ring.
    pub vector_base: u32,
    /// The first word of the member's confidence plane in the pass ring.
    pub conf_base: u32,
    /// The first word of the member's pair stats in the pass ring.
    pub stats_base: u32,
    /// 1 when the stack holds the member.
    pub present: u32,
}

/// Push constants for [scene_cell_readings].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellReadingsParams {
    /// The frame's width in pixels.
    pub width: u32,
    /// The frame's height in pixels.
    pub height: u32,
    /// The fine blocks across the frame.
    pub blocks_x: u32,
    /// The fine blocks down the frame.
    pub blocks_y: u32,
    /// Horizontal subsampling shift from the motion field to this plane.
    pub shift_x: u32,
    /// Vertical subsampling shift from the motion field to this plane.
    pub shift_y: u32,
    /// Words between consecutive pixels in the plane buffer.
    pub channel_stride: u32,
    /// Word offset of the sampled channel within each pixel.
    pub channel_offset: u32,
    /// The lag table, one entry per member slot.
    pub members: [StackMemberEntry; STACK_MEMBERS as usize],
}

const _: () = assert!(
    size_of::<StackMemberEntry>() == (MEMBER_WORDS * 4) as usize,
    "a lag table entry holds five words"
);

/// Where a member's shift tile starts and the sub-pixel offset it is shifted by.
#[derive(Copy, Clone)]
struct MemberPlace {
    /// The tile's left column, which may lie outside the frame.
    tile_x: i32,
    /// The tile's top row, which may lie outside the frame.
    tile_y: i32,
    /// The sub-pixel shift along x.
    offset_x: f32,
    /// The sub-pixel shift along y.
    offset_y: f32,
}

impl MemberPlace {
    const ZERO: MemberPlace = MemberPlace {
        tile_x: 0,
        tile_y: 0,
        offset_x: 0.0,
        offset_y: 0.0,
    };
}

/// The shared memory one member's phase shift works in.
struct ShiftScratch<'a> {
    /// The member's tile, in 8-bit codes.
    tile: &'a mut [f32; TILE_PIXELS as usize],
    /// The tile's rows once shifted along x, then from [TAPS_BASE] the filter taps along x and y.
    rows: &'a mut [f32; ROW_WORDS],
}

/// The size of a plane and the side of its shift tile.
#[derive(Copy, Clone)]
struct ShiftFrame {
    /// The plane's width in pixels.
    width: u32,
    /// The plane's height in pixels.
    height: u32,
    /// Words between consecutive pixels in the plane buffer.
    channel_stride: u32,
    /// Word offset of the sampled channel within each pixel.
    channel_offset: u32,
    /// [SHIFT_TILE] as an `f32`, the period of the shift filter.
    tile_size: f32,
}

/// Reads each 8x8 cell's grain from its five frame stack, writing [FIELDS] values per cell.
///
/// Each member moves by the whole-pixel vector of the fine block at the cell's origin, then by its
/// sub-pixel offset through a DFT phase shift on a tile [SHIFT_MARGIN] pixels wider on each side.
/// The phase shift is a periodic sinc filter, separable along x and y. Samples past the plane's
/// edges repeat the edge.
///
/// A member repeats its neighbour towards the centre when their mean squared difference is at most
/// `2 * level * F * ln(1 / F) / (1 - F)`, with `F` the repeat floor and `level` half the median
/// member to centre difference. Repeats merge with the frame they repeat before the variance, and
/// members whose lag is cut are left out. Cb and Cr hold [CHROMA_NEUTRAL].
///
/// One workgroup runs per cell, one thread per pixel. Every member read comes from a clamped index
/// ahead of any branch, and every barrier sits under a branch that is uniform across the
/// workgroup. `tile_size_bits` holds [SHIFT_TILE] and `box_taps_bits` the 9 taps of the box mean,
/// both as `f32` bits, so each stays a true division.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "the reading binds five frames, the pass ring and its scratch"
)]
pub fn scene_cell_readings(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(num_workgroups)] workgroups: UVec3,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(spec_constant(id = 0))] tile_size_bits: u32,
    #[spirv(spec_constant(id = 1))] box_taps_bits: u32,
    #[spirv(push_constant)] params: &CellReadingsParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] member_0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] member_1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] member_2: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] member_3: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] offsets: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] stats: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] confidence: &[f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_PIXELS as usize],
    #[spirv(workgroup)] rows: &mut [f32; ROW_WORDS],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
) {
    let tile_size = f32::from_bits(tile_size_bits);
    let box_taps = f32::from_bits(box_taps_bits);
    let width = params.width;
    let height = params.height;

    let unit = local_id.x;
    let cell_x = workgroup_id.x;
    let cell_y = workgroup_id.y;
    let cell = cell_y * workgroups.x + cell_x;
    let origin_x = (cell_x * CELL_SIZE) as i32;
    let origin_y = (cell_y * CELL_SIZE) as i32;
    let local_x = unit & (CELL_SIZE - 1);
    let local_y = unit >> 3;
    let pixel_x = clamp_to(origin_x + local_x as i32, width);
    let pixel_y = clamp_to(origin_y + local_y as i32, height);

    let raw_planes = udiv_unchecked(CELL_UNITS, plane_dim);
    let planes = raw_planes.max(1);
    let subgroup = udiv_unchecked(unit, plane_dim);

    // The fine block whose step cell starts at the cell's origin.
    let step_x = 2_u32 << params.shift_x;
    let step_y = 2_u32 << params.shift_y;
    let block_x = (cell_x * step_x).min(params.blocks_x - 1);
    let block_y = (cell_y * step_y).min(params.blocks_y - 1);
    let block = block_y * params.blocks_x + block_x;
    let scale_x = (1_u32 << params.shift_x) as f32;
    let scale_y = (1_u32 << params.shift_y) as f32;

    let mut lags = [0_i32; STACK_FRAMES as usize];
    let mut member_live = [0_u32; STACK_MEMBERS as usize];
    let mut places = [MemberPlace::ZERO; STACK_MEMBERS as usize];
    let mut speeds = [0.0_f32; STACK_MEMBERS as usize];
    let mut speed_count = 0_u32;

    unroll!(MEMBER in 0..4 => {
        let index = MEMBER as usize;
        let entry = params.members[index];
        let cut_word = read_unchecked(stats, entry.stats_base + STATS_CUT);
        let source = entry.vector_base + block * 2;
        let vector_x = read_unchecked(vectors, source);
        let vector_y = read_unchecked(vectors, source + 1);
        let offset_x = read_unchecked(offsets, source);
        let offset_y = read_unchecked(offsets, source + 1);

        let present = entry.present != 0;
        let conf = read_unchecked(confidence, entry.conf_base + block);
        let joins = present & (cut_word == 0) & (conf >= CONF_SCENE_MIN);
        lags[index] = entry.lag;
        member_live[index] = u32::from(joins);

        if joins {
            let moved_x = (vector_x as f32 + offset_x) / scale_x;
            let moved_y = (vector_y as f32 + offset_y) / scale_y;
            let whole_x = fround(moved_x) as i32;
            let whole_y = fround(moved_y) as i32;
            let frac_x = moved_x - whole_x as f32;
            let frac_y = moved_y - whole_y as f32;
            places[index] = MemberPlace {
                tile_x: origin_x + whole_x - SHIFT_MARGIN as i32,
                tile_y: origin_y + whole_y - SHIFT_MARGIN as i32,
                offset_x: frac_x,
                offset_y: frac_y,
            };

            let moved_y_square = moved_y * moved_y;
            let moved_square = ffma(moved_x, moved_x, moved_y_square);
            let distance = fsqrt(moved_square);
            let lag_frames = entry.lag.abs() as f32;
            write_unchecked(&mut speeds, speed_count, distance / lag_frames);
            speed_count += 1;
        }
    });

    let live = [member_live[0], member_live[1], member_live[2], member_live[3], 1];

    let frame = ShiftFrame {
        width,
        height,
        channel_stride: params.channel_stride,
        channel_offset: params.channel_offset,
        tile_size,
    };
    let mut scratch = ShiftScratch { tile, rows };
    let mut aligned = [0.0_f32; STACK_FRAMES as usize];
    let centre_pixel = pixel_y * width + pixel_x;
    let centre_index = centre_pixel * params.channel_stride + params.channel_offset;
    let centre_value = read_unchecked(centre, centre_index);
    aligned[CENTRE as usize] = centre_value * CODE_SCALE;

    if live[0] != 0 {
        aligned[0] = shifted_sample(member_0, &mut scratch, unit, places[0], frame);
    }

    if live[1] != 0 {
        aligned[1] = shifted_sample(member_1, &mut scratch, unit, places[1], frame);
    }

    if live[2] != 0 {
        aligned[2] = shifted_sample(member_2, &mut scratch, unit, places[2], frame);
    }

    if live[3] != 0 {
        aligned[3] = shifted_sample(member_3, &mut scratch, unit, places[3], frame);
    }

    let mut mean_partials = [0.0_f32; STACK_FRAMES as usize];
    unroll!(FRAME in 0..5 => {
        mean_partials[FRAME as usize] = plane_sum(aligned[FRAME as usize]);
    });

    if plane_lane == 0 {
        unroll!(FRAME in 0..5 => {
            write_unchecked(
                sums,
                FRAME * MAX_SUBGROUPS + subgroup,
                mean_partials[FRAME as usize],
            );
        });
    }

    sync_cube();

    let pixel_count = CELL_UNITS as f32;
    let bessel_count = (CELL_UNITS - 1) as f32;
    let mut demeaned = [0.0_f32; STACK_FRAMES as usize];
    unroll!(FRAME in 0..5 => {
        let index = FRAME as usize;
        let frame_total = sum_subgroups(sums, FRAME, planes);
        let frame_mean = frame_total / pixel_count;
        demeaned[index] = aligned[index] - frame_mean;
    });

    // Every thread has read the spatial mean totals before the stack reduction reuses `sums`.
    sync_cube();

    let mut neighbours = [0_u32; STACK_MEMBERS as usize];
    unroll!(MEMBER in 0..4 => {
        neighbours[MEMBER as usize] = towards_centre(&lags, &live, MEMBER);
    });

    // Each member's squared differences to the centre and to its neighbour, then the lag energies.
    let centre_sample = demeaned[CENTRE as usize];
    let mut stack_partials = [0.0_f32; STACK_SUMS as usize];
    unroll!(MEMBER in 0..4 => {
        let index = MEMBER as usize;
        let neighbour_sample = read_unchecked(&demeaned, neighbours[index]);
        let to_centre = demeaned[index] - centre_sample;
        let to_neighbour = demeaned[index] - neighbour_sample;
        let counted = if live[index] != 0 { 1.0_f32 } else { 0.0 };
        let centre_square = to_centre * to_centre;
        let neighbour_square = to_neighbour * to_neighbour;
        let centre_masked = centre_square * counted;
        let neighbour_masked = neighbour_square * counted;
        stack_partials[index] = plane_sum(centre_masked);
        stack_partials[(MEMBER + STACK_MEMBERS) as usize] = plane_sum(neighbour_masked);
    });

    let lag1_energy = lag_energy(&demeaned, &lags, &live, 1);
    let lag2_energy = lag_energy(&demeaned, &lags, &live, 2);
    stack_partials[LAG_SUMS as usize] = plane_sum(lag1_energy);
    stack_partials[(LAG_SUMS + 1) as usize] = plane_sum(lag2_energy);

    if plane_lane == 0 {
        unroll!(SLOT in 0..10 => {
            write_unchecked(
                sums,
                SLOT * MAX_SUBGROUPS + subgroup,
                stack_partials[SLOT as usize],
            );
        });
    }

    sync_cube();

    let mut neighbour_differences = [0.0_f32; STACK_MEMBERS as usize];
    let mut live_differences = [0.0_f32; STACK_MEMBERS as usize];
    let mut live_count = 0_u32;
    unroll!(MEMBER in 0..4 => {
        let index = MEMBER as usize;
        let centre_total = sum_subgroups(sums, MEMBER, planes);
        let neighbour_total = sum_subgroups(sums, MEMBER + STACK_MEMBERS, planes);
        let to_centre = centre_total / bessel_count;
        neighbour_differences[index] = neighbour_total / bessel_count;

        if live[index] != 0 {
            write_unchecked(&mut live_differences, live_count, to_centre);
            live_count += 1;
        }
    });

    let lag1_total = sum_subgroups(sums, LAG_SUMS, planes);
    let lag2_total = sum_subgroups(sums, LAG_SUMS + 1, planes);
    let lag1_pairs = lag_pairs(&lags, &live, 1);
    let lag2_pairs = lag_pairs(&lags, &live, 2);
    let lag1 = lag_reading(lag1_total, lag1_pairs);
    let lag2 = lag_reading(lag2_total, lag2_pairs);

    let median_difference = median_of(&mut live_differences, live_count);
    let level_guess = median_difference * 0.5;
    let doubled_guess = 2.0 * level_guess;
    let threshold = doubled_guess * REPEAT_SHARE;
    let neighbourhood = Neighbourhood {
        lags: &lags,
        live: &live,
        neighbours: &neighbours,
        differences: &neighbour_differences,
    };
    let mut groups = [0_u32; STACK_FRAMES as usize];
    let looks = merge_repeats(&neighbourhood, threshold, &mut groups);
    let pixel_level = group_variance(&demeaned, &live, &groups, looks);

    let mut frame_total = 0.0_f32;
    let mut frame_count = 0.0_f32;
    unroll!(FRAME in 0..5 => {
        if live[FRAME as usize] != 0 {
            frame_total += aligned[FRAME as usize];
            frame_count += 1.0;
        }
    });

    let temporal_mean = frame_total / frame_count;
    let centre_pixel = aligned[CENTRE as usize];
    write_unchecked(scratch.rows, unit, centre_pixel);

    // Every thread has read the first reduction's totals and written its centre pixel.
    sync_cube();

    let centre_pixels = &*scratch.rows;
    let gradient_x = cell_gradient(centre_pixels, local_x, local_y, 1, 0);
    let gradient_y = cell_gradient(centre_pixels, local_x, local_y, 0, 1);
    let box_mean = cell_box_mean(centre_pixels, local_x, local_y, box_taps);
    let high_pass = centre_pixel - box_mean;

    let gradient_y_square = gradient_y * gradient_y;
    let gradient_square = ffma(gradient_x, gradient_x, gradient_y_square);
    let detail_square = high_pass * high_pass;
    let level_plane = plane_sum(pixel_level);
    let gradient_plane = plane_sum(gradient_square);
    let detail_plane = plane_sum(detail_square);
    let luma_plane = plane_sum(temporal_mean);
    let min_plane = plane_min_f32(temporal_mean);
    let max_plane = plane_max(temporal_mean);

    if plane_lane == 0 {
        write_unchecked(sums, SUM_LEVEL * MAX_SUBGROUPS + subgroup, level_plane);
        write_unchecked(sums, SUM_GRADIENT * MAX_SUBGROUPS + subgroup, gradient_plane);
        write_unchecked(sums, SUM_DETAIL * MAX_SUBGROUPS + subgroup, detail_plane);
        write_unchecked(sums, SUM_LUMA * MAX_SUBGROUPS + subgroup, luma_plane);
        write_unchecked(sums, CELL_MIN * MAX_SUBGROUPS + subgroup, min_plane);
        write_unchecked(sums, CELL_MAX * MAX_SUBGROUPS + subgroup, max_plane);
    }

    sync_cube();

    if unit == 0 {
        let base = cell * FIELDS;
        let level_total = sum_subgroups(sums, SUM_LEVEL, planes);
        let gradient_total = sum_subgroups(sums, SUM_GRADIENT, planes);
        let detail_total = sum_subgroups(sums, SUM_DETAIL, planes);
        let luma_total = sum_subgroups(sums, SUM_LUMA, planes);
        let luma_min = min_subgroups(sums, CELL_MIN, planes);
        let luma_max = max_subgroups(sums, CELL_MAX, planes);

        let mut level = level_total / bessel_count;
        if looks < 2 {
            level = f32::from_bits(NAN_BITS);
        }

        let motion = median_of(&mut speeds, speed_count);
        write_unchecked(out, base + LEVEL, level);
        write_unchecked(out, base + GRADIENT, gradient_total / pixel_count);
        write_unchecked(out, base + DETAIL, detail_total / pixel_count);
        write_unchecked(out, base + MOTION, motion);
        write_unchecked(out, base + LAG1, lag1);
        write_unchecked(out, base + LAG2, lag2);
        write_unchecked(out, base + LUMA, luma_total / pixel_count);
        write_unchecked(out, base + LUMA_MIN, luma_min);
        write_unchecked(out, base + LUMA_MAX, luma_max);
        write_unchecked(out, base + CB, CHROMA_NEUTRAL);
        write_unchecked(out, base + CR, CHROMA_NEUTRAL);
        write_unchecked(out, base + LOOKS, looks as f32);
    }
}

/// Clamps `value` to a position between 0 and `limit - 1`.
#[inline(always)]
fn clamp_to(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let clamped = sclamp(value, 0, last);

    clamped as u32
}

/// The weight of a periodic sinc on a tile of `tile_size` pixels at `distance`.
///
/// It is the inverse DFT of a phase shift, so it equals 1 at a distance of 0.
#[inline(always)]
fn periodic_sinc(distance: f32, tile_size: f32) -> f32 {
    let angle = PI * distance;
    let numerator = fsin(angle);
    let tile_angle = angle / tile_size;
    let tile_sine = fsin(tile_angle);
    let denominator = tile_size * tile_sine;
    let near_zero = distance.abs() < TAP_EPSILON;
    let safe_denominator = if near_zero { 1.0 } else { denominator };
    let ratio = numerator / safe_denominator;

    if near_zero { 1.0 } else { ratio }
}

/// The sample at this thread's pixel of a member's cell, moved to `place` and phase shifted.
///
/// Every thread of the workgroup must call it, since it syncs the workgroup.
#[inline(always)]
fn shifted_sample(
    plane: &[f32],
    scratch: &mut ShiftScratch,
    unit: u32,
    place: MemberPlace,
    frame: ShiftFrame,
) -> f32 {
    let zero_x = place.offset_x.abs() < TAP_EPSILON;
    let zero_y = place.offset_y.abs() < TAP_EPSILON;
    if zero_x & zero_y {
        let local_x = (unit & (CELL_SIZE - 1)) as i32;
        let local_y = (unit >> 3) as i32;
        let sample_x = clamp_to(place.tile_x + SHIFT_MARGIN as i32 + local_x, frame.width);
        let sample_y = clamp_to(place.tile_y + SHIFT_MARGIN as i32 + local_y, frame.height);
        let pixel_index = sample_y * frame.width + sample_x;
        let source = pixel_index * frame.channel_stride + frame.channel_offset;
        let value = read_unchecked(plane, source);

        return value * CODE_SCALE;
    }

    let along_y = unit >= SHIFT_TAPS;
    let tap = unit & (SHIFT_TAPS - 1);
    let offset = if along_y { place.offset_y } else { place.offset_x };
    let distance = tap as f32 - TAP_CENTRE + offset;
    let weight = periodic_sinc(distance, frame.tile_size);
    write_unchecked(scratch.rows, TAPS_BASE + unit, weight);

    // Every thread loads at least one tile pixel, so the first read sits ahead of the loop.
    let ge_one = u32::from(unit >= SHIFT_TILE);
    let ge_two = u32::from(unit >= 2 * SHIFT_TILE);
    let mut tile_row = ge_one + ge_two;
    let mut tile_column = unit - tile_row * SHIFT_TILE;
    let mut pixel = unit;
    let first_source = tile_source(place, tile_column, tile_row, frame);
    let mut value = read_unchecked(plane, first_source);
    loop {
        write_unchecked(scratch.tile, pixel, value * CODE_SCALE);
        pixel += CELL_UNITS;

        if pixel >= TILE_PIXELS {
            break;
        }

        tile_row += 2;
        tile_column += 14;
        if tile_column >= SHIFT_TILE {
            tile_column -= SHIFT_TILE;
            tile_row += 1;
        }

        let source = tile_source(place, tile_column, tile_row, frame);
        value = read_unchecked(plane, source);
    }

    sync_cube();

    let mut index = unit;
    loop {
        let row = index >> 3;
        let column = index & (CELL_SIZE - 1);
        let row_start = row * SHIFT_TILE;
        let mut total = 0.0_f32;

        unroll!(SOURCE in 0..25 => {
            let weight = read_unchecked(scratch.rows, TAPS_BASE + column + SHIFT_TILE - 1 - SOURCE);
            let value = read_unchecked(scratch.tile, row_start + SOURCE);
            total = ffma(value, weight, total);
        });

        write_unchecked(scratch.rows, index, total);
        index += CELL_UNITS;

        if index >= ROW_PIXELS {
            break;
        }
    }

    sync_cube();

    let column = unit & (CELL_SIZE - 1);
    let row = unit >> 3;
    let mut total = 0.0_f32;

    unroll!(SOURCE in 0..25 => {
        let tap = TAPS_BASE + SHIFT_TAPS + row + SHIFT_TILE - 1 - SOURCE;
        let weight = read_unchecked(scratch.rows, tap);
        let value = read_unchecked(scratch.rows, SOURCE * CELL_SIZE + column);
        total = ffma(value, weight, total);
    });

    // Every thread has read the tile and taps before the next member overwrites them.
    sync_cube();

    total
}

/// The word of the plane sample at tile position `(tile_column, tile_row)` of `place`.
#[inline(always)]
fn tile_source(place: MemberPlace, tile_column: u32, tile_row: u32, frame: ShiftFrame) -> u32 {
    let sample_x = clamp_to(place.tile_x + tile_column as i32, frame.width);
    let sample_y = clamp_to(place.tile_y + tile_row as i32, frame.height);
    let pixel_index = sample_y * frame.width + sample_x;

    pixel_index * frame.channel_stride + frame.channel_offset
}

/// A frame and its distance from the centre in frames.
#[derive(Copy, Clone)]
struct Nearest {
    /// The frame's index among the stack's frames.
    frame: u32,
    /// The frame's distance from the centre, in frames.
    distance: i32,
}

/// The live frame next to `member` towards the centre, the centre when none sits between.
#[inline(always)]
fn towards_centre(lags: &[i32; 5], live: &[u32; 5], member: u32) -> u32 {
    let lag = lags[member as usize];
    let lag_distance = lag.abs();
    let mut nearest = Nearest {
        frame: CENTRE,
        distance: 0,
    };

    unroll!(OTHER in 0..4 => {
        let other_lag = lags[OTHER as usize];
        let distance = other_lag.abs();
        let same_side = other_lag * lag > 0;
        let between = (distance < lag_distance) & (distance > nearest.distance);
        let is_live = live[OTHER as usize] != 0;
        if is_live & same_side & between {
            nearest = Nearest {
                frame: OTHER,
                distance,
            };
        }
    });

    nearest.frame
}

/// What [merge_repeats] reads of each member.
struct Neighbourhood<'a> {
    /// Each frame's lag, the centre's 0.
    lags: &'a [i32; 5],
    /// Non-zero when each frame joins the stack.
    live: &'a [u32; 5],
    /// Each member's neighbour towards the centre.
    neighbours: &'a [u32; 4],
    /// Each member's mean squared difference to its neighbour.
    differences: &'a [f32; 4],
}

/// Assigns each live frame a group, a repeat joining the group of the frame it repeats.
///
/// Members are placed outwards from the centre, so a neighbour's group is always set first. It
/// returns the group count.
#[inline(always)]
fn merge_repeats(neighbourhood: &Neighbourhood, threshold: f32, groups: &mut [u32; 5]) -> u32 {
    let mut furthest = 0_u32;
    unroll!(FRAME in 0..5 => {
        let distance = neighbourhood.lags[FRAME as usize].unsigned_abs();
        if neighbourhood.live[FRAME as usize] != 0 {
            furthest = furthest.max(distance);
        }
    });

    let mut looks = 1_u32;
    if furthest == 0 {
        return looks;
    }

    let mut distance = 1_u32;
    loop {
        unroll!(MEMBER in 0..4 => {
            let index = MEMBER as usize;
            let at_distance = neighbourhood.lags[index].unsigned_abs() == distance;
            let is_live = neighbourhood.live[index] != 0;
            if is_live & at_distance {
                if neighbourhood.differences[index] <= threshold {
                    let neighbour = neighbourhood.neighbours[index];
                    groups[index] = read_unchecked(groups, neighbour);
                } else {
                    groups[index] = looks;
                    looks += 1;
                }
            }
        });

        distance += 1;

        if distance > furthest {
            break;
        }
    }

    looks
}

#[inline(always)]
fn has_group(group: u32, looks: u32) -> bool {
    group < looks
}

/// This pixel's variance of the group means, `ddof = 1`, or 0 with fewer than 2 groups.
///
/// It sums squared deviations about the average group mean, which keeps faint grain on bright
/// content accurate in f32.
#[inline(always)]
fn group_variance(aligned: &[f32; 5], live: &[u32; 5], groups: &[u32; 5], looks: u32) -> f32 {
    let mut group_sums = [0.0_f32; STACK_FRAMES as usize];
    let mut group_sizes = [0.0_f32; STACK_FRAMES as usize];

    unroll!(FRAME in 0..5 => {
        if live[FRAME as usize] != 0 {
            let group = groups[FRAME as usize];
            let group_sum = read_unchecked(&group_sums, group);
            let group_size = read_unchecked(&group_sizes, group);
            write_unchecked(&mut group_sums, group, group_sum + aligned[FRAME as usize]);
            write_unchecked(&mut group_sizes, group, group_size + 1.0);
        }
    });

    let mut mean_total = 0.0_f32;
    unroll!(GROUP in 0..5 => {
        if has_group(GROUP, looks) {
            let mean = group_sums[GROUP as usize] / group_sizes[GROUP as usize];
            group_sums[GROUP as usize] = mean;
            mean_total += mean;
        }
    });

    let count = looks as f32;
    let average = mean_total / count;
    let mut spread = 0.0_f32;
    unroll!(GROUP in 0..5 => {
        if has_group(GROUP, looks) {
            let deviation = group_sums[GROUP as usize] - average;
            spread = ffma(deviation, deviation, spread);
        }
    });

    let degrees = fmax(count - 1.0, 1.0);
    let variance = spread / degrees;

    if looks >= 2 { variance } else { 0.0 }
}

/// The gradient of the cell's centre frame at `(x, y)` along `(step_x, step_y)`.
///
/// It takes central differences inside the cell and one-sided ones on its edges.
#[inline(always)]
fn cell_gradient(pixels: &[f32; ROW_WORDS], x: u32, y: u32, step_x: u32, step_y: u32) -> f32 {
    let position = x * step_x + y * step_y;
    let last = CELL_SIZE - 1;
    let before = if position == 0 { position } else { position - 1 };
    let after = if position == last { position } else { position + 1 };
    let span = (after - before) as f32;

    let before_x = if step_x == 1 { before } else { x };
    let before_y = if step_y == 1 { before } else { y };
    let after_x = if step_x == 1 { after } else { x };
    let after_y = if step_y == 1 { after } else { y };
    let lower = read_unchecked(pixels, before_y * CELL_SIZE + before_x);
    let upper = read_unchecked(pixels, after_y * CELL_SIZE + after_x);

    (upper - lower) / span
}

/// The 3x3 box mean of the cell's centre frame at `(x, y)`, repeating the cell's edges.
///
/// `box_taps` is 9, the taps the total divides by.
#[inline(always)]
fn cell_box_mean(pixels: &[f32; ROW_WORDS], x: u32, y: u32, box_taps: f32) -> f32 {
    let mut total = 0.0_f32;

    unroll!(TAP in 0..9 => {
        let column = clamp_to(x as i32 + (TAP % 3) as i32 - 1, CELL_SIZE);
        let row = clamp_to(y as i32 + (TAP / 3) as i32 - 1, CELL_SIZE);
        total += read_unchecked(pixels, row * CELL_SIZE + column);
    });

    total / box_taps
}

/// Sums the `planes` subgroup partials stored in `slot` of `sums`.
#[inline(always)]
fn sum_subgroups(sums: &[f32; SUM_WORDS], slot: u32, planes: u32) -> f32 {
    let base = slot * MAX_SUBGROUPS;
    let mut total = 0.0_f32;
    let mut index = 0_u32;
    loop {
        total += read_unchecked(sums, base + index);
        index += 1;

        if index >= planes {
            break;
        }
    }

    total
}

/// Returns the minimum of the `planes` subgroup partials stored in `slot` of `sums`.
#[inline(always)]
fn min_subgroups(sums: &[f32; SUM_WORDS], slot: u32, planes: u32) -> f32 {
    let base = slot * MAX_SUBGROUPS;
    let mut low = read_unchecked(sums, base);
    let mut index = 1_u32;
    if index < planes {
        loop {
            let value = read_unchecked(sums, base + index);
            low = fmin(low, value);
            index += 1;

            if index >= planes {
                break;
            }
        }
    }

    low
}

/// Returns the maximum of the `planes` subgroup partials stored in `slot` of `sums`.
#[inline(always)]
fn max_subgroups(sums: &[f32; SUM_WORDS], slot: u32, planes: u32) -> f32 {
    let base = slot * MAX_SUBGROUPS;
    let mut high = read_unchecked(sums, base);
    let mut index = 1_u32;
    if index < planes {
        loop {
            let value = read_unchecked(sums, base + index);
            high = fmax(high, value);
            index += 1;

            if index >= planes {
                break;
            }
        }
    }

    high
}

/// Whether frame `second` comes after frame `first`, so each pair is visited once.
const fn is_later(first: u32, second: u32) -> bool {
    second > first
}

/// This pixel's half squared differences, summed over the live frame pairs `gap` frames apart.
#[inline(always)]
fn lag_energy(aligned: &[f32; 5], lags: &[i32; 5], live: &[u32; 5], gap: i32) -> f32 {
    let mut energy = 0.0_f32;

    unroll!(FIRST in 0..5 => {
        unroll!(SECOND in 0..5 => {
            if is_later(FIRST, SECOND) {
                let both = (live[FIRST as usize] & live[SECOND as usize]) != 0;
                let lag_gap = lags[FIRST as usize] - lags[SECOND as usize];
                let apart = lag_gap.abs();
                let difference = aligned[FIRST as usize] - aligned[SECOND as usize];
                let square = difference * difference;
                let half_square = square * 0.5;
                energy += if both & (apart == gap) { half_square } else { 0.0 };
            }
        });
    });

    energy
}

/// The live frame pairs `gap` frames apart.
#[inline(always)]
fn lag_pairs(lags: &[i32; 5], live: &[u32; 5], gap: i32) -> u32 {
    let mut pairs = 0_u32;

    unroll!(FIRST in 0..5 => {
        unroll!(SECOND in 0..5 => {
            if is_later(FIRST, SECOND) {
                let both = (live[FIRST as usize] & live[SECOND as usize]) != 0;
                let lag_gap = lags[FIRST as usize] - lags[SECOND as usize];
                let apart = lag_gap.abs();
                pairs += if both & (apart == gap) { 1 } else { 0 };
            }
        });
    });

    pairs
}

/// Half the mean squared difference per pixel of `pairs` frame pairs, NaN with no pair.
#[inline(always)]
fn lag_reading(total: f32, pairs: u32) -> f32 {
    let mut reading = f32::from_bits(NAN_BITS);
    if pairs > 0 {
        let samples = (pairs * (CELL_UNITS - 1)) as f32;
        reading = total / samples;
    }

    reading
}

/// The median of the first `count` values, sorting them in place, NaN when `count` is 0.
#[inline(always)]
fn median_of(values: &mut [f32; 4], count: u32) -> f32 {
    unroll!(PASS in 0..4 => {
        if PASS < count {
            unroll!(INDEX in 1..4 => {
                if INDEX < count {
                    let lower = values[INDEX as usize - 1];
                    let upper = values[INDEX as usize];
                    if lower > upper {
                        values[INDEX as usize - 1] = upper;
                        values[INDEX as usize] = lower;
                    }
                }
            });
        }
    });

    let mut median = f32::from_bits(NAN_BITS);
    if count > 0 {
        let half = count >> 1;
        let odd = count & 1;
        let middle = read_unchecked(values, half);
        let below = read_unchecked(values, half + odd - 1);
        median = (middle + below) * 0.5;
    }

    median
}
