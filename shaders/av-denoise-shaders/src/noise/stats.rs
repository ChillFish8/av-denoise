use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{MOVED_LANE, NOISE_BLOCK};
use crate::helpers::{
    ffma,
    fmax,
    plane_shuffle_down_f32,
    plane_sum,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    write_unchecked,
};
use crate::sized::sized_entries;

/// The Immerkær lanes in each partial and each results row, one per channel.
const LANES: u32 = 2;

/// Width of one [nlm_noise_partial] workgroup.
const PARTIAL_BLOCK_X: u32 = 32;

/// Threads in one [nlm_noise_partial] workgroup.
const PARTIAL_THREADS: u32 = PARTIAL_BLOCK_X * 8;

/// Threads in the one [nlm_noise_reduce] workgroup.
const REDUCE_THREADS: u32 = 256;

/// Shared words of [nlm_noise_partial], one per lane of every thread.
const PARTIAL_SCRATCH: usize = (PARTIAL_THREADS * LANES) as usize;

/// Shared words of [nlm_noise_reduce], one per lane of every thread.
const REDUCE_SCRATCH: usize = (REDUCE_THREADS * LANES) as usize;

/// Push constants for [nlm_noise_partial].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NoisePartialParams {
    /// The ring frame to read.
    pub frame: u32,
}

/// The per-block stage of the Immerkær noise estimate.
///
/// Each interior pixel applies a 3x3 mask that cancels smooth content and leaves mostly noise. The
/// block sums the absolute responses of each channel into its own lane of the block's partials.
/// Border pixels, threads past the image and unused lanes add zero. Thread `l` sums lane `l` over
/// every thread in order.
///
/// `input` is an interleaved ring of `channels` samples per pixel, with `channels` one or two.
#[spirv(compute(threads(32, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn nlm_noise_partial(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &NoisePartialParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] partials: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; PARTIAL_SCRATCH],
) {
    let x = global_id.x;
    let y = global_id.y;
    let interior = (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1);

    let mut responses = [0.0_f32; LANES as usize];
    if interior {
        let centre = (params.frame * height + y) * width + x;
        let mask = Mask {
            centre,
            width,
            channels,
        };

        unroll!(LANE in 0..2 => {
            if LANE < channels {
                responses[LANE as usize] = mask.response(input, LANE);
            }
        });
    }

    unroll!(LANE in 0..2 => {
        let magnitude = if LANE < channels {
            responses[LANE as usize].abs()
        } else {
            0.0
        };
        write_unchecked(scratch, thread_id * LANES + LANE, magnitude);
    });

    sync_cube();

    if thread_id < LANES {
        let cubes_x = width.div_ceil(PARTIAL_BLOCK_X);
        let cube_index = workgroup_id.y * cubes_x + workgroup_id.x;
        let total = sum_lane(scratch, thread_id, PARTIAL_THREADS);
        write_unchecked(partials, cube_index * LANES + thread_id, total);
    }
}

/// The 3x3 Immerkær mask around one pixel of an interleaved frame.
#[derive(Copy, Clone)]
struct Mask {
    /// The pixel index of the centre.
    centre: u32,
    /// The frame width in pixels, which is the step between rows.
    width: u32,
    /// The interleaved channels per pixel.
    channels: u32,
}

impl Mask {
    /// The mask response of `lane`, four times the centre less twice the edges plus the corners.
    ///
    /// Two fused steps add the corners to four times the centre, then take away twice the edges.
    #[inline(always)]
    fn response(self, input: &[f32], lane: u32) -> f32 {
        let up = self.centre - self.width;
        let down = self.centre + self.width;

        let middle = self.sample(input, self.centre, lane);
        let left = self.sample(input, self.centre - 1, lane);
        let right = self.sample(input, self.centre + 1, lane);
        let above = self.sample(input, up, lane);
        let below = self.sample(input, down, lane);
        let up_left = self.sample(input, up - 1, lane);
        let up_right = self.sample(input, up + 1, lane);
        let down_left = self.sample(input, down - 1, lane);
        let down_right = self.sample(input, down + 1, lane);

        let edges = left + right + above + below;
        let corners = up_left + up_right + down_left + down_right;
        let middle_and_corners = ffma(middle, 4.0, corners);
        ffma(edges, -2.0, middle_and_corners)
    }

    #[inline(always)]
    fn sample(self, input: &[f32], pixel: u32, lane: u32) -> f32 {
        read_unchecked(input, pixel * self.channels + lane)
    }
}

/// Sums `lane` of the first `threads` lane pairs of `scratch`, in thread order.
///
/// `threads` is at least 1. The loop tests at the bottom so it compiles to a single back-edge.
#[inline(always)]
fn sum_lane<const N: usize>(scratch: &[f32; N], lane: u32, threads: u32) -> f32 {
    let mut total = 0.0_f32;
    let mut thread = 0;
    loop {
        total += read_unchecked(scratch, thread * LANES + lane);
        thread += 1;

        if thread >= threads {
            break;
        }
    }

    total
}

/// Push constants for [nlm_noise_reduce].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NoiseReduceParams {
    /// The results row to write.
    pub slot: u32,
    /// The partials to sum, one per block of [nlm_noise_partial].
    pub partials: u32,
}

/// The final stage of the Immerkær noise estimate.
///
/// A single workgroup sums every partial into the per-lane totals in row `slot` of `results`.
/// Thread `l` sums lane `l` over every thread in order. `partials` is at least 1.
///
/// Each thread reads its first partial from a clamped index before any bounds check, so the
/// descriptor loads once at the top. Threads with no partial drop that read.
#[spirv(compute(threads(256)))]
pub fn nlm_noise_reduce(
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &NoiseReduceParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] results: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; REDUCE_SCRATCH],
) {
    let count = params.partials;
    let first = thread_id.min(count - 1);
    let mut value_0 = read_unchecked(partials, first * LANES);
    let mut value_1 = read_unchecked(partials, first * LANES + 1);

    let mut sum_0 = 0.0_f32;
    let mut sum_1 = 0.0_f32;
    let mut partial = thread_id;
    loop {
        let inside = partial < count;
        sum_0 = if inside { sum_0 + value_0 } else { sum_0 };
        sum_1 = if inside { sum_1 + value_1 } else { sum_1 };
        partial += REDUCE_THREADS;

        if partial >= count {
            break;
        }

        value_0 = read_unchecked(partials, partial * LANES);
        value_1 = read_unchecked(partials, partial * LANES + 1);
    }

    write_unchecked(scratch, thread_id * LANES, sum_0);
    write_unchecked(scratch, thread_id * LANES + 1, sum_1);

    sync_cube();

    if thread_id < LANES {
        let total = sum_lane(scratch, thread_id, REDUCE_THREADS);
        write_unchecked(results, params.slot * LANES + thread_id, total);
    }
}

/// Threads in one temporal stats workgroup, one per pixel of a block.
const STATS_THREADS: u32 = NOISE_BLOCK * NOISE_BLOCK;

/// Maximum subgroups in one temporal stats workgroup, sized for 16-wide subgroups.
const MAX_STATS_SUBGROUPS: u32 = STATS_THREADS / 16;

/// Shared words reserved for the four gain-check subgroup reductions.
const GAIN_WORDS: u32 = 4 * MAX_STATS_SUBGROUPS;

/// First shared word of the record-lane subgroup reductions.
const RECORD_BASE: u32 = GAIN_WORDS;

/// The offset of a record's channel-0 texture past `2 * channels`.
const TEXTURE_LANE: u32 = 1;

/// The offset past `2 * channels` where every other channel's texture starts.
const BLOCK_LANES: u32 = MOVED_LANE + 1;

/// The largest share of the zero-vector residual variance a block's compensated residual may keep
/// for the block to follow its motion vector.
const COMPENSATION_GAIN_MAX: f32 = 0.5;

/// The side of one texture cell in pixels, and the cells on each side of a block.
const CELL_SIDE: u32 = 4;

/// The texture cells in one block.
const BLOCK_CELLS: u32 = CELL_SIDE * CELL_SIDE;

/// Shared words of the stats entry for `channels` channels.
const fn stats_scratch(channels: u32) -> usize {
    let record_words = (2 * channels + 1) * STATS_THREADS;
    let tile_words = channels * STATS_THREADS;
    (RECORD_BASE + record_words + tile_words) as usize
}

const _: () = assert!(
    STATS_THREADS == 256 && MAX_STATS_SUBGROUPS == 16,
    "the subgroup reduction scratch assumes 256 threads and 16-wide minimum subgroups"
);
const _: () = assert!(
    NOISE_BLOCK == CELL_SIDE * CELL_SIDE && BLOCK_CELLS == 16 && BLOCK_CELLS * 2 <= GAIN_WORDS,
    "a block holds a 4x4 grid of 4x4-pixel cells and two channels of cell means fit in GAIN_WORDS"
);

/// Push constants for the temporal stats entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct TemporalNoiseStatsParams {
    /// The ring slot to measure.
    pub slot_new: u32,
    /// The ring slot it is differenced against.
    pub slot_prev: u32,
    /// The `i32` word of `mv_field` where the motion grid starts.
    pub mv_offset: u32,
}

/// Writes one temporal residual record per 16x16 block of the frame.
///
/// The residual is the new slot minus the previous slot. Each record holds the per-channel `sum_d`
/// and `sum_d2`, then `sum_lag`, the lag-1 product of neighbouring channel-0 residuals. Pixels
/// outside the frame add nothing, and a lag pair never crosses a block boundary.
///
/// Channel 0's `texture` follows. The block's in-frame pixels split into a 4x4 grid of 4x4-pixel
/// cells of the new frame, and a channel's texture is the mean squared difference between the
/// means of horizontally and vertically adjacent cells fully inside the frame. A block with fewer
/// than two such cells writes 0. Then `moved`, 1.0 when the block followed a non-zero motion
/// vector, else 0.0. Every other channel's texture comes last.
///
/// Each block reads the whole-pixel vector of the motion block covering its origin, from the
/// `mv_step` grid of `mv_blocks_x` by `mv_blocks_y` blocks at word `mv_offset` of `mv_field`. The
/// block follows the vector only when its channel-0 residual variance along it, over the pixels
/// whose match stays in the frame, is at most [COMPENSATION_GAIN_MAX] times the zero-vector
/// variance. A block with no match inside the frame follows its vector unchecked. A followed block
/// whose shifted extent leaves the frame writes every lane as 0.
///
/// `stats` is the new slot's own region of the ring. Thread `l` sums record lane `l` over every
/// thread in order. Every branch around a barrier is uniform across the workgroup.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[inline(always)]
fn nlm_temporal_noise_stats<const CHANNELS: u32, const SCRATCH: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    plane_dim: u32,
    plane_lane: u32,
    params: &TemporalNoiseStatsParams,
    width: u32,
    height: u32,
    mv_step: u32,
    mv_blocks_x: u32,
    mv_blocks_y: u32,
    input: &[f32],
    stats: &mut [f32],
    mv_field: &[i32],
    scratch: &mut [f32; SCRATCH],
) {
    const { assert!(SCRATCH == stats_scratch(CHANNELS)) };

    let record_len = 3 * CHANNELS + BLOCK_LANES - 1;
    let scratch_len = 2 * CHANNELS + 1;
    let tile_base = RECORD_BASE + scratch_len * STATS_THREADS;
    let frame = RingFrame::<CHANNELS> { width, height };

    let local_x = local_id.x;
    let local_y = local_id.y;
    let thread_id = local_y * NOISE_BLOCK + local_x;

    let raw_planes = udiv_unchecked(STATS_THREADS, plane_dim);
    let planes = raw_planes.max(1);
    let subgroup = udiv_unchecked(thread_id, plane_dim);

    let block_origin_x = workgroup_id.x * NOISE_BLOCK;
    let block_origin_y = workgroup_id.y * NOISE_BLOCK;
    let global_x = block_origin_x + local_x;
    let global_y = block_origin_y + local_y;

    // The in-frame extent of this block, so a pair never reaches past its slice of the frame.
    let block_w = NOISE_BLOCK.min(width - block_origin_x);
    let block_h = NOISE_BLOCK.min(height - block_origin_y);

    // The vector is uniform across the workgroup, so no barrier sits behind a divergent branch.
    let raw_mv_col = udiv_unchecked(block_origin_x, mv_step);
    let raw_mv_row = udiv_unchecked(block_origin_y, mv_step);
    let mv_col = raw_mv_col.min(mv_blocks_x - 1);
    let mv_row = raw_mv_row.min(mv_blocks_y - 1);
    let mv_idx = params.mv_offset + (mv_row * mv_blocks_x + mv_col) * 2;
    let vector_x = read_unchecked(mv_field, mv_idx);
    let vector_y = read_unchecked(mv_field, mv_idx + 1);

    let in_frame = (global_x < width) & (global_y < height);
    let match_x = global_x as i32 + vector_x;
    let match_y = global_y as i32 + vector_y;
    let match_inside_x = (match_x >= 0) & (match_x < width as i32);
    let match_inside_y = (match_y >= 0) & (match_y < height as i32);
    let match_in_frame = match_inside_x & match_inside_y;

    let mut new_luma = 0.0_f32;
    let mut zero_residual = 0.0_f32;
    let mut vector_residual = 0.0_f32;
    if in_frame {
        let new_word = frame.word(params.slot_new, global_x, global_y);
        let still_word = frame.word(params.slot_prev, global_x, global_y);
        new_luma = read_unchecked(input, new_word);
        let still_luma = read_unchecked(input, still_word);
        zero_residual = new_luma - still_luma;

        if match_in_frame {
            let match_word = frame.word(params.slot_prev, match_x as u32, match_y as u32);
            let match_luma = read_unchecked(input, match_word);
            vector_residual = new_luma - match_luma;
        }
    }

    let zero_sq = zero_residual * zero_residual;
    let vector_sq = vector_residual * vector_residual;
    let zero_sum_plane = plane_sum(zero_residual);
    let zero_sq_plane = plane_sum(zero_sq);
    let vector_sum_plane = plane_sum(vector_residual);
    let vector_sq_plane = plane_sum(vector_sq);

    if plane_lane == 0 {
        write_unchecked(scratch, subgroup, zero_sum_plane);
        write_unchecked(scratch, MAX_STATS_SUBGROUPS + subgroup, zero_sq_plane);
        write_unchecked(scratch, 2 * MAX_STATS_SUBGROUPS + subgroup, vector_sum_plane);
        write_unchecked(scratch, 3 * MAX_STATS_SUBGROUPS + subgroup, vector_sq_plane);
    }

    sync_cube();

    let zero_sum = sum_stats_subgroups(scratch, 0, planes);
    let zero_sum_sq = sum_stats_subgroups(scratch, MAX_STATS_SUBGROUPS, planes);
    let vector_sum = sum_stats_subgroups(scratch, 2 * MAX_STATS_SUBGROUPS, planes);
    let vector_sum_sq = sum_stats_subgroups(scratch, 3 * MAX_STATS_SUBGROUPS, planes);

    let left = block_origin_x as i32 + vector_x;
    let top = block_origin_y as i32 + vector_y;
    let right = left + block_w as i32;
    let bottom = top + block_h as i32;
    let span_w = right.min(width as i32) - left.max(0);
    let span_h = bottom.min(height as i32) - top.max(0);
    let overlap_w = span_w.max(0);
    let overlap_h = span_h.max(0);
    let matched_pixels = (overlap_w * overlap_h) as f32;
    let block_pixels = (block_w * block_h) as f32;

    let zero_mean = zero_sum / block_pixels;
    let zero_variance = zero_sum_sq / block_pixels - zero_mean * zero_mean;
    let safe_pixels = fmax(matched_pixels, 1.0);
    let vector_mean = vector_sum / safe_pixels;
    let vector_variance = vector_sum_sq / safe_pixels - vector_mean * vector_mean;

    // A block with no match inside the frame cannot check its vector, so it follows it and
    // zeroes below rather than read a zero-vector residual the vector says is moving.
    let has_vector = (vector_x != 0) | (vector_y != 0);
    let unchecked = matched_pixels == 0.0;
    let earns_keep = vector_variance <= COMPENSATION_GAIN_MAX * zero_variance;
    let follows = has_vector & (unchecked | earns_keep);

    let fits_x = (left >= 0) & (right <= width as i32);
    let fits_y = (top >= 0) & (bottom <= height as i32);
    let matched = !follows | (fits_x & fits_y);
    let shift_x = if follows { vector_x } else { 0 };
    let shift_y = if follows { vector_y } else { 0 };
    let moved = if follows & matched { 1.0_f32 } else { 0.0 };

    let valid = in_frame & matched;

    let chosen_luma_residual = if follows { vector_residual } else { zero_residual };
    let mut residual = [0.0_f32; 2];
    let mut new_values = [0.0_f32; 2];
    if valid {
        residual[0] = chosen_luma_residual;
        new_values[0] = new_luma;

        if CHANNELS > 1 {
            let prev_x = (global_x as i32 + shift_x) as u32;
            let prev_y = (global_y as i32 + shift_y) as u32;
            let new_word = frame.word(params.slot_new, global_x, global_y);
            let prev_word = frame.word(params.slot_prev, prev_x, prev_y);
            let new_value = read_unchecked(input, new_word + 1);
            let prev_value = read_unchecked(input, prev_word + 1);
            residual[1] = new_value - prev_value;
            new_values[1] = new_value;
        }
    }

    // Every 16-pixel row stays inside one subgroup, so lag-1 neighbours shuffle without LDS.
    let d0 = residual[0];
    let neighbour = plane_shuffle_down_f32(d0, 1);
    let pair_valid = valid & (local_x + 1 < block_w);
    let lag = if pair_valid { d0 * neighbour } else { 0.0 };

    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < CHANNELS {
            let lane_residual = residual[CHANNEL as usize];
            let lane_square = lane_residual * lane_residual;
            let residual_slot = RECORD_BASE + CHANNEL * STATS_THREADS + thread_id;
            let square_slot = RECORD_BASE + (CHANNELS + CHANNEL) * STATS_THREADS + thread_id;
            write_unchecked(scratch, residual_slot, lane_residual);
            write_unchecked(scratch, square_slot, lane_square);
        }
    });
    let lag_slot = RECORD_BASE + 2 * CHANNELS * STATS_THREADS + thread_id;
    write_unchecked(scratch, lag_slot, lag);

    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < CHANNELS {
            let channel_tile = tile_base + CHANNEL * STATS_THREADS;
            write_unchecked(scratch, channel_tile + thread_id, new_values[CHANNEL as usize]);
        }
    });

    sync_cube();

    let blocks_x = (width + NOISE_BLOCK - 1) >> 4;
    let block_index = workgroup_id.y * blocks_x + workgroup_id.x;
    let out_base = block_index * record_len;

    if thread_id < scratch_len {
        let lane_base = RECORD_BASE + thread_id * STATS_THREADS;
        let total = sum_record_lane(scratch, lane_base);
        write_unchecked(stats, out_base + thread_id, total);
    }

    write_all_cell_means::<CHANNELS, SCRATCH>(scratch, tile_base, thread_id);

    sync_cube();

    if thread_id == 0 {
        let texture_0 = cell_texture(scratch, 0, block_w, block_h);
        write_unchecked(stats, out_base + 2 * CHANNELS + TEXTURE_LANE, texture_0);
        write_unchecked(stats, out_base + 2 * CHANNELS + MOVED_LANE, moved);

        if CHANNELS > 1 {
            let texture_1 = cell_texture(scratch, BLOCK_CELLS, block_w, block_h);
            let lane = 2 * CHANNELS + BLOCK_LANES;
            write_unchecked(stats, out_base + lane, texture_1);
        }
    }
}

/// One frame of an interleaved ring of `CHANNELS` samples per pixel.
#[derive(Copy, Clone)]
struct RingFrame<const CHANNELS: u32> {
    width: u32,
    height: u32,
}

impl<const CHANNELS: u32> RingFrame<CHANNELS> {
    /// The word of channel 0 of pixel `(x, y)` in ring slot `slot`.
    #[inline(always)]
    fn word(self, slot: u32, x: u32, y: u32) -> u32 {
        let pixel = (slot * self.height + y) * self.width + x;
        pixel * CHANNELS
    }
}

/// Sums `planes` subgroup partials starting at `base` in `scratch`.
#[inline(always)]
fn sum_stats_subgroups<const N: usize>(scratch: &[f32; N], base: u32, planes: u32) -> f32 {
    let mut total = 0.0_f32;
    let mut index = 0_u32;
    loop {
        total += read_unchecked(scratch, base + index);
        index += 1;

        if index >= planes {
            break;
        }
    }

    total
}

/// Sums [STATS_THREADS] contiguous record-lane values starting at `base` in thread order.
#[inline(always)]
fn sum_record_lane<const N: usize>(scratch: &[f32; N], base: u32) -> f32 {
    let mut total = 0.0_f32;
    let mut thread = 0_u32;
    loop {
        total += read_unchecked(scratch, base + thread);
        thread += 1;

        if thread >= STATS_THREADS {
            break;
        }
    }

    total
}

/// Writes the 16 cell means for every channel into the first `16 * CHANNELS` scratch slots.
#[inline(always)]
fn write_all_cell_means<const CHANNELS: u32, const N: usize>(
    scratch: &mut [f32; N],
    tile_base: u32,
    thread_id: u32,
) {
    if thread_id < BLOCK_CELLS * CHANNELS {
        let channel = thread_id >> 4;
        let cell_id = thread_id & (BLOCK_CELLS - 1);
        let cell_x = cell_id & (CELL_SIDE - 1);
        let cell_y = cell_id >> 2;
        let channel_tile = tile_base + channel * STATS_THREADS;
        let mut cell = 0.0_f32;

        unroll!(DY in 0..4 => {
            unroll!(DX in 0..4 => {
                let row = CELL_SIDE * cell_y + DY;
                let column = CELL_SIDE * cell_x + DX;
                cell += read_unchecked(scratch, channel_tile + row * NOISE_BLOCK + column);
            });
        });

        write_unchecked(scratch, thread_id, cell / 16.0);
    }
}

/// The mean squared difference between adjacent cell means that lie fully inside the block.
///
/// Each step adds its square with one fused rounding. A block with fewer than two such cells
/// reads 0.
#[inline(always)]
fn cell_texture<const N: usize>(scratch: &[f32; N], base: u32, block_w: u32, block_h: u32) -> f32 {
    let full_cols = block_w >> 2;
    let full_rows = block_h >> 2;
    let mut energy = 0.0_f32;
    let mut pairs = 0_u32;

    unroll!(CELL_Y in 0..4 => {
        unroll!(CELL_X in 0..4 => {
            let inside = (CELL_X < full_cols) & (CELL_Y < full_rows);
            if inside {
                let here = read_unchecked(scratch, base + CELL_Y * CELL_SIDE + CELL_X);

                if CELL_X + 1 < full_cols {
                    let right_cell = read_unchecked(scratch, base + CELL_Y * CELL_SIDE + CELL_X + 1);
                    let step_x = here - right_cell;
                    energy = ffma(step_x, step_x, energy);
                    pairs += 1;
                }

                if CELL_Y + 1 < full_rows {
                    let below_cell = read_unchecked(scratch, base + (CELL_Y + 1) * CELL_SIDE + CELL_X);
                    let step_y = here - below_cell;
                    energy = ffma(step_y, step_y, energy);
                    pairs += 1;
                }
            }
        });
    });

    if pairs > 0 {
        return energy / pairs as f32;
    }

    0.0
}

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    nlm_temporal_noise_stats(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(subgroup_size)] plane_dim: u32,
        #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
        #[spirv(push_constant)] params: &TemporalNoiseStatsParams,
        #[spirv(spec_constant(id = 0))] width: u32,
        #[spirv(spec_constant(id = 1))] height: u32,
        #[spirv(spec_constant(id = 2))] mv_step: u32,
        #[spirv(spec_constant(id = 3))] mv_blocks_x: u32,
        #[spirv(spec_constant(id = 4))] mv_blocks_y: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] stats: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &[i32],
        #[spirv(workgroup)] scratch: &mut [f32; stats_scratch(1)],
    ),
    [(c1, (16, 16), 1, { stats_scratch(1) })],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    nlm_temporal_noise_stats(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(subgroup_size)] plane_dim: u32,
        #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
        #[spirv(push_constant)] params: &TemporalNoiseStatsParams,
        #[spirv(spec_constant(id = 0))] width: u32,
        #[spirv(spec_constant(id = 1))] height: u32,
        #[spirv(spec_constant(id = 2))] mv_step: u32,
        #[spirv(spec_constant(id = 3))] mv_blocks_x: u32,
        #[spirv(spec_constant(id = 4))] mv_blocks_y: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] stats: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &[i32],
        #[spirv(workgroup)] scratch: &mut [f32; stats_scratch(2)],
    ),
    [(c2, (16, 16), 2, { stats_scratch(2) })],
);
