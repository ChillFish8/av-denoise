use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{MOVED_LANE, NOISE_BLOCK};
use crate::helpers::{ffma, fmax, read_unchecked, sync_cube, unroll, write_unchecked};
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

/// Shared words of the stats entry for `channels` channels, `2 * channels + 2` per thread.
const fn stats_scratch(channels: u32) -> usize {
    ((2 * channels + 2) * STATS_THREADS) as usize
}

const _: () = assert!(
    STATS_THREADS == 256,
    "the gain check's eight halving rounds need 256 threads"
);
const _: () = assert!(
    NOISE_BLOCK == CELL_SIDE * CELL_SIDE,
    "a block holds a 4x4 grid of 4x4-pixel cells"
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
    let tile_base = STATS_THREADS * scratch_len;
    let frame = RingFrame::<CHANNELS> { width, height };

    let local_x = local_id.x;
    let local_y = local_id.y;
    let thread_id = local_y * NOISE_BLOCK + local_x;

    let block_origin_x = workgroup_id.x * NOISE_BLOCK;
    let block_origin_y = workgroup_id.y * NOISE_BLOCK;
    let global_x = block_origin_x + local_x;
    let global_y = block_origin_y + local_y;

    // The in-frame extent of this block, so a pair never reaches past its slice of the frame.
    let block_w = NOISE_BLOCK.min(width - block_origin_x);
    let block_h = NOISE_BLOCK.min(height - block_origin_y);

    // The vector is uniform across the workgroup, so no barrier sits behind a divergent branch.
    let mv_col = (block_origin_x / mv_step).min(mv_blocks_x - 1);
    let mv_row = (block_origin_y / mv_step).min(mv_blocks_y - 1);
    let mv_idx = params.mv_offset + (mv_row * mv_blocks_x + mv_col) * 2;
    let vector_x = read_unchecked(mv_field, mv_idx);
    let vector_y = read_unchecked(mv_field, mv_idx + 1);

    let in_frame = (global_x < width) & (global_y < height);
    let match_x = global_x as i32 + vector_x;
    let match_y = global_y as i32 + vector_y;
    let match_inside_x = (match_x >= 0) & (match_x < width as i32);
    let match_inside_y = (match_y >= 0) & (match_y < height as i32);
    let match_in_frame = match_inside_x & match_inside_y;

    let mut zero_residual = 0.0_f32;
    let mut vector_residual = 0.0_f32;
    if in_frame {
        let new_word = frame.word(params.slot_new, global_x, global_y);
        let still_word = frame.word(params.slot_prev, global_x, global_y);
        let new_luma = read_unchecked(input, new_word);
        let still_luma = read_unchecked(input, still_word);
        zero_residual = new_luma - still_luma;

        if match_in_frame {
            let match_word = frame.word(params.slot_prev, match_x as u32, match_y as u32);
            let match_luma = read_unchecked(input, match_word);
            vector_residual = new_luma - match_luma;
        }
    }

    write_unchecked(scratch, thread_id, zero_residual);
    write_unchecked(scratch, STATS_THREADS + thread_id, zero_residual * zero_residual);
    write_unchecked(scratch, 2 * STATS_THREADS + thread_id, vector_residual);
    write_unchecked(
        scratch,
        3 * STATS_THREADS + thread_id,
        vector_residual * vector_residual,
    );

    sync_cube();

    // Eight halving rounds fold the four runs into their first slots.
    unroll!(STEP in 0..8 => {
        const CHECK_STRIDE: u32 = 128 >> STEP;
        if thread_id < CHECK_STRIDE {
            unroll!(RUN in 0..4 => {
                let here = RUN * STATS_THREADS + thread_id;
                let partner = here + CHECK_STRIDE;
                let sum = read_unchecked(scratch, here) + read_unchecked(scratch, partner);
                write_unchecked(scratch, here, sum);
            });
        }

        sync_cube();
    });

    let zero_sum = read_unchecked(scratch, 0);
    let zero_sum_sq = read_unchecked(scratch, STATS_THREADS);
    let vector_sum = read_unchecked(scratch, 2 * STATS_THREADS);
    let vector_sum_sq = read_unchecked(scratch, 3 * STATS_THREADS);

    // Every thread has read the totals before the runs are overwritten below.
    sync_cube();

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

    let mut residual = [0.0_f32; 2];
    let mut new_values = [0.0_f32; 2];
    if valid {
        let prev_x = (global_x as i32 + shift_x) as u32;
        let prev_y = (global_y as i32 + shift_y) as u32;
        let new_word = frame.word(params.slot_new, global_x, global_y);
        let prev_word = frame.word(params.slot_prev, prev_x, prev_y);

        unroll!(CHANNEL in 0..2 => {
            if CHANNEL < CHANNELS {
                let new_value = read_unchecked(input, new_word + CHANNEL);
                let prev_value = read_unchecked(input, prev_word + CHANNEL);
                residual[CHANNEL as usize] = new_value - prev_value;
                new_values[CHANNEL as usize] = new_value;
            }
        });
    }

    let d0 = residual[0];
    write_unchecked(scratch, tile_base + thread_id, new_values[0]);

    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < CHANNELS {
            let lane_residual = residual[CHANNEL as usize];
            let base = thread_id * scratch_len;
            write_unchecked(scratch, base + CHANNEL, lane_residual);
            write_unchecked(scratch, base + CHANNELS + CHANNEL, lane_residual * lane_residual);
        }
    });

    sync_cube();

    // Lane 0 of the next thread holds its channel-0 residual. The last thread reads the first
    // tile word, which stays inside the scratch, and drops it.
    let pair_valid = valid & (local_x + 1 < block_w);
    let neighbour = read_unchecked(scratch, (thread_id + 1) * scratch_len);
    let lag = if pair_valid { d0 * neighbour } else { 0.0 };
    write_unchecked(scratch, thread_id * scratch_len + 2 * CHANNELS, lag);

    sync_cube();

    let blocks_x = width.div_ceil(NOISE_BLOCK);
    let block_index = workgroup_id.y * blocks_x + workgroup_id.x;
    let out_base = block_index * record_len;

    if thread_id < scratch_len {
        let total = sum_record_lane(scratch, thread_id, scratch_len);
        write_unchecked(stats, out_base + thread_id, total);
    }

    // Every lane total is read before the cell means overwrite the first lanes.
    sync_cube();

    write_cell_means(scratch, tile_base, thread_id);

    sync_cube();

    if thread_id == 0 {
        let texture = cell_texture(scratch, block_w, block_h);
        write_unchecked(stats, out_base + 2 * CHANNELS + TEXTURE_LANE, texture);
        write_unchecked(stats, out_base + 2 * CHANNELS + MOVED_LANE, moved);
    }

    // Each further channel reuses the tile and the cell slots after the previous channel's read.
    unroll!(CHANNEL in 1..2 => {
        if CHANNEL < CHANNELS {
            sync_cube();

            write_unchecked(scratch, tile_base + thread_id, new_values[CHANNEL as usize]);

            sync_cube();

            write_cell_means(scratch, tile_base, thread_id);

            sync_cube();

            if thread_id == 0 {
                let texture = cell_texture(scratch, block_w, block_h);
                let lane = 2 * CHANNELS + BLOCK_LANES + CHANNEL - 1;
                write_unchecked(stats, out_base + lane, texture);
            }
        }
    });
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

/// Sums record lane `lane` of every thread's `scratch_len` interleaved lanes, in thread order.
///
/// The loop tests at the bottom so it compiles to a single back-edge.
#[inline(always)]
fn sum_record_lane<const N: usize>(scratch: &[f32; N], lane: u32, scratch_len: u32) -> f32 {
    let mut total = 0.0_f32;
    let mut thread = 0;
    loop {
        total += read_unchecked(scratch, thread * scratch_len + lane);
        thread += 1;

        if thread >= STATS_THREADS {
            break;
        }
    }

    total
}

/// Writes the means of the tile's 16 cells of 4x4 pixels into the first 16 scratch slots.
#[inline(always)]
fn write_cell_means<const N: usize>(scratch: &mut [f32; N], tile_base: u32, thread_id: u32) {
    if thread_id < BLOCK_CELLS {
        let cell_x = thread_id % CELL_SIDE;
        let cell_y = thread_id / CELL_SIDE;
        let mut cell = 0.0_f32;

        unroll!(DY in 0..4 => {
            unroll!(DX in 0..4 => {
                let row = CELL_SIDE * cell_y + DY;
                let column = CELL_SIDE * cell_x + DX;
                cell += read_unchecked(scratch, tile_base + row * NOISE_BLOCK + column);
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
fn cell_texture<const N: usize>(scratch: &[f32; N], block_w: u32, block_h: u32) -> f32 {
    let full_cols = block_w / CELL_SIDE;
    let full_rows = block_h / CELL_SIDE;
    let mut energy = 0.0_f32;
    let mut pairs = 0_u32;

    unroll!(CELL_Y in 0..4 => {
        unroll!(CELL_X in 0..4 => {
            let inside = (CELL_X < full_cols) & (CELL_Y < full_rows);
            if inside {
                let here = read_unchecked(scratch, CELL_Y * CELL_SIDE + CELL_X);

                if CELL_X + 1 < full_cols {
                    let right_cell = read_unchecked(scratch, CELL_Y * CELL_SIDE + CELL_X + 1);
                    let step_x = here - right_cell;
                    energy = ffma(step_x, step_x, energy);
                    pairs += 1;
                }

                if CELL_Y + 1 < full_rows {
                    let below_cell = read_unchecked(scratch, (CELL_Y + 1) * CELL_SIDE + CELL_X);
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
