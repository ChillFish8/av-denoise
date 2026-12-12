use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{
    CELL,
    CELL_ROUNDS,
    CELL_THREADS,
    CLIP_HIGH,
    CLIP_LOW,
    FLAT_RANGE,
    PlaneLayout,
    REDUCE_THREADS,
    in_band,
};
use crate::helpers::{
    atomic_add_relaxed_i32,
    ffma,
    fmax,
    fmin,
    fsqrt,
    read_unchecked,
    sync_cube,
    to_u32_fast,
    unroll,
    write_unchecked,
};

/// The shared tile width, one cell plus [HALO_X] pixels each side.
const TILE_W: u32 = 20;

/// The shared tile height, one cell plus the 3 lag rows below it.
const TILE_H: u32 = 11;

/// The words of the shared tile.
const TILE_LEN: u32 = TILE_W * TILE_H;

/// The largest horizontal lag.
const HALO_X: u32 = 6;

/// The horizontal lags in each lag row below the cell's own, `-HALO_X..=HALO_X`.
const LAG_ROW_W: u32 = 2 * HALO_X + 1;

/// The measured lags, each summed by its own thread.
const LAG_LANES: u32 = 46;

/// The lag sums plus the accepted pixel count.
const AUTOCOV_LEN: u32 = LAG_LANES + 1;

/// One cell's autocovariance record followed by its strength group.
const PARTIAL_LEN: u32 = AUTOCOV_LEN + 1;

/// Shared lanes for sums of the grain, its square, the clean sample and the squared neighbour
/// differences.
const SUM_LANES: u32 = 4;

/// Shared lanes for the lowest and highest clean and source samples.
const RANGE_LANES: u32 = 2;

/// The std buckets of a histogram row, one more edge than buckets.
const STD_BUCKETS: u32 = 64;

/// The brightness bins of a histogram.
const LUMA_BINS: u32 = 16;

/// Counts in one histogram, brightness bins by std buckets.
const HIST_LEN: u32 = LUMA_BINS * STD_BUCKETS;

/// Neighbouring std buckets that share one strength group.
const BUCKETS_PER_GROUP: u32 = 4;

/// The strength groups, each with its own autocovariance record.
const STRENGTH_GROUPS: u32 = STD_BUCKETS / BUCKETS_PER_GROUP;

/// Halving rounds that reduce [REDUCE_THREADS] values to one.
const CHUNK_ROUNDS: u32 = REDUCE_THREADS.ilog2();

/// The lowest motion confidence a source cell needs.
const CONF_MIN: f32 = 0.8;

/// The lowest grain std a source cell needs.
const STD_MIN: f32 = 0.05 / 255.0;

/// The side of one colour block, in pixels.
const COLOUR_BLOCK: u32 = 16;

/// The means each colour block holds, luma then Cb then Cr.
const COLOUR_MEAN_FIELDS: u32 = 3;

/// The 8-bit luma span of one brightness bin.
const COLOUR_BRIGHTNESS_STEP: f32 = 16.0;

/// The shared words of the measure's sum lanes.
const SUM_WORDS: usize = (SUM_LANES * CELL_THREADS) as usize;

/// The shared words of the measure's lowest or highest samples.
const RANGE_WORDS: usize = (RANGE_LANES * CELL_THREADS) as usize;

/// The shared words of the reduce, one column per thread for each strength group.
const SCRATCH_WORDS: usize = (STRENGTH_GROUPS * REDUCE_THREADS) as usize;

/// Push constants for [grain_save_vectors].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainSaveParams {
    /// The neighbour's first word in the motion field.
    pub mv_offset: u32,
    /// The neighbour's first word in the confidence.
    pub conf_offset: u32,
    /// The saved ring entry the vectors go to.
    pub entry: u32,
}

/// Copies one neighbour's motion vectors and confidence into saved ring entry `entry`.
///
/// Each thread strides by `total_threads`, so a clamped grid still covers every block.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or the push constants"
)]
pub fn grain_save_vectors(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &GrainSaveParams,
    #[spirv(spec_constant(id = 0))] blocks: u32,
    #[spirv(spec_constant(id = 1))] total_threads: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mv_field: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] confidence: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] saved_mv: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] saved_conf: &mut [f32],
) {
    let mut block = global_id.x;
    if block >= blocks {
        return;
    }

    loop {
        let saved_block = params.entry * blocks + block;
        let source_mv = params.mv_offset + block * 2;
        let dx = read_unchecked(mv_field, source_mv);
        let dy = read_unchecked(mv_field, source_mv + 1);
        write_unchecked(saved_mv, saved_block * 2, dx);
        write_unchecked(saved_mv, saved_block * 2 + 1, dy);

        let conf = read_unchecked(confidence, params.conf_offset + block);
        write_unchecked(saved_conf, saved_block, conf);

        block += total_threads;

        if block >= blocks {
            break;
        }
    }
}

/// The vertical offset of lag lane `lane`, the lags of the cell's own row first.
#[inline(always)]
fn lag_row(lane: u32) -> u32 {
    let mut row = 0;
    if lane > HALO_X {
        let below = lane - (HALO_X + 1);
        row = 1 + below / LAG_ROW_W;
    }

    row
}

/// The tile column offset of lag lane `lane`, its horizontal offset plus [HALO_X].
#[inline(always)]
fn lag_column(lane: u32) -> u32 {
    let mut column = lane + HALO_X;
    if lane > HALO_X {
        let below = lane - (HALO_X + 1);
        column = below % LAG_ROW_W;
    }

    column
}

/// Moves `value` by `shift` and clamps it into `0..limit`.
#[inline(always)]
fn clamp_shift(value: u32, shift: i32, limit: u32) -> u32 {
    let moved = value as i32 + shift;
    let low = moved.max(0);
    let high = limit as i32 - 1;
    let clamped = low.min(high);

    clamped as u32
}

/// The frame shape and motion grid one measure reads.
#[derive(Copy, Clone)]
struct MeasureShape {
    /// The plane width in pixels.
    width: u32,
    /// The plane height in pixels.
    height: u32,
    /// The interleaved samples per pixel.
    channels: u32,
    /// The channel every sample is read from.
    channel: u32,
    /// The motion blocks in one row.
    blocks_x: u32,
    /// The motion blocks in one column.
    blocks_y: u32,
    /// The motion grid's step in pixels.
    step: u32,
}

impl MeasureShape {
    /// The motion block of a cell, clamped into the block grid.
    #[inline(always)]
    fn block_for(&self, cell_x: u32, cell_y: u32) -> u32 {
        let raw_x = cell_x * CELL / self.step;
        let raw_y = cell_y * CELL / self.step;
        let block_x = raw_x.min(self.blocks_x - 1);
        let block_y = raw_y.min(self.blocks_y - 1);

        block_y * self.blocks_x + block_x
    }

    /// The sample at pixel `(x, y)` of ring slot `slot`.
    #[inline(always)]
    fn sample(&self, input: &[f32], x: u32, y: u32, slot: u32) -> f32 {
        let layout = PlaneLayout {
            width: self.width,
            height: self.height,
            channels: self.channels,
            channel: self.channel,
        };

        layout.sample(input, x, y, slot)
    }
}

/// The motion-compensated source grain at one pixel, using the vector of the pixel's own cell.
#[inline(always)]
fn source_grain_at(
    shape: &MeasureShape,
    input: &[f32],
    saved_mv: &[i32],
    x: u32,
    y: u32,
    params: &GrainMeasureParams,
    entry_base: u32,
) -> f32 {
    let block = shape.block_for(x / CELL, y / CELL);
    let mv_index = entry_base + block * 2;
    let dx = read_unchecked(saved_mv, mv_index);
    let dy = read_unchecked(saved_mv, mv_index + 1);
    let next_x = clamp_shift(x, dx, shape.width);
    let next_y = clamp_shift(y, dy, shape.height);
    let next = shape.sample(input, next_x, next_y, params.slot_next);
    let current = shape.sample(input, x, y, params.slot_t);

    (next - current) * core::f32::consts::FRAC_1_SQRT_2
}

/// The highest bucket whose lower edge is at or below `grain_std`.
#[inline(always)]
fn bucket_for(grain_std: f32, edges: &[f32]) -> u32 {
    let mut bucket = 0;
    let mut index = 1;

    loop {
        let edge = read_unchecked(edges, index);
        if grain_std >= edge {
            bucket = index;
        }

        index += 1;

        if index >= STD_BUCKETS {
            break;
        }
    }

    bucket
}

#[inline(always)]
fn luma_bin(mean: f32) -> u32 {
    let scaled_mean = mean * LUMA_BINS as f32;
    let scaled = to_u32_fast(scaled_mean);

    scaled.min(LUMA_BINS - 1)
}

/// Whether a one-frame cell has a brightness to bin by, always true without a colour grid.
#[inline(always)]
fn means_ready(has_luma_means: u32, means_blocks_x: u32) -> bool {
    let mut ready = true;
    if means_blocks_x > 0 {
        ready = has_luma_means != 0;
    }

    ready
}

/// The brightness bin of a one-frame cell.
///
/// Without a colour grid it is the bin of the cell's denoised `mean`. Otherwise it is the bin of
/// the mean luma of the colour block the cell origin falls in, on the 8-bit scale.
#[inline(always)]
fn frame_bin(luma_means: &[f32], mean: f32, cell_x: u32, cell_y: u32, means_blocks_x: u32) -> u32 {
    let mut bin = luma_bin(mean);
    if means_blocks_x > 0 {
        let block_x = cell_x * CELL / COLOUR_BLOCK;
        let block_y = cell_y * CELL / COLOUR_BLOCK;
        let block = block_y * means_blocks_x + block_x;
        let block_luma = read_unchecked(luma_means, block * COLOUR_MEAN_FIELDS);
        let scaled_luma = block_luma / COLOUR_BRIGHTNESS_STEP;
        let scaled = to_u32_fast(scaled_luma);
        bin = scaled.min(LUMA_BINS - 1);
    }

    bin
}

/// The sample standard deviation of [CELL_THREADS] values from their sum and sum of squares.
///
/// `std_divisor` is `CELL_THREADS - 1`.
#[inline(always)]
fn std_of(sum: f32, sum_sq: f32, std_divisor: f32) -> f32 {
    let count = CELL_THREADS as f32;
    let squared_sum = sum * sum;
    let mean_square = squared_sum / count;
    let variance = (sum_sq - mean_square) / std_divisor;
    let positive = fmax(variance, 0.0);

    fsqrt(positive)
}

/// The squared differences from one pixel of a row-major cell to its right and down neighbours.
///
/// A pixel on the cell's right column or bottom row skips the neighbour it lacks.
#[inline(always)]
fn neighbour_squares(
    values: &[f32; CELL_THREADS as usize],
    local_x: u32,
    local_y: u32,
    thread_id: u32,
) -> f32 {
    let here = read_unchecked(values, thread_id);
    let mut total = 0.0;

    if local_x + 1 < CELL {
        let right = read_unchecked(values, thread_id + 1) - here;
        total = ffma(right, right, total);
    }

    if local_y + 1 < CELL {
        let down = read_unchecked(values, thread_id + CELL) - here;
        total = ffma(down, down, total);
    }

    total
}

/// Push constants for [grain_measure].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainMeasureParams {
    /// The ring slot of the measured frame.
    pub slot_t: u32,
    /// The ring slot of the next frame, or the frame's own without one.
    pub slot_next: u32,
    /// The saved ring entry of the vectors from the frame to the next.
    pub source_entry: u32,
    /// Non-zero when the frame has a next frame and saved vectors to it.
    pub has_source: u32,
    /// Non-zero when `luma_means` holds the frame's colour block means.
    pub has_luma_means: u32,
    /// The frame's first count in `hist`.
    pub hist_offset: u32,
}

/// Measures one completed frame's source grain and one-frame grain over one 8x8 cell.
///
/// One `CELL x CELL` workgroup runs per cell. Every sample is read from channel `channel`. Source
/// grain is the motion-compensated difference of ring slots `slot_t` and `slot_next`, divided by
/// sqrt 2 so it carries one frame's grain std. One-frame grain is the high-pass std of slot
/// `slot_t` over the cell. A zero `has_source` rejects every cell.
///
/// Every cell needs a flat `out_t`, a mean inside the luma band when `luma_band` is set, and no
/// source sample near clipping. A source cell must also sit off the left, right and bottom edges,
/// and needs a confident vector and a grain std above the floor. A one-frame cell with a colour
/// grid also needs a set `has_luma_means`.
///
/// Each accepted cell adds one count to its brightness bin and std bucket of the frame's
/// histograms at `hist_offset`, the source grain's first and the one-frame grain's next. Every cell
/// writes its partial, the 46 lag sums, pixel count and strength group of its source grain, as
/// zeros when rejected. The lag sums take the cell's mean source grain off every pixel first.
///
/// `std_divisor_bits` holds the bits of 63 and `high_pass_divisor_bits` the bits of 224.
#[spirv(compute(threads(8, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
pub fn grain_measure(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] cell_id: UVec3,
    #[spirv(push_constant)] params: &GrainMeasureParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] blocks_x: u32,
    #[spirv(spec_constant(id = 4))] blocks_y: u32,
    #[spirv(spec_constant(id = 5))] step: u32,
    #[spirv(spec_constant(id = 6))] channel: u32,
    #[spirv(spec_constant(id = 7))] luma_band: u32,
    #[spirv(spec_constant(id = 8))] means_blocks_x: u32,
    #[spirv(spec_constant(id = 9))] std_divisor_bits: u32,
    #[spirv(spec_constant(id = 10))] high_pass_divisor_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out_t: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] saved_mv: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] saved_conf: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] luma_means: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] hist: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] partials: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN as usize],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
    #[spirv(workgroup)] lows: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] highs: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] accepted: &mut [f32; 1],
    #[spirv(workgroup)] strength_group: &mut [f32; 1],
    #[spirv(workgroup)] frame_values: &mut [f32; CELL_THREADS as usize],
) {
    let shape = MeasureShape {
        width,
        height,
        channels,
        channel,
        blocks_x,
        blocks_y,
        step,
    };
    let std_divisor = f32::from_bits(std_divisor_bits);
    let high_pass_divisor = f32::from_bits(high_pass_divisor_bits);

    let cells_x = width / CELL;
    let cells_y = height / CELL;
    let blocks = blocks_x * blocks_y;
    let local_x = local_id.x;
    let local_y = local_id.y;
    let thread_id = local_y * CELL + local_x;
    let cell_x = cell_id.x;
    let cell_y = cell_id.y;
    let origin_x = cell_x * CELL;
    let origin_y = cell_y * CELL;
    let x = origin_x + local_x;
    let y = origin_y + local_y;
    let block = shape.block_for(cell_x, cell_y);
    let source_base = params.source_entry * blocks * 2;

    let clean_index = (y * width + x) * channels + channel;
    let clean = read_unchecked(out_t, clean_index);
    let current = shape.sample(input, x, y, params.slot_t);
    let dx = read_unchecked(saved_mv, source_base + block * 2);
    let dy = read_unchecked(saved_mv, source_base + block * 2 + 1);
    let next_x = clamp_shift(x, dx, width);
    let next_y = clamp_shift(y, dy, height);
    let next = shape.sample(input, next_x, next_y, params.slot_next);
    let own_grain = (next - current) * core::f32::consts::FRAC_1_SQRT_2;
    let own_index = local_y * TILE_W + local_x + HALO_X;
    write_unchecked(tile, own_index, own_grain);

    // The one-frame values sit relative to the cell origin's sample, which keeps them small in f32.
    let origin = shape.sample(input, origin_x, origin_y, params.slot_t);
    let centred = current - origin;
    write_unchecked(frame_values, thread_id, centred);

    sync_cube();

    let high_pass = neighbour_squares(frame_values, local_x, local_y, thread_id);
    let own_square = own_grain * own_grain;
    let source_low = fmin(current, next);
    let source_high = fmax(current, next);

    write_unchecked(sums, thread_id, own_grain);
    write_unchecked(sums, CELL_THREADS + thread_id, own_square);
    write_unchecked(sums, 2 * CELL_THREADS + thread_id, clean);
    write_unchecked(sums, 3 * CELL_THREADS + thread_id, high_pass);
    write_unchecked(lows, thread_id, clean);
    write_unchecked(lows, CELL_THREADS + thread_id, source_low);
    write_unchecked(highs, thread_id, clean);
    write_unchecked(highs, CELL_THREADS + thread_id, source_high);

    sync_cube();

    unroll!(ROUND in 0..6 => {
        const STRIDE: u32 = CELL_THREADS >> (ROUND + 1);

        if thread_id < STRIDE {
            unroll!(LANE in 0..4 => {
                let here = LANE * CELL_THREADS + thread_id;
                let there = here + STRIDE;
                let own = read_unchecked(sums, here);
                let partner = read_unchecked(sums, there);
                write_unchecked(sums, here, own + partner);
            });

            unroll!(LANE in 0..2 => {
                let here = LANE * CELL_THREADS + thread_id;
                let there = here + STRIDE;
                let own_low = read_unchecked(lows, here);
                let partner_low = read_unchecked(lows, there);
                let lowest = fmin(own_low, partner_low);
                write_unchecked(lows, here, lowest);

                let own_high = read_unchecked(highs, here);
                let partner_high = read_unchecked(highs, there);
                let highest = fmax(own_high, partner_high);
                write_unchecked(highs, here, highest);
            });
        }

        sync_cube();
    });

    if thread_id == 0 {
        let count = CELL_THREADS as f32;
        let grain_sum = read_unchecked(sums, 0);
        let grain_square_sum = read_unchecked(sums, CELL_THREADS);
        let clean_sum = read_unchecked(sums, 2 * CELL_THREADS);
        let high_pass_sum = read_unchecked(sums, 3 * CELL_THREADS);
        let grain_std = std_of(grain_sum, grain_square_sum, std_divisor);
        let mean = clean_sum / count;
        let frame_variance = high_pass_sum / high_pass_divisor;
        let frame_std = fsqrt(frame_variance);
        let clean_high = read_unchecked(highs, 0);
        let clean_low = read_unchecked(lows, 0);
        let range = clean_high - clean_low;
        let source_low = read_unchecked(lows, CELL_THREADS);
        let source_high = read_unchecked(highs, CELL_THREADS);

        let off_left = cell_x >= 1;
        let off_right = cell_x + 2 <= cells_x;
        let off_bottom = cell_y + 2 <= cells_y;
        let interior = off_left & off_right & off_bottom;
        let confidence = read_unchecked(saved_conf, params.source_entry * blocks + block);

        let has_source = params.has_source != 0;
        let flat = range < FLAT_RANGE;
        let banded = in_band(mean, luma_band);
        let above_clip = source_low >= CLIP_LOW;
        let below_clip = source_high <= CLIP_HIGH;
        let usable = has_source & flat & banded & above_clip & below_clip;
        let confident = confidence >= CONF_MIN;
        let grainy = grain_std > STD_MIN;
        let passes = usable & interior & confident & grainy;
        write_unchecked(accepted, 0, 0.0);
        write_unchecked(strength_group, 0, 0.0);

        if passes {
            write_unchecked(accepted, 0, 1.0);
            let bucket = bucket_for(grain_std, edges);
            let bin = luma_bin(mean);
            let slot = params.hist_offset + bin * STD_BUCKETS + bucket;
            let group = bucket / BUCKETS_PER_GROUP;
            write_unchecked(strength_group, 0, group as f32);
            // SAFETY: the host binds both of the frame's histograms past `hist_offset`.
            let target = unsafe { hist.index_unchecked_mut(slot as usize) };
            atomic_add_relaxed_i32(target, 1);
        }

        let ready = means_ready(params.has_luma_means, means_blocks_x);
        let frame_passes = usable & ready;
        if frame_passes {
            let bucket = bucket_for(frame_std, edges);
            let bin = frame_bin(luma_means, mean, cell_x, cell_y, means_blocks_x);
            let frame_offset = params.hist_offset + HIST_LEN;
            let slot = frame_offset + bin * STD_BUCKETS + bucket;
            // SAFETY: the host binds both of the frame's histograms past `hist_offset`.
            let target = unsafe { hist.index_unchecked_mut(slot as usize) };
            atomic_add_relaxed_i32(target, 1);
        }
    }

    sync_cube();

    let take = read_unchecked(accepted, 0);
    let is_accepted = take > 0.5;

    // Source grain over an accepted cell's halo, clamped into the frame as a guard.
    if is_accepted {
        let mut fill = thread_id;

        loop {
            let tile_x = fill % TILE_W;
            let tile_y = fill / TILE_W;
            let past_left_halo = tile_x >= HALO_X;
            let before_right_halo = tile_x < HALO_X + CELL;
            let in_cell_rows = tile_y < CELL;
            let in_cell = in_cell_rows & past_left_halo & before_right_halo;
            if !in_cell {
                let raw_x = origin_x as i32 + tile_x as i32 - HALO_X as i32;
                let read_x = clamp_shift(0, raw_x, width);
                let read_y = clamp_shift(origin_y + tile_y, 0, height);
                let grain = source_grain_at(&shape, input, saved_mv, read_x, read_y, params, source_base);
                write_unchecked(tile, fill, grain);
            }

            fill += CELL_THREADS;

            if fill >= TILE_LEN {
                break;
            }
        }
    }

    sync_cube();

    let grain_mean = read_unchecked(sums, 0) / CELL_THREADS as f32;
    let cell_index = cell_y * cells_x + cell_x;
    let base = cell_index * PARTIAL_LEN;

    // Thread `thread_id` sums lag `thread_id` over the cell's pixels.
    if thread_id < LAG_LANES {
        let row = lag_row(thread_id);
        let column = lag_column(thread_id);
        let mut lag_sum = 0.0;

        if is_accepted {
            unroll!(PIXEL_Y in 0..8 => {
                unroll!(PIXEL_X in 0..8 => {
                    const CENTRE_INDEX: u32 = PIXEL_Y * TILE_W + PIXEL_X + HALO_X;
                    let neighbour_index = (PIXEL_Y + row) * TILE_W + PIXEL_X + column;
                    let centre = read_unchecked(tile, CENTRE_INDEX) - grain_mean;
                    let neighbour = read_unchecked(tile, neighbour_index) - grain_mean;
                    lag_sum = ffma(centre, neighbour, lag_sum);
                });
            });
        }

        write_unchecked(partials, base + thread_id, lag_sum);
    }

    if thread_id == LAG_LANES {
        let pixels = take * CELL_THREADS as f32;
        let group = read_unchecked(strength_group, 0);
        write_unchecked(partials, base + LAG_LANES, pixels);
        write_unchecked(partials, base + AUTOCOV_LEN, group);
    }
}

/// Push constants for [grain_reduce_partials].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainReduceParams {
    /// The frame's first record value in `chunk`.
    pub record_offset: u32,
    /// The cells whose partials the frame holds.
    pub cells: u32,
}

/// Adds one lane of every cell's partial into its strength group's record in `chunk`.
///
/// One workgroup of [REDUCE_THREADS] threads runs per lane, 47 in all. The frame's records start
/// at `record_offset` in `chunk`, one per strength group, and keep their earlier sums. Each thread
/// adds its cells into its own column of a per-group scratch, and the columns then reduce to one
/// value per group. A cell's group is clamped to the last group.
#[spirv(compute(threads(128)))]
pub fn grain_reduce_partials(
    #[spirv(workgroup_id)] lane_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &GrainReduceParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] chunk: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; SCRATCH_WORDS],
) {
    let lane = lane_id.x;

    unroll!(GROUP in 0..16 => {
        write_unchecked(scratch, GROUP * REDUCE_THREADS + thread_id, 0.0);
    });

    let mut cell = thread_id;
    if cell < params.cells {
        loop {
            let base = cell * PARTIAL_LEN;
            let raw_value = read_unchecked(partials, base + AUTOCOV_LEN);
            let raw_group = to_u32_fast(raw_value);
            let group = raw_group.min(STRENGTH_GROUPS - 1);
            let slot = group * REDUCE_THREADS + thread_id;
            let value = read_unchecked(partials, base + lane);
            let total = read_unchecked(scratch, slot);
            write_unchecked(scratch, slot, total + value);
            cell += REDUCE_THREADS;

            if cell >= params.cells {
                break;
            }
        }
    }

    sync_cube();

    unroll!(ROUND in 0..7 => {
        const STRIDE: u32 = REDUCE_THREADS >> (ROUND + 1);

        if thread_id < STRIDE {
            unroll!(GROUP in 0..16 => {
                let here = GROUP * REDUCE_THREADS + thread_id;
                let there = here + STRIDE;
                let own = read_unchecked(scratch, here);
                let partner = read_unchecked(scratch, there);
                write_unchecked(scratch, here, own + partner);
            });
        }

        sync_cube();
    });

    if thread_id < STRENGTH_GROUPS {
        let target = params.record_offset + thread_id * AUTOCOV_LEN + lane;
        let reduced = read_unchecked(scratch, thread_id * REDUCE_THREADS);
        let earlier = read_unchecked(chunk, target);
        write_unchecked(chunk, target, earlier + reduced);
    }
}

const _: () = assert!(CELL_ROUNDS == 6, "the cell reduce runs six halving rounds");
const _: () = assert!(CHUNK_ROUNDS == 7, "the chunk reduce runs seven halving rounds");
const _: () = assert!(STRENGTH_GROUPS == 16, "the chunk reduce clears sixteen groups");
const _: () = assert!(
    SUM_LANES == 4 && RANGE_LANES == 2,
    "the cell reduce adds four sums and two ranges"
);
const _: () = assert!(TILE_H == CELL + 3, "the tile holds the cell and three lag rows");
