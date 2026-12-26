use core::f32::consts::{FRAC_1_SQRT_2, PI};

use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{
    CELL,
    CELL_ROUNDS,
    CELL_THREADS,
    CLIP_HIGH,
    CLIP_LOW,
    FLAT_RANGE,
    MAX_CLEAN_SLOPE,
    MEASURE_CLEAN_RANGE_MULT,
    MEASURE_CLEAN_STD_MULT,
    MEASURE_LINE_RANGE_MULT,
    MEASURE_PLANE_AREA,
    MEASURE_PLANE_SS_U,
    MEASURE_PLANE_SS_V,
    PlaneLayout,
    REDUCE_THREADS,
    SPATIAL_SUM_STD_MULT,
    in_band,
};
use crate::helpers::{
    ffma,
    fmax,
    fmin,
    fround,
    fsin,
    fsqrt,
    read_unchecked,
    sclamp,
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

/// Extra border pixels around the `20 x 11` tile for the unitary periodic-sinc shift.
const SHIFT_MARGIN: u32 = 2;

/// Odd width of the `slot_next` shift footprint (`2` left, `3` right around the `20`-wide tile).
const SHIFT_W: u32 = TILE_W + 2 * SHIFT_MARGIN + 1;

/// Odd height of the `slot_next` shift footprint (`2` top, `2` bottom around the `11`-high tile).
const SHIFT_H: u32 = TILE_H + 2 * SHIFT_MARGIN;

/// Pixels loaded into the `25 x 15` shift footprint.
const SHIFT_PIXELS: u32 = SHIFT_W * SHIFT_H;

/// Intermediate pixels produced by the horizontal shift pass (`15 x 20`).
const ROW_PIXELS: u32 = SHIFT_H * TILE_W;

/// Horizontal periodic-sinc taps (`SHIFT_W + TILE_W - 1`).
const TAPS_X: u32 = SHIFT_W + TILE_W - 1;

/// Vertical periodic-sinc taps (`SHIFT_H + TILE_H - 1`).
const TAPS_Y: u32 = SHIFT_H + TILE_H - 1;

/// Zero-distance index inside the horizontal tap table.
const TAP_CENTRE_X: f32 = (SHIFT_W - 1 - SHIFT_MARGIN) as f32;

/// Zero-distance index inside the vertical tap table.
const TAP_CENTRE_Y: f32 = (SHIFT_H - 1 - SHIFT_MARGIN) as f32;

/// Start offset of horizontal taps packed inside `shift_rows`.
const TAPS_X_BASE: u32 = ROW_PIXELS;

/// Start offset of vertical taps packed inside `shift_rows`.
const TAPS_Y_BASE: u32 = ROW_PIXELS + TAPS_X;

/// Shared words for the X-shifted rows plus both tap tables.
const SHIFT_ROW_WORDS: usize = (ROW_PIXELS + TAPS_X + TAPS_Y) as usize;

/// Threshold below which a fractional offset or tap distance is treated as zero.
const TAP_EPSILON: f32 = 1.0e-6;

/// The horizontal lags in each lag row below the cell's own, `-HALO_X..=HALO_X`.
const LAG_ROW_W: u32 = 2 * HALO_X + 1;

/// The measured lags, each summed by its own thread.
const LAG_LANES: u32 = 46;

/// The lag sums plus the accepted pixel count.
const AUTOCOV_LEN: u32 = LAG_LANES + 1;

/// One cell's autocovariance record followed by its strength group.
const PARTIAL_LEN: u32 = AUTOCOV_LEN + 1;

/// Shared lanes for sums in Phase 1 (plane fit & residual stats) and Phase 3 (grain stats).
const SUM_LANES: u32 = 4;

/// Shared lanes for the lowest and highest clean and source samples.
const RANGE_LANES: u32 = 2;

/// The std buckets, one more edge than buckets.
const STD_BUCKETS: u32 = 64;

/// Neighbouring std buckets that share one strength group.
const BUCKETS_PER_GROUP: u32 = 4;

/// The strength groups, each with its own autocovariance record.
const STRENGTH_GROUPS: u32 = STD_BUCKETS / BUCKETS_PER_GROUP;

/// Halving rounds that reduce [REDUCE_THREADS] values to one.
const CHUNK_ROUNDS: u32 = REDUCE_THREADS.ilog2();

/// The lowest forward-backward motion confidence a source cell needs.
const CONF_MIN: f32 = 0.5;

/// The lowest grain std a source cell needs.
const STD_MIN: f32 = 0.05 / 255.0;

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

/// Copies one neighbour's sub-pixel motion vectors and confidence into saved ring entry `entry`.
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] mv_field: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] confidence: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] saved_mv: &mut [f32],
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

/// Clamps `value` to a position between `0` and `limit - 1`.
#[inline(always)]
fn clamp_to(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let clamped = sclamp(value, 0, last);

    clamped as u32
}

/// The weight of an odd-length periodic sinc on a tile of `tile_size` pixels at `distance`.
///
/// It is the inverse DFT of a phase shift, so it is strictly unitary and equals `1.0` at `0.0`.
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

    /// The denoised sample at pixel `(x, y)` of `out_t`.
    #[inline(always)]
    fn clean_sample(&self, out_t: &[f32], x: u32, y: u32) -> f32 {
        let index = (y * self.width + x) * self.channels + self.channel;

        read_unchecked(out_t, index)
    }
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
    /// Normalized frame sigma hint for this plane, or `0.0` when unmeasured/clean.
    pub sigma_hint: f32,
}

/// Measures one completed frame's source grain autocovariance over one 8x8 cell.
///
/// One `CELL x CELL` workgroup runs per cell. Every sample is read from channel `channel`. Source
/// grain is the sub-pixel motion-compensated difference of ring slots `slot_t` and `slot_next`
/// using the centre cell's single `f32` motion vector and an odd-length `25 x 15` unitary
/// periodic-sinc phase shift, divided by sqrt 2 so it carries one frame's grain std. A zero
/// `has_source` or non-finite vector rejects the cell.
///
/// Flatness (`out_t`) and clipping (`slot_t` and `slot_next`) are gated over the full `25 x 15`
/// shift footprint so edges and clipped pixels cannot ring into the `20 x 11` lag tile.
///
/// `std_divisor_bits` holds the bits of `63.0`, `shift_w_bits` holds `25.0`, and `shift_h_bits`
/// holds `15.0`.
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
    #[spirv(spec_constant(id = 8))] std_divisor_bits: u32,
    #[spirv(spec_constant(id = 9))] shift_w_bits: u32,
    #[spirv(spec_constant(id = 10))] shift_h_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out_t: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] saved_mv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] saved_conf: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] partials: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; TILE_LEN as usize],
    #[spirv(workgroup)] shift_tile: &mut [f32; SHIFT_PIXELS as usize],
    #[spirv(workgroup)] shift_rows: &mut [f32; SHIFT_ROW_WORDS],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
    #[spirv(workgroup)] lows: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] highs: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] accepted: &mut [f32; 1],
    #[spirv(workgroup)] strength_group: &mut [f32; 1],
    #[spirv(workgroup)] plane_slopes: &mut [f32; 2],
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
    let shift_w = f32::from_bits(shift_w_bits);
    let shift_h = f32::from_bits(shift_h_bits);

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
    let block = shape.block_for(cell_x, cell_y);
    let source_base = params.source_entry * blocks * 2;

    // Phase 0: workgroup-uniform early reject before touching shared memory.
    let mv_x = read_unchecked(saved_mv, source_base + block * 2);
    let mv_y = read_unchecked(saved_mv, source_base + block * 2 + 1);
    let mv_finite = mv_x.is_finite() & mv_y.is_finite();
    let off_left = cell_x >= 1;
    let off_right = cell_x + 2 <= cells_x;
    let off_bottom = cell_y + 2 <= cells_y;
    let interior = off_left & off_right & off_bottom;
    let confidence = read_unchecked(saved_conf, params.source_entry * blocks + block);
    let confident = confidence >= CONF_MIN;
    let has_source = params.has_source != 0;
    let uniform_ok = has_source & interior & confident & mv_finite;

    if uniform_ok {
        let whole_x = fround(mv_x) as i32;
        let whole_y = fround(mv_y) as i32;
        let frac_x = mv_x - whole_x as f32;
        let frac_y = mv_y - whole_y as f32;

        // Phase 1: full 25x15 shift-footprint plane-detrended clean flatness, core luma band,
        // thin-line row/column-mean check, core triangle guard, and slot_t clipping.
        let clean_core = shape.clean_sample(out_t, origin_x + local_x, origin_y + local_y);
        let curr_core = shape.sample(input, origin_x + local_x, origin_y + local_y, params.slot_t);

        let footprint_x = origin_x as i32 - (HALO_X + SHIFT_MARGIN) as i32;
        let footprint_y = origin_y as i32 - SHIFT_MARGIN as i32;
        let mut sum_c = 0.0_f32;
        let mut sum_u = 0.0_f32;
        let mut sum_v = 0.0_f32;
        let mut shift_curr_low = f32::INFINITY;
        let mut shift_curr_high = f32::NEG_INFINITY;

        let mut idx = thread_id;
        loop {
            let sx = idx % SHIFT_W;
            let sy = idx / SHIFT_W;
            let px = clamp_to(footprint_x + sx as i32, width);
            let py = clamp_to(footprint_y + sy as i32, height);
            let clean = shape.clean_sample(out_t, px, py);
            let curr = shape.sample(input, px, py, params.slot_t);
            let coord_u = sx as f32 - 12.0;
            let coord_v = sy as f32 - 7.0;
            write_unchecked(shift_tile, idx, clean);
            sum_c += clean;
            sum_u = ffma(coord_u, clean, sum_u);
            sum_v = ffma(coord_v, clean, sum_v);
            shift_curr_low = fmin(shift_curr_low, curr);
            shift_curr_high = fmax(shift_curr_high, curr);

            idx += CELL_THREADS;
            if idx >= SHIFT_PIXELS {
                break;
            }
        }

        write_unchecked(sums, thread_id, sum_c);
        write_unchecked(sums, CELL_THREADS + thread_id, sum_u);
        write_unchecked(sums, 2 * CELL_THREADS + thread_id, sum_v);
        write_unchecked(sums, 3 * CELL_THREADS + thread_id, clean_core);
        write_unchecked(lows, CELL_THREADS + thread_id, shift_curr_low);
        write_unchecked(highs, CELL_THREADS + thread_id, shift_curr_high);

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

                let curr_here = CELL_THREADS + thread_id;
                let curr_there = curr_here + STRIDE;
                let own_low = read_unchecked(lows, curr_here);
                let partner_low = read_unchecked(lows, curr_there);
                write_unchecked(lows, curr_here, fmin(own_low, partner_low));

                let own_high = read_unchecked(highs, curr_here);
                let partner_high = read_unchecked(highs, curr_there);
                write_unchecked(highs, curr_here, fmax(own_high, partner_high));
            }

            sync_cube();
        });

        let plane_a = read_unchecked(sums, 0) / MEASURE_PLANE_AREA;
        let plane_b = read_unchecked(sums, CELL_THREADS) / MEASURE_PLANE_SS_U;
        let plane_c = read_unchecked(sums, 2 * CELL_THREADS) / MEASURE_PLANE_SS_V;
        let clean_core_mean = read_unchecked(sums, 3 * CELL_THREADS) / CELL_THREADS as f32;
        let curr_low = read_unchecked(lows, CELL_THREADS);
        let curr_high = read_unchecked(highs, CELL_THREADS);
        if thread_id == 0 {
            write_unchecked(plane_slopes, 0, plane_b);
            write_unchecked(plane_slopes, 1, plane_c);
        }

        sync_cube();

        let mut resid_low = f32::INFINITY;
        let mut resid_high = f32::NEG_INFINITY;
        let mut resid_sq_sum = 0.0_f32;
        let mut detrend_idx = thread_id;
        loop {
            let sx = detrend_idx % SHIFT_W;
            let sy = detrend_idx / SHIFT_W;
            let coord_u = sx as f32 - 12.0;
            let coord_v = sy as f32 - 7.0;
            let fitted = ffma(plane_c, coord_v, ffma(plane_b, coord_u, plane_a));
            let resid = read_unchecked(shift_tile, detrend_idx) - fitted;
            write_unchecked(shift_tile, detrend_idx, resid);
            resid_low = fmin(resid_low, resid);
            resid_high = fmax(resid_high, resid);
            resid_sq_sum = ffma(resid, resid, resid_sq_sum);

            detrend_idx += CELL_THREADS;
            if detrend_idx >= SHIFT_PIXELS {
                break;
            }
        }

        sync_cube();

        let core_tile_idx = (local_y + SHIFT_MARGIN) * SHIFT_W + (local_x + HALO_X + SHIFT_MARGIN);
        let clean_core_resid = read_unchecked(shift_tile, core_tile_idx);
        let rem_core = curr_core - clean_core;
        write_unchecked(sums, thread_id, resid_sq_sum);
        write_unchecked(
            sums,
            CELL_THREADS + thread_id,
            clean_core_resid * clean_core_resid,
        );
        write_unchecked(sums, 2 * CELL_THREADS + thread_id, rem_core);
        write_unchecked(sums, 3 * CELL_THREADS + thread_id, rem_core * rem_core);
        write_unchecked(lows, thread_id, resid_low);
        write_unchecked(highs, thread_id, resid_high);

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

                let own_low = read_unchecked(lows, thread_id);
                let partner_low = read_unchecked(lows, thread_id + STRIDE);
                write_unchecked(lows, thread_id, fmin(own_low, partner_low));

                let own_high = read_unchecked(highs, thread_id);
                let partner_high = read_unchecked(highs, thread_id + STRIDE);
                write_unchecked(highs, thread_id, fmax(own_high, partner_high));
            }

            sync_cube();
        });

        let total_resid_sq = read_unchecked(sums, 0);
        let clean_core_sq = read_unchecked(sums, CELL_THREADS);
        let rem_core_sum = read_unchecked(sums, 2 * CELL_THREADS);
        let rem_core_sq = read_unchecked(sums, 3 * CELL_THREADS);
        let total_resid_low = read_unchecked(lows, 0);
        let total_resid_high = read_unchecked(highs, 0);

        sync_cube();

        // Thin-line row/column-mean edge check over detrended shift_tile.
        if thread_id < SHIFT_H {
            let row_base = thread_id * SHIFT_W;
            let mut row_sum = 0.0_f32;
            let mut sx = 0_u32;
            loop {
                row_sum += read_unchecked(shift_tile, row_base + sx);
                sx += 1;
                if sx >= SHIFT_W {
                    break;
                }
            }
            write_unchecked(sums, thread_id, row_sum / SHIFT_W as f32);
        }
        let col = thread_id.wrapping_sub(SHIFT_H);
        if col < SHIFT_W {
            let mut col_sum = 0.0_f32;
            let mut sy = 0_u32;
            loop {
                col_sum += read_unchecked(shift_tile, sy * SHIFT_W + col);
                sy += 1;
                if sy >= SHIFT_H {
                    break;
                }
            }
            write_unchecked(sums, CELL_THREADS + col, col_sum / SHIFT_H as f32);
        }

        sync_cube();

        if thread_id == 0 {
            let mut row_lo = f32::INFINITY;
            let mut row_hi = f32::NEG_INFINITY;
            let mut r = 0_u32;
            loop {
                let val = read_unchecked(sums, r);
                row_lo = fmin(row_lo, val);
                row_hi = fmax(row_hi, val);
                r += 1;
                if r >= SHIFT_H {
                    break;
                }
            }
            let mut col_lo = f32::INFINITY;
            let mut col_hi = f32::NEG_INFINITY;
            let mut c = 0_u32;
            loop {
                let val = read_unchecked(sums, CELL_THREADS + c);
                col_lo = fmin(col_lo, val);
                col_hi = fmax(col_hi, val);
                c += 1;
                if c >= SHIFT_W {
                    break;
                }
            }
            let line_range = fmax(row_hi - row_lo, col_hi - col_lo);

            let resid_range = total_resid_high - total_resid_low;
            let resid_std = fsqrt(fmax(total_resid_sq / 372.0, 0.0));
            let clean_core_std = fsqrt(fmax(clean_core_sq / 61.0, 0.0));
            let rem_core_var = (rem_core_sq - rem_core_sum * rem_core_sum / 64.0) / 63.0;
            let rem_core_std = fsqrt(fmax(rem_core_var, 0.0));
            let slope_ok = (plane_b.abs() <= MAX_CLEAN_SLOPE) & (plane_c.abs() <= MAX_CLEAN_SLOPE);
            let sigma_hint = params.sigma_hint;
            let noise_ok = (sigma_hint > 0.0)
                & (resid_std <= MEASURE_CLEAN_STD_MULT * sigma_hint)
                & (clean_core_std <= MEASURE_CLEAN_STD_MULT * sigma_hint)
                & ((clean_core_std + rem_core_std) <= SPATIAL_SUM_STD_MULT * sigma_hint)
                & (resid_range < fmax(FLAT_RANGE, MEASURE_CLEAN_RANGE_MULT * sigma_hint))
                & (line_range <= fmax(FLAT_RANGE, MEASURE_LINE_RANGE_MULT * sigma_hint));
            let halo_flat = slope_ok & ((resid_range < FLAT_RANGE) | noise_ok);
            let banded = in_band(clean_core_mean, luma_band);
            let curr_unclipped = (curr_low >= CLIP_LOW) & (curr_high <= CLIP_HIGH);
            let pre_passes = halo_flat & banded & curr_unclipped;
            write_unchecked(accepted, 0, if pre_passes { 1.0 } else { 0.0 });
            write_unchecked(strength_group, 0, 0.0);
        }

        sync_cube();

        let pre_ok = read_unchecked(accepted, 0) > 0.5;
        if pre_ok {
            // Phase 2: warp slot_next onto the 20x11 lag tile using the centre cell's single MV.
            let tile_origin_x = origin_x as i32 - HALO_X as i32;
            let tile_origin_y = origin_y as i32;
            let mut next_low = f32::INFINITY;
            let mut next_high = f32::NEG_INFINITY;
            let zero_frac = (frac_x.abs() < TAP_EPSILON) & (frac_y.abs() < TAP_EPSILON);

            if zero_frac {
                let mut fill = thread_id;
                loop {
                    let tx = fill % TILE_W;
                    let ty = fill / TILE_W;
                    let curr_x = tile_origin_x + tx as i32;
                    let curr_y = tile_origin_y + ty as i32;
                    let sample_curr_x = clamp_to(curr_x, width);
                    let sample_curr_y = clamp_to(curr_y, height);
                    let sample_next_x = clamp_to(curr_x + whole_x, width);
                    let sample_next_y = clamp_to(curr_y + whole_y, height);
                    let curr_val = shape.sample(input, sample_curr_x, sample_curr_y, params.slot_t);
                    let next_val = shape.sample(input, sample_next_x, sample_next_y, params.slot_next);
                    next_low = fmin(next_low, next_val);
                    next_high = fmax(next_high, next_val);
                    write_unchecked(tile, fill, (next_val - curr_val) * FRAC_1_SQRT_2);

                    fill += CELL_THREADS;
                    if fill >= TILE_LEN {
                        break;
                    }
                }
            } else {
                // Separate call sites keep both spec-constant divisors direct in SPIR-V OpFDiv.
                if thread_id < TAPS_X {
                    let distance = thread_id as f32 - TAP_CENTRE_X + frac_x;
                    let weight = periodic_sinc(distance, shift_w);
                    write_unchecked(shift_rows, TAPS_X_BASE + thread_id, weight);
                }

                if thread_id < TAPS_Y {
                    let distance = thread_id as f32 - TAP_CENTRE_Y + frac_y;
                    let weight = periodic_sinc(distance, shift_h);
                    write_unchecked(shift_rows, TAPS_Y_BASE + thread_id, weight);
                }

                let ramp_b = read_unchecked(plane_slopes, 0);
                let ramp_c = read_unchecked(plane_slopes, 1);
                let shift_origin_x = tile_origin_x + whole_x - SHIFT_MARGIN as i32;
                let shift_origin_y = tile_origin_y + whole_y - SHIFT_MARGIN as i32;
                let mut load_idx = thread_id;
                loop {
                    let sx = load_idx % SHIFT_W;
                    let sy = load_idx / SHIFT_W;
                    let sample_x = clamp_to(shift_origin_x + sx as i32, width);
                    let sample_y = clamp_to(shift_origin_y + sy as i32, height);
                    let sample = shape.sample(input, sample_x, sample_y, params.slot_next);
                    next_low = fmin(next_low, sample);
                    next_high = fmax(next_high, sample);
                    let coord_u = sx as f32 - 12.0;
                    let coord_v = sy as f32 - 7.0;
                    let ramp = ffma(ramp_c, coord_v, ramp_b * coord_u);
                    write_unchecked(shift_tile, load_idx, sample - ramp);

                    load_idx += CELL_THREADS;
                    if load_idx >= SHIFT_PIXELS {
                        break;
                    }
                }

                sync_cube();

                let mut row_idx = thread_id;
                loop {
                    let sy = row_idx / TILE_W;
                    let tx = row_idx % TILE_W;
                    let row_base = sy * SHIFT_W;
                    let tap_start = TAPS_X_BASE + tx + (SHIFT_W - 1);
                    let mut sum = 0.0_f32;
                    let mut sx = 0_u32;
                    loop {
                        let sample = read_unchecked(shift_tile, row_base + sx);
                        let weight = read_unchecked(shift_rows, tap_start - sx);
                        sum = ffma(sample, weight, sum);
                        sx += 1;
                        if sx >= SHIFT_W {
                            break;
                        }
                    }
                    write_unchecked(shift_rows, row_idx, sum);

                    row_idx += CELL_THREADS;
                    if row_idx >= ROW_PIXELS {
                        break;
                    }
                }

                sync_cube();

                let mut fill = thread_id;
                loop {
                    let ty = fill / TILE_W;
                    let tx = fill % TILE_W;
                    let tap_start = TAPS_Y_BASE + ty + (SHIFT_H - 1);
                    let mut next_val = 0.0_f32;
                    let mut sy = 0_u32;
                    loop {
                        let row_sample = read_unchecked(shift_rows, sy * TILE_W + tx);
                        let weight = read_unchecked(shift_rows, tap_start - sy);
                        next_val = ffma(row_sample, weight, next_val);
                        sy += 1;
                        if sy >= SHIFT_H {
                            break;
                        }
                    }

                    let shifted_u = (tx + SHIFT_MARGIN) as f32 - 12.0 + frac_x;
                    let shifted_v = (ty + SHIFT_MARGIN) as f32 - 7.0 + frac_y;
                    next_val = ffma(ramp_c, shifted_v, ffma(ramp_b, shifted_u, next_val));

                    let sample_curr_x = clamp_to(tile_origin_x + tx as i32, width);
                    let sample_curr_y = clamp_to(tile_origin_y + ty as i32, height);
                    let curr_val = shape.sample(input, sample_curr_x, sample_curr_y, params.slot_t);
                    next_low = fmin(next_low, next_val);
                    next_high = fmax(next_high, next_val);
                    write_unchecked(tile, fill, (next_val - curr_val) * FRAC_1_SQRT_2);

                    fill += CELL_THREADS;
                    if fill >= TILE_LEN {
                        break;
                    }
                }
            }

            sync_cube();

            // Phase 3: core 8x8 grain stats and slot_next clipping gate.
            let own_grain = read_unchecked(tile, local_y * TILE_W + local_x + HALO_X);
            write_unchecked(sums, thread_id, own_grain);
            write_unchecked(sums, CELL_THREADS + thread_id, own_grain * own_grain);
            write_unchecked(lows, thread_id, next_low);
            write_unchecked(highs, thread_id, next_high);

            sync_cube();

            unroll!(ROUND in 0..6 => {
                const STRIDE: u32 = CELL_THREADS >> (ROUND + 1);

                if thread_id < STRIDE {
                    unroll!(LANE in 0..2 => {
                        let here = LANE * CELL_THREADS + thread_id;
                        let there = here + STRIDE;
                        let own = read_unchecked(sums, here);
                        let partner = read_unchecked(sums, there);
                        write_unchecked(sums, here, own + partner);
                    });

                    let own_low = read_unchecked(lows, thread_id);
                    let partner_low = read_unchecked(lows, thread_id + STRIDE);
                    write_unchecked(lows, thread_id, fmin(own_low, partner_low));

                    let own_high = read_unchecked(highs, thread_id);
                    let partner_high = read_unchecked(highs, thread_id + STRIDE);
                    write_unchecked(highs, thread_id, fmax(own_high, partner_high));
                }

                sync_cube();
            });

            if thread_id == 0 {
                let grain_sum = read_unchecked(sums, 0);
                let grain_square_sum = read_unchecked(sums, CELL_THREADS);
                let grain_std = std_of(grain_sum, grain_square_sum, std_divisor);
                let next_min = read_unchecked(lows, 0);
                let next_max = read_unchecked(highs, 0);
                let next_unclipped = (next_min >= CLIP_LOW) & (next_max <= CLIP_HIGH);
                let passes = next_unclipped & (grain_std > STD_MIN);
                write_unchecked(accepted, 0, if passes { 1.0 } else { 0.0 });
                if passes {
                    let bucket = bucket_for(grain_std, edges);
                    let group = bucket / BUCKETS_PER_GROUP;
                    write_unchecked(strength_group, 0, group as f32);
                } else {
                    write_unchecked(strength_group, 0, 0.0);
                }
            }

            sync_cube();
        }
    }

    // Phase 4: 46-lag autocovariance output (never reads shared memory when !uniform_ok).
    let is_accepted = uniform_ok && (read_unchecked(accepted, 0) > 0.5);
    let take = if is_accepted { 1.0_f32 } else { 0.0_f32 };
    let cell_index = cell_y * cells_x + cell_x;
    let base = cell_index * PARTIAL_LEN;

    if thread_id < LAG_LANES {
        let row = lag_row(thread_id);
        let column = lag_column(thread_id);
        let mut lag_sum = 0.0_f32;

        if is_accepted {
            let grain_mean = read_unchecked(sums, 0) / CELL_THREADS as f32;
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
        let group = if is_accepted {
            read_unchecked(strength_group, 0)
        } else {
            0.0_f32
        };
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
    "the cell reduce uses four sum lanes and two range lanes"
);
const _: () = assert!(
    SHIFT_W % 2 == 1 && SHIFT_H % 2 == 1,
    "periodic sinc dimensions must be odd for exact unitarity"
);
const _: () = assert!(
    TAPS_X <= CELL_THREADS && TAPS_Y <= CELL_THREADS,
    "each tap table fits in one workgroup pass"
);
const _: () = assert!(
    TILE_W == 20 && TILE_H == 11 && SHIFT_W == 25 && SHIFT_H == 15,
    "grain measure tile and shift footprint dimensions match spec constants"
);
const _: () = assert!(TILE_H == CELL + 3, "the tile holds the cell and three lag rows");
