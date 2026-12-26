use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{
    CLIP_HIGH,
    CLIP_LOW,
    FLAT_RANGE,
    MAX_CLEAN_SLOPE,
    PlaneLayout,
    SPATIAL_CLEAN_RANGE_MULT,
    SPATIAL_CLEAN_STD_MULT,
    SPATIAL_SUBBLOCK_RANGE_MULT,
    SPATIAL_SUM_STD_MULT,
    in_band,
};
use crate::helpers::{ffma, fmax, fmin, fsqrt, read_unchecked, sync_cube, unroll, write_unchecked};

/// Side length of one spatial AR cell, in pixels.
const SPATIAL_CELL: u32 = 16;

/// Threads in one spatial AR workgroup (`16 x 16 = 256`).
const SPATIAL_THREADS: u32 = SPATIAL_CELL * SPATIAL_CELL;

/// Largest horizontal lag (`-6..=6`).
const HALO_X: u32 = 6;

/// Largest vertical lag (`0..=3`).
const MAX_LAG_Y: u32 = 3;

/// Width of the shared tile (`16 + 2 * 6 = 28`).
const SPATIAL_TILE_W: u32 = SPATIAL_CELL + 2 * HALO_X;

/// Height of the shared tile (`16 + 3 = 19`).
const SPATIAL_TILE_H: u32 = SPATIAL_CELL + MAX_LAG_Y;

/// Total elements in the `28 x 19` shared tile (`532`).
const SPATIAL_TILE_LEN: u32 = SPATIAL_TILE_W * SPATIAL_TILE_H;

/// Horizontal lags in each lag row below `dy = 0` (`-6..=6`).
const LAG_ROW_W: u32 = 2 * HALO_X + 1;

/// Number of measured half-plane autocovariance lags.
const LAG_LANES: u32 = 46;

/// Lag sums plus accepted pixel count (`47`).
const AUTOCOV_LEN: u32 = LAG_LANES + 1;

/// Partial record length per cell: autocovariance record plus strength group (`48`).
const PARTIAL_LEN: u32 = AUTOCOV_LEN + 1;

/// Number of std buckets (`64`, 65 edges).
const STD_BUCKETS: u32 = 64;

/// Neighbouring std buckets that share one strength group.
const BUCKETS_PER_GROUP: u32 = 4;

/// Lowest grain std a cell needs to join the histogram.
const STD_MIN: f32 = 0.05 / 255.0;

/// Orthogonal coordinate sum of squares over a `16 x 16` cell (`16 * sum((x - 7.5)^2) = 5440`).
const PLANE_COORD_SS: f32 = 5440.0;

/// Shared words for 3-lane sum reductions (`sum_val`, `sum_u`, `sum_v`).
const SUM_WORDS: usize = (3 * SPATIAL_THREADS) as usize;

/// Shared words for 2-lane min/max reductions (`clean`, `curr`).
const RANGE_WORDS: usize = (2 * SPATIAL_THREADS) as usize;

/// Push constants for [grain_spatial_measure].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainSpatialMeasureParams {
    /// Current frame's ring slot in `input`.
    pub slot_t: u32,
    /// Normalized frame sigma hint for this plane, or `0.0` when unmeasured/clean.
    pub sigma_hint: f32,
}

/// Measures `16x16` plane-detrended spatial autocovariance of `input(slot_t)` on smooth `out_t`
/// cells, writing the same 48-word partial format as `grain_measure`.
#[spirv(compute(threads(16, 16)))]
#[expect(
    clippy::too_many_arguments,
    reason = "compute entry point binds buffers, spec constants and workgroup scratch"
)]
pub fn grain_spatial_measure(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] channel: u32,
    #[spirv(spec_constant(id = 4))] luma_band: u32,
    #[spirv(spec_constant(id = 5))] std_divisor_bits: u32,
    #[spirv(push_constant)] params: &GrainSpatialMeasureParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out_t: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] edges: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] partials: &mut [f32],
    #[spirv(workgroup)] tile: &mut [f32; SPATIAL_TILE_LEN as usize],
    #[spirv(workgroup)] clean_tile: &mut [f32; SPATIAL_TILE_LEN as usize],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
    #[spirv(workgroup)] lows: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] highs: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] accepted: &mut [f32; 1],
    #[spirv(workgroup)] strength_group: &mut [f32; 1],
) {
    let std_divisor = f32::from_bits(std_divisor_bits);
    let cells_x = width / SPATIAL_CELL;
    let cell_x = workgroup_id.x;
    let cell_y = workgroup_id.y;
    let origin_x = cell_x * SPATIAL_CELL;
    let origin_y = cell_y * SPATIAL_CELL;
    let local_x = local_id.x;
    let local_y = local_id.y;
    let thread_id = local_y * SPATIAL_CELL + local_x;

    let shape = PlaneLayout {
        width,
        height,
        channels,
        channel,
    };

    let interior = (origin_x >= HALO_X)
        & (origin_x + SPATIAL_CELL + HALO_X <= width)
        & (origin_y + SPATIAL_CELL + MAX_LAG_Y <= height);

    if interior {
        // Phase 1: plane-detrended out_t flatness, grain triangle guard, 4x4 sub-block edge check,
        // core luma band, and unclipped input(slot_t).
        let tile_origin_x = origin_x - HALO_X;
        let mut curr_low = f32::INFINITY;
        let mut curr_high = f32::NEG_INFINITY;

        let mut idx = thread_id;
        loop {
            let tx = idx % SPATIAL_TILE_W;
            let ty = idx / SPATIAL_TILE_W;
            let px = tile_origin_x + tx;
            let py = origin_y + ty;
            let clean_val = shape.sample(out_t, px, py, 0);
            let curr_val = shape.sample(input, px, py, params.slot_t);
            curr_low = fmin(curr_low, curr_val);
            curr_high = fmax(curr_high, curr_val);
            write_unchecked(clean_tile, idx, clean_val);
            write_unchecked(tile, idx, curr_val);

            idx += SPATIAL_THREADS;
            if idx >= SPATIAL_TILE_LEN {
                break;
            }
        }

        write_unchecked(lows, SPATIAL_THREADS + thread_id, curr_low);
        write_unchecked(highs, SPATIAL_THREADS + thread_id, curr_high);
        sync_cube();

        let core_idx = local_y * SPATIAL_TILE_W + local_x + HALO_X;
        let core_clean = read_unchecked(clean_tile, core_idx);
        let core_input = read_unchecked(tile, core_idx);
        let rem = core_input - core_clean;
        let coord_u = local_x as f32 - 7.5;
        let coord_v = local_y as f32 - 7.5;
        write_unchecked(sums, thread_id, core_clean);
        write_unchecked(sums, SPATIAL_THREADS + thread_id, coord_u * core_clean);
        write_unchecked(sums, 2 * SPATIAL_THREADS + thread_id, coord_v * core_clean);
        sync_cube();

        unroll!(ROUND in 0..8 => {
            const STRIDE: u32 = SPATIAL_THREADS >> (ROUND + 1);
            if thread_id < STRIDE {
                unroll!(LANE in 0..3 => {
                    let here = LANE * SPATIAL_THREADS + thread_id;
                    let there = here + STRIDE;
                    let own = read_unchecked(sums, here);
                    let partner = read_unchecked(sums, there);
                    write_unchecked(sums, here, own + partner);
                });

                let curr_here = SPATIAL_THREADS + thread_id;
                let curr_there = curr_here + STRIDE;
                let own_lo = read_unchecked(lows, curr_here);
                let partner_lo = read_unchecked(lows, curr_there);
                write_unchecked(lows, curr_here, fmin(own_lo, partner_lo));

                let own_hi = read_unchecked(highs, curr_here);
                let partner_hi = read_unchecked(highs, curr_there);
                write_unchecked(highs, curr_here, fmax(own_hi, partner_hi));
            }
            sync_cube();
        });

        let a_c = read_unchecked(sums, 0) / SPATIAL_THREADS as f32;
        let b_c = read_unchecked(sums, SPATIAL_THREADS) / PLANE_COORD_SS;
        let c_c = read_unchecked(sums, 2 * SPATIAL_THREADS) / PLANE_COORD_SS;
        let curr_lo = read_unchecked(lows, SPATIAL_THREADS);
        let curr_hi = read_unchecked(highs, SPATIAL_THREADS);
        sync_cube();

        let mut clean_resid_lo = f32::INFINITY;
        let mut clean_resid_hi = f32::NEG_INFINITY;
        let mut clean_detrend_idx = thread_id;
        loop {
            let tx = clean_detrend_idx % SPATIAL_TILE_W;
            let ty = clean_detrend_idx / SPATIAL_TILE_W;
            let tile_u = tx as f32 - 13.5;
            let tile_v = ty as f32 - 7.5;
            let fitted = ffma(c_c, tile_v, ffma(b_c, tile_u, a_c));
            let resid = read_unchecked(clean_tile, clean_detrend_idx) - fitted;
            write_unchecked(clean_tile, clean_detrend_idx, resid);
            clean_resid_lo = fmin(clean_resid_lo, resid);
            clean_resid_hi = fmax(clean_resid_hi, resid);

            clean_detrend_idx += SPATIAL_THREADS;
            if clean_detrend_idx >= SPATIAL_TILE_LEN {
                break;
            }
        }
        sync_cube();

        let core_clean_resid = read_unchecked(clean_tile, core_idx);
        write_unchecked(sums, thread_id, core_clean_resid * core_clean_resid);
        write_unchecked(sums, SPATIAL_THREADS + thread_id, rem);
        write_unchecked(sums, 2 * SPATIAL_THREADS + thread_id, rem * rem);
        write_unchecked(lows, thread_id, clean_resid_lo);
        write_unchecked(highs, thread_id, clean_resid_hi);
        sync_cube();

        unroll!(ROUND in 0..8 => {
            const STRIDE: u32 = SPATIAL_THREADS >> (ROUND + 1);
            if thread_id < STRIDE {
                unroll!(LANE in 0..3 => {
                    let here = LANE * SPATIAL_THREADS + thread_id;
                    let there = here + STRIDE;
                    let own = read_unchecked(sums, here);
                    let partner = read_unchecked(sums, there);
                    write_unchecked(sums, here, own + partner);
                });

                let own_lo = read_unchecked(lows, thread_id);
                let partner_lo = read_unchecked(lows, thread_id + STRIDE);
                write_unchecked(lows, thread_id, fmin(own_lo, partner_lo));

                let own_hi = read_unchecked(highs, thread_id);
                let partner_hi = read_unchecked(highs, thread_id + STRIDE);
                write_unchecked(highs, thread_id, fmax(own_hi, partner_hi));
            }
            sync_cube();
        });

        let clean_sq_sum = read_unchecked(sums, 0);
        let rem_sum = read_unchecked(sums, SPATIAL_THREADS);
        let rem_sq_sum = read_unchecked(sums, 2 * SPATIAL_THREADS);
        let total_clean_resid_lo = read_unchecked(lows, 0);
        let total_clean_resid_hi = read_unchecked(highs, 0);
        sync_cube();

        // Compute the 16 4x4 sub-block means of detrended core clean_tile.
        if thread_id < 16 {
            let sb_x = (thread_id & 3) * 4;
            let sb_y = (thread_id >> 2) * 4;
            let mut sb_sum = 0.0_f32;
            let mut dy = 0_u32;
            loop {
                let row_base = (sb_y + dy) * SPATIAL_TILE_W + HALO_X + sb_x;
                let mut dx = 0_u32;
                loop {
                    sb_sum += read_unchecked(clean_tile, row_base + dx);
                    dx += 1;
                    if dx >= 4 {
                        break;
                    }
                }
                dy += 1;
                if dy >= 4 {
                    break;
                }
            }
            write_unchecked(sums, thread_id, sb_sum * (1.0 / 16.0));
        }
        sync_cube();

        if thread_id == 0 {
            let mut sb_lo = f32::INFINITY;
            let mut sb_hi = f32::NEG_INFINITY;
            let mut sb = 0_u32;
            loop {
                let val = read_unchecked(sums, sb);
                sb_lo = fmin(sb_lo, val);
                sb_hi = fmax(sb_hi, val);
                sb += 1;
                if sb >= 16 {
                    break;
                }
            }
            let subblock_range = sb_hi - sb_lo;

            let clean_resid_range = total_clean_resid_hi - total_clean_resid_lo;
            let clean_resid_std = fsqrt(fmax(clean_sq_sum / 253.0, 0.0));
            let rem_var = (rem_sq_sum - rem_sum * rem_sum / 256.0) / 255.0;
            let rem_resid_std = fsqrt(fmax(rem_var, 0.0));
            let slope_ok = (b_c.abs() <= MAX_CLEAN_SLOPE) & (c_c.abs() <= MAX_CLEAN_SLOPE);
            let sigma_hint = params.sigma_hint;
            let noise_ok = (sigma_hint > 0.0)
                & (clean_resid_std <= SPATIAL_CLEAN_STD_MULT * sigma_hint)
                & ((clean_resid_std + rem_resid_std) <= SPATIAL_SUM_STD_MULT * sigma_hint)
                & (clean_resid_range < fmax(FLAT_RANGE, SPATIAL_CLEAN_RANGE_MULT * sigma_hint))
                & (subblock_range <= fmax(FLAT_RANGE, SPATIAL_SUBBLOCK_RANGE_MULT * sigma_hint));
            let halo_flat = slope_ok & ((clean_resid_range < FLAT_RANGE) | noise_ok);
            let banded = in_band(a_c, luma_band);
            let curr_unclipped = (curr_lo >= CLIP_LOW) & (curr_hi <= CLIP_HIGH);
            let pre_passes = halo_flat & banded & curr_unclipped;
            write_unchecked(accepted, 0, if pre_passes { 1.0 } else { 0.0 });
            write_unchecked(strength_group, 0, 0.0);
        }
        sync_cube();

        let pre_ok = read_unchecked(accepted, 0) > 0.5;
        if pre_ok {
            // Phase 2: fit orthogonal 2D plane on core 16x16 and detrend entire 28x19 tile.
            let core_val = read_unchecked(tile, local_y * SPATIAL_TILE_W + local_x + HALO_X);
            let coord_u = local_x as f32 - 7.5;
            let coord_v = local_y as f32 - 7.5;
            write_unchecked(sums, thread_id, core_val);
            write_unchecked(sums, SPATIAL_THREADS + thread_id, coord_u * core_val);
            write_unchecked(sums, 2 * SPATIAL_THREADS + thread_id, coord_v * core_val);
            sync_cube();

            unroll!(ROUND in 0..8 => {
                const STRIDE: u32 = SPATIAL_THREADS >> (ROUND + 1);
                if thread_id < STRIDE {
                    unroll!(LANE in 0..3 => {
                        let here = LANE * SPATIAL_THREADS + thread_id;
                        let there = here + STRIDE;
                        let own = read_unchecked(sums, here);
                        let partner = read_unchecked(sums, there);
                        write_unchecked(sums, here, own + partner);
                    });
                }
                sync_cube();
            });

            let plane_a = read_unchecked(sums, 0) / SPATIAL_THREADS as f32;
            let plane_b = read_unchecked(sums, SPATIAL_THREADS) / PLANE_COORD_SS;
            let plane_c = read_unchecked(sums, 2 * SPATIAL_THREADS) / PLANE_COORD_SS;

            let mut detrend_idx = thread_id;
            loop {
                let tx = detrend_idx % SPATIAL_TILE_W;
                let ty = detrend_idx / SPATIAL_TILE_W;
                let tile_u = tx as f32 - 13.5;
                let tile_v = ty as f32 - 7.5;
                let fitted = ffma(plane_c, tile_v, ffma(plane_b, tile_u, plane_a));
                let raw = read_unchecked(tile, detrend_idx);
                write_unchecked(tile, detrend_idx, raw - fitted);

                detrend_idx += SPATIAL_THREADS;
                if detrend_idx >= SPATIAL_TILE_LEN {
                    break;
                }
            }
            sync_cube();

            // Phase 3: core 16x16 residual variance and strength group assignment.
            let resid = read_unchecked(tile, local_y * SPATIAL_TILE_W + local_x + HALO_X);
            write_unchecked(sums, thread_id, resid * resid);
            sync_cube();

            unroll!(ROUND in 0..8 => {
                const STRIDE: u32 = SPATIAL_THREADS >> (ROUND + 1);
                if thread_id < STRIDE {
                    let own = read_unchecked(sums, thread_id);
                    let partner = read_unchecked(sums, thread_id + STRIDE);
                    write_unchecked(sums, thread_id, own + partner);
                }
                sync_cube();
            });

            if thread_id == 0 {
                let sum_sq = read_unchecked(sums, 0);
                let grain_std = fsqrt(fmax(sum_sq / std_divisor, 0.0));
                let passes = grain_std > STD_MIN;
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

    // Phase 4: unconditional 48-word partial write so reused buffers never leak stale values.
    let is_accepted = interior && (read_unchecked(accepted, 0) > 0.5);
    let cell_index = cell_y * cells_x + cell_x;
    let base = cell_index * PARTIAL_LEN;

    if thread_id < LAG_LANES {
        let row = lag_row(thread_id);
        let column = lag_column(thread_id);
        let mut lag_sum = 0.0_f32;

        if is_accepted {
            let mut py = 0_u32;
            loop {
                let centre_row = py * SPATIAL_TILE_W + HALO_X;
                let neighbour_row = (py + row) * SPATIAL_TILE_W + column;
                unroll!(PX in 0..16 => {
                    let centre_val = read_unchecked(tile, centre_row + PX);
                    let neighbour_val = read_unchecked(tile, neighbour_row + PX);
                    lag_sum = ffma(centre_val, neighbour_val, lag_sum);
                });
                py += 1;
                if py >= SPATIAL_CELL {
                    break;
                }
            }
        }

        write_unchecked(partials, base + thread_id, lag_sum);
    }

    if thread_id == LAG_LANES {
        let pixels = if is_accepted { SPATIAL_THREADS as f32 } else { 0.0 };
        let group = if is_accepted {
            read_unchecked(strength_group, 0)
        } else {
            0.0
        };
        write_unchecked(partials, base + LAG_LANES, pixels);
        write_unchecked(partials, base + AUTOCOV_LEN, group);
    }
}

#[inline(always)]
fn lag_row(lane: u32) -> u32 {
    if lane <= HALO_X {
        0
    } else {
        1 + (lane - HALO_X - 1) / LAG_ROW_W
    }
}

#[inline(always)]
fn lag_column(lane: u32) -> u32 {
    if lane <= HALO_X {
        HALO_X + lane
    } else {
        (lane - HALO_X - 1) % LAG_ROW_W
    }
}

#[inline(always)]
fn bucket_for(std: f32, edges: &[f32]) -> u32 {
    let mut low = 0_u32;
    let mut high = STD_BUCKETS;

    unroll!(STEP in 0..6 => {
        let _ = STEP;
        let mid = (low + high) >> 1;
        let edge = read_unchecked(edges, mid);
        let above = std >= edge;
        low = if above { mid } else { low };
        high = if above { high } else { mid };
    });

    let _ = high;
    low.min(STD_BUCKETS - 1)
}
