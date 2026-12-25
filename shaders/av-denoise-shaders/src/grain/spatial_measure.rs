use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{CLIP_HIGH, CLIP_LOW, FLAT_RANGE, PlaneLayout, in_band};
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
        // Phase 1: check halo flatness on out_t, core luma band, and unclipped input(slot_t).
        let tile_origin_x = origin_x - HALO_X;
        let mut clean_low = f32::INFINITY;
        let mut clean_high = f32::NEG_INFINITY;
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
            clean_low = fmin(clean_low, clean_val);
            clean_high = fmax(clean_high, clean_val);
            curr_low = fmin(curr_low, curr_val);
            curr_high = fmax(curr_high, curr_val);
            write_unchecked(tile, idx, curr_val);

            idx += SPATIAL_THREADS;
            if idx >= SPATIAL_TILE_LEN {
                break;
            }
        }

        let core_clean = shape.sample(out_t, origin_x + local_x, origin_y + local_y, 0);
        write_unchecked(sums, thread_id, core_clean);
        write_unchecked(lows, thread_id, clean_low);
        write_unchecked(lows, SPATIAL_THREADS + thread_id, curr_low);
        write_unchecked(highs, thread_id, clean_high);
        write_unchecked(highs, SPATIAL_THREADS + thread_id, curr_high);
        sync_cube();

        unroll!(ROUND in 0..8 => {
            const STRIDE: u32 = SPATIAL_THREADS >> (ROUND + 1);
            if thread_id < STRIDE {
                let own_sum = read_unchecked(sums, thread_id);
                let partner_sum = read_unchecked(sums, thread_id + STRIDE);
                write_unchecked(sums, thread_id, own_sum + partner_sum);

                unroll!(LANE in 0..2 => {
                    let here = LANE * SPATIAL_THREADS + thread_id;
                    let there = here + STRIDE;
                    let own_lo = read_unchecked(lows, here);
                    let partner_lo = read_unchecked(lows, there);
                    write_unchecked(lows, here, fmin(own_lo, partner_lo));

                    let own_hi = read_unchecked(highs, here);
                    let partner_hi = read_unchecked(highs, there);
                    write_unchecked(highs, here, fmax(own_hi, partner_hi));
                });
            }
            sync_cube();
        });

        if thread_id == 0 {
            let clean_sum = read_unchecked(sums, 0);
            let clean_lo = read_unchecked(lows, 0);
            let clean_hi = read_unchecked(highs, 0);
            let curr_lo = read_unchecked(lows, SPATIAL_THREADS);
            let curr_hi = read_unchecked(highs, SPATIAL_THREADS);
            let halo_flat = (clean_hi - clean_lo) < FLAT_RANGE;
            let banded = in_band(clean_sum / SPATIAL_THREADS as f32, luma_band);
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
