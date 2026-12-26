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
    PLANE_COORD_SS_8,
    PlaneLayout,
    REDUCE_THREADS,
    in_band,
};
use crate::helpers::{ffma, fmax, fmin, read_unchecked, sync_cube, to_u32_fast, unroll, write_unchecked};

/// Number of luma bins for removed-grain variance accumulation.
const REMOVED_BINS: u32 = 16;

/// Values stored per removed-grain bin (`[count, sum, sum_sq]`).
const REMOVED_BIN_WORDS: u32 = 3;

/// Values stored per cell partial (`[count, sum, sum_sq, bin]`).
const REMOVED_PARTIAL_LEN: u32 = 4;

/// Shared words for 3-lane cell sum reductions (`clean`, `resid`, `resid^2`).
const SUM_WORDS: usize = (3 * CELL_THREADS) as usize;

/// Shared words for 2-lane cell min/max reductions (`clean`, `curr`).
const RANGE_WORDS: usize = (2 * CELL_THREADS) as usize;

/// Shared words for chunk-level bin reduction (`16 * 128 = 2048`).
const REDUCE_SCRATCH_WORDS: usize = (REMOVED_BINS * REDUCE_THREADS) as usize;

/// Push constants for [grain_removed_measure].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainRemovedMeasureParams {
    /// Current frame's ring slot in `input`.
    pub slot_t: u32,
}

/// Measures smooth-cell removed-grain statistics (`input(slot_t) - out_t`) over `8x8` cells,
/// writing `[count, sum, sum_sq, bin]` unconditionally for every cell.
#[spirv(compute(threads(8, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "compute entry point binds buffers, spec constants and workgroup scratch"
)]
pub fn grain_removed_measure(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] cell_id: UVec3,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] channel: u32,
    #[spirv(spec_constant(id = 4))] luma_binned: u32,
    #[spirv(push_constant)] params: &GrainRemovedMeasureParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out_t: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] partials: &mut [f32],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
    #[spirv(workgroup)] lows: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] highs: &mut [f32; RANGE_WORDS],
) {
    let cells_x = width / CELL;
    let cell_x = cell_id.x;
    let cell_y = cell_id.y;
    let local_x = local_id.x;
    let local_y = local_id.y;
    let thread_id = local_y * CELL + local_x;

    let shape = PlaneLayout {
        width,
        height,
        channels,
        channel,
    };

    let px = cell_x * CELL + local_x;
    let py = cell_y * CELL + local_y;
    let clean_val = shape.sample(out_t, px, py, 0);
    let curr_val = shape.sample(input, px, py, params.slot_t);
    let resid = curr_val - clean_val;
    let coord_u = local_x as f32 - 3.5;
    let coord_v = local_y as f32 - 3.5;

    // Pass 1: orthogonal 8x8 plane fit on clean_val and raw clipping ranges.
    write_unchecked(sums, thread_id, clean_val);
    write_unchecked(sums, CELL_THREADS + thread_id, coord_u * clean_val);
    write_unchecked(sums, 2 * CELL_THREADS + thread_id, coord_v * clean_val);
    write_unchecked(lows, thread_id, clean_val);
    write_unchecked(lows, CELL_THREADS + thread_id, curr_val);
    write_unchecked(highs, thread_id, clean_val);
    write_unchecked(highs, CELL_THREADS + thread_id, curr_val);
    sync_cube();

    unroll!(ROUND in 0..6 => {
        const STRIDE: u32 = CELL_THREADS >> (ROUND + 1);
        if thread_id < STRIDE {
            unroll!(LANE in 0..3 => {
                let here = LANE * CELL_THREADS + thread_id;
                let there = here + STRIDE;
                let own = read_unchecked(sums, here);
                let partner = read_unchecked(sums, there);
                write_unchecked(sums, here, own + partner);
            });

            unroll!(LANE in 0..2 => {
                let here = LANE * CELL_THREADS + thread_id;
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

    let clean_sum = read_unchecked(sums, 0);
    let a_c = clean_sum / CELL_THREADS as f32;
    let b_c = read_unchecked(sums, CELL_THREADS) / PLANE_COORD_SS_8;
    let c_c = read_unchecked(sums, 2 * CELL_THREADS) / PLANE_COORD_SS_8;
    let clean_lo = read_unchecked(lows, 0);
    let clean_hi = read_unchecked(highs, 0);
    let curr_lo = read_unchecked(lows, CELL_THREADS);
    let curr_hi = read_unchecked(highs, CELL_THREADS);
    sync_cube();

    // Pass 2: detrended clean residual range and removed-grain sums.
    let fitted = ffma(c_c, coord_v, ffma(b_c, coord_u, a_c));
    let clean_resid = clean_val - fitted;
    write_unchecked(sums, thread_id, resid);
    write_unchecked(sums, CELL_THREADS + thread_id, ffma(resid, resid, 0.0));
    write_unchecked(lows, thread_id, clean_resid);
    write_unchecked(highs, thread_id, clean_resid);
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

            let own_lo = read_unchecked(lows, thread_id);
            let partner_lo = read_unchecked(lows, thread_id + STRIDE);
            write_unchecked(lows, thread_id, fmin(own_lo, partner_lo));

            let own_hi = read_unchecked(highs, thread_id);
            let partner_hi = read_unchecked(highs, thread_id + STRIDE);
            write_unchecked(highs, thread_id, fmax(own_hi, partner_hi));
        }
        sync_cube();
    });

    if thread_id == 0 {
        let resid_sum = read_unchecked(sums, 0);
        let resid_sq_sum = read_unchecked(sums, CELL_THREADS);
        let clean_resid_lo = read_unchecked(lows, 0);
        let clean_resid_hi = read_unchecked(highs, 0);

        let slope_ok = (b_c.abs() <= MAX_CLEAN_SLOPE) & (c_c.abs() <= MAX_CLEAN_SLOPE);
        let flat = slope_ok & ((clean_resid_hi - clean_resid_lo) < FLAT_RANGE);
        let banded = in_band(a_c, luma_binned);
        let clean_unclipped = (clean_lo >= CLIP_LOW) & (clean_hi <= CLIP_HIGH);
        let curr_unclipped = (curr_lo >= CLIP_LOW) & (curr_hi <= CLIP_HIGH);
        let passes = flat & banded & clean_unclipped & curr_unclipped;

        let cell_index = cell_y * cells_x + cell_x;
        let base = cell_index * REMOVED_PARTIAL_LEN;

        if passes {
            let bin = if luma_binned != 0 {
                let clean_mean = clean_sum / CELL_THREADS as f32;
                let scaled = fmax(clean_mean * REMOVED_BINS as f32, 0.0);
                to_u32_fast(scaled).min(REMOVED_BINS - 1)
            } else {
                0
            };
            write_unchecked(partials, base, CELL_THREADS as f32);
            write_unchecked(partials, base + 1, resid_sum);
            write_unchecked(partials, base + 2, resid_sq_sum);
            write_unchecked(partials, base + 3, bin as f32);
        } else {
            write_unchecked(partials, base, 0.0);
            write_unchecked(partials, base + 1, 0.0);
            write_unchecked(partials, base + 2, 0.0);
            write_unchecked(partials, base + 3, 0.0);
        }
    }
}

/// Push constants for [grain_removed_reduce].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainRemovedReduceParams {
    /// Start word in `chunk_removed` for this frame-plane's 48-word removed-grain record.
    pub record_offset: u32,
    /// Number of `8x8` cell partials to reduce.
    pub cells: u32,
}

/// Reduces per-cell removed-grain partials into 16 bins at `record_offset` in `chunk_removed`.
///
/// Dispatched with 3 workgroups (`workgroup_id.x` selects lane `0: count`, `1: sum`, `2: sum_sq`).
#[spirv(compute(threads(128)))]
pub fn grain_removed_reduce(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(push_constant)] params: &GrainRemovedReduceParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] chunk_removed: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; REDUCE_SCRATCH_WORDS],
) {
    let thread_id = local_id.x;
    let lane = group_id.x;

    unroll!(BIN in 0..16 => {
        write_unchecked(scratch, BIN * REDUCE_THREADS + thread_id, 0.0);
    });

    let mut cell = thread_id;
    if cell < params.cells {
        loop {
            let base = cell * REMOVED_PARTIAL_LEN;
            let raw_bin = read_unchecked(partials, base + 3);
            let bin = to_u32_fast(raw_bin).min(REMOVED_BINS - 1);
            let slot = bin * REDUCE_THREADS + thread_id;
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
            unroll!(BIN in 0..16 => {
                let here = BIN * REDUCE_THREADS + thread_id;
                let there = here + STRIDE;
                let own = read_unchecked(scratch, here);
                let partner = read_unchecked(scratch, there);
                write_unchecked(scratch, here, own + partner);
            });
        }
        sync_cube();
    });

    if thread_id < REMOVED_BINS {
        let target = params.record_offset + thread_id * REMOVED_BIN_WORDS + lane;
        let reduced = read_unchecked(scratch, thread_id * REDUCE_THREADS);
        let earlier = read_unchecked(chunk_removed, target);
        write_unchecked(chunk_removed, target, earlier + reduced);
    }
}

const _: () = assert!(CELL_ROUNDS == 6, "cell reduce runs six halving rounds");
const _: () = assert!(REMOVED_BINS == 16, "removed-grain reduce uses sixteen bins");
const _: () = assert!(
    REMOVED_BIN_WORDS == 3,
    "each removed-grain bin holds count, sum, sum_sq"
);
