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
    PERSIST_CLEAN_RANGE_MULT,
    PLANE_COORD_SS_8,
    PlaneLayout,
    REDUCE_THREADS,
    SPATIAL_CLEAN_STD_MULT,
    SPATIAL_SUM_STD_MULT,
    in_band,
};
use crate::helpers::{ffma, fmax, fmin, fsqrt, read_unchecked, sync_cube, unroll, write_unchecked};

/// Projections kept of each cell's source pixels.
const PROJECTIONS: u32 = 8;

/// Completed frames the persistence history holds.
const HISTORY_FRAMES: u32 = 9;

/// Values kept of each cell per history frame, the projections and then the flat flag.
const HISTORY_ENTRY_LEN: u32 = PROJECTIONS + 1;

/// Values in one lag's record, the cell count, the auto sum and the cross sum.
const LAG_RECORD_LEN: u32 = 3;

/// Threads in one workgroup that adds a block of cells at one lag.
const PERSIST_THREADS: u32 = 256;

/// Cells each persisting thread adds.
const PERSIST_CELLS_PER_THREAD: u32 = 4;

/// Cells one persisting workgroup adds.
const PERSIST_BLOCK_CELLS: u32 = PERSIST_CELLS_PER_THREAD * PERSIST_THREADS;

/// Bits in one pattern word.
const WORD_BITS: u32 = 32;

/// Pattern words per projection.
const WORDS_PER_PATTERN: u32 = 2;

/// Shared sum lanes, one per projection and one for the denoised channel.
const SUM_LANES: u32 = PROJECTIONS + 1;

/// Shared range lanes, one for the denoised channel and one for the source channel.
const RANGE_LANES: u32 = 2;

/// Scales a cell's summed squared projections of both frames to one pixel's variance.
const AUTO_SCALE: f32 = 1.0 / (2 * PROJECTIONS * CELL_THREADS) as f32;

/// Scales a cell's summed projection products to one pixel's covariance.
const CROSS_SCALE: f32 = 1.0 / (PROJECTIONS * CELL_THREADS) as f32;

/// The shared words of the projection's sum lanes.
const SUM_WORDS: usize = (SUM_LANES * CELL_THREADS) as usize;

/// The shared words of the projection's lowest or highest samples.
const RANGE_WORDS: usize = (RANGE_LANES * CELL_THREADS) as usize;

/// The shared words of the persist reduce, one lane of each record per thread.
const PERSIST_WORDS: usize = (LAG_RECORD_LEN * PERSIST_THREADS) as usize;

/// The shared words of the final reduce, one lane of each record per thread.
const RECORD_WORDS: usize = (LAG_RECORD_LEN * REDUCE_THREADS) as usize;

/// The sign of a pixel in a projection, from the pattern's two words.
#[inline(always)]
fn pattern_sign(patterns: &[u32], projection: u32, bit: u32) -> f32 {
    let word_index = projection * WORDS_PER_PATTERN + bit / WORD_BITS;
    let word = read_unchecked(patterns, word_index);
    let set = (word >> (bit % WORD_BITS)) & 1;
    let set_value = set as f32;

    ffma(set_value, 2.0, -1.0)
}

/// Push constants for [grain_project].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainProjectParams {
    /// The ring slot of the projected frame.
    pub frame_slot: u32,
    /// The history slot the projections go to.
    pub history_slot: u32,
    /// Normalized frame sigma hint for this plane, or `0.0` when unmeasured/clean.
    pub sigma_hint: f32,
}

/// Writes one completed frame's cell projections and flat flags into history slot `history_slot`.
///
/// One `CELL x CELL` workgroup runs per cell. Each projection sums channel `channel` of the cell's
/// source from ring slot `frame_slot`, adding pixel `y * 8 + x` where that bit of the pattern is
/// set and taking it away where it is clear. `patterns` holds two words per pattern, the low bits
/// first. The flag is 1 when that channel of the denoised cell in `output` is flat and no source
/// sample of it is near clipping, otherwise 0. With `luma_band`, the denoised mean must also sit
/// inside the luma band. Every cell writes its entry.
#[spirv(compute(threads(8, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
pub fn grain_project(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] cell_id: UVec3,
    #[spirv(push_constant)] params: &GrainProjectParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] channel: u32,
    #[spirv(spec_constant(id = 4))] luma_band: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] patterns: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] history: &mut [f32],
    #[spirv(workgroup)] sums: &mut [f32; SUM_WORDS],
    #[spirv(workgroup)] lows: &mut [f32; RANGE_WORDS],
    #[spirv(workgroup)] highs: &mut [f32; RANGE_WORDS],
) {
    let cells_x = width / CELL;
    let cells = cells_x * (height / CELL);
    let thread_id = local_id.y * CELL + local_id.x;
    let x = cell_id.x * CELL + local_id.x;
    let y = cell_id.y * CELL + local_id.y;
    let layout = PlaneLayout {
        width,
        height,
        channels,
        channel,
    };
    let sample = layout.sample(input, x, y, params.frame_slot);
    let clean_index = (y * width + x) * channels + channel;
    let clean = read_unchecked(output, clean_index);
    let coord_u = local_id.x as f32 - 3.5;
    let coord_v = local_id.y as f32 - 3.5;
    let rem = sample - clean;

    // Pass 1: orthogonal 8x8 plane fit on clean plus removed-grain sums.
    write_unchecked(sums, thread_id, clean);
    write_unchecked(sums, CELL_THREADS + thread_id, coord_u * clean);
    write_unchecked(sums, 2 * CELL_THREADS + thread_id, coord_v * clean);
    write_unchecked(sums, 3 * CELL_THREADS + thread_id, rem);
    write_unchecked(sums, 4 * CELL_THREADS + thread_id, rem * rem);
    sync_cube();

    unroll!(ROUND in 0..6 => {
        const STRIDE: u32 = CELL_THREADS >> (ROUND + 1);
        if thread_id < STRIDE {
            unroll!(LANE in 0..5 => {
                let here = LANE * CELL_THREADS + thread_id;
                let there = here + STRIDE;
                let own = read_unchecked(sums, here);
                let partner = read_unchecked(sums, there);
                write_unchecked(sums, here, own + partner);
            });
        }
        sync_cube();
    });

    let a_c = read_unchecked(sums, 0) / CELL_THREADS as f32;
    let b_c = read_unchecked(sums, CELL_THREADS) / PLANE_COORD_SS_8;
    let c_c = read_unchecked(sums, 2 * CELL_THREADS) / PLANE_COORD_SS_8;
    let rem_sum = read_unchecked(sums, 3 * CELL_THREADS);
    let rem_sq_sum = read_unchecked(sums, 4 * CELL_THREADS);
    sync_cube();

    let fitted = ffma(c_c, coord_v, ffma(b_c, coord_u, a_c));
    let clean_resid = clean - fitted;

    // Pass 2: 8 Walsh projections plus detrended clean residual squared and min/max ranges.
    unroll!(PROJECTION in 0..8 => {
        let sign = pattern_sign(patterns, PROJECTION, thread_id);
        let projected = sign * sample;
        write_unchecked(sums, PROJECTION * CELL_THREADS + thread_id, projected);
    });

    write_unchecked(
        sums,
        PROJECTIONS * CELL_THREADS + thread_id,
        clean_resid * clean_resid,
    );
    write_unchecked(lows, thread_id, clean_resid);
    write_unchecked(lows, CELL_THREADS + thread_id, sample);
    write_unchecked(highs, thread_id, clean_resid);
    write_unchecked(highs, CELL_THREADS + thread_id, sample);

    sync_cube();

    unroll!(ROUND in 0..6 => {
        const STRIDE: u32 = CELL_THREADS >> (ROUND + 1);

        if thread_id < STRIDE {
            unroll!(LANE in 0..9 => {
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
        let cell = cell_id.y * cells_x + cell_id.x;
        let base = (params.history_slot * cells + cell) * HISTORY_ENTRY_LEN;

        unroll!(PROJECTION in 0..8 => {
            let projected = read_unchecked(sums, PROJECTION * CELL_THREADS);
            write_unchecked(history, base + PROJECTION, projected);
        });

        let clean_sq_sum = read_unchecked(sums, PROJECTIONS * CELL_THREADS);
        let clean_resid_high = read_unchecked(highs, 0);
        let clean_resid_low = read_unchecked(lows, 0);
        let clean_resid_range = clean_resid_high - clean_resid_low;
        let source_low = read_unchecked(lows, CELL_THREADS);
        let source_high = read_unchecked(highs, CELL_THREADS);

        let clean_resid_std = fsqrt(fmax(clean_sq_sum / 61.0, 0.0));
        let rem_var = (rem_sq_sum - rem_sum * rem_sum / 64.0) / 63.0;
        let rem_resid_std = fsqrt(fmax(rem_var, 0.0));
        let slope_ok = (b_c.abs() <= MAX_CLEAN_SLOPE) & (c_c.abs() <= MAX_CLEAN_SLOPE);
        let sigma_hint = params.sigma_hint;
        let noise_ok = (sigma_hint > 0.0)
            & (clean_resid_std <= SPATIAL_CLEAN_STD_MULT * sigma_hint)
            & ((clean_resid_std + rem_resid_std) <= SPATIAL_SUM_STD_MULT * sigma_hint)
            & (clean_resid_range < fmax(FLAT_RANGE, PERSIST_CLEAN_RANGE_MULT * sigma_hint));
        let narrow = slope_ok & ((clean_resid_range < FLAT_RANGE) | noise_ok);
        let banded = in_band(a_c, luma_band);
        let above_clip = source_low >= CLIP_LOW;
        let below_clip = source_high <= CLIP_HIGH;
        let flat = narrow & banded & above_clip & below_clip;
        let mut flag = 0.0;
        if flat {
            flag = 1.0;
        }

        write_unchecked(history, base + PROJECTIONS, flag);
    }
}

/// Push constants for [grain_persist].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainPersistParams {
    /// The history slot of the newest frame.
    pub now_slot: u32,
    /// The cells of one history slot.
    pub cells: u32,
    /// The blocks of cells one lag covers.
    pub blocks: u32,
}

/// Writes the persistence sums of history slot `now_slot` against each earlier slot, per block of
/// cells, into `partials`.
///
/// A grid of `blocks` by lags runs, with [PERSIST_THREADS] threads per workgroup. The workgroup at
/// `(block, n)` covers the [PERSIST_BLOCK_CELLS] cells from `block * PERSIST_BLOCK_CELLS` at lag
/// `n + 1`. Each workgroup writes the cell count, auto sum and cross sum of its block at
/// `(n * blocks + block) * 3`. A cell counts when it is flagged flat in both slots.
#[spirv(compute(threads(256)))]
pub fn grain_persist(
    #[spirv(workgroup_id)] group_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &GrainPersistParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] history: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] partials: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; PERSIST_WORDS],
) {
    let block = group_id.x;
    let lag_index = group_id.y;
    let now_slot = params.now_slot;
    let cells = params.cells;
    let earlier_slot = (now_slot + HISTORY_FRAMES - 1 - lag_index) % HISTORY_FRAMES;
    let first_cell = block * PERSIST_BLOCK_CELLS + thread_id;
    let mut cell_count = 0.0;
    let mut auto_sum = 0.0;
    let mut cross_sum = 0.0;

    unroll!(STEP in 0..4 => {
        let cell = first_cell + STEP * PERSIST_THREADS;
        if cell < cells {
            let now_base = (now_slot * cells + cell) * HISTORY_ENTRY_LEN;
            let earlier_base = (earlier_slot * cells + cell) * HISTORY_ENTRY_LEN;
            let now_flag = read_unchecked(history, now_base + PROJECTIONS);
            let earlier_flag = read_unchecked(history, earlier_base + PROJECTIONS);
            let both_flags = now_flag * earlier_flag;

            if both_flags > 0.5 {
                let mut squares = 0.0;
                let mut products = 0.0;

                unroll!(PROJECTION in 0..8 => {
                    let now_value = read_unchecked(history, now_base + PROJECTION);
                    let earlier_value = read_unchecked(history, earlier_base + PROJECTION);
                    // Each square adds into the running sum in turn, the order RADV runs
                    // CubeCL's kernel in.
                    squares = ffma(now_value, now_value, squares);
                    squares = ffma(earlier_value, earlier_value, squares);
                    products = ffma(now_value, earlier_value, products);
                });

                cell_count += 1.0;
                auto_sum = ffma(squares, AUTO_SCALE, auto_sum);
                cross_sum = ffma(products, CROSS_SCALE, cross_sum);
            }
        }
    });

    write_unchecked(scratch, thread_id, cell_count);
    write_unchecked(scratch, PERSIST_THREADS + thread_id, auto_sum);
    write_unchecked(scratch, 2 * PERSIST_THREADS + thread_id, cross_sum);

    sync_cube();

    unroll!(ROUND in 0..8 => {
        const STRIDE: u32 = PERSIST_THREADS >> (ROUND + 1);

        if thread_id < STRIDE {
            unroll!(LANE in 0..3 => {
                let here = LANE * PERSIST_THREADS + thread_id;
                let there = here + STRIDE;
                let own = read_unchecked(scratch, here);
                let partner = read_unchecked(scratch, there);
                write_unchecked(scratch, here, own + partner);
            });
        }

        sync_cube();
    });

    if thread_id < LAG_RECORD_LEN {
        let target = (lag_index * params.blocks + block) * LAG_RECORD_LEN + thread_id;
        let reduced = read_unchecked(scratch, thread_id * PERSIST_THREADS);
        write_unchecked(partials, target, reduced);
    }
}

/// Push constants for [grain_persist_reduce].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainPersistReduceParams {
    /// The frame's first value in `record`.
    pub record_offset: u32,
    /// The blocks of cells each lag's partials cover.
    pub blocks: u32,
}

/// Adds each lag's block partials from [grain_persist] into `record`.
///
/// One workgroup of [REDUCE_THREADS] threads runs per lag, as many lags as [grain_persist] ran.
/// Each lag's cell count, auto sum and cross sum add into `record` at `record_offset` plus the
/// lag's offset.
#[spirv(compute(threads(128)))]
pub fn grain_persist_reduce(
    #[spirv(workgroup_id)] lag_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &GrainPersistReduceParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] record: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; RECORD_WORDS],
) {
    let lag_index = lag_id.x;
    let blocks = params.blocks;
    let lag_base = lag_index * blocks;

    unroll!(LANE in 0..3 => {
        write_unchecked(scratch, LANE * REDUCE_THREADS + thread_id, 0.0);
    });

    let mut block = thread_id;
    if block < blocks {
        loop {
            let base = (lag_base + block) * LAG_RECORD_LEN;

            unroll!(LANE in 0..3 => {
                let slot = LANE * REDUCE_THREADS + thread_id;
                let total = read_unchecked(scratch, slot);
                let value = read_unchecked(partials, base + LANE);
                write_unchecked(scratch, slot, total + value);
            });

            block += REDUCE_THREADS;

            if block >= blocks {
                break;
            }
        }
    }

    sync_cube();

    unroll!(ROUND in 0..7 => {
        const STRIDE: u32 = REDUCE_THREADS >> (ROUND + 1);

        if thread_id < STRIDE {
            unroll!(LANE in 0..3 => {
                let here = LANE * REDUCE_THREADS + thread_id;
                let there = here + STRIDE;
                let own = read_unchecked(scratch, here);
                let partner = read_unchecked(scratch, there);
                write_unchecked(scratch, here, own + partner);
            });
        }

        sync_cube();
    });

    if thread_id < LAG_RECORD_LEN {
        let target = params.record_offset + lag_index * LAG_RECORD_LEN + thread_id;
        let reduced = read_unchecked(scratch, thread_id * REDUCE_THREADS);
        let earlier = read_unchecked(record, target);
        write_unchecked(record, target, earlier + reduced);
    }
}

const _: () = assert!(CELL_ROUNDS == 6, "the projection reduce runs six halving rounds");
const _: () = assert!(
    PROJECTIONS == 8 && SUM_LANES == 9,
    "the projection unrolls eight patterns"
);
const _: () = assert!(
    PERSIST_THREADS.ilog2() == 8,
    "the persist reduce runs eight halving rounds"
);
const _: () = assert!(
    REDUCE_THREADS.ilog2() == 7,
    "the final reduce runs seven halving rounds"
);
const _: () = assert!(
    PERSIST_CELLS_PER_THREAD == 4,
    "each persisting thread unrolls four cells"
);
