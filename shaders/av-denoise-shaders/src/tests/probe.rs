use spirv_std::arch::{IndexUnchecked, subgroup_ballot, subgroup_ballot_bit_count};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    atomic_add_relaxed_u32,
    clamp_fast,
    fexp,
    fma_f16,
    fmax,
    fmin,
    plane_any,
    plane_shuffle_down_f32,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sync_cube,
    sync_plane,
    to_i32_fast,
    to_u32_fast,
    unroll,
    workgroup_atomic_add_u32,
    workgroup_atomic_load_u32,
    workgroup_atomic_store_u32,
    write_unchecked,
};
use crate::motion::block_match::{coarse_entries, fine_entries, mc_block_match_coarse, mc_block_match_fine};
use crate::noise::colour_fit::{ColourTableDivisors, colour_gain_pair, colour_table_value};
use crate::shared::dct8::{DCT8_BASIS, dct8_reg_fwd, dct8_reg_inv};
use crate::sized::sized_entries;

/// Writes `clamp_fast(input, 0.0, 1.0)` as f32 bits.
pub const MODE_CLAMP_FAST: u32 = 0;

/// Writes `to_i32_fast(input)` as i32 bits.
pub const MODE_TO_I32_FAST: u32 = 1;

/// Writes `to_u32_fast(input)`.
pub const MODE_TO_U32_FAST: u32 = 2;

/// Reads three inputs per thread as f16 and writes their `fma_f16` as f32 bits.
pub const MODE_FMA_F16: u32 = 3;

/// Writes the subgroup sum of the lane indices as f32 bits.
pub const MODE_PLANE_SUM: u32 = 4;

/// Writes the lane index of the neighbour found by xor-ing with 1, as f32 bits.
pub const MODE_PLANE_SHUFFLE_XOR: u32 = 5;

/// Adds 1 to `outputs[0]` from every thread.
pub const MODE_ATOMIC_ADD: u32 = 6;

/// Writes the lane index within the subgroup.
pub const MODE_LANE: u32 = 7;

/// Reads the input pair a thread falls in and writes its `fmax` on even threads and its `fmin` on
/// odd ones, as f32 bits.
pub const MODE_FMAX_FMIN: u32 = 8;

/// Thread 0 writes the indices of a 25 step `unroll!`, then `I * 10 + J` for a nested 3 by 5 one.
pub const MODE_UNROLL: u32 = 9;

/// Writes shared memory, runs `sync_cube`, then writes the next thread's slot.
pub const MODE_SYNC_CUBE: u32 = 10;

/// Writes shared memory, runs `sync_plane`, then writes the slot of the lane found by xor-ing with 1.
pub const MODE_SYNC_PLANE: u32 = 11;

/// Zeroes [ATOMIC_BINS] shared bins, adds 1 to bin `thread % ATOMIC_BINS` from every thread, then
/// writes each bin's total from its own thread.
pub const MODE_WORKGROUP_ATOMIC_ADD: u32 = 12;

/// The shared bins [MODE_WORKGROUP_ATOMIC_ADD] counts into.
const ATOMIC_BINS: u32 = 4;

/// Threads in one workgroup of [helper_probe].
const PROBE_THREADS: u32 = 256;

/// Push constants for [helper_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct HelperProbeParams {
    /// Which helper to run, one of the `MODE_*` constants.
    pub mode: u32,
    /// Threads at or past this index do nothing.
    pub count: u32,
}

/// Runs one helper per thread and writes its result into `outputs`, for tests on the GPU.
#[spirv(compute(threads(256)))]
pub fn helper_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &HelperProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inputs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outputs: &mut [u32],
    #[spirv(workgroup)] shared: &mut [u32; 256],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let mode = params.mode;
    if mode == MODE_CLAMP_FAST {
        let input = read_unchecked(inputs, index);
        let clamped = clamp_fast(input, 0.0, 1.0);
        write_unchecked(outputs, index, clamped.to_bits());
    } else if mode == MODE_TO_I32_FAST {
        let input = read_unchecked(inputs, index);
        let truncated = to_i32_fast(input);
        write_unchecked(outputs, index, truncated as u32);
    } else if mode == MODE_TO_U32_FAST {
        let input = read_unchecked(inputs, index);
        let truncated = to_u32_fast(input);
        write_unchecked(outputs, index, truncated);
    } else if mode == MODE_FMA_F16 {
        let factor_a = read_unchecked(inputs, index * 3) as f16;
        let factor_b = read_unchecked(inputs, index * 3 + 1) as f16;
        let addend = read_unchecked(inputs, index * 3 + 2) as f16;
        let fused = fma_f16(factor_a, factor_b, addend) as f32;
        write_unchecked(outputs, index, fused.to_bits());
    } else if mode == MODE_PLANE_SUM {
        let sum = plane_sum(lane as f32);
        write_unchecked(outputs, index, sum.to_bits());
    } else if mode == MODE_PLANE_SHUFFLE_XOR {
        let neighbour = plane_shuffle_xor(lane as f32, 1);
        write_unchecked(outputs, index, neighbour.to_bits());
    } else if mode == MODE_ATOMIC_ADD {
        // SAFETY: the host always binds at least one output word.
        let counter = unsafe { outputs.index_unchecked_mut(0) };
        atomic_add_relaxed_u32(counter, 1);
    } else if mode == MODE_LANE {
        write_unchecked(outputs, index, lane);
    } else if mode == MODE_FMAX_FMIN {
        let pair_start = index & !1;
        let left = read_unchecked(inputs, pair_start);
        let right = read_unchecked(inputs, pair_start + 1);
        let larger = fmax(left, right);
        let smaller = fmin(left, right);

        let result = if index == pair_start { larger } else { smaller };
        write_unchecked(outputs, index, result.to_bits());
    } else if mode == MODE_UNROLL {
        if index == 0 {
            probe_unroll(outputs);
        }
    } else if mode == MODE_SYNC_CUBE {
        // SAFETY: `local_index` is below the workgroup size, which is the shared length.
        unsafe { *shared.index_unchecked_mut(local_index as usize) = local_index };
        sync_cube();

        let neighbour = (local_index + 1) % PROBE_THREADS;
        // SAFETY: `neighbour` wraps below the workgroup size.
        let value = unsafe { *shared.index_unchecked(neighbour as usize) };
        write_unchecked(outputs, index, value);
    } else if mode == MODE_SYNC_PLANE {
        // SAFETY: `local_index` is below the workgroup size, which is the shared length.
        unsafe { *shared.index_unchecked_mut(local_index as usize) = lane };
        sync_plane();

        let neighbour = local_index ^ 1;
        // SAFETY: flipping the low bit keeps an index below the even workgroup size.
        let value = unsafe { *shared.index_unchecked(neighbour as usize) };
        write_unchecked(outputs, index, value);
    } else if mode == MODE_WORKGROUP_ATOMIC_ADD {
        probe_workgroup_atomics(index, local_index, outputs, shared);
    }
}

/// Counts every thread into [ATOMIC_BINS] shared bins with the workgroup atomics.
#[inline(always)]
fn probe_workgroup_atomics(index: u32, local_index: u32, outputs: &mut [u32], shared: &mut [u32; 256]) {
    let owns_bin = local_index < ATOMIC_BINS;
    if owns_bin {
        // SAFETY: the bin index is below the shared length.
        let bin = unsafe { shared.index_unchecked_mut(local_index as usize) };
        workgroup_atomic_store_u32(bin, 0);
    }

    sync_cube();

    let target = local_index % ATOMIC_BINS;
    // SAFETY: the bin index is below the shared length.
    let bin = unsafe { shared.index_unchecked_mut(target as usize) };
    workgroup_atomic_add_u32(bin, 1);

    sync_cube();

    if owns_bin {
        // SAFETY: the bin index is below the shared length.
        let bin = unsafe { shared.index_unchecked(local_index as usize) };
        let total = workgroup_atomic_load_u32(bin);
        write_unchecked(outputs, index, total);
    }
}

/// Writes the outputs of [MODE_UNROLL] from constant indices only.
#[inline(always)]
fn probe_unroll(outputs: &mut [u32]) {
    let mut steps = [0_u32; 25];
    unroll!(I in 0..25 => {
        steps[I as usize] = I;
    });
    unroll!(I in 0..25 => {
        write_unchecked(outputs, I, steps[I as usize]);
    });

    unroll!(I in 0..3 => {
        unroll!(J in 0..5 => {
            write_unchecked(outputs, 25 + I * 5 + J, I * 10 + J);
        });
    });
}

/// Writes `SIZE` into the output slot of every thread in the workgroup.
#[inline(always)]
fn sized_probe<const SIZE: u32>(local_index: u32, outputs: &mut [u32]) {
    write_unchecked(outputs, local_index, SIZE);
}

sized_entries!(
    sized_probe(
        #[spirv(local_invocation_index)] local_index: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outputs: &mut [u32],
    ),
    [(narrow, 64, 64), (tile, (8, 4), 32)],
);

// The fine 16-pixel SAD search, pinned to a subgroup wider than its workgroup in
// `ENTRY_SUBGROUP_SIZES`, so its argmin takes the serial scan.
fine_entries!((serial_probe, 16, 4, true, false));

// The coarse refit search, pinned the same way so its argmin takes the serial scan.
coarse_entries!((serial_probe, 32, 8, 4, 2, true));

/// Push constants for [colour_gain_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GainProbeParams {
    /// The first word of the table the single lookup and the first of the pair read.
    pub first_base: u32,
    /// The first word of the table the second of the pair reads.
    pub second_base: u32,
    /// Threads at or past this index do nothing.
    pub count: u32,
}

/// Looks up the gains of every query colour in the log gain tables of `table`, for tests on the GPU.
///
/// Query `i` is a mean luma, Cb and Cr from word `3 * i` of `queries`. Its three outputs are the
/// exponent of [colour_table_value] at `first_base`, then the pair [colour_gain_pair] gives at
/// `first_base` and `second_base`. `tau_bits` and `span_bits_*` hold the lookup's divisors as
/// `f32` bits.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn colour_gain_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &GainProbeParams,
    #[spirv(spec_constant(id = 0))] tau_bits: u32,
    #[spirv(spec_constant(id = 1))] span_bits_1: u32,
    #[spirv(spec_constant(id = 2))] span_bits_2: u32,
    #[spirv(spec_constant(id = 3))] span_bits_3: u32,
    #[spirv(spec_constant(id = 4))] span_bits_4: u32,
    #[spirv(spec_constant(id = 5))] span_bits_5: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] table: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] queries: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] gains: &mut [f32],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let span_bits = [span_bits_1, span_bits_2, span_bits_3, span_bits_4, span_bits_5];
    let divisors = ColourTableDivisors::from_bits(tau_bits, span_bits);
    let query = index * 3;
    let luma = read_unchecked(queries, query);
    let cb = read_unchecked(queries, query + 1);
    let cr = read_unchecked(queries, query + 2);

    let log_gain = colour_table_value(table, params.first_base, luma, cb, cr, divisors);
    let gain = fexp(log_gain);
    let bases = (params.first_base, params.second_base);
    let (first_gain, second_gain) = colour_gain_pair(table, bases, luma, cb, cr, divisors);

    let output = index * 3;
    write_unchecked(gains, output, gain);
    write_unchecked(gains, output + 1, first_gain);
    write_unchecked(gains, output + 2, second_gain);
}

/// Push constants for [gap_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GapProbeParams {
    /// Threads at or past this index do nothing.
    pub count: u32,
}

/// Adds each word of `inputs` to the same word of `outputs`, for tests on the GPU.
///
/// `_unused` is never read, so the compiled entry has no binding 1.
#[spirv(compute(threads(64)))]
pub fn gap_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &GapProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inputs: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] _unused: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] outputs: &mut [u32],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let input = read_unchecked(inputs, index);
    let output = read_unchecked(outputs, index);
    write_unchecked(outputs, index, input + output);
}

/// Writes every [DCT8_BASIS] entry as f32 bits, in order.
#[spirv(compute(threads(1)))]
pub fn dct8_basis_probe(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outputs: &mut [u32]) {
    unroll!(I in 0..64 => {
        const ENTRY: f32 = DCT8_BASIS[I as usize];
        write_unchecked(outputs, I, ENTRY.to_bits());
    });
}

/// Push constants for [dct8_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Dct8ProbeParams {
    /// Threads at or past this index do nothing.
    pub count: u32,
    /// 1 to run [dct8_reg_inv] after [dct8_reg_fwd], 0 to run the forward transform alone.
    pub round_trip: u32,
}

/// Transforms each 8-value line of `lines` in place, one line per thread, for tests on the GPU.
#[spirv(compute(threads(64)))]
pub fn dct8_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &Dct8ProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lines: &mut [f32],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let start = index * 8;
    let mut line = [0.0_f32; 8];
    unroll!(I in 0..8 => {
        line[I as usize] = read_unchecked(lines, start + I);
    });

    dct8_reg_fwd(&mut line);
    if params.round_trip != 0 {
        dct8_reg_inv(&mut line);
    }

    unroll!(I in 0..8 => {
        write_unchecked(lines, start + I, line[I as usize]);
    });
}

/// Writes each thread's subgroup size, then the lanes a ballot of every thread counts.
pub const SUBGROUP_MODE_SIZE: u32 = 0;

/// The `voter` thread votes true and every thread writes what [plane_any] returns, as 0 or 1.
pub const SUBGROUP_MODE_ANY: u32 = 1;

/// Writes the lane index [plane_shuffle_down_f32] reads `delta` lanes above, as f32 bits.
pub const SUBGROUP_MODE_SHUFFLE_DOWN: u32 = 2;

/// Push constants for the `subgroup_probe` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SubgroupProbeParams {
    /// Which helper to run, one of the `SUBGROUP_MODE_*` constants.
    pub mode: u32,
    /// The lanes [SUBGROUP_MODE_SHUFFLE_DOWN] reads above each lane.
    pub delta: u32,
    /// The thread that votes true in [SUBGROUP_MODE_ANY], or a value past every thread for none.
    pub voter: u32,
}

/// Runs one subgroup helper on every thread of a `THREADS` thread workgroup.
///
/// Every thread reaches every helper, so the votes and shuffles see each active lane.
#[inline(always)]
fn subgroup_probe<const THREADS: u32>(
    local_index: u32,
    lane: u32,
    subgroup_size: u32,
    params: &SubgroupProbeParams,
    outputs: &mut [u32],
) {
    let mode = params.mode;
    if mode == SUBGROUP_MODE_SIZE {
        let ballot = subgroup_ballot(true);
        let active = subgroup_ballot_bit_count(ballot);
        write_unchecked(outputs, local_index * 2, subgroup_size);
        write_unchecked(outputs, local_index * 2 + 1, active);
    } else if mode == SUBGROUP_MODE_ANY {
        let vote = local_index == params.voter;
        let any = plane_any(vote);
        write_unchecked(outputs, local_index, u32::from(any));
    } else if mode == SUBGROUP_MODE_SHUFFLE_DOWN {
        let source = plane_shuffle_down_f32(lane as f32, params.delta);
        write_unchecked(outputs, local_index, source.to_bits());
    }
}

// Both entries are pinned to 64 lanes in `ENTRY_SUBGROUP_SIZES`, so the partial one runs 32 active
// lanes in a 64-lane subgroup.
sized_entries!(
    subgroup_probe(
        #[spirv(local_invocation_index)] local_index: u32,
        #[spirv(subgroup_local_invocation_id)] lane: u32,
        #[spirv(subgroup_size)] subgroup_size: u32,
        #[spirv(push_constant)] params: &SubgroupProbeParams,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outputs: &mut [u32],
    ),
    [(full, 64, 64), (partial, 32, 32)],
);
