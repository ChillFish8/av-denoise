use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    atomic_add_relaxed_u32,
    clamp_fast,
    fma_f16,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    to_i32_fast,
    to_u32_fast,
    write_unchecked,
};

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
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &HelperProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inputs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outputs: &mut [u32],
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
    }
}
