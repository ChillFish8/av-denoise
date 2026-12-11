use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::write_unchecked;

/// Zeroes `accum`, `weight_sum` and `max_weight` in one dispatch.
///
/// Threads stride over the words by `total_threads`. The first loop clears a word of all three
/// buffers, and the second clears the rest of `accum`, which holds every channel of a pixel.
/// `accum_len` must be at least `weight_len`.
#[spirv(compute(threads(256)))]
pub fn nlm_zero_accumulators(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] accum_len: u32,
    #[spirv(spec_constant(id = 1))] weight_len: u32,
    #[spirv(spec_constant(id = 2))] total_threads: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] accum: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weight_sum: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] max_weight: &mut [f32],
) {
    let mut index = global_id.x;

    if index < weight_len {
        loop {
            write_unchecked(accum, index, 0.0);
            write_unchecked(weight_sum, index, 0.0);
            write_unchecked(max_weight, index, 0.0);
            index += total_threads;

            if index >= weight_len {
                break;
            }
        }
    }

    if index < accum_len {
        loop {
            write_unchecked(accum, index, 0.0);
            index += total_threads;

            if index >= accum_len {
                break;
            }
        }
    }
}

/// Zeroes the first `length` words of `target`.
///
/// Threads stride over the words by `total_threads`. A zero bit pattern clears `f32`, `u32` and
/// `i32` words alike.
#[spirv(compute(threads(256)))]
pub fn zero_words(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] length: u32,
    #[spirv(spec_constant(id = 1))] total_threads: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] target: &mut [u32],
) {
    let mut index = global_id.x;
    if index >= length {
        return;
    }

    loop {
        write_unchecked(target, index, 0);
        index += total_threads;

        if index >= length {
            break;
        }
    }
}
