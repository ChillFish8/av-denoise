use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{read_unchecked, unroll, write_unchecked};

/// Values each thread converts per stride iteration.
const ELEMS_PER_THREAD: u32 = 4;

/// Push constants for [nlm_cast_f16].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CastF16Params {
    /// The first value of the slot, the same in both buffers.
    pub offset: u32,
    /// The values in the slot.
    pub length: u32,
    /// Threads in the whole dispatch, used as the loop stride in four-value chunks.
    pub total_threads: u32,
}

/// Writes `length` values of `source` from `offset` into the same positions of `target` as f16.
///
/// Each thread converts four contiguous values per iteration and strides by `total_threads * 4`,
/// with a scalar tail for lengths not divisible by four. Reads and writes are unchecked, so both
/// buffers must hold at least `offset + length` values.
#[spirv(compute(threads(256)))]
pub fn nlm_cast_f16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &CastF16Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] target: &mut [f16],
) {
    let stride = params.total_threads * ELEMS_PER_THREAD;
    let mut base = global_id.x * ELEMS_PER_THREAD;
    if base >= params.length {
        return;
    }

    loop {
        let position = params.offset + base;
        let remaining = params.length - base;

        if remaining >= ELEMS_PER_THREAD {
            unroll!(LANE in 0..4 => {
                let value = read_unchecked(source, position + LANE);
                let half = value as f16;
                write_unchecked(target, position + LANE, half);
            });
        } else {
            let mut lane = 0;
            loop {
                let value = read_unchecked(source, position + lane);
                let half = value as f16;
                write_unchecked(target, position + lane, half);
                lane += 1;

                if lane >= remaining {
                    break;
                }
            }
        }

        base += stride;

        if base >= params.length {
            break;
        }
    }
}
