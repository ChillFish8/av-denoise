use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{read_unchecked, write_unchecked};

/// Push constants for [nlm_cast_f16].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CastF16Params {
    /// The first value of the slot, the same in both buffers.
    pub offset: u32,
    /// The values in the slot.
    pub length: u32,
    /// Threads in the whole dispatch, used as the loop stride.
    pub total_threads: u32,
}

/// Writes `length` values of `source` from `offset` into the same positions of `target` as f16.
///
/// The loop is strided by `total_threads`, so a grid capped below the value count still covers it.
/// Reads and writes are unchecked, so both buffers must hold at least `offset + length` values.
#[spirv(compute(threads(256)))]
pub fn nlm_cast_f16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &CastF16Params,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] target: &mut [f16],
) {
    let mut index = global_id.x;
    if index >= params.length {
        return;
    }

    loop {
        let position = params.offset + index;
        let value = read_unchecked(source, position);
        let half = value as f16;
        write_unchecked(target, position, half);
        index += params.total_threads;

        if index >= params.length {
            break;
        }
    }
}
