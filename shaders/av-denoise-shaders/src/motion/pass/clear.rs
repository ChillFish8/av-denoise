use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::write_unchecked;
use crate::noise::STATS_CUT;

/// Push constants for [pass_clear_lag].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClearLagParams {
    /// The fine blocks of one lag.
    pub blocks: u32,
}

/// Zeroes one lag's vectors, offsets, costs and stats words before `cut`.
///
/// One unit runs per fine block. The `cut` word, word 4, is left alone.
#[spirv(compute(threads(256)))]
pub fn pass_clear_lag(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ClearLagParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] offsets: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] costs: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] stats: &mut [f32],
) {
    let block = global_id.x;
    if block < STATS_CUT {
        write_unchecked(stats, block, 0.0);
    }

    if block >= params.blocks {
        return;
    }

    let first = block * 2;
    write_unchecked(vectors, first, 0);
    write_unchecked(vectors, first + 1, 0);
    write_unchecked(offsets, first, 0.0);
    write_unchecked(offsets, first + 1, 0.0);
    write_unchecked(costs, block, 0.0);
}
