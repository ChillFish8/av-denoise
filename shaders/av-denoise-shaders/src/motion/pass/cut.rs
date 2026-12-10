use spirv_std::spirv;

use super::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::helpers::{read_unchecked, write_unchecked};

/// Writes the pooled quick stats over a lag's `quick_v` and `quick_area` words, when any pair
/// pooled.
///
/// `pooled` holds the pooled `quick_v`, `quick_area` and 1 when any pair pooled.
#[spirv(compute(threads(1)))]
pub fn pass_pool_quick(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pooled: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] stats: &mut [f32],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        let quick_v = read_unchecked(pooled, 0);
        let quick_area = read_unchecked(pooled, 1);
        write_unchecked(stats, STATS_QUICK_V, quick_v);
        write_unchecked(stats, STATS_QUICK_AREA, quick_area);
    }
}
