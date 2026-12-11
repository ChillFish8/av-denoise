use super::{PassRingBuffers, check_centre_slot, check_slice};
use crate::gpu::shader_index::PASS_CLEAR_LAG;
use crate::gpu::{GpuClient, GpuError, Launch, WORD_BYTES};
use crate::motion::pass::constants::CLEAR_UNITS;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::ring::PAIR_STATS_WORDS;

const _: () = assert!(
    PASS_CLEAR_LAG.workgroup[0] == CLEAR_UNITS,
    "pass_clear_lag runs one thread per fine block"
);

/// Queues zeros over everything but the cut word of ring slice `slice` of `centre_slot`.
///
/// `fine` is the fine grid of the ring's frames. A `centre_slot` past the ring, or a `slice` past
/// a centre's, is refused.
pub(crate) fn clear_slice(
    client: &GpuClient,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    slice: u32,
    fine: &PassGrid,
) -> Result<(), GpuError> {
    check_centre_slot(&PASS_CLEAR_LAG, ring.layout, centre_slot)?;
    check_slice(&PASS_CLEAR_LAG, ring.layout, slice)?;

    // Lag `slice + 1` is one of the lags this slice holds.
    let lag = slice as i32 + 1;
    let blocks = fine.blocks() as u32;
    let vector_offset = ring.layout.vector_offset(centre_slot, lag) as u64;
    let cost_offset = ring.layout.cost_offset(centre_slot, lag) as u64;
    let stats_offset = ring.layout.stats_offset(centre_slot, lag) as u64;
    let vector_bytes = u64::from(blocks) * 2 * WORD_BYTES;
    let cost_bytes = u64::from(blocks) * WORD_BYTES;
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;

    let push = [blocks];
    let bindings = [
        ring.vectors.range(vector_offset, vector_bytes),
        ring.offsets.range(vector_offset, vector_bytes),
        ring.costs.range(cost_offset, cost_bytes),
        ring.stats.range(stats_offset, stats_bytes),
    ];
    let groups = blocks.div_ceil(CLEAR_UNITS);
    let launch = Launch {
        kernel: &PASS_CLEAR_LAG,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, 1, 1],
    };

    client.dispatch(&launch)
}
