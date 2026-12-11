use crate::gpu::shader_index::PASS_POOL_QUICK;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::motion::pass::constants::POOLED_WORDS;

const _: () = assert!(
    PASS_POOL_QUICK.workgroup[0] == 1,
    "pass_pool_quick writes one lag's stats from one thread"
);
const _: () = assert!(
    POOLED_WORDS == 3,
    "pass_pool_quick reads quick_v, quick_area and the pooled flag"
);

/// Queues the window's pooled quick stats in `pooled` over the quick stats of one lag's `stats`,
/// when any pair pooled.
pub fn apply_pooled(client: &GpuClient, pooled: &GpuBuffer, stats: BufferRange<'_>) -> Result<(), GpuError> {
    let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;
    let bindings = [pooled.range(0, pooled_bytes), stats];
    let launch = Launch {
        kernel: &PASS_POOL_QUICK,
        spec: &[],
        push: &[],
        bindings: &bindings,
        groups: [1, 1, 1],
    };

    client.dispatch(&launch)
}
