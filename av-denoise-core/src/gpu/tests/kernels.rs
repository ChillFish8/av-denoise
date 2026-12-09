use crate::gpu::shader_index::COPY_WORDS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};

/// Threads in one workgroup of every 1D kernel.
pub(super) const BLOCK_1D: u32 = 256;

/// Queues `copy_words` from `source` into `target` on `groups` workgroups.
///
/// The threads stride over every word of `source`, so any group count copies all of it.
pub(super) fn dispatch_copy_words(
    client: &GpuClient,
    source: &GpuBuffer,
    target: &GpuBuffer,
    groups: u32,
) -> Result<(), GpuError> {
    let words = (source.bytes() / 4) as u32;
    let push = [words, groups * BLOCK_1D];
    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source.whole(), target.whole()],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch)
}
