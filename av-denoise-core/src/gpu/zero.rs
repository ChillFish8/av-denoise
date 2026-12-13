use super::shader_index::ZERO_WORDS;
use super::{BufferRange, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::engine::{BLOCK_1D, MAX_GRID_1D};

const _: () = assert!(
    ZERO_WORDS.workgroup[0] == BLOCK_1D,
    "the zero grid counts BLOCK_1D threads per workgroup"
);

/// The workgroups that cover `length` words, capped at [MAX_GRID_1D](crate::engine::MAX_GRID_1D).
pub(crate) fn zero_groups(length: u32) -> u32 {
    let groups = length.div_ceil(BLOCK_1D);

    groups.clamp(1, MAX_GRID_1D)
}

/// Zeroes every word of `target`.
///
/// An empty window queues nothing.
pub fn zero_words(client: &GpuClient, target: BufferRange<'_>) -> Result<(), GpuError> {
    let length = (target.bytes / WORD_BYTES) as u32;
    if length == 0 {
        return Ok(());
    }

    let groups = zero_groups(length);
    let total_threads = groups * BLOCK_1D;

    let spec = [length, total_threads];
    let bindings = [target];
    let launch = Launch {
        kernel: &ZERO_WORDS,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch)
}
