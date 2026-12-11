use super::AccumBuffers;
use crate::engine::{BLOCK_1D, MAX_GRID_1D};
use crate::gpu::shader_index::{NLM_ZERO_ACCUMULATORS, ZERO_WORDS};
use crate::gpu::{BufferRange, GpuClient, GpuError, Launch, WORD_BYTES};

const _: () = assert!(
    NLM_ZERO_ACCUMULATORS.workgroup[0] == BLOCK_1D,
    "the zero grid counts BLOCK_1D threads per workgroup"
);
const _: () = assert!(
    ZERO_WORDS.workgroup[0] == BLOCK_1D,
    "the zero grid counts BLOCK_1D threads per workgroup"
);

/// The workgroups that cover `length` words, capped at [MAX_GRID_1D](crate::engine::MAX_GRID_1D).
fn zero_groups(length: u32) -> u32 {
    let groups = length.div_ceil(BLOCK_1D);

    groups.clamp(1, MAX_GRID_1D)
}

/// Fails when `words` is shorter than the weight sums the zero kernel also clears it up to.
fn check_accumulator_words(words: u32, weight_len: u32) -> Result<(), GpuError> {
    if words >= weight_len {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: NLM_ZERO_ACCUMULATORS.name,
        what: "accumulator words",
        expected: weight_len as usize,
        got: words as usize,
    })
}

/// Zeroes every word of the running sums in `accum`.
///
/// Both `accum` and `max_weight` must hold at least as many words as `weight_sum`.
pub fn zero_accumulators(client: &GpuClient, accum: &AccumBuffers) -> Result<(), GpuError> {
    let accum_len = (accum.accum.bytes() / WORD_BYTES) as u32;
    let weight_len = (accum.weight_sum.bytes() / WORD_BYTES) as u32;
    let max_len = (accum.max_weight.bytes() / WORD_BYTES) as u32;
    check_accumulator_words(accum_len, weight_len)?;
    check_accumulator_words(max_len, weight_len)?;

    let groups = zero_groups(accum_len);
    let total_threads = groups * BLOCK_1D;

    let spec = [accum_len, weight_len, total_threads];
    let bindings = [
        accum.accum.whole(),
        accum.weight_sum.whole(),
        accum.max_weight.whole(),
    ];
    let launch = Launch {
        kernel: &NLM_ZERO_ACCUMULATORS,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch)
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
