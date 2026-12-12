use crate::engine::MAX_GRID_1D;
use crate::gpu::shader_index::NLM_CAST_F16;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::noise::check_bytes;

/// Threads in one [NLM_CAST_F16] workgroup.
const CAST_THREADS: u32 = 256;

/// Values each thread converts per stride iteration.
const CAST_ELEMS_PER_THREAD: u32 = 4;

/// The bytes of one f16 value.
const HALF_BYTES: u64 = size_of::<half::f16>() as u64;

const _: () = assert!(
    NLM_CAST_F16.workgroup[0] == CAST_THREADS,
    "the cast grid counts CAST_THREADS threads per workgroup"
);

/// Writes `length` values of the f32 ring `source` from `offset` into the same positions of the f16
/// ring `target`, rounding to nearest even.
///
/// The grid is capped at [MAX_GRID_1D](crate::engine::MAX_GRID_1D) workgroups and each thread
/// strides over the slot. An empty slot queues nothing. It fails with
/// [GpuError::MissingFeature](crate::gpu::GpuError::MissingFeature) on a device without f16.
pub fn cast_slot_f16(
    client: &GpuClient,
    source: &GpuBuffer,
    target: &GpuBuffer,
    offset: u32,
    length: u32,
) -> Result<(), GpuError> {
    if length == 0 {
        return Ok(());
    }

    let end = u64::from(offset) + u64::from(length);
    let source_range = source.whole();
    let target_range = target.whole();
    check_bytes(NLM_CAST_F16.name, "source bytes", end * WORD_BYTES, source_range)?;
    check_bytes(NLM_CAST_F16.name, "target bytes", end * HALF_BYTES, target_range)?;

    let chunks = length.div_ceil(CAST_ELEMS_PER_THREAD);
    let groups = chunks.div_ceil(CAST_THREADS).min(MAX_GRID_1D);
    let total_threads = groups * CAST_THREADS;
    let push = [offset, length, total_threads];
    let launch = Launch {
        kernel: &NLM_CAST_F16,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source_range, target_range],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch)
}
