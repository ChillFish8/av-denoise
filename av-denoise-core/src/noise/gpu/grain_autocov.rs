use super::history::GpuReadingHistory;
use crate::gpu::shader_index::GRAIN_AUTOCOV;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::{DERIVED_WORDS, GRAIN_AUTOCOV_WORDS};

/// The bytes of one `f32` word.
const WORD_BYTES: u64 = size_of::<f32>() as u64;

const _: () = assert!(
    GRAIN_AUTOCOV.workgroup[0] == GRAIN_AUTOCOV_WORDS,
    "grain_autocov needs a thread per table word"
);

/// Queues the grain autocovariance of stream frame `frame` into `table`.
///
/// It reads the frame's band rms from its slot of `history` and the luma sigma from `derived`.
/// `weights` holds [grain_lag_weights](crate::noise::grain_autocov::grain_lag_weights).
pub fn launch_grain_autocov(
    client: &GpuClient,
    history: &GpuReadingHistory,
    derived: &GpuBuffer,
    weights: &GpuBuffer,
    table: &GpuBuffer,
    frame: u32,
) -> Result<(), GpuError> {
    let history_slot = history.slot_of(frame);
    let derived_bytes = u64::from(DERIVED_WORDS) * WORD_BYTES;
    let table_bytes = u64::from(GRAIN_AUTOCOV_WORDS) * WORD_BYTES;

    let push = [history_slot];
    let bindings = [
        history.records().whole(),
        derived.range(0, derived_bytes),
        weights.range(0, table_bytes),
        table.range(0, table_bytes),
    ];
    let launch = Launch {
        kernel: &GRAIN_AUTOCOV,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}
