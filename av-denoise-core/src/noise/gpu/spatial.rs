use super::{FrameGeometry, WORD_BYTES, check_bytes};
use crate::gpu::shader_index::{NLM_NOISE_PARTIAL, NLM_NOISE_REDUCE};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, check_channels};
use crate::noise::spatial::{RESULTS_PER_SLOT, partials_len};
use crate::noise::{IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y, IMMERKAER_LANES, NOISE_BLOCK_1D};

const _: () = assert!(
    NLM_NOISE_PARTIAL.workgroup[0] == IMMERKAER_BLOCK_X
        && NLM_NOISE_PARTIAL.workgroup[1] == IMMERKAER_BLOCK_Y,
    "nlm_noise_partial runs one thread per pixel of an Immerkær block"
);
const _: () = assert!(
    NLM_NOISE_REDUCE.workgroup[0] == NOISE_BLOCK_1D,
    "nlm_noise_reduce runs NOISE_BLOCK_1D threads"
);
const _: () = assert!(
    IMMERKAER_BLOCK_X * IMMERKAER_BLOCK_Y >= IMMERKAER_LANES,
    "nlm_noise_partial needs a thread per lane"
);
const _: () = assert!(
    NOISE_BLOCK_1D >= IMMERKAER_LANES,
    "nlm_noise_reduce needs a thread per lane"
);

/// Queues both stages of the Immerkær noise estimate for one frame.
///
/// The partial stage reads ring frame `slot` of `input` and writes one partial per lane of every
/// block into `partials`. The reduce stage sums them into row `slot` of `results`, which holds
/// [IMMERKAER_LANES](crate::noise::spatial::IMMERKAER_LANES) values per row. `partials` must hold
/// [partials_len](crate::noise::spatial::partials_len) values, `results` must reach row `slot` and
/// `input` must reach frame `slot`. An empty frame writes zeros to its results row.
pub fn run_noise_estimate(
    client: &GpuClient,
    input: &GpuBuffer,
    partials: BufferRange<'_>,
    results: BufferRange<'_>,
    frame: FrameGeometry,
    channels: u32,
    slot: u32,
) -> Result<(), GpuError> {
    check_channels(&NLM_NOISE_PARTIAL, channels)?;

    let partials_words = partials_len(frame.width, frame.height) as u64;
    let partials_bytes = partials_words * WORD_BYTES;
    check_bytes(NLM_NOISE_PARTIAL.name, "partials bytes", partials_bytes, partials)?;

    let rows = u64::from(slot) + 1;
    let results_bytes = rows * RESULTS_PER_SLOT as u64 * WORD_BYTES;
    check_bytes(NLM_NOISE_REDUCE.name, "results bytes", results_bytes, results)?;

    let frame_words = u64::from(frame.width) * u64::from(frame.height) * u64::from(channels);
    let input_bytes = rows * frame_words * WORD_BYTES;
    let ring = input.whole();
    check_bytes(NLM_NOISE_PARTIAL.name, "input bytes", input_bytes, ring)?;

    let cubes_x = frame.width.div_ceil(IMMERKAER_BLOCK_X);
    let cubes_y = frame.height.div_ceil(IMMERKAER_BLOCK_Y);
    let block_count = cubes_x * cubes_y;
    if block_count == 0 {
        return queue_zero_row(client, results, slot);
    }

    let partial_spec = [frame.width, frame.height, channels];
    let partial_push = [slot];
    let partial_bindings = [input.range(0, input_bytes), partials];
    let partial_launch = Launch {
        kernel: &NLM_NOISE_PARTIAL,
        spec: &partial_spec,
        push: bytemuck::cast_slice(&partial_push),
        bindings: &partial_bindings,
        groups: [cubes_x, cubes_y, 1],
    };
    client.dispatch(&partial_launch)?;

    queue_reduce(client, partials, results, slot, block_count)
}

/// Writes zeros to row `slot` of `results` by reducing one block of zero partials.
fn queue_zero_row(client: &GpuClient, results: BufferRange<'_>, slot: u32) -> Result<(), GpuError> {
    let zero_partials = [0.0_f32; IMMERKAER_LANES as usize];
    let zeros = client.upload_read_only(&zero_partials)?;

    queue_reduce(client, zeros.whole(), results, slot, 1)
}

fn queue_reduce(
    client: &GpuClient,
    partials: BufferRange<'_>,
    results: BufferRange<'_>,
    slot: u32,
    block_count: u32,
) -> Result<(), GpuError> {
    let reduce_push = [slot, block_count];
    let reduce_bindings = [partials, results];
    let reduce_launch = Launch {
        kernel: &NLM_NOISE_REDUCE,
        spec: &[],
        push: bytemuck::cast_slice(&reduce_push),
        bindings: &reduce_bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&reduce_launch)
}
