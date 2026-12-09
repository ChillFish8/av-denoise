use super::{FrameGeometry, check_channels};
use crate::gpu::shader_index::{NLM_NOISE_PARTIAL, NLM_NOISE_REDUCE};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::{IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y, IMMERKAER_LANES, NOISE_BLOCK_1D};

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
/// [partials_len](crate::noise::spatial::partials_len) values and `results` must reach row `slot`.
/// An empty frame queues nothing.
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

    let cubes_x = frame.width.div_ceil(IMMERKAER_BLOCK_X);
    let cubes_y = frame.height.div_ceil(IMMERKAER_BLOCK_Y);
    let block_count = cubes_x * cubes_y;
    if block_count == 0 {
        return Ok(());
    }

    let partial_spec = [frame.width, frame.height, channels];
    let partial_push = [slot];
    let partial_bindings = [input.whole(), partials];
    let partial_launch = Launch {
        kernel: &NLM_NOISE_PARTIAL,
        spec: &partial_spec,
        push: bytemuck::cast_slice(&partial_push),
        bindings: &partial_bindings,
        groups: [cubes_x, cubes_y, 1],
    };
    client.dispatch(&partial_launch)?;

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
