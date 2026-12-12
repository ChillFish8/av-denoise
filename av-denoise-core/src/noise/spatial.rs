#[cfg(test)]
use super::stats::{lower_quartile, sort_ascending};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::{FrameGeometry, NOISE_BLOCK_1D, WORD_BYTES, check_bytes};
use super::{IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y, NOISE_CHANNELS};
use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{NLM_NOISE_PARTIAL, NLM_NOISE_REDUCE};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, check_channels};

/// The Immerkær lanes in each partial and each results row, one per channel.
///
/// A luma frame leaves lane 1 at 0.
pub(crate) const IMMERKAER_LANES: u32 = NOISE_CHANNELS;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    NLM_NOISE_PARTIAL.workgroup[0] == IMMERKAER_BLOCK_X
        && NLM_NOISE_PARTIAL.workgroup[1] == IMMERKAER_BLOCK_Y,
    "nlm_noise_partial runs one thread per pixel of an Immerkær block"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    NLM_NOISE_REDUCE.workgroup[0] == NOISE_BLOCK_1D,
    "nlm_noise_reduce runs NOISE_BLOCK_1D threads"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    IMMERKAER_BLOCK_X * IMMERKAER_BLOCK_Y >= IMMERKAER_LANES,
    "nlm_noise_partial needs a thread per lane"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    NOISE_BLOCK_1D >= IMMERKAER_LANES,
    "nlm_noise_reduce needs a thread per lane"
);

/// The `f32` length of one frame's first-stage partials.
///
/// Each block holds [IMMERKAER_LANES] partials.
pub(crate) fn partials_len(width: u32, height: u32) -> usize {
    let cubes = width.div_ceil(IMMERKAER_BLOCK_X) * height.div_ceil(IMMERKAER_BLOCK_Y);
    (cubes * IMMERKAER_LANES) as usize
}

/// The byte stride between partials ring slots, padded to the buffer-binding alignment.
pub(crate) fn noise_partials_slot_stride_bytes(width: u32, height: u32, align: StorageAlign) -> u64 {
    let partials_bytes = partials_len(width, height) as u64 * size_of::<f32>() as u64;
    align.pad_bytes(partials_bytes)
}

/// The Immerkær totals each ring slot keeps in the results buffer, one per lane.
pub(crate) const RESULTS_PER_SLOT: usize = IMMERKAER_LANES as usize;

/// The `sqrt(pi / 2)` factor of the Immerkær sigma.
pub(crate) fn immerkaer_sigma_scale() -> f32 {
    std::f32::consts::FRAC_PI_2.sqrt()
}

/// Turns the summed absolute mask responses into an Immerkær sigma.
///
/// The interior area leaves out the one-pixel border the mask cannot reach.
#[cfg(test)]
pub(crate) fn sigma_from_abs_sum(abs_sum: f32, width: u32, height: u32) -> f32 {
    let interior = ((width - 2) as f32) * ((height - 2) as f32);
    immerkaer_sigma_scale() * abs_sum / (6.0 * interior)
}

/// The per-channel lower quartile of the per-block Immerkær sigmas in one slot's partials.
///
/// Each block's sigma uses the [sigma_from_abs_sum] formula over its tile's overlap with the frame
/// interior. A block with no overlap is skipped so a spurious zero cannot dilute the quartile.
/// Where noise is uneven across a frame this reads lower than the frame-wide mean, which makes it
/// the cautious estimate. Channels past the active count stay 0.
#[cfg(test)]
pub(crate) fn sigma_block_p25_from_partials(
    partials: &[f32],
    channels: u32,
    width: u32,
    height: u32,
) -> [f32; NOISE_CHANNELS as usize] {
    let cubes_x = width.div_ceil(IMMERKAER_BLOCK_X);
    let cubes_y = height.div_ceil(IMMERKAER_BLOCK_Y);
    let channels = channels as usize;
    let scale = immerkaer_sigma_scale();

    let mut cube_sigmas: Vec<Vec<f32>> = vec![Vec::new(); channels];

    for cube_y in 0..cubes_y {
        let tile_y0 = cube_y * IMMERKAER_BLOCK_Y;
        let tile_y1 = ((cube_y + 1) * IMMERKAER_BLOCK_Y).min(height);
        let overlap_y0 = tile_y0.max(1);
        let overlap_y1 = tile_y1.min(height - 1);

        for cube_x in 0..cubes_x {
            let tile_x0 = cube_x * IMMERKAER_BLOCK_X;
            let tile_x1 = ((cube_x + 1) * IMMERKAER_BLOCK_X).min(width);
            let overlap_x0 = tile_x0.max(1);
            let overlap_x1 = tile_x1.min(width - 1);

            if overlap_x1 <= overlap_x0 || overlap_y1 <= overlap_y0 {
                continue;
            }

            let area = ((overlap_x1 - overlap_x0) * (overlap_y1 - overlap_y0)) as f32;
            let cube_index = (cube_y * cubes_x + cube_x) as usize;
            let base = cube_index * IMMERKAER_LANES as usize;

            for (channel, sigmas) in cube_sigmas.iter_mut().enumerate() {
                let sum = partials[base + channel];
                let cube_sigma = scale * sum / (6.0 * area);
                sigmas.push(cube_sigma);
            }
        }
    }

    let mut sigma_low = [0.0f32; NOISE_CHANNELS as usize];
    for (channel, sigmas) in cube_sigmas.iter_mut().enumerate() {
        if sigmas.is_empty() {
            continue;
        }

        sort_ascending(sigmas);
        sigma_low[channel] = lower_quartile(sigmas);
    }

    sigma_low
}

/// Queues both stages of the Immerkær noise estimate for one frame.
///
/// The partial stage reads ring frame `slot` of `input` and writes one partial per lane of every
/// block into `partials`. The reduce stage sums them into row `slot` of `results`, which holds
/// [IMMERKAER_LANES] values per row. `partials` must hold [partials_len] values, `results` must
/// reach row `slot` and `input` must reach frame `slot`. An empty frame writes zeros to its
/// results row.
#[cfg(any(feature = "vulkan", feature = "metal"))]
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn queue_zero_row(client: &GpuClient, results: BufferRange<'_>, slot: u32) -> Result<(), GpuError> {
    let zero_partials = [0.0_f32; IMMERKAER_LANES as usize];
    let zeros = client.upload_read_only(&zero_partials)?;

    queue_reduce(client, zeros.whole(), results, slot, 1)
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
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
