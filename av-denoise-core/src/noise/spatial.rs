#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::{nlm_noise_partial, nlm_noise_reduce};
#[cfg(test)]
use super::stats::{lower_quartile, sort_ascending};
use super::{IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y, NOISE_BLOCK_1D, NOISE_CHANNELS};
use crate::engine::align::StorageAlign;

/// The inputs one Immerkær noise estimate needs.
pub(crate) struct NoiseCtx<'a> {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub frame_count: u32,
    pub frame: u32,
    pub slot: u32,
    pub input_buf: &'a Handle,
    pub partials_buf: &'a Handle,
    pub results_buf: &'a Handle,
}

/// The Immerkær lanes in each partial and each results row, one per channel.
///
/// A luma frame leaves lane 1 at 0.
pub(crate) const IMMERKAER_LANES: u32 = NOISE_CHANNELS;

/// The `f32` length of one frame's first-stage partials.
///
/// Each block holds [IMMERKAER_LANES](crate::noise::spatial::IMMERKAER_LANES) partials.
pub(crate) fn partials_len(width: u32, height: u32) -> usize {
    let cubes = width.div_ceil(IMMERKAER_BLOCK_X) * height.div_ceil(IMMERKAER_BLOCK_Y);
    (cubes * IMMERKAER_LANES) as usize
}

/// The byte stride between partials ring slots, padded to the buffer-binding alignment.
///
/// wgpu rejects a bind-group offset that is not a multiple of its
/// `min_storage_buffer_offset_alignment`, and a small frame can leave [partials_len] short of one.
pub(crate) fn noise_partials_slot_stride_bytes(width: u32, height: u32, align: StorageAlign) -> u64 {
    let partials_bytes = partials_len(width, height) as u64 * size_of::<f32>() as u64;
    align.pad_bytes(partials_bytes)
}

/// The Immerkær totals each ring slot keeps in the results buffer, one per lane.
pub(crate) const RESULTS_PER_SLOT: usize = IMMERKAER_LANES as usize;

/// The [RESULTS_PER_SLOT](crate::noise::spatial::RESULTS_PER_SLOT) Immerkær totals `slot`
/// holds in the results buffer.
#[cfg(test)]
pub(crate) fn noise_results_slot_view(results_buf: &Handle, frame_count: u32, slot: u32) -> Handle {
    let row_bytes = (RESULTS_PER_SLOT * size_of::<f32>()) as u64;
    let total_bytes = frame_count as u64 * row_bytes;
    let start = slot as u64 * row_bytes;
    let end_trim = total_bytes - start - row_bytes;

    results_buf.clone().offset_start(start).offset_end(end_trim)
}

/// One slot's first-stage partials within the partials ring.
pub(crate) fn noise_partials_slot_view(
    partials_buf: &Handle,
    width: u32,
    height: u32,
    frame_count: u32,
    slot: u32,
    align: StorageAlign,
) -> Handle {
    let slot_len_bytes = partials_len(width, height) as u64 * size_of::<f32>() as u64;
    let stride = noise_partials_slot_stride_bytes(width, height, align);
    let total_bytes = frame_count as u64 * stride;
    let start = slot as u64 * stride;
    let end_trim = total_bytes - start - slot_len_bytes;

    partials_buf.clone().offset_start(start).offset_end(end_trim)
}

/// Runs both stages of the Immerkær noise estimate for one frame.
///
/// The mask is cheap and needs only one frame, but it reads correlated grain low because the grain
/// looks partly like content to it. The per-channel totals land in this frame's slot of the results
/// buffer, which holds [RESULTS_PER_SLOT](crate::noise::spatial::RESULTS_PER_SLOT) values per slot of
/// the input ring's frame capacity.
pub(crate) fn run_noise_estimate(client: &Client, ctx: &NoiseCtx<'_>) -> Result<(), anyhow::Error> {
    let total_input = (ctx.frame_count * ctx.height * ctx.width * ctx.channels) as usize;
    let partials_count = partials_len(ctx.width, ctx.height);
    let total_results = ctx.frame_count as usize * RESULTS_PER_SLOT;
    let vector_width = ctx.channels as usize;
    let cubes_x = ctx.width.div_ceil(IMMERKAER_BLOCK_X);
    let cubes_y = ctx.height.div_ceil(IMMERKAER_BLOCK_Y);

    unsafe {
        nlm_noise_partial::launch_unchecked(
            client,
            CubeCount::new_2d(cubes_x, cubes_y),
            CubeDim::new_2d(IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y),
            vector_width,
            BufferArg::from_raw_parts(ctx.input_buf.clone(), total_input),
            BufferArg::from_raw_parts(ctx.partials_buf.clone(), partials_count),
            ctx.frame,
            ctx.width,
            ctx.height,
            ctx.channels,
            IMMERKAER_BLOCK_X,
            IMMERKAER_BLOCK_Y,
        );
    }

    let block_count = partials_count as u32 / IMMERKAER_LANES;

    unsafe {
        nlm_noise_reduce::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(NOISE_BLOCK_1D),
            BufferArg::from_raw_parts(ctx.partials_buf.clone(), partials_count),
            BufferArg::from_raw_parts(ctx.results_buf.clone(), total_results),
            ctx.slot,
            block_count,
            NOISE_BLOCK_1D,
        );
    }

    Ok(())
}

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
