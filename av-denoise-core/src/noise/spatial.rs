#[cfg(test)]
use super::stats::{lower_quartile, sort_ascending};
use super::{IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y, NOISE_CHANNELS};
use crate::engine::align::StorageAlign;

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
