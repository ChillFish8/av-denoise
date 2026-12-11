#![expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]

mod colour;
mod colour_fit;
mod correlation;
mod cut_gate;
mod fold;
mod fold_backend;
mod fold_frames;
pub(crate) mod fold_reference;
pub(crate) mod frames;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gpu;
mod grain_autocov;
mod records;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod reference;
mod sample;
pub(crate) mod select;
mod spatial;
pub(crate) mod spectrum;
mod spectrum_fold;
mod state;
mod stats;
mod tables;
mod temporal;
mod window;
mod y4m;

use cubecl::prelude::*;
use cubecl::server::Handle;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::temporal::temporal_stats_slot_view;
use super::{
    DERIVED_FLAT_CUT,
    DERIVED_NOISE_OFFSET,
    DERIVED_SIGMA,
    DERIVED_SIGMA_SCALE,
    DERIVED_SPECTRUM,
    DERIVED_WEIGHT_SCALE,
    DERIVED_WORDS,
    DerivedValues,
    SPECTRUM_FACTORS,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::engine::align::StorageAlign;

/// The step between the values a test derived buffer holds in the words its kernel must not read.
const UNREAD_WORD_STEP: f32 = -1.0e4;

/// A derived buffer whose word `h2_field` holds `h2_inv_norm` and whose noise offset word holds
/// `noise_offset`.
///
/// Every other word holds its own large negative value, so an NLM kernel that reads the wrong word
/// gives infinite or zero weights.
pub(crate) fn nlm_noise_buffer(
    client: &Client,
    h2_field: u32,
    h2_inv_norm: f32,
    noise_offset: f32,
) -> Handle {
    let words = nlm_noise_words(h2_field, h2_inv_norm, noise_offset);
    let bytes = f32::as_bytes(&words);

    client.create_from_slice(bytes)
}

/// The words of [nlm_noise_buffer].
pub(crate) fn nlm_noise_words(h2_field: u32, h2_inv_norm: f32, noise_offset: f32) -> Vec<f32> {
    let mut words = unread_words();
    words[h2_field as usize] = h2_inv_norm;
    words[DERIVED_NOISE_OFFSET as usize] = noise_offset;

    words
}

/// The values the collab filter reads from the derived buffer.
#[derive(Debug, Clone, Copy)]
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) struct CollabNoise<'a> {
    /// One sigma per live channel.
    pub(crate) sigma: &'a [f32],
    pub(crate) weight_scale: f32,
}

/// A derived buffer holding `noise` in the words the collab filter reads, with every band factor
/// at 1 and a flat cut of 0.
///
/// Every other word, the sigma of each channel past the live ones included, holds its own large
/// negative value. A kernel that reads the wrong word then thresholds with a nonsense sigma or
/// scatters a negative weight.
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) fn collab_noise_buffer(client: &Client, noise: CollabNoise) -> Handle {
    let unit_spectrum = DerivedValues::default().spectrum;
    collab_spectrum_buffer(client, noise, &unit_spectrum, 0.0)
}

/// [collab_noise_buffer] with `spectrum` as the band factors and `flat_cut` as the flat cut.
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) fn collab_spectrum_buffer(
    client: &Client,
    noise: CollabNoise,
    spectrum: &[f32; SPECTRUM_FACTORS as usize],
    flat_cut: f32,
) -> Handle {
    let words = collab_words(noise, spectrum, flat_cut);
    let bytes = f32::as_bytes(&words);

    client.create_from_slice(bytes)
}

/// [collab_spectrum_buffer] with the sigma scale word set to `sigma_scale`.
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) fn collab_scaled_buffer(
    client: &Client,
    noise: CollabNoise,
    spectrum: &[f32; SPECTRUM_FACTORS as usize],
    flat_cut: f32,
    sigma_scale: f32,
) -> Handle {
    let mut words = collab_words(noise, spectrum, flat_cut);
    words[DERIVED_SIGMA_SCALE as usize] = sigma_scale;
    let bytes = f32::as_bytes(&words);

    client.create_from_slice(bytes)
}

#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
fn collab_words(noise: CollabNoise, spectrum: &[f32; SPECTRUM_FACTORS as usize], flat_cut: f32) -> Vec<f32> {
    let mut words = unread_words();

    let spectrum_start = DERIVED_SPECTRUM as usize;
    let spectrum_end = spectrum_start + spectrum.len();
    words[spectrum_start..spectrum_end].copy_from_slice(spectrum);
    words[DERIVED_FLAT_CUT as usize] = flat_cut;

    let sigma_start = DERIVED_SIGMA as usize;
    let sigma_end = sigma_start + noise.sigma.len();
    words[sigma_start..sigma_end].copy_from_slice(noise.sigma);

    words[DERIVED_WEIGHT_SCALE as usize] = noise.weight_scale;

    words
}

/// Every word of a derived buffer at its own large negative value.
fn unread_words() -> Vec<f32> {
    (0..DERIVED_WORDS)
        .map(|index| UNREAD_WORD_STEP * (index + 1) as f32)
        .collect()
}

/// Reads one ring slot's temporal-stats region back.
///
/// The ring handle is sliced to the slot, so the transfer skips the rest of the ring.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[expect(
    clippy::too_many_arguments,
    reason = "the readback needs the ring handle plus every shape value that locates one slot in it"
)]
pub(crate) fn read_temporal_stats_slot(
    client: &Client,
    stats_buf: &Handle,
    width: u32,
    height: u32,
    channels: u32,
    frame_count: u32,
    slot: u32,
    align: StorageAlign,
) -> Result<Vec<f32>, anyhow::Error> {
    let sliced = temporal_stats_slot_view(stats_buf, width, height, channels, frame_count, slot, align);
    let bytes = client
        .read_one(sliced)
        .map_err(|error| anyhow::anyhow!("temporal noise stats readback failed: {error}"))?;
    let records = f32::from_bytes(&bytes).to_vec();

    Ok(records)
}
