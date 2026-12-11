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
mod spectrum;
mod spectrum_fold;
mod state;
mod stats;
mod tables;
mod temporal;
mod window;
mod y4m;

use super::{DERIVED_NOISE_OFFSET, DERIVED_WORDS};

/// The step between the values a test derived buffer holds in the words its kernel must not read.
const UNREAD_WORD_STEP: f32 = -1.0e4;

/// A derived buffer's words with `h2_field` holding `h2_inv_norm` and the noise offset word holding
/// `noise_offset`.
pub(crate) fn nlm_noise_words(h2_field: u32, h2_inv_norm: f32, noise_offset: f32) -> Vec<f32> {
    let mut words = unread_words();
    words[h2_field as usize] = h2_inv_norm;
    words[DERIVED_NOISE_OFFSET as usize] = noise_offset;

    words
}

/// Every word of a derived buffer at its own large negative value.
fn unread_words() -> Vec<f32> {
    (0..DERIVED_WORDS)
        .map(|index| UNREAD_WORD_STEP * (index + 1) as f32)
        .collect()
}
