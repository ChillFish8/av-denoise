#[cfg(any(feature = "vulkan", feature = "metal"))]
mod colour;
mod colour_checks;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod colour_fit;
mod colour_fit_checks;
mod correlation;
mod cut_gate;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod fold;
mod fold_backend;
mod fold_checks;
mod fold_frames;
pub(crate) mod fold_reference;
pub(crate) mod frames;
mod grain_autocov;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod history;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod noise_stream;
mod records;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod reference;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod ring;
mod sample;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod sample_kernels;
pub(crate) mod select;
mod spatial;
mod spectrum;
mod spectrum_fold;
mod state;
mod stats;
mod tables;
mod temporal;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod temporal_kernels;
mod window;
mod y4m;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::FrameGeometry;
use super::{DERIVED_NOISE_OFFSET, DERIVED_WORDS};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::GpuClient;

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

/// Width and height of each noise test case.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) const NOISE_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (8, 8)];

#[cfg(any(feature = "vulkan", feature = "metal"))]
const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// One frame shape a noise test runs.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseParityCase {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    pub channels: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl NoiseParityCase {
    /// Every size of [NOISE_PARITY_SIZES] at one and at two channels.
    pub(crate) fn all() -> Vec<NoiseParityCase> {
        let mut cases = Vec::with_capacity(NOISE_PARITY_SIZES.len() * 2);

        for (width, height) in NOISE_PARITY_SIZES {
            for channels in [1, 2] {
                cases.push(NoiseParityCase {
                    width,
                    height,
                    channels,
                });
            }
        }

        cases
    }

    pub(crate) fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub(crate) fn geometry(&self) -> FrameGeometry {
        FrameGeometry {
            width: self.width,
            height: self.height,
        }
    }

    /// `frames` interleaved frames of hashed samples between 0 and 1.
    pub(crate) fn noisy_ring(&self, frames: u32, seed: u32) -> Vec<f32> {
        let samples = self.pixels() * frames as usize * self.channels as usize;

        (0..samples as u32)
            .map(|index| {
                let hash = (index ^ seed).wrapping_mul(GOLDEN_RATIO_HASH);
                let top_bits = hash >> 8;
                top_bits as f32 / (1 << 24) as f32
            })
            .collect()
    }
}

/// The device's own storage alignment, which pads ring slots as little as possible.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn device_align(client: &GpuClient) -> StorageAlign {
    let alignment = client.properties().storage_offset_alignment;
    StorageAlign::new(alignment)
}
