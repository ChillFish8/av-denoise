mod colour;
mod colour_fit;
mod fold;
mod fold_frames;
mod frames;
mod grain_autocov;
mod history;
mod noise_stream;
mod ring;
mod sample;
mod select;
mod spatial;
mod spectrum;
mod state;
mod stream;
mod temporal;

use crate::engine::align::StorageAlign;
use crate::gpu::GpuClient;
pub(crate) use crate::gpu::parity::{
    assert_field_parity,
    assert_same_bits,
    assert_sum_parity,
    cubecl_client,
    read_cubecl,
    read_cubecl_u32,
};
use crate::noise::gpu::FrameGeometry;

/// Width and height of each noise parity case.
pub(crate) const NOISE_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (8, 8)];

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// One frame shape a noise parity test runs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseParityCase {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    pub channels: u32,
}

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
pub(crate) fn device_align(client: &GpuClient) -> StorageAlign {
    let alignment = client.properties().storage_offset_alignment;
    StorageAlign::new(alignment)
}
