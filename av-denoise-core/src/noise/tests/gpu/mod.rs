mod colour;
mod colour_fit;
mod fold;
mod grain_autocov;
mod history;
mod ring;
mod sample;
mod select;
mod spatial;
mod spectrum;
mod temporal;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_bits_eq, assert_within, is_bit_exact};
use crate::gpu::{GpuApi, GpuClient};
use crate::noise::gpu::FrameGeometry;

/// Width and height of each noise parity case.
pub(crate) const NOISE_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (8, 8)];

/// How far a sum on Metal may stray from the exact one, relative to the largest expected sum.
const METAL_SUM_TOLERANCE: f32 = 1.0e-5;

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// One frame shape a noise parity test runs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseParityCase {
    pub width: u32,
    pub height: u32,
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

pub(crate) fn cubecl_client() -> Client {
    crate::tests::compilation_cache::install_test_compilation_cache();
    crate::testing::test_client()
}

pub(crate) fn read_cubecl(client: &Client, handle: Handle) -> Vec<f32> {
    let bytes = client.read_one(handle).expect("read the cubecl buffer");
    f32::from_bytes(&bytes).to_vec()
}

pub(crate) fn read_cubecl_u32(client: &Client, handle: &Handle) -> Vec<u32> {
    let handle = handle.clone();
    let bytes = client.read_one(handle).expect("read the cubecl buffer");
    u32::from_bytes(&bytes).to_vec()
}

/// Panics unless `expected` and `got` hold the same bits, on every API.
pub(crate) fn assert_same_bits(label: &str, expected: &[f32], got: &[f32]) {
    let expected_bits: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();
    let got_bits: Vec<u32> = got.iter().map(|value| value.to_bits()).collect();
    assert_bits_eq(label, &expected_bits, &got_bits);
}

/// Compares sums bit for bit on Vulkan and within [METAL_SUM_TOLERANCE] of the largest on Metal.
pub(crate) fn assert_sum_parity(api: GpuApi, label: &str, expected: &[f32], got: &[f32]) {
    if is_bit_exact(api) {
        assert_same_bits(label, expected, got);
        return;
    }

    let largest = expected
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f32, |largest, value| largest.max(value.abs()));
    let tolerance = largest * METAL_SUM_TOLERANCE;
    assert_within(label, expected, got, tolerance);
}
