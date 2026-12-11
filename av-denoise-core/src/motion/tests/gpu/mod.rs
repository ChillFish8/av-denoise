mod block_match;
mod chroma_map;
mod compensate;
mod match_runner;
mod model_candidate;
mod producer_kernels;
mod pyramid;
mod seeding;
mod shared;

use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_bits_eq, is_bit_exact};
use crate::gpu::{GpuApi, GpuClient};

/// Width and height of each motion parity case.
///
/// 96x64 gives a third pyramid level smaller than one search window.
pub(crate) const MOTION_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (96, 64)];

/// The value every word a kernel must leave alone starts at.
pub(crate) const UNWRITTEN: f32 = f32::NAN;

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// One frame shape a motion parity test runs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MotionParityCase {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    pub channels: u32,
}

impl MotionParityCase {
    /// Every size of [MOTION_PARITY_SIZES] at one and at two channels.
    pub(crate) fn all() -> Vec<MotionParityCase> {
        let mut cases = Vec::with_capacity(MOTION_PARITY_SIZES.len() * 2);

        for (width, height) in MOTION_PARITY_SIZES {
            for channels in [1, 2] {
                cases.push(MotionParityCase {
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

    pub(crate) fn label(&self) -> String {
        format!("{}x{} c{}", self.width, self.height, self.channels)
    }
}

/// `len` hashed values between 0 and 1.
pub(crate) fn hashed_values(len: usize, seed: u32) -> Vec<f32> {
    (0..len as u32)
        .map(|index| {
            let hash = (index ^ seed).wrapping_mul(GOLDEN_RATIO_HASH);
            let top_bits = hash >> 8;
            top_bits as f32 / (1 << 24) as f32
        })
        .collect()
}

/// A storage alignment both backends accept, so one slot layout serves both.
pub(crate) fn shared_align(cubecl: &Client, gpu: &GpuClient) -> StorageAlign {
    let cubecl_bytes = cubecl.properties().memory.alignment;
    let gpu_bytes = gpu.properties().storage_offset_alignment;
    let bytes = cubecl_bytes.max(gpu_bytes);

    StorageAlign::new(bytes)
}

/// Compares motion vectors exactly where kernels are bit-exact, and allows 1% of them to differ
/// elsewhere.
pub(crate) fn assert_vectors_parity(api: GpuApi, label: &str, expected: &[u32], got: &[u32]) {
    if is_bit_exact(api) {
        assert_bits_eq(label, expected, got);
        return;
    }

    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");
    let differing = expected
        .iter()
        .zip(got)
        .filter(|(expected, got)| expected != got)
        .count();
    assert!(
        differing * 100 <= expected.len(),
        "{label}: {differing} of {} vectors differ",
        expected.len()
    );
}

/// The rust-gpu device's own storage alignment, for tests that never open CubeCL.
pub(crate) fn gpu_align(gpu: &GpuClient) -> StorageAlign {
    let bytes = gpu.properties().storage_offset_alignment;
    StorageAlign::new(bytes)
}
