mod block_match;
mod chroma_map;
mod compensate;
pub(crate) mod match_runner;
mod model_candidate;
mod producer_kernels;
mod pyramid;
mod seeding;
mod shared;

use crate::engine::align::StorageAlign;
use crate::gpu::GpuClient;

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
    pub(crate) fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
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

/// The rust-gpu device's own storage alignment.
pub(crate) fn gpu_align(gpu: &GpuClient) -> StorageAlign {
    let bytes = gpu.properties().storage_offset_alignment;
    StorageAlign::new(bytes)
}
