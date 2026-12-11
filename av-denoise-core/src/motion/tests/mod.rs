pub(crate) mod argmin;
pub(crate) mod block_match;
mod chroma_map;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod compensate;
mod luma_ring;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod match_runner;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod model_candidate;
pub(crate) mod model_candidate_checks;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod producer_kernels;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod pyramid;
pub(crate) mod runner;
pub(crate) mod seeding;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod shared;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::GpuClient;

/// Width and height of each motion parity case.
///
/// 96x64 gives a third pyramid level smaller than one search window.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) const MOTION_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (96, 64)];

/// The value every word a kernel must leave alone starts at.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) const UNWRITTEN: f32 = f32::NAN;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// One frame shape a motion parity test runs.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MotionParityCase {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    pub channels: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl MotionParityCase {
    pub(crate) fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// `len` hashed values between 0 and 1.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn hashed_values(len: usize, seed: u32) -> Vec<f32> {
    (0..len as u32)
        .map(|index| {
            let hash = (index ^ seed).wrapping_mul(GOLDEN_RATIO_HASH);
            let top_bits = hash >> 8;
            top_bits as f32 / (1 << 24) as f32
        })
        .collect()
}

/// The GPU device's own storage alignment.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn gpu_align(gpu: &GpuClient) -> StorageAlign {
    let bytes = gpu.properties().storage_offset_alignment;
    StorageAlign::new(bytes)
}

/// Clamps `value - delta` into `0..limit`, matching the kernel's clamp-to-edge reads.
pub(crate) fn shift_clamped(value: i32, delta: i32, limit: i32) -> i32 {
    (value - delta).clamp(0, limit - 1)
}

/// Builds a frame that reads `world` shifted by `(shift_x, shift_y)` pixels, clamped to its edges.
pub(crate) fn frame_shifted_by(
    world: &[f32],
    width: u32,
    height: u32,
    shift_x: i32,
    shift_y: i32,
) -> Vec<f32> {
    let mut frame = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let source_x = shift_clamped(x as i32, shift_x, width as i32) as u32;
            let source_y = shift_clamped(y as i32, shift_y, height as i32) as u32;
            frame[(y * width + x) as usize] = world[(source_y * width + source_x) as usize];
        }
    }

    frame
}
