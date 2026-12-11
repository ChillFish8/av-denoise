use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::nlmeans::ChannelMode;

/// Frames in every fixture ring. The centre is slot 1, with a neighbour either side.
pub(crate) const RING_FRAMES: u32 = 3;

/// Gives hashed content weights spread over most of 0..1 at the fixture patch sizes.
pub(crate) const H2_INV_NORM: f32 = 0.5;

/// The noise offset every fixture pair subtracts.
pub(crate) const NOISE_OFFSET: f32 = 1.0;

/// A value between 0.2 and 0.8, distinct for every index and seed.
pub(crate) fn hashed_unit(index: u32, seed: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    let unit = hash as f32 / u32::MAX as f32;
    0.2 + 0.6 * unit
}

/// A ring of `frames` frames of hashed values, with `channels` lanes per pixel.
pub(crate) fn hashed_ring(width: u32, height: u32, channels: u32, frames: u32, seed: u32) -> Vec<f32> {
    let len = width * height * channels * frames;
    (0..len).map(|index| hashed_unit(index, seed)).collect()
}

/// A unit-variance pseudo-Gaussian sample at `idx`, decorrelated across `seed` values.
///
/// It sums four hash-derived uniforms between -0.5 and 0.5 (Irwin-Hall), whose variance is 1/3.
pub(crate) fn seeded_unit_gaussian(idx: u32, seed: u32) -> f32 {
    let unit_std = (1.0f32 / 3.0f32).sqrt();

    let mut sum = 0.0f32;
    for k in 0..4u32 {
        let mut hash = (idx * 4 + k)
            .wrapping_mul(2654435761)
            .wrapping_add(seed.wrapping_mul(0x9E37_79B9).wrapping_add(k));
        hash ^= hash >> 15;
        hash = hash.wrapping_mul(0x85EB_CA6B);
        hash ^= hash >> 13;
        sum += (hash as f32 / u32::MAX as f32) - 0.5;
    }

    sum / unit_std
}

/// Adds independent pseudo-Gaussian noise to a `width * height` clean field, clamping once after.
///
/// Two calls with different `seed`s over the same `clean` field produce two independently noisy
/// copies of it.
pub(crate) fn noisy_field_over(clean: &[f32], width: u32, height: u32, sigma: f32, seed: u32) -> Vec<f32> {
    let mut frame = vec![0.0f32; (width * height) as usize];
    for idx in 0..(width * height) {
        let sample = seeded_unit_gaussian(idx, seed);
        frame[idx as usize] = (clean[idx as usize] + sample * sigma).clamp(0.0, 1.0);
    }

    frame
}

/// A `size * size` flat `base` field with [noisy_field_over] noise added.
pub(crate) fn noisy_copy(size: u32, base: f32, sigma: f32, seed: u32) -> Vec<f32> {
    let clean = vec![base; (size * size) as usize];
    noisy_field_over(&clean, size, size, sigma, seed)
}

#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) fn upload(client: &Client, values: &[f32]) -> Handle {
    let bytes = f32::as_bytes(values);
    client.create_from_slice(bytes)
}

/// The geometry and switches of one windowed launch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WindowSpec {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) channels: ChannelMode,
    pub(crate) patch_radius: u32,
    pub(crate) search_radius: u32,
    pub(crate) pair: bool,
    pub(crate) reference: bool,
    pub(crate) confidence: bool,
    /// Whether the strength is read from the pilot's derived word.
    pub(crate) pilot: bool,
}

impl WindowSpec {
    pub(crate) fn single(width: u32, height: u32, channels: ChannelMode) -> Self {
        Self {
            width,
            height,
            channels,
            patch_radius: 2,
            search_radius: 3,
            pair: false,
            reference: false,
            confidence: false,
            pilot: false,
        }
    }

    pub(crate) fn pair(width: u32, height: u32, channels: ChannelMode) -> Self {
        Self {
            pair: true,
            ..Self::single(width, height, channels)
        }
    }
}
