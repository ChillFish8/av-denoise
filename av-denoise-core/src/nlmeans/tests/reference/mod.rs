pub(crate) mod bilateral;
mod checks;
pub(crate) mod pixel;
pub(crate) mod separable;
pub(crate) mod window;

use crate::nlmeans::gpu::NlmGeometry;

/// Width and height of each nlmeans parity case.
///
/// 7x5 is smaller than every block and tile, so every tile fill reads clamped pixels.
pub(crate) const NLM_PARITY_SIZES: [(u32, u32); 4] = [(1920, 1080), (641, 359), (96, 64), (7, 5)];

/// The most channels a pixel holds, the lane count of a [Line].
pub(crate) const MAX_CHANNELS: usize = 2;

/// One pixel's channel samples. Lanes past the frame's channel count hold 0.
pub(crate) type Line = [f32; MAX_CHANNELS];

/// The multiplier of the 64-bit linear congruential generator behind [noisy_ring].
const LCG_MULTIPLIER: u64 = 6_364_136_223_846_793_005;

/// The increment of the 64-bit linear congruential generator behind [noisy_ring].
const LCG_INCREMENT: u64 = 1_442_695_040_888_963_407;

/// The width of the uniform noise [noisy_ring] adds to its pattern.
const NOISE_AMPLITUDE: f32 = 0.1;

/// The width in pixels of each stripe in the [noisy_ring] pattern.
const STRIPE_WIDTH: u32 = 8;

/// The pixels the [noisy_ring] stripes move per frame.
const STRIPE_SPEED: u32 = 2;

/// Clamps `value` to a position between 0 and `limit - 1`.
pub(crate) fn host_clamp_coord(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let clamped = value.clamp(0, last);

    clamped as u32
}

/// Reads the pixel at `x`, `y` of slot `frame` in an interleaved ring, clamped to the frame edges.
pub(crate) fn host_read_clamped(frames: &[f32], geometry: NlmGeometry, x: i32, y: i32, frame: u32) -> Line {
    let clamped_x = host_clamp_coord(x, geometry.width) as usize;
    let clamped_y = host_clamp_coord(y, geometry.height) as usize;
    let width = geometry.width as usize;
    let height = geometry.height as usize;
    let channels = geometry.channels as usize;

    let row = frame as usize * height + clamped_y;
    let first = (row * width + clamped_x) * channels;
    let mut line = [0.0; MAX_CHANNELS];
    line[..channels].copy_from_slice(&frames[first..first + channels]);

    line
}

/// The channel-scaled sum of the squares of the first `channels` lanes of `diff`.
///
/// Luma is `d * (d * 3)` and chroma is `fma(a, a, b * b) * 1.5`, as the shader computes them.
pub(crate) fn host_scaled_distance(diff: Line, channels: u32) -> f32 {
    let [first, second] = diff;
    let scale = host_channel_scale(channels);

    if channels == 1 {
        let scaled = first * scale;
        return first.mul_add(scaled, 0.0);
    }

    let second_sq = second * second;
    let sum = first.mul_add(first, second_sq);
    sum * scale
}

/// The running sums a window or accumulate kernel adds into, laid out as the GPU buffers are.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HostAccum {
    /// The weighted pixel sum, one value per channel of every pixel.
    pub(crate) accum: Vec<f32>,
    /// The sum of the weights, one value per pixel.
    pub(crate) weight_sum: Vec<f32>,
    /// The largest weight seen, one value per pixel.
    pub(crate) max_weight: Vec<f32>,
}

/// The per-channel distance scale, 3 for luma and 1.5 for chroma.
pub(crate) fn host_channel_scale(channels: u32) -> f32 {
    match channels {
        1 => 3.0,
        _ => 1.5,
    }
}

/// The Welsch weight of a patch distance `sum` once the expected `noise_offset` is taken off.
pub(crate) fn host_welsch_weight(sum: f32, h2_inv_norm: f32, noise_offset: f32) -> f32 {
    let excess = (sum - noise_offset).max(0.0);
    let exponent = -excess * h2_inv_norm;

    exponent.exp()
}

/// A ring of `frames` noisy frames of interleaved samples between 0 and 1, the same for each `seed`.
///
/// Each frame shows diagonal stripes over a horizontal ramp, moved [STRIPE_SPEED] pixels from the
/// previous frame, with uniform noise from a linear congruential generator added on top.
pub(crate) fn noisy_ring(width: u32, height: u32, channels: u32, frames: u32, seed: u64) -> Vec<f32> {
    let samples = width as usize * height as usize * channels as usize * frames as usize;
    let mut state = seed;
    let mut ring = Vec::with_capacity(samples);

    for index in 0..samples {
        let pixel = (index / channels as usize) as u64;
        let lane = (index % channels as usize) as u32;
        let x = (pixel % width as u64) as u32;
        let row = (pixel / width as u64) as u32;
        let y = row % height;
        let frame = row / height;

        state = state.wrapping_mul(LCG_MULTIPLIER).wrapping_add(LCG_INCREMENT);
        let top_bits = (state >> 40) as f32;
        let noise = top_bits / (1 << 24) as f32 - 0.5;

        let base = pattern_value(x, y, frame, lane, width);
        let sample = base + noise * NOISE_AMPLITUDE;
        ring.push(sample);
    }

    ring
}

/// The noise-free [noisy_ring] value at one pixel lane.
fn pattern_value(x: u32, y: u32, frame: u32, lane: u32, width: u32) -> f32 {
    let diagonal = x + y + frame * STRIPE_SPEED + lane * STRIPE_WIDTH;
    let stripe = (diagonal / STRIPE_WIDTH) % 2;
    let ramp = x as f32 / width as f32;

    0.3 + 0.4 * stripe as f32 + 0.2 * ramp
}
