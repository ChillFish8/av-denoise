use super::{Line, MAX_CHANNELS, host_read_clamped};
use crate::nlmeans::gpu::NlmGeometry;

/// One bilateral launch, the frame it reads and the terms its weights use.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BilateralShape {
    /// The frame size and channel count.
    pub(crate) geometry: NlmGeometry,
    /// The ring slot read and written.
    pub(crate) frame: u32,
    /// The neighbours either side of each pixel on both axes.
    pub(crate) radius: u32,
    /// The spatial term `1 / (2 * sigma_s^2)`.
    pub(crate) inv_two_sigma_s_sq: f32,
    /// The range term `1 / (2 * sigma_r^2)`.
    pub(crate) inv_two_sigma_r_sq: f32,
}

/// The sum of the squared lane differences in the shader's order.
///
/// Chroma fuses the first square into the second, matching the shape RADV gives the sum.
fn host_range_sq(diff: Line, channels: u32) -> f32 {
    let [first, second] = diff;
    if channels == 1 {
        return first * first;
    }

    let second_sq = second * second;
    first.mul_add(first, second_sq)
}

/// The bilateral weight of a neighbour `distance_sq` pixels squared away with lane gap `range_sq`.
fn host_weight(shape: BilateralShape, distance_sq: i32, range_sq: f32) -> f32 {
    let spatial = distance_sq as f32 * shape.inv_two_sigma_s_sq;
    let exponent = range_sq.mul_add(shape.inv_two_sigma_r_sq, spatial);
    let negated = -exponent;

    negated.exp()
}

/// The bilateral filter of one pixel, with neighbours past the frame edges reading the edge pixel.
fn host_bilateral_pixel(frames: &[f32], shape: BilateralShape, x: u32, y: u32) -> Line {
    let geometry = shape.geometry;
    let channels = geometry.channels as usize;
    let radius = shape.radius as i32;
    let center = host_read_clamped(frames, geometry, x as i32, y as i32, shape.frame);

    let mut weight_sum = 0.0_f32;
    let mut weighted_sum = [0.0_f32; MAX_CHANNELS];
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let neighbour_x = x as i32 + dx;
            let neighbour_y = y as i32 + dy;
            let neighbour = host_read_clamped(frames, geometry, neighbour_x, neighbour_y, shape.frame);

            let mut diff = [0.0_f32; MAX_CHANNELS];
            for lane in 0..channels {
                diff[lane] = neighbour[lane] - center[lane];
            }

            let range_sq = host_range_sq(diff, geometry.channels);
            let distance_sq = dx * dx + dy * dy;
            let weight = host_weight(shape, distance_sq, range_sq);

            for lane in 0..channels {
                weighted_sum[lane] = neighbour[lane].mul_add(weight, weighted_sum[lane]);
            }
            weight_sum += weight;
        }
    }

    let inv_weight_sum = 1.0 / weight_sum;
    let mut filtered = [0.0_f32; MAX_CHANNELS];
    for lane in 0..channels {
        filtered[lane] = weighted_sum[lane] * inv_weight_sum;
    }

    filtered
}

/// The bilateral filter of slot `shape.frame` of `frames`, one frame of interleaved samples.
///
/// The taps run row by row, left to right, as the kernel's do. The host `exp` and `1 / x` round
/// differently from the GPU's, so the result only matches within a bound.
pub(crate) fn host_bilateral(frames: &[f32], shape: BilateralShape) -> Vec<f32> {
    let geometry = shape.geometry;
    let channels = geometry.channels as usize;
    let mut output = Vec::with_capacity(geometry.frame_words() as usize);

    for y in 0..geometry.height {
        for x in 0..geometry.width {
            let filtered = host_bilateral_pixel(frames, shape, x, y);
            output.extend_from_slice(&filtered[..channels]);
        }
    }

    output
}
