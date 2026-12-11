use super::{MAX_CHANNELS, host_read_clamped, host_scaled_distance, host_welsch_weight};
use crate::nlmeans::gpu::NlmGeometry;

/// The frames, table and settings of one single window.
#[derive(Clone, Copy)]
pub(crate) struct HostWindow<'a> {
    /// The ring the weighed pixels come from.
    pub input: &'a [f32],
    /// The ring the distances are read from, or `None` to read them from `input`.
    pub reference: Option<&'a [f32]>,
    /// The size and channels of each frame.
    pub geometry: NlmGeometry,
    /// The patch radius.
    pub patch_radius: u32,
    /// The search radius.
    pub search_radius: u32,
    /// The ring slot of the frame weighed against itself.
    pub frame_t: u32,
    /// The strength.
    pub h2_inv_norm: f32,
    /// One noise floor offset per window offset, row-major over the window.
    pub offsets: &'a [f32],
}

/// The running sums a window adds into.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HostAccum {
    /// The weighted pixel sum, one word per channel of every pixel.
    pub accum: Vec<f32>,
    /// The sum of the weights, one word per pixel.
    pub weight_sum: Vec<f32>,
    /// The largest weight seen, one word per pixel.
    pub max_weight: Vec<f32>,
}

/// The single window over `window`'s frame, added into `start`.
///
/// Each pixel walks the window row-major and skips the zero offset. Its patch distance sums the
/// scaled squared distances row by row, so it follows the direct candidates' order. Each weighed
/// lane fuses into its running sum, which is added to `start` at the end.
pub(crate) fn host_window_single(window: &HostWindow, start: &HostAccum) -> HostAccum {
    let geometry = window.geometry;
    let channels = geometry.channels as usize;
    let mut result = start.clone();

    for y in 0..geometry.height {
        for x in 0..geometry.width {
            let pixel = (y * geometry.width + x) as usize;
            let sums = pixel_sums(window, x as i32, y as i32);

            for lane in 0..channels {
                let word = pixel * channels + lane;
                result.accum[word] += sums.accum[lane];
            }

            result.weight_sum[pixel] += sums.weight_sum;
            result.max_weight[pixel] = result.max_weight[pixel].max(sums.max_weight);
        }
    }

    result
}

/// One pixel's sums over its window.
struct PixelSums {
    /// The weighted neighbour sum, one lane per channel.
    accum: [f32; MAX_CHANNELS],
    /// The sum of the weights.
    weight_sum: f32,
    /// The largest weight.
    max_weight: f32,
}

fn pixel_sums(window: &HostWindow, x: i32, y: i32) -> PixelSums {
    let geometry = window.geometry;
    let channels = geometry.channels as usize;
    let reach = window.search_radius as i32;
    let side = 2 * window.search_radius + 1;
    let mut sums = PixelSums {
        accum: [0.0; MAX_CHANNELS],
        weight_sum: 0.0,
        max_weight: 0.0,
    };

    for q_y in -reach..=reach {
        for q_x in -reach..=reach {
            if (q_x == 0) & (q_y == 0) {
                continue;
            }

            let lut_row = (q_y + reach) as u32;
            let lut_column = (q_x + reach) as u32;
            let lut_index = (lut_row * side + lut_column) as usize;
            let distance = patch_distance(window, x, y, q_x, q_y);
            let offset = window.offsets[lut_index];
            let weight = host_welsch_weight(distance, window.h2_inv_norm, offset);

            let neighbour = host_read_clamped(window.input, geometry, x + q_x, y + q_y, window.frame_t);
            let lanes = sums.accum.iter_mut().zip(neighbour).take(channels);
            for (sum, sample) in lanes {
                *sum = sample.mul_add(weight, *sum);
            }

            sums.weight_sum += weight;
            sums.max_weight = sums.max_weight.max(weight);
        }
    }

    sums
}

/// The patch distance between the pixel at `x`, `y` and its neighbour `q_x`, `q_y` away.
fn patch_distance(window: &HostWindow, x: i32, y: i32, q_x: i32, q_y: i32) -> f32 {
    let geometry = window.geometry;
    let frames = window.reference.unwrap_or(window.input);
    let radius = window.patch_radius as i32;
    let mut sum = 0.0_f32;

    for offset_y in -radius..=radius {
        for offset_x in -radius..=radius {
            let centre_x = x + offset_x;
            let centre_y = y + offset_y;
            let centre = host_read_clamped(frames, geometry, centre_x, centre_y, window.frame_t);
            let source_x = centre_x + q_x;
            let source_y = centre_y + q_y;
            let source = host_read_clamped(frames, geometry, source_x, source_y, window.frame_t);
            let diff = [centre[0] - source[0], centre[1] - source[1]];

            sum += host_scaled_distance(diff, geometry.channels);
        }
    }

    sum
}
