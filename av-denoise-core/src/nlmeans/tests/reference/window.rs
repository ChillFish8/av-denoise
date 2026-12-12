use super::{MAX_CHANNELS, host_read_clamped, host_scaled_distance, host_welsch_weight};
use crate::nlmeans::NlmGeometry;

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

            for (lane, &accum) in sums.accum.iter().enumerate().take(channels) {
                let word = pixel * channels + lane;
                result.accum[word] += accum;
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

/// The motion confidence of a forward and backward neighbour for [host_window_pair].
#[derive(Clone, Copy)]
pub(crate) struct HostConfidence<'a> {
    /// The forward neighbour's confidence, one word per motion block.
    pub forward: &'a [f32],
    /// The backward neighbour's confidence, one word per motion block.
    pub backward: &'a [f32],
    /// The pixels between neighbouring motion blocks.
    pub step: u32,
    /// The motion blocks across the frame.
    pub blocks_x: u32,
    /// The motion blocks down the frame.
    pub blocks_y: u32,
}

/// The frames, confidence and settings of one pair window.
#[derive(Clone, Copy)]
pub(crate) struct HostWindowPair<'a> {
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
    /// The ring slot of the centre frame.
    pub frame_t: u32,
    /// The ring slot of the forward neighbour.
    pub frame_fwd: u32,
    /// The ring slot of the backward neighbour.
    pub frame_bwd: u32,
    /// The strength.
    pub h2_inv_norm: f32,
    /// The noise floor offset.
    pub noise_offset: f32,
    /// The motion confidence of the pair, or `None` when disabled.
    pub confidence: Option<HostConfidence<'a>>,
}

/// The pair window over `window`'s neighbour frames, added into `start`.
///
/// Each pixel walks the whole search window row-major, including the zero offset. Its forward and
/// backward patch distances sum scaled squared distances row by row, matching the direct
/// candidates' order. Each weighed neighbour lane fuses into its running sum, which is added to
/// `start` at the end.
pub(crate) fn host_window_pair(window: &HostWindowPair, start: &HostAccum) -> HostAccum {
    let geometry = window.geometry;
    let channels = geometry.channels as usize;
    let mut result = start.clone();

    for y in 0..geometry.height {
        for x in 0..geometry.width {
            let pixel = (y * geometry.width + x) as usize;
            let sums = pair_pixel_sums(window, x, y);

            for (lane, &accum) in sums.accum.iter().enumerate().take(channels) {
                let word = pixel * channels + lane;
                result.accum[word] += accum;
            }

            result.weight_sum[pixel] += sums.weight_sum;
            result.max_weight[pixel] = result.max_weight[pixel].max(sums.max_weight);
        }
    }

    result
}

fn pair_pixel_sums(window: &HostWindowPair, x: u32, y: u32) -> PixelSums {
    let geometry = window.geometry;
    let channels = geometry.channels as usize;
    let reach = window.search_radius as i32;
    let mut sums = PixelSums {
        accum: [0.0; MAX_CHANNELS],
        weight_sum: 0.0,
        max_weight: 0.0,
    };

    for q_y in -reach..=reach {
        for q_x in -reach..=reach {
            let fwd_distance = pair_patch_distance(window, x as i32, y as i32, q_x, q_y, window.frame_fwd);
            let bwd_distance = pair_patch_distance(window, x as i32, y as i32, -q_x, -q_y, window.frame_bwd);
            let mut weight_fwd = host_welsch_weight(fwd_distance, window.h2_inv_norm, window.noise_offset);
            let mut weight_bwd = host_welsch_weight(bwd_distance, window.h2_inv_norm, window.noise_offset);

            if let Some(confidence) = window.confidence {
                let block_col = (x / confidence.step).min(confidence.blocks_x - 1);
                let block_row = (y / confidence.step).min(confidence.blocks_y - 1);
                let block_index = (block_row * confidence.blocks_x + block_col) as usize;
                let scale_fwd = confidence.forward[block_index].max(0.0);
                let scale_bwd = confidence.backward[block_index].max(0.0);
                weight_fwd *= scale_fwd;
                weight_bwd *= scale_bwd;
            }

            let fwd_x = x as i32 + q_x;
            let fwd_y = y as i32 + q_y;
            let bwd_x = x as i32 - q_x;
            let bwd_y = y as i32 - q_y;
            let fwd_pixel = host_read_clamped(window.input, geometry, fwd_x, fwd_y, window.frame_fwd);
            let bwd_pixel = host_read_clamped(window.input, geometry, bwd_x, bwd_y, window.frame_bwd);

            for lane in 0..channels {
                let after_fwd = fwd_pixel[lane].mul_add(weight_fwd, sums.accum[lane]);
                sums.accum[lane] = bwd_pixel[lane].mul_add(weight_bwd, after_fwd);
            }

            let pair_weight = weight_fwd + weight_bwd;
            sums.weight_sum += pair_weight;
            let pair_max = weight_fwd.max(weight_bwd);
            sums.max_weight = sums.max_weight.max(pair_max);
        }
    }

    sums
}

/// The patch distance between pixel `x`, `y` in `frame_t` and its neighbour `q_x`, `q_y` away in
/// `frame_q`.
fn pair_patch_distance(window: &HostWindowPair, x: i32, y: i32, q_x: i32, q_y: i32, frame_q: u32) -> f32 {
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
            let source = host_read_clamped(frames, geometry, source_x, source_y, frame_q);
            let diff = [centre[0] - source[0], centre[1] - source[1]];

            sum += host_scaled_distance(diff, geometry.channels);
        }
    }

    sum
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
