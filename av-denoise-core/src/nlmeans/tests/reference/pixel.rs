use super::{HostAccum, Line, host_clamp_coord, host_read_clamped, host_scaled_distance};
use crate::nlmeans::gpu::NlmGeometry;

/// The forward and backward distances of one pair launch.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PairDistances {
    /// The distance to each pixel's forward neighbour.
    pub(crate) forward: Vec<f32>,
    /// The distance to each pixel's backward neighbour.
    pub(crate) backward: Vec<f32>,
}

/// The channel-scaled squared distance between two pixels.
fn scaled_distance(centre: Line, neighbour: Line, channels: u32) -> f32 {
    let first = centre[0] - neighbour[0];
    let second = centre[1] - neighbour[1];

    host_scaled_distance([first, second], channels)
}

/// The distance of every pixel of slot `frame_t` to its neighbour at `offset` in the same slot.
pub(crate) fn host_distance(
    frames: &[f32],
    geometry: NlmGeometry,
    frame_t: u32,
    offset: (i32, i32),
) -> Vec<f32> {
    let (q_x, q_y) = offset;
    let mut dist = Vec::with_capacity(geometry.pixels() as usize);

    for y in 0..geometry.height as i32 {
        for x in 0..geometry.width as i32 {
            let centre = host_read_clamped(frames, geometry, x, y, frame_t);
            let neighbour = host_read_clamped(frames, geometry, x + q_x, y + q_y, frame_t);
            let distance = scaled_distance(centre, neighbour, geometry.channels);
            dist.push(distance);
        }
    }

    dist
}

/// The forward and backward distances of every pixel to its neighbours at `offset`.
///
/// The forward distance compares slot `frame_t` with slot `frame_fwd` at the pixel plus the
/// offset, and the backward one compares slot `frame_bwd` with slot `frame_t` there.
pub(crate) fn host_distance_pair(
    frames: &[f32],
    geometry: NlmGeometry,
    frame_t: u32,
    frame_fwd: u32,
    frame_bwd: u32,
    offset: (i32, i32),
) -> PairDistances {
    let (q_x, q_y) = offset;
    let pixels = geometry.pixels() as usize;
    let mut forward = Vec::with_capacity(pixels);
    let mut backward = Vec::with_capacity(pixels);

    for y in 0..geometry.height as i32 {
        for x in 0..geometry.width as i32 {
            let neighbour_x = x + q_x;
            let neighbour_y = y + q_y;

            let fwd_centre = host_read_clamped(frames, geometry, x, y, frame_t);
            let fwd_neighbour = host_read_clamped(frames, geometry, neighbour_x, neighbour_y, frame_fwd);
            let fwd_distance = scaled_distance(fwd_centre, fwd_neighbour, geometry.channels);
            forward.push(fwd_distance);

            let bwd_centre = host_read_clamped(frames, geometry, x, y, frame_bwd);
            let bwd_neighbour = host_read_clamped(frames, geometry, neighbour_x, neighbour_y, frame_t);
            let bwd_distance = scaled_distance(bwd_centre, bwd_neighbour, geometry.channels);
            backward.push(bwd_distance);
        }
    }

    PairDistances { forward, backward }
}

/// Adds every pixel's neighbours at `offset` and minus `offset` in slot `frame` into `sums`.
///
/// The forward weight is the pixel's own, and the backward one is read at the backward neighbour,
/// clamped to the frame. Each lane adds the forward then the backward product, each fused.
pub(crate) fn host_accumulate(
    input: &[f32],
    geometry: NlmGeometry,
    weights: &[f32],
    sums: &mut HostAccum,
    frame: u32,
    offset: (i32, i32),
) {
    let (q_x, q_y) = offset;
    let width = geometry.width;
    let channels = geometry.channels as usize;

    for y in 0..geometry.height as i32 {
        for x in 0..width as i32 {
            let pixel = (y as u32 * width + x as u32) as usize;
            let weight_fwd = weights[pixel];

            let bwd_x = host_clamp_coord(x - q_x, width);
            let bwd_y = host_clamp_coord(y - q_y, geometry.height);
            let bwd_pixel = (bwd_y * width + bwd_x) as usize;
            let weight_bwd = weights[bwd_pixel];

            let fwd_line = host_read_clamped(input, geometry, x + q_x, y + q_y, frame);
            let bwd_line = host_read_clamped(input, geometry, x - q_x, y - q_y, frame);

            let pair_max = weight_fwd.max(weight_bwd);
            sums.max_weight[pixel] = pair_max.max(sums.max_weight[pixel]);

            for lane in 0..channels {
                let word = pixel * channels + lane;
                let with_fwd = fwd_line[lane].mul_add(weight_fwd, sums.accum[word]);
                sums.accum[word] = bwd_line[lane].mul_add(weight_bwd, with_fwd);
            }

            let pair_sum = weight_fwd + weight_bwd;
            sums.weight_sum[pixel] += pair_sum;
        }
    }
}

/// The denoised frame from the running sums in `sums` and slot `centre_frame` of `input`.
///
/// Each value is `(original * self_weight + accum) / (self_weight + weight_sum)`, where
/// `self_weight` is `wref * max_weight`. A denominator of at most `1e-30` keeps the original.
pub(crate) fn host_finish(
    input: &[f32],
    geometry: NlmGeometry,
    sums: &HostAccum,
    centre_frame: u32,
    wref: f32,
) -> Vec<f32> {
    let channels = geometry.channels as usize;
    let frame_words = geometry.frame_words() as usize;
    let frame_start = centre_frame as usize * frame_words;
    let mut output = Vec::with_capacity(frame_words);

    for pixel in 0..geometry.pixels() as usize {
        let self_weight = wref * sums.max_weight[pixel];
        let denominator = self_weight + sums.weight_sum[pixel];
        let inv_denominator = 1.0 / denominator;

        for lane in 0..channels {
            let word = pixel * channels + lane;
            let original = input[frame_start + word];
            if denominator > 1e-30 {
                let weighted = original.mul_add(self_weight, sums.accum[word]);
                let value = weighted * inv_denominator;
                output.push(value);
            } else {
                output.push(original);
            }
        }
    }

    output
}
