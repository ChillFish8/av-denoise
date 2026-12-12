use super::{HostAccum, host_clamp_coord, host_read_clamped, host_welsch_weight};
use crate::nlmeans::NlmGeometry;
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_NOISE_OFFSET};

/// A plane of one value per pixel and the patch radius its box sums span.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxShape {
    /// The plane width in pixels.
    pub(crate) width: u32,
    /// The plane height in pixels.
    pub(crate) height: u32,
    /// The pixels each sum reaches either side of its centre.
    pub(crate) patch_radius: u32,
}

impl BoxShape {
    fn taps(&self) -> i32 {
        2 * self.patch_radius as i32 + 1
    }

    fn value(&self, plane: &[f32], x: i32, y: i32) -> f32 {
        let clamped_x = host_clamp_coord(x, self.width) as usize;
        let clamped_y = host_clamp_coord(y, self.height) as usize;

        plane[clamped_y * self.width as usize + clamped_x]
    }

    /// Sums the column of `plane` around `x`, `y` top to bottom, each row clamped to the edges.
    pub(crate) fn column_sum(&self, plane: &[f32], x: i32, y: i32) -> f32 {
        let radius = self.patch_radius as i32;
        let mut sum = 0.0_f32;
        for tap in 0..self.taps() {
            sum += self.value(plane, x, y - radius + tap);
        }

        sum
    }
}

/// The motion confidence of a paired launch, one grid per neighbour.
pub(crate) struct ConfidenceGrid {
    /// The forward neighbour's confidence, one word per block.
    pub(crate) forward: Vec<f32>,
    /// The backward neighbour's confidence, one word per block.
    pub(crate) backward: Vec<f32>,
    /// The pixels between neighbouring blocks.
    pub(crate) step: u32,
    /// The blocks across the frame.
    pub(crate) blocks_x: u32,
    /// The blocks down the frame.
    pub(crate) blocks_y: u32,
}

impl ConfidenceGrid {
    /// The block holding the pixel at `x`, `y`, with pixels past the last block reading it.
    fn block(&self, x: u32, y: u32) -> usize {
        let column = (x / self.step).min(self.blocks_x - 1);
        let row = (y / self.step).min(self.blocks_y - 1);

        (row * self.blocks_x + column) as usize
    }
}

/// One paired vertical weight launch over a frame ring.
pub(crate) struct PairLaunch<'a> {
    /// The frame and its channel count.
    pub(crate) geometry: NlmGeometry,
    /// The rows each column sum spans either side of its pixel.
    pub(crate) patch_radius: u32,
    /// The forward neighbours' row sums.
    pub(crate) hsum_fwd: &'a [f32],
    /// The backward neighbours' row sums.
    pub(crate) hsum_bwd: &'a [f32],
    /// The frame ring both neighbours read.
    pub(crate) ring: &'a [f32],
    /// The running sums before the launch.
    pub(crate) start: &'a HostAccum,
    /// The confidence grid, when confidence is on.
    pub(crate) confidence: Option<&'a ConfidenceGrid>,
    /// The derived buffer words.
    pub(crate) noise: &'a [f32],
    /// The ring slots of the forward and backward neighbours.
    pub(crate) frames: (u32, u32),
    /// The search offset.
    pub(crate) offset: (i32, i32),
}

/// Sums `2 * patch_radius + 1` values of each row around every pixel, left to right.
///
/// Columns past the frame edges read the edge pixel.
pub(crate) fn host_horizontal_sum(plane: &[f32], shape: BoxShape) -> Vec<f32> {
    let radius = shape.patch_radius as i32;
    let mut sums = Vec::with_capacity(plane.len());

    for y in 0..shape.height as i32 {
        for x in 0..shape.width as i32 {
            let mut sum = 0.0_f32;
            for tap in 0..shape.taps() {
                sum += shape.value(plane, x - radius + tap, y);
            }

            sums.push(sum);
        }
    }

    sums
}

/// Sums `2 * patch_radius + 1` values of each column around every pixel, top to bottom.
///
/// Rows past the frame edges read the edge pixel.
pub(crate) fn host_vertical_sum(plane: &[f32], shape: BoxShape) -> Vec<f32> {
    let mut sums = Vec::with_capacity(plane.len());

    for y in 0..shape.height as i32 {
        for x in 0..shape.width as i32 {
            let sum = shape.column_sum(plane, x, y);
            sums.push(sum);
        }
    }

    sums
}

/// The Welsch weight of every [host_vertical_sum] once `noise_offset` is taken off.
pub(crate) fn host_vertical_weight(
    plane: &[f32],
    shape: BoxShape,
    h2_inv_norm: f32,
    noise_offset: f32,
) -> Vec<f32> {
    let sums = host_vertical_sum(plane, shape);

    sums.iter()
        .map(|&sum| host_welsch_weight(sum, h2_inv_norm, noise_offset))
        .collect()
}

/// Weighs each pixel's forward and backward neighbours by their column sums and adds them into the
/// running sums.
///
/// The backward column sits at the pixel minus the offset. Confidence scales both weights by the
/// pixel's block, and then the weight sum adds the forward weight before the backward one.
pub(crate) fn host_vweight_pair_accumulate(launch: &PairLaunch) -> HostAccum {
    let geometry = launch.geometry;
    let shape = BoxShape {
        width: geometry.width,
        height: geometry.height,
        patch_radius: launch.patch_radius,
    };
    let h2_inv_norm = launch.noise[DERIVED_H2_INV_NORM as usize];
    let noise_offset = launch.noise[DERIVED_NOISE_OFFSET as usize];
    let (frame_fwd, frame_bwd) = launch.frames;
    let (q_x, q_y) = launch.offset;
    let channels = geometry.channels as usize;
    let mut sums = launch.start.clone();

    for y in 0..geometry.height as i32 {
        for x in 0..geometry.width as i32 {
            let sum_fwd = shape.column_sum(launch.hsum_fwd, x, y);
            let sum_bwd = shape.column_sum(launch.hsum_bwd, x - q_x, y - q_y);
            let mut weight_fwd = host_welsch_weight(sum_fwd, h2_inv_norm, noise_offset);
            let mut weight_bwd = host_welsch_weight(sum_bwd, h2_inv_norm, noise_offset);
            if let Some(grid) = launch.confidence {
                let block = grid.block(x as u32, y as u32);
                let scale_fwd = grid.forward[block].max(0.0);
                let scale_bwd = grid.backward[block].max(0.0);
                weight_fwd *= scale_fwd;
                weight_bwd *= scale_bwd;
            }

            let fwd_pixel = host_read_clamped(launch.ring, geometry, x + q_x, y + q_y, frame_fwd);
            let bwd_pixel = host_read_clamped(launch.ring, geometry, x - q_x, y - q_y, frame_bwd);
            let pixel = y as usize * geometry.width as usize + x as usize;
            for lane in 0..channels {
                let word = pixel * channels + lane;
                let fwd_sum = fwd_pixel[lane].mul_add(weight_fwd, sums.accum[word]);
                sums.accum[word] = bwd_pixel[lane].mul_add(weight_bwd, fwd_sum);
            }

            let current_sum = sums.weight_sum[pixel];
            sums.weight_sum[pixel] = match launch.confidence {
                Some(_) => (current_sum + weight_fwd) + weight_bwd,
                None => current_sum + (weight_fwd + weight_bwd),
            };

            let pair_max = weight_fwd.max(weight_bwd);
            sums.max_weight[pixel] = pair_max.max(sums.max_weight[pixel]);
        }
    }

    sums
}
