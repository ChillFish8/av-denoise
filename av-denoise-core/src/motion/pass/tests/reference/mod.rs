mod refine;
mod search;
mod stats;

pub(crate) use self::refine::{host_recalculate, host_subpixel, host_unrelated_energy};
pub(crate) use self::search::{HostStarts, host_level_search};
pub(crate) use self::stats::{host_level3_stats, host_quick_noise};
use crate::motion::pass::guide::gaussian_weights;
use crate::motion::pass::params::{COARSE_SCALE, PassParams};

const NO_MATCH_COST: f32 = f32::MAX;
const MIN_NOISE_ENERGY: f32 = 1.0e-12;
const COARSE_V_SHARE: f32 = 0.2;
const COARSE_AREA_SHARE: f32 = 0.05;
const LK_WIDE: u32 = 32;
const LK_NARROW: u32 = 16;
const MAX_RHO: f32 = 0.95;

/// The cost the kernel holds before it scores a candidate.
const NO_COST: f32 = 1.0e30;

/// A plane of samples in row order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Plane {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<f32>,
}

impl Plane {
    pub(crate) fn new(width: u32, height: u32, samples: Vec<f32>) -> Self {
        assert_eq!(samples.len(), (width * height) as usize);

        Self {
            width,
            height,
            samples,
        }
    }

    /// The sample at `(x, y)`, clamped to the plane.
    pub(crate) fn at(&self, x: i32, y: i32) -> f32 {
        let clamped_x = x.clamp(0, self.width as i32 - 1) as u32;
        let clamped_y = y.clamp(0, self.height as i32 - 1) as u32;

        self.samples[(clamped_y * self.width + clamped_x) as usize]
    }
}

/// Whole-pixel vectors per block, as `[dx, dy]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VectorField {
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub vectors: Vec<[i32; 2]>,
}

impl VectorField {
    /// Reads interleaved `dx, dy` words, one pair per block.
    pub(crate) fn from_words(blocks_x: u32, blocks_y: u32, words: &[i32]) -> Self {
        let blocks = (blocks_x * blocks_y) as usize;
        let (pairs, _) = words[..blocks * 2].as_chunks::<2>();
        let vectors = pairs.to_vec();

        Self {
            blocks_x,
            blocks_y,
            vectors,
        }
    }

    /// The vector of block `(block_x, block_y)`, clamped to the grid.
    pub(crate) fn at(&self, block_x: i32, block_y: i32) -> [i32; 2] {
        let clamped_x = block_x.clamp(0, self.blocks_x as i32 - 1) as u32;
        let clamped_y = block_y.clamp(0, self.blocks_y as i32 - 1) as u32;

        self.vectors[(clamped_y * self.blocks_x + clamped_x) as usize]
    }
}

/// A camera model as `m00, m01, m10, m11, tx, ty`, mapping a centre frame point to the neighbour.
pub(crate) type Affine = [f32; 6];

pub(crate) const IDENTITY: Affine = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// A camera model that moves every point by `(shift_x, shift_y)`.
pub(crate) fn translation(shift_x: f32, shift_y: f32) -> Affine {
    [1.0, 0.0, 0.0, 1.0, shift_x, shift_y]
}

/// Blurs `plane` with a Gaussian of `blur`, as the guide kernels do.
pub(crate) fn host_blur(plane: &Plane, blur: f32) -> Plane {
    let weights = gaussian_weights(blur);
    let radius = (weights.len() / 2) as i32;

    let mut rows = Vec::with_capacity(plane.samples.len());
    for y in 0..plane.height as i32 {
        for x in 0..plane.width as i32 {
            let mut total = 0.0f32;
            for (tap, weight) in weights.iter().enumerate() {
                let tap_x = x + tap as i32 - radius;
                total += weight * plane.at(tap_x, y);
            }

            rows.push(total);
        }
    }

    let rows = Plane::new(plane.width, plane.height, rows);

    let mut blurred = Vec::with_capacity(plane.samples.len());
    for y in 0..plane.height as i32 {
        for x in 0..plane.width as i32 {
            let mut total = 0.0f32;
            for (tap, weight) in weights.iter().enumerate() {
                let tap_y = y + tap as i32 - radius;
                total += weight * rows.at(x, tap_y);
            }

            blurred.push(total);
        }
    }

    Plane::new(plane.width, plane.height, blurred)
}

/// Averages each [COARSE_SCALE] square of `plane`, as the downsample kernel does.
pub(crate) fn host_downsample(plane: &Plane) -> Plane {
    let scale = COARSE_SCALE as i32;
    let width = plane.width.div_ceil(COARSE_SCALE);
    let height = plane.height.div_ceil(COARSE_SCALE);
    let inverse_area = 1.0f32 / (scale * scale) as f32;

    let mut samples = Vec::with_capacity((width * height) as usize);
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let mut total = 0.0f32;
            for row in 0..scale {
                for column in 0..scale {
                    total += plane.at(x * scale + column, y * scale + row);
                }
            }

            samples.push(total * inverse_area);
        }
    }

    Plane::new(width, height, samples)
}

/// The camera motion at a point, rounded and capped to the plane.
fn camera_vector(camera: &Affine, centre_x: f32, centre_y: f32, plane: &Plane) -> [i32; 2] {
    scaled_camera_vector(camera, centre_x, centre_y, plane, 1)
}

/// The camera motion at a point of a plane `scale` times coarser than the frame, in the plane's
/// pixels, rounded and capped to the plane.
fn scaled_camera_vector(
    camera: &Affine,
    centre_x: f32,
    centre_y: f32,
    plane: &Plane,
    scale: u32,
) -> [i32; 2] {
    let frame_x = centre_x * scale as f32;
    let frame_y = centre_y * scale as f32;
    let mapped_x = camera[0] * frame_x + camera[1] * frame_y + camera[4];
    let mapped_y = camera[2] * frame_x + camera[3] * frame_y + camera[5];
    let inverse_scale = 1.0 / scale as f32;
    let level_dx = (mapped_x - frame_x) * inverse_scale;
    let level_dy = (mapped_y - frame_y) * inverse_scale;
    let limit_x = plane.width as f32;
    let limit_y = plane.height as f32;
    let capped_dx = level_dx.clamp(-limit_x, limit_x);
    let capped_dy = level_dy.clamp(-limit_y, limit_y);
    let rounded_dx = (capped_dx + 0.5).floor();
    let rounded_dy = (capped_dy + 0.5).floor();

    [rounded_dx as i32, rounded_dy as i32]
}

/// The `block` square of `plane` at `origin` in row order, clamped to the plane.
fn block_samples(plane: &Plane, origin: (i32, i32), block: u32) -> Vec<f32> {
    let mut samples = Vec::with_capacity((block * block) as usize);
    for pixel_y in 0..block as i32 {
        for pixel_x in 0..block as i32 {
            let sample = plane.at(origin.0 + pixel_x, origin.1 + pixel_y);
            samples.push(sample);
        }
    }

    samples
}

/// The penalty per pixel of distance from the predictor, as the search kernels weigh it.
fn deviation_weight(samples: &[f32], v: f32, area: f32, params: &PassParams) -> f32 {
    deviation_weight_scaled(samples, samples.len() as f32, 1.0, v, area, params)
}

/// The penalty per pixel of distance from the predictor, with optional stride-2 energy scaling.
fn deviation_weight_scaled(
    samples: &[f32],
    block_pixels: f32,
    energy_scale: f32,
    v: f32,
    area: f32,
    params: &PassParams,
) -> f32 {
    let sample_pixels = samples.len() as f32;
    let inverse_pixels = 1.0f32 / sample_pixels;

    let mut total = 0.0f32;
    for sample in samples {
        total += sample;
    }

    let mean = total * inverse_pixels;
    let mut raw_energy = 0.0f32;
    for sample in samples {
        let deviation = sample - mean;
        raw_energy = deviation.mul_add(deviation, raw_energy);
    }

    let energy = raw_energy * energy_scale;
    let noise_energy = (v * block_pixels).max(MIN_NOISE_ENERGY);
    let ratio = energy / noise_energy;
    let raw_lambda = params.lambda_flat / (1.0 + ratio / params.ratio_knee);
    let lambda = raw_lambda.max(params.lambda_min);
    let spread = (8.0 * block_pixels * area).sqrt();

    lambda * v * spread
}

/// The SSD between `samples` and the `neighbour` block at `origin` moved by `vector`.
///
/// Each square fuses onto the sum in row order with one rounding, as the shaders' Fma does.
fn candidate_ssd(
    neighbour: &Plane,
    samples: &[f32],
    origin: (i32, i32),
    vector: [i32; 2],
    block: u32,
) -> f32 {
    let mut ssd = 0.0f32;
    for pixel_y in 0..block as i32 {
        for pixel_x in 0..block as i32 {
            let moved_x = origin.0 + vector[0] + pixel_x;
            let moved_y = origin.1 + vector[1] + pixel_y;
            let moved = neighbour.at(moved_x, moved_y);
            let index = (pixel_y * block as i32 + pixel_x) as usize;
            let difference = moved - samples[index];
            ssd = difference.mul_add(difference, ssd);
        }
    }

    ssd
}
