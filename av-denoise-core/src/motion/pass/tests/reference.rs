use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::gaussian_weights;
use crate::motion::pass::kernels::{MIN_NOISE_ENERGY, NO_MATCH_COST};
use crate::motion::pass::params::{LevelSpec, PassParams};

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

/// The per-component median of the 3x3 parent neighbourhood, clamped to the grid.
fn neighbour_median(parent: &VectorField, block_x: i32, block_y: i32) -> [i32; 2] {
    let mut values_x = Vec::with_capacity(9);
    let mut values_y = Vec::with_capacity(9);
    for offset_y in -1..=1 {
        for offset_x in -1..=1 {
            let vector = parent.at(block_x + offset_x, block_y + offset_y);
            values_x.push(vector[0]);
            values_y.push(vector[1]);
        }
    }

    values_x.sort_unstable();
    values_y.sort_unstable();

    [values_x[4], values_y[4]]
}

/// The camera motion at a point, rounded and capped to the plane.
fn camera_vector(camera: &Affine, centre_x: f32, centre_y: f32, plane: &Plane) -> [i32; 2] {
    let mapped_x = camera[0] * centre_x + camera[1] * centre_y + camera[4];
    let mapped_y = camera[2] * centre_x + camera[3] * centre_y + camera[5];
    let level_dx = mapped_x - centre_x;
    let level_dy = mapped_y - centre_y;
    let limit_x = plane.width as f32;
    let limit_y = plane.height as f32;
    let capped_dx = level_dx.clamp(-limit_x, limit_x);
    let capped_dy = level_dy.clamp(-limit_y, limit_y);
    let rounded_dx = (capped_dx + 0.5).floor();
    let rounded_dy = (capped_dy + 0.5).floor();

    [rounded_dx as i32, rounded_dy as i32]
}

/// The cost the kernel holds before it scores a candidate.
const NO_COST: f32 = 1.0e30;

/// The best candidate so far, compared on cost, then deviation, then search order.
///
/// `vector` is `None` until a candidate beats the starting cost.
#[derive(Debug, Clone, Copy)]
struct Best {
    cost: f32,
    deviation: u32,
    ssd: f32,
    vector: Option<[i32; 2]>,
}

/// The host twin of the level search kernel.
///
/// `centre` and `neighbour` are the level's guides. It returns each block's vector and the SSD of
/// each winner.
#[expect(
    clippy::too_many_arguments,
    reason = "the reference takes every input the kernel binds"
)]
pub(crate) fn host_level_search(
    centre: &Plane,
    neighbour: &Plane,
    parent: Option<&VectorField>,
    camera: &Affine,
    v: f32,
    area: f32,
    level: &LevelSpec,
    params: &PassParams,
) -> (VectorField, Vec<f32>) {
    let block = level.block;
    let step = level.step;
    let radius = level.radius as i32;
    let grid = PassGrid::for_level(centre.width, centre.height, level);
    let block_pixels = (block * block) as f32;
    let inverse_pixels = 1.0f32 / block_pixels;
    let side = 2 * radius + 1;

    let blocks = grid.blocks() as usize;
    let mut vectors = Vec::with_capacity(blocks);
    let mut costs = Vec::with_capacity(blocks);
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            let (origin_x, origin_y) = grid.block_origin(block_x, block_y);

            let mut samples = Vec::with_capacity((block * block) as usize);
            for pixel_y in 0..block as i32 {
                for pixel_x in 0..block as i32 {
                    let sample = centre.at(origin_x + pixel_x, origin_y + pixel_y);
                    samples.push(sample);
                }
            }

            let mut total = 0.0f32;
            for sample in &samples {
                total += sample;
            }

            let mean = total * inverse_pixels;
            let mut energy = 0.0f32;
            for sample in &samples {
                let deviation = sample - mean;
                energy += deviation * deviation;
            }

            let noise_energy = (v * block_pixels).max(MIN_NOISE_ENERGY);
            let ratio = energy / noise_energy;
            let raw_lambda = params.lambda_flat / (1.0 + ratio / params.ratio_knee);
            let lambda = raw_lambda.max(params.lambda_min);
            let spread = (8.0 * block_pixels * area).sqrt();
            let weight = lambda * v * spread;

            let centre_x = (block_x * step + step / 2) as f32;
            let centre_y = (block_y * step + step / 2) as f32;
            let camera_start = camera_vector(camera, centre_x, centre_y, centre);

            let (starts, predictor) = match parent {
                None => (vec![camera_start, [0, 0]], camera_start),
                Some(parent) => {
                    let parent_x = (block_x / 2) as i32;
                    let parent_y = (block_y / 2) as i32;
                    let own = parent.at(parent_x, parent_y);
                    let median = neighbour_median(parent, parent_x, parent_y);
                    let starts = vec![own, median, [0, 0], camera_start];

                    (starts, median)
                },
            };

            let mut best = Best {
                cost: NO_COST,
                deviation: u32::MAX,
                ssd: 0.0,
                vector: None,
            };
            for start in &starts {
                for offset in 0..side * side {
                    let candidate_x = start[0] + offset % side - radius;
                    let candidate_y = start[1] + offset / side - radius;

                    let mut ssd = 0.0f32;
                    for pixel_y in 0..block as i32 {
                        for pixel_x in 0..block as i32 {
                            let moved_x = origin_x + candidate_x + pixel_x;
                            let moved_y = origin_y + candidate_y + pixel_y;
                            let moved = neighbour.at(moved_x, moved_y);
                            let index = (pixel_y * block as i32 + pixel_x) as usize;
                            let difference = moved - samples[index];
                            ssd += difference * difference;
                        }
                    }

                    let deviation_x = (candidate_x - predictor[0]).unsigned_abs();
                    let deviation_y = (candidate_y - predictor[1]).unsigned_abs();
                    let deviation = deviation_x + deviation_y;
                    let cost = ssd + weight * deviation as f32;

                    let cheaper = cost < best.cost;
                    let closer = cost == best.cost && deviation < best.deviation;
                    if cheaper || closer {
                        best = Best {
                            cost,
                            deviation,
                            ssd,
                            vector: Some([candidate_x, candidate_y]),
                        };
                    }
                }
            }

            match best.vector {
                Some(vector) => {
                    vectors.push(vector);
                    costs.push(best.ssd);
                },
                None => {
                    vectors.push(predictor);
                    costs.push(NO_MATCH_COST);
                },
            }
        }
    }

    let field = VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    };

    (field, costs)
}
