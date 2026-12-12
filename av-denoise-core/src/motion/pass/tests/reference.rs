use crate::motion::pass::constants::UNRELATED_PART;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::gaussian_weights;
use crate::motion::pass::params::{COARSE_SCALE, FINE, LEVEL3, LEVELS, LevelSpec, PassParams, V_FLOOR};
use crate::motion::pass::stats::{AREA_LEVEL, QUICK_LEVEL};

const NO_MATCH_COST: f32 = f32::MAX;
const MIN_NOISE_ENERGY: f32 = 1.0e-12;
const COARSE_V_SHARE: f32 = 0.2;
const COARSE_AREA_SHARE: f32 = 0.05;
const LK_WIDE: u32 = 32;
const LK_NARROW: u32 = 16;
const MAX_RHO: f32 = 0.95;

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

/// Even-strided `(2x, 2y)` samples of a `block` square of `plane` at `origin` in row order.
fn block_samples_stride2(plane: &Plane, origin: (i32, i32), block: u32) -> Vec<f32> {
    let side = (block / 2) as i32;
    let mut samples = Vec::with_capacity((side * side) as usize);
    for pixel_y in 0..side {
        for pixel_x in 0..side {
            let sample = plane.at(origin.0 + pixel_x * 2, origin.1 + pixel_y * 2);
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

/// Strided `(2x, 2y)` SSD between `samples_stride2` and `neighbour` moved by `vector`, scaled by 4.
fn candidate_ssd_stride2(
    neighbour: &Plane,
    samples_stride2: &[f32],
    origin: (i32, i32),
    vector: [i32; 2],
    block: u32,
) -> f32 {
    let side = (block / 2) as i32;
    let mut ssd = 0.0f32;
    for pixel_y in 0..side {
        for pixel_x in 0..side {
            let moved_x = origin.0 + vector[0] + pixel_x * 2;
            let moved_y = origin.1 + vector[1] + pixel_y * 2;
            let moved = neighbour.at(moved_x, moved_y);
            let index = (pixel_y * side + pixel_x) as usize;
            let difference = moved - samples_stride2[index];
            ssd = difference.mul_add(difference, ssd);
        }
    }

    ssd * 4.0
}

/// The scaled vector of the coarse block's 3x3 neighbourhood whose exact SSD is lowest.
///
/// The coarse block itself comes first, then its neighbours in row order from the one after it.
/// Ties keep the earlier vector.
fn closest_coarse(
    neighbour: &Plane,
    samples: &[f32],
    origin: (i32, i32),
    coarse: &VectorField,
    place: (i32, i32),
    block: u32,
) -> [i32; 2] {
    let scale = COARSE_SCALE as i32;

    let mut best: Option<([i32; 2], f32)> = None;
    for choice in 0..9 {
        let neighbour_index = (choice + 4) % 9;
        let column = place.0 + neighbour_index % 3 - 1;
        let row = place.1 + neighbour_index / 3 - 1;
        let coarse_vector = coarse.at(column, row);
        let vector = [coarse_vector[0] * scale, coarse_vector[1] * scale];
        let ssd = candidate_ssd(neighbour, samples, origin, vector, block);

        let cheaper = best.is_none_or(|(_, best_ssd)| ssd < best_ssd);
        if cheaper {
            best = Some((vector, ssd));
        }
    }

    let (vector, _) = best.expect("the neighbourhood holds nine vectors");
    vector
}

/// One ranked candidate for the 2-stage wide-level host reference.
#[derive(Clone, Copy)]
struct RankedCandidate {
    cost: f32,
    deviation: u32,
    index: u32,
    vector: [i32; 2],
}

/// Reports whether `lhs` beats `rhs` in strict `(cost, deviation, index)` order.
fn ranked_better(lhs: RankedCandidate, rhs: RankedCandidate) -> bool {
    let cheaper = lhs.cost < rhs.cost;
    let same_cost = lhs.cost == rhs.cost;
    let closer = lhs.deviation < rhs.deviation;
    let same_dev = lhs.deviation == rhs.deviation;
    let earlier = lhs.index < rhs.index;
    cheaper || (same_cost && (closer || (same_dev && earlier)))
}

/// Two-stage stride-2 plus filtered 1-px search with exact Top-4 finalist re-scoring.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the wide-level GPU search parameters"
)]
fn wide_level_search(
    full_samples: &[f32],
    neighbour: &Plane,
    samples_stride2: &[f32],
    origin: (i32, i32),
    block: u32,
    radius: i32,
    predictor: [i32; 2],
    weight: f32,
    starts: &[[i32; 2]],
) -> ([i32; 2], f32) {
    let mut distinct: Vec<[i32; 2]> = Vec::new();
    for &start in starts {
        if !distinct.contains(&start) {
            distinct.push(start);
        }
    }

    let coarse_side = radius + 1;
    let coarse_window = (coarse_side * coarse_side) as u32;
    let mut stage_a: Vec<RankedCandidate> = Vec::new();

    for (start_idx, &window) in distinct.iter().enumerate() {
        for ky in 0..coarse_side {
            for kx in 0..coarse_side {
                let cand_x = window[0] + kx * 2 - radius;
                let cand_y = window[1] + ky * 2 - radius;
                let seen = distinct[..start_idx].iter().any(|earlier| {
                    let dx = cand_x - earlier[0];
                    let dy = cand_y - earlier[1];
                    (dx & 1) == 0 && (dy & 1) == 0 && dx.abs() <= radius && dy.abs() <= radius
                });
                if seen {
                    continue;
                }

                let ssd = candidate_ssd_stride2(neighbour, samples_stride2, origin, [cand_x, cand_y], block);
                let dev_x = (cand_x - predictor[0]).unsigned_abs();
                let dev_y = (cand_y - predictor[1]).unsigned_abs();
                let deviation = dev_x + dev_y;
                let cost = weight.mul_add(deviation as f32, ssd);
                if cost < NO_COST {
                    let offset = (ky * coarse_side + kx) as u32;
                    let entry = RankedCandidate {
                        cost,
                        deviation,
                        index: start_idx as u32 * coarse_window + offset,
                        vector: [cand_x, cand_y],
                    };
                    stage_a.push(entry);
                }
            }
        }
    }

    stage_a.sort_by(|lhs, rhs| {
        if ranked_better(*lhs, *rhs) {
            std::cmp::Ordering::Less
        } else if ranked_better(*rhs, *lhs) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    stage_a.truncate(4);

    let full_side = (2 * radius + 1) as u32;
    let full_window = full_side * full_side;
    let mut stage_b: Vec<RankedCandidate> = Vec::new();

    for (peak_slot, peak) in stage_a.iter().enumerate() {
        for oy in -2..=2 {
            for ox in -2..=2 {
                let cand_x = peak.vector[0] + ox;
                let cand_y = peak.vector[1] + oy;
                let dup = stage_a[..peak_slot].iter().any(|earlier| {
                    let dx = (cand_x - earlier.vector[0]).abs();
                    let dy = (cand_y - earlier.vector[1]).abs();
                    dx <= 2 && dy <= 2
                });
                if dup {
                    continue;
                }

                let mut win_idx = None;
                for (start_idx, &window) in distinct.iter().enumerate() {
                    let dx = cand_x - window[0];
                    let dy = cand_y - window[1];
                    if dx.abs() <= radius && dy.abs() <= radius {
                        let col = (dx + radius) as u32;
                        let row = (dy + radius) as u32;
                        win_idx = Some(start_idx as u32 * full_window + row * full_side + col);
                        break;
                    }
                }
                let Some(win_idx) = win_idx else {
                    continue;
                };

                let ssd = candidate_ssd_stride2(neighbour, samples_stride2, origin, [cand_x, cand_y], block);
                let dev_x = (cand_x - predictor[0]).unsigned_abs();
                let dev_y = (cand_y - predictor[1]).unsigned_abs();
                let deviation = dev_x + dev_y;
                let cost = weight.mul_add(deviation as f32, ssd);
                if cost < NO_COST {
                    stage_b.push(RankedCandidate {
                        cost,
                        deviation,
                        index: win_idx,
                        vector: [cand_x, cand_y],
                    });
                }
            }
        }
    }

    stage_b.sort_by(|lhs, rhs| {
        if ranked_better(*lhs, *rhs) {
            std::cmp::Ordering::Less
        } else if ranked_better(*rhs, *lhs) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    stage_b.truncate(4);

    let mut best: Option<(RankedCandidate, f32)> = None;
    for finalist in stage_b {
        let exact_ssd = candidate_ssd(neighbour, full_samples, origin, finalist.vector, block);
        let exact_cost = weight.mul_add(finalist.deviation as f32, exact_ssd);
        if exact_cost < NO_COST {
            let entry = RankedCandidate {
                cost: exact_cost,
                deviation: finalist.deviation,
                index: finalist.index,
                vector: finalist.vector,
            };
            let beats = best.is_none_or(|(cur, _)| ranked_better(entry, cur));
            if beats {
                best = Some((entry, exact_ssd));
            }
        }
    }

    match best {
        Some((winner, exact_ssd)) => (winner.vector, exact_ssd),
        None => (predictor, NO_MATCH_COST),
    }
}

/// One block's window search, as the kernels' shared search runs it.
struct WindowSearch<'a> {
    neighbour: &'a Plane,
    samples: &'a [f32],
    origin: (i32, i32),
    block: u32,
    radius: i32,
    predictor: [i32; 2],
    weight: f32,
}

impl WindowSearch<'_> {
    /// The winning vector and its SSD, or the predictor and [NO_MATCH_COST] when nothing compares.
    fn run(&self, starts: &[[i32; 2]]) -> ([i32; 2], f32) {
        let side = 2 * self.radius + 1;

        let mut best = Best {
            cost: NO_COST,
            deviation: u32::MAX,
            ssd: 0.0,
            vector: None,
        };
        for start in starts {
            for offset in 0..side * side {
                let candidate_x = start[0] + offset % side - self.radius;
                let candidate_y = start[1] + offset / side - self.radius;
                let candidate = [candidate_x, candidate_y];
                let ssd = candidate_ssd(self.neighbour, self.samples, self.origin, candidate, self.block);

                let deviation_x = (candidate_x - self.predictor[0]).unsigned_abs();
                let deviation_y = (candidate_y - self.predictor[1]).unsigned_abs();
                let deviation = deviation_x + deviation_y;
                let cost = ssd + self.weight * deviation as f32;

                let cheaper = cost < best.cost;
                let closer = cost == best.cost && deviation < best.deviation;
                if cheaper || closer {
                    best = Best {
                        cost,
                        deviation,
                        ssd,
                        vector: Some(candidate),
                    };
                }
            }
        }

        match best.vector {
            Some(vector) => (vector, best.ssd),
            None => (self.predictor, NO_MATCH_COST),
        }
    }
}

/// Where one level's host search starts, as
/// [LevelStarts](crate::motion::pass::search::LevelStarts) sets it.
#[derive(Clone, Copy)]
pub(crate) enum HostStarts<'a> {
    Coarse,
    Camera {
        seeds: Option<&'a VectorField>,
        coarse: Option<&'a VectorField>,
    },
    Parent(&'a VectorField),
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
    starts: HostStarts,
    camera: &Affine,
    v: f32,
    area: f32,
    level: &LevelSpec,
    params: &PassParams,
) -> (VectorField, Vec<f32>) {
    let block = level.block;
    let step = level.step;
    let grid = PassGrid::for_level(centre.width, centre.height, level);

    let (v, area) = match starts {
        HostStarts::Coarse => (v * COARSE_V_SHARE, area * COARSE_AREA_SHARE),
        _ => (v, area),
    };

    let blocks = grid.blocks() as usize;
    let mut vectors = Vec::with_capacity(blocks);
    let mut costs = Vec::with_capacity(blocks);
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            let origin = grid.block_origin(block_x, block_y);
            let full_samples = block_samples(centre, origin, block);
            let stride2 = matches!(starts, HostStarts::Camera { .. });
            let samples_stride2 = if stride2 {
                block_samples_stride2(centre, origin, block)
            } else {
                Vec::new()
            };
            let weight = if stride2 {
                deviation_weight_scaled(&samples_stride2, (block * block) as f32, 4.0, v, area, params)
            } else {
                deviation_weight(&full_samples, v, area, params)
            };

            let centre_x = (block_x * step + step / 2) as f32;
            let centre_y = (block_y * step + step / 2) as f32;
            let scale = match starts {
                HostStarts::Coarse => COARSE_SCALE,
                _ => 1,
            };
            let camera_start = scaled_camera_vector(camera, centre_x, centre_y, centre, scale);
            let parent_x = (block_x / 2) as i32;
            let parent_y = (block_y / 2) as i32;

            let (block_starts, predictor) = match starts {
                HostStarts::Coarse => (vec![camera_start, [0, 0]], camera_start),
                HostStarts::Camera { seeds, coarse } => {
                    let mut block_starts = vec![camera_start, [0, 0]];
                    if let Some(seeds) = seeds {
                        let seed = seeds.at(block_x as i32, block_y as i32);
                        block_starts.push(seed);
                    }

                    if let Some(coarse) = coarse {
                        let closest = closest_coarse(
                            neighbour,
                            &full_samples,
                            origin,
                            coarse,
                            (parent_x, parent_y),
                            block,
                        );
                        block_starts.push(closest);
                    }

                    (block_starts, camera_start)
                },
                HostStarts::Parent(parent) => {
                    let own = parent.at(parent_x, parent_y);
                    let median = neighbour_median(parent, parent_x, parent_y);
                    let block_starts = vec![own, median, [0, 0], camera_start];

                    (block_starts, median)
                },
            };

            let (vector, cost) = match starts {
                HostStarts::Camera { .. } => wide_level_search(
                    &full_samples,
                    neighbour,
                    &samples_stride2,
                    origin,
                    block,
                    level.radius as i32,
                    predictor,
                    weight,
                    &block_starts,
                ),
                HostStarts::Coarse | HostStarts::Parent(_) => {
                    let search = WindowSearch {
                        neighbour,
                        samples: &full_samples,
                        origin,
                        block,
                        radius: level.radius as i32,
                        predictor,
                        weight,
                    };
                    search.run(&block_starts)
                },
            };
            vectors.push(vector);
            costs.push(cost);
        }
    }

    let field = VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    };

    (field, costs)
}

/// The sum and the squared deviation from the mean of `samples`, summed in f64.
fn sum_and_spread(samples: &[f32]) -> (f64, f64) {
    let count = samples.len() as f64;
    let total: f64 = samples.iter().map(|sample| f64::from(*sample)).sum();
    let mean = total / count;
    let spread = samples
        .iter()
        .map(|sample| (f64::from(*sample) - mean).powi(2))
        .sum();

    (total, spread)
}

/// What a match of `centre` against `moved` would cost against unrelated content, in f64.
fn unrelated_cost(centre: &[f32], moved: &[f32]) -> f64 {
    let count = centre.len() as f64;
    let (centre_total, centre_spread) = sum_and_spread(centre);
    let (moved_total, moved_spread) = sum_and_spread(moved);
    let mean_gap = (centre_total - moved_total) / count;

    centre_spread + moved_spread + count * mean_gap * mean_gap
}

/// The samples of the `part`th [UNRELATED_PART](crate::motion::pass::kernels::UNRELATED_PART)
/// square of a row-major `block` sized block.
fn part_samples(samples: &[f32], block: u32, part: u32) -> Vec<f32> {
    let side = UNRELATED_PART as usize;
    let parts_across = block / UNRELATED_PART;
    let left = ((part % parts_across) * UNRELATED_PART) as usize;
    let top = ((part / parts_across) * UNRELATED_PART) as usize;

    let mut part_values = Vec::with_capacity(side * side);
    for row in top..top + side {
        let start = row * block as usize + left;
        part_values.extend_from_slice(&samples[start..start + side]);
    }

    part_values
}

/// Each block's unrelated energy and the least of it over the block's parts.
pub(crate) struct HostUnrelated {
    pub energies: Vec<f32>,
    pub part_energies: Vec<f32>,
}

/// The host twin of [pass_unrelated_energy](crate::motion::pass::kernels::pass_unrelated_energy).
pub(crate) fn host_unrelated_energy(
    centre: &Plane,
    neighbour: &Plane,
    field: &VectorField,
    level: &LevelSpec,
) -> HostUnrelated {
    let grid = PassGrid::for_level(centre.width, centre.height, level);
    let parts_across = level.block / UNRELATED_PART;

    let mut energies = Vec::with_capacity(grid.blocks() as usize);
    let mut part_energies = Vec::with_capacity(grid.blocks() as usize);
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            let origin = grid.block_origin(block_x, block_y);
            let vector = field.at(block_x as i32, block_y as i32);
            let moved = (origin.0 + vector[0], origin.1 + vector[1]);
            let centre_samples = block_samples(centre, origin, level.block);
            let moved_samples = block_samples(neighbour, moved, level.block);
            let energy = unrelated_cost(&centre_samples, &moved_samples);
            energies.push(energy as f32);

            let mut least = f64::MAX;
            for part in 0..parts_across * parts_across {
                let centre_part = part_samples(&centre_samples, level.block, part);
                let moved_part = part_samples(&moved_samples, level.block, part);
                let part_energy = unrelated_cost(&centre_part, &moved_part);
                least = least.min(part_energy);
            }

            part_energies.push(least as f32);
        }
    }

    HostUnrelated {
        energies,
        part_energies,
    }
}

/// The level-3 field's bilinear value at a fine block's centre, rounded half up.
///
/// Positions past the outer level-3 block centres take the edge block's vector.
fn inherited_vector(parent: &VectorField, fine: &PassGrid, coarse: &PassGrid, block: (u32, u32)) -> [i32; 2] {
    let (fine_x, fine_y) = fine.block_origin(block.0, block.1);
    let (coarse_x, coarse_y) = coarse.block_origin(0, 0);
    let fine_half = (FINE.block / 2) as i32;
    let coarse_half = (LEVEL3.block / 2) as i32;
    let distance_x = fine_x + fine_half - coarse_x - coarse_half;
    let distance_y = fine_y + fine_half - coarse_y - coarse_half;
    let last_x = (coarse.blocks_x - 1) as f32;
    let last_y = (coarse.blocks_y - 1) as f32;
    let position_x = (distance_x as f32 / LEVEL3.step as f32).clamp(0.0, last_x);
    let position_y = (distance_y as f32 / LEVEL3.step as f32).clamp(0.0, last_y);
    let low_x = position_x.floor();
    let low_y = position_y.floor();
    let blend_x = position_x - low_x;
    let blend_y = position_y - low_y;
    let left = low_x as i32;
    let top = low_y as i32;

    let top_left = parent.at(left, top);
    let top_right = parent.at(left + 1, top);
    let bottom_left = parent.at(left, top + 1);
    let bottom_right = parent.at(left + 1, top + 1);

    let mut inherited = [0i32; 2];
    for axis in 0..2 {
        let upper_left = top_left[axis] as f32;
        let upper = upper_left + (top_right[axis] as f32 - upper_left) * blend_x;
        let lower_left = bottom_left[axis] as f32;
        let lower = lower_left + (bottom_right[axis] as f32 - lower_left) * blend_x;
        let value = upper + (lower - upper) * blend_y;
        inherited[axis] = (value + 0.5).floor() as i32;
    }

    inherited
}

/// The fine field, its stored costs and which blocks the recalculation searched.
pub(crate) struct Recalculated {
    pub field: VectorField,
    pub costs: Vec<f32>,
    pub searched: Vec<bool>,
}

/// The host twin of the recalculation kernel, probe7's `recalculate`.
///
/// `centre` and `neighbour` are blur 1.0 guides and `parent` is the level-3 field.
pub(crate) fn host_recalculate(
    centre: &Plane,
    neighbour: &Plane,
    parent: &VectorField,
    v: f32,
    area: f32,
    params: &PassParams,
) -> Recalculated {
    let fine = PassGrid::for_level(centre.width, centre.height, &FINE);
    let coarse = PassGrid::for_level(centre.width, centre.height, &LEVEL3);
    let block_pixels = (FINE.block * FINE.block) as f32;
    let spread = (8.0 * block_pixels * area).sqrt();
    let floored_v = v.max(V_FLOOR);
    let threshold = 2.0 * floored_v * block_pixels + params.recalc_k * floored_v * spread;

    let blocks = fine.blocks() as usize;
    let mut vectors = Vec::with_capacity(blocks);
    let mut costs = Vec::with_capacity(blocks);
    let mut searched = Vec::with_capacity(blocks);
    for block_y in 0..fine.blocks_y {
        for block_x in 0..fine.blocks_x {
            let origin = fine.block_origin(block_x, block_y);
            let samples = block_samples(centre, origin, FINE.block);
            let inherited = inherited_vector(parent, &fine, &coarse, (block_x, block_y));
            let inherited_ssd = candidate_ssd(neighbour, &samples, origin, inherited, FINE.block);

            if inherited_ssd <= threshold || inherited_ssd.is_nan() {
                vectors.push(inherited);
                costs.push(inherited_ssd);
                searched.push(false);
                continue;
            }

            let weight = deviation_weight(&samples, v, area, params);
            let own = parent.at((block_x / 2) as i32, (block_y / 2) as i32);
            let search = WindowSearch {
                neighbour,
                samples: &samples,
                origin,
                block: FINE.block,
                radius: params.recalc_radius as i32,
                predictor: inherited,
                weight,
            };
            let (vector, cost) = search.run(&[inherited, own]);
            vectors.push(vector);
            costs.push(cost);
            searched.push(true);
        }
    }

    let field = VectorField {
        blocks_x: fine.blocks_x,
        blocks_y: fine.blocks_y,
        vectors,
    };

    Recalculated {
        field,
        costs,
        searched,
    }
}

/// The sample of `plane` at a whole pixel plus a fraction, interpolated bilinearly.
fn bilinear(plane: &Plane, whole: (i32, i32), fraction: (f32, f32)) -> f32 {
    let top_left = plane.at(whole.0, whole.1);
    let top_right = plane.at(whole.0 + 1, whole.1);
    let bottom_left = plane.at(whole.0, whole.1 + 1);
    let bottom_right = plane.at(whole.0 + 1, whole.1 + 1);
    let upper = top_left + (top_right - top_left) * fraction.0;
    let lower = bottom_left + (bottom_right - bottom_left) * fraction.0;

    upper + (lower - upper) * fraction.1
}

/// Whether any of a block's eight neighbours differs from its vector by at least `edge_px` (L1).
pub(crate) fn is_motion_edge(field: &VectorField, block_x: i32, block_y: i32, edge_px: u32) -> bool {
    let own = field.at(block_x, block_y);

    let mut largest = 0u32;
    for offset_y in -1..=1 {
        for offset_x in -1..=1 {
            let other = field.at(block_x + offset_x, block_y + offset_y);
            let gap_x = (other[0] - own[0]).unsigned_abs();
            let gap_y = (other[1] - own[1]).unsigned_abs();
            largest = largest.max(gap_x + gap_y);
        }
    }

    largest >= edge_px
}

/// The window sums of one Lucas-Kanade round.
#[derive(Default)]
struct LkSums {
    xx: f64,
    yy: f64,
    xy: f64,
    rhs_x: f64,
    rhs_y: f64,
}

/// The host twin of the sub-pixel kernel, probe7's `refine` with the adaptive window.
///
/// `centre` and `neighbour` are blur 1.0 guides and `field` is the fine field. Sums run in `f64`.
pub(crate) fn host_subpixel(
    centre: &Plane,
    neighbour: &Plane,
    field: &VectorField,
    v: f32,
    params: &PassParams,
) -> Vec<[f32; 2]> {
    let fine = PassGrid::for_level(centre.width, centre.height, &FINE);

    let mut offsets = Vec::with_capacity(fine.blocks() as usize);
    for block_y in 0..fine.blocks_y {
        for block_x in 0..fine.blocks_x {
            let origin = fine.block_origin(block_x, block_y);
            let vector = field.at(block_x as i32, block_y as i32);
            let edge = is_motion_edge(field, block_x as i32, block_y as i32, params.lk_edge_px);
            let window = if edge { LK_NARROW } else { LK_WIDE } as i32;
            let pad = (window - FINE.block as i32) / 2;
            let window_x = origin.0 - pad;
            let window_y = origin.1 - pad;
            let ridge = f64::from(((window - 2) * (window - 2)) as f32 * v);

            let mut target = Vec::with_capacity((window * window) as usize);
            for pixel_y in 0..window {
                for pixel_x in 0..window {
                    let sample = centre.at(window_x + pixel_x, window_y + pixel_y);
                    target.push(sample);
                }
            }

            let mut offset = [0.0f32; 2];
            for _ in 0..params.lk_rounds {
                let floor_x = offset[0].floor();
                let floor_y = offset[1].floor();
                let fraction = (offset[0] - floor_x, offset[1] - floor_y);

                let mut moving = Vec::with_capacity(target.len());
                for pixel_y in 0..window {
                    for pixel_x in 0..window {
                        let whole_x = window_x + vector[0] + pixel_x + floor_x as i32;
                        let whole_y = window_y + vector[1] + pixel_y + floor_y as i32;
                        let sample = bilinear(neighbour, (whole_x, whole_y), fraction);
                        moving.push(sample);
                    }
                }

                let sums = lk_sums(&moving, &target, window as usize);
                let gram_xx = sums.xx + ridge;
                let gram_yy = sums.yy + ridge;
                let determinant = gram_xx * gram_yy - sums.xy * sums.xy;
                if determinant > 0.0 {
                    let step_x = (gram_yy * sums.rhs_x - sums.xy * sums.rhs_y) / determinant;
                    let step_y = (gram_xx * sums.rhs_y - sums.xy * sums.rhs_x) / determinant;
                    offset[0] = (offset[0] + step_x as f32).clamp(-params.lk_clip, params.lk_clip);
                    offset[1] = (offset[1] + step_y as f32).clamp(-params.lk_clip, params.lk_clip);
                }
            }

            offsets.push(offset);
        }
    }

    offsets
}

/// The gradient products and residual terms over the window's interior.
///
/// Gradients are the central differences of the moving and target windows, averaged.
fn lk_sums(moving: &[f32], target: &[f32], window: usize) -> LkSums {
    let mut sums = LkSums::default();
    for pixel_y in 1..window - 1 {
        for pixel_x in 1..window - 1 {
            let index = pixel_y * window + pixel_x;
            let moving_x = (moving[index + 1] - moving[index - 1]) * 0.5;
            let target_x = (target[index + 1] - target[index - 1]) * 0.5;
            let moving_y = (moving[index + window] - moving[index - window]) * 0.5;
            let target_y = (target[index + window] - target[index - window]) * 0.5;
            let gradient_x = f64::from((moving_x + target_x) * 0.5);
            let gradient_y = f64::from((moving_y + target_y) * 0.5);
            let error = f64::from(moving[index] - target[index]);

            sums.xx += gradient_x * gradient_x;
            sums.yy += gradient_y * gradient_y;
            sums.xy += gradient_x * gradient_y;
            sums.rhs_x -= gradient_x * error;
            sums.rhs_y -= gradient_y * error;
        }
    }

    sums
}

/// Sums `values` by halving their count each round, as the kernels' tree reductions do.
///
/// `values` holds a power of two entries.
fn tree_sum(values: &[f32]) -> f32 {
    let mut partial = values.to_vec();
    let mut stride = partial.len() / 2;
    while stride > 0 {
        for index in 0..stride {
            partial[index] += partial[index + stride];
        }

        stride /= 2;
    }

    partial[0]
}

/// The energy and lag-1 autocorrelation of one block's residual, mean removed.
///
/// The residual is the `neighbour` block moved by `vector` less the `centre` block at `origin`.
fn residual_stats(
    centre: &Plane,
    neighbour: &Plane,
    origin: (i32, i32),
    vector: [i32; 2],
    block: u32,
) -> (f32, f32) {
    let side = block as i32;
    let inverse_pixels = 1.0f32 / (block * block) as f32;
    let inverse_pairs = 1.0f32 / (block * (block - 1)) as f32;

    let mut residuals = Vec::with_capacity((block * block) as usize);
    for pixel_y in 0..side {
        for pixel_x in 0..side {
            let reference = centre.at(origin.0 + pixel_x, origin.1 + pixel_y);
            let moved_x = origin.0 + vector[0] + pixel_x;
            let moved_y = origin.1 + vector[1] + pixel_y;
            let moved = neighbour.at(moved_x, moved_y);
            residuals.push(moved - reference);
        }
    }

    let total = tree_sum(&residuals);
    let mean = total * inverse_pixels;
    let centred: Vec<f32> = residuals.iter().map(|residual| residual - mean).collect();

    let mut squares = Vec::with_capacity(centred.len());
    let mut along_x = Vec::with_capacity(centred.len());
    let mut along_y = Vec::with_capacity(centred.len());
    for (index, value) in centred.iter().enumerate() {
        let pixel_x = index as u32 % block;
        let pixel_y = index as u32 / block;
        let right = if pixel_x + 1 < block {
            value * centred[index + 1]
        } else {
            0.0
        };
        let below = if pixel_y + 1 < block {
            value * centred[index + block as usize]
        } else {
            0.0
        };

        squares.push(value * value);
        along_x.push(right);
        along_y.push(below);
    }

    let energy = tree_sum(&squares) * inverse_pixels;
    let mean_x = tree_sum(&along_x) * inverse_pairs;
    let mean_y = tree_sum(&along_y) * inverse_pairs;
    let rho = if energy > 0.0 {
        (mean_x / energy + mean_y / energy) * 0.5
    } else {
        0.0
    };

    (energy, rho)
}

/// The `quantile` of `values`, interpolated linearly between the two nearest ranks.
fn linear_quantile(values: &[f32], quantile: f32) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);

    let last = sorted.len() as u32 - 1;
    let position = quantile * last as f32;
    let lower = (position.floor() as u32).min(last);
    let upper = (lower + 1).min(last);
    let fraction = position - lower as f32;
    let low_value = sorted[lower as usize];
    let high_value = sorted[upper as usize];

    low_value + (high_value - low_value) * fraction
}

/// Whether a `block` square at `origin` lies inside `plane`.
fn footprint_inside(plane: &Plane, origin: (i32, i32), block: u32) -> bool {
    let side = block as i32;
    let fits_x = origin.0 >= 0 && origin.0 + side <= plane.width as i32;
    let fits_y = origin.1 >= 0 && origin.1 + side <= plane.height as i32;

    fits_x && fits_y
}

/// One block's residual stats and whether both its footprints lie inside the frame.
struct BlockStats {
    energy: f32,
    rho: f32,
    inside: bool,
}

fn block_stats(
    centre: &Plane,
    neighbour: &Plane,
    origin: (i32, i32),
    vector: [i32; 2],
    block: u32,
) -> BlockStats {
    let (energy, rho) = residual_stats(centre, neighbour, origin, vector, block);
    let moved = (origin.0 + vector[0], origin.1 + vector[1]);
    let centre_inside = footprint_inside(centre, origin, block);
    let moved_inside = footprint_inside(centre, moved, block);

    BlockStats {
        energy,
        rho,
        inside: centre_inside && moved_inside,
    }
}

/// The calm half's median energy and grain area.
///
/// Only blocks inside the frame count, or every block when none is. A block is calm when its
/// energy is at or below the median energy of the blocks that count.
fn calm_stats(blocks: &[BlockStats]) -> (f32, f32) {
    let any_inside = blocks.iter().any(|entry| entry.inside);
    let scope: Vec<&BlockStats> = blocks
        .iter()
        .filter(|entry| entry.inside || !any_inside)
        .collect();
    let energies: Vec<f32> = scope.iter().map(|entry| entry.energy).collect();
    let threshold = linear_quantile(&energies, 0.5);

    let mut calm_energies = Vec::new();
    let mut calm_rhos = Vec::new();
    for entry in &scope {
        if entry.energy <= threshold {
            calm_energies.push(entry.energy);
            calm_rhos.push(entry.rho);
        }
    }

    let calm_energy = linear_quantile(&calm_energies, 0.5);
    let median_rho = linear_quantile(&calm_rhos, 0.5);
    let rho = median_rho.clamp(0.0, MAX_RHO);
    let ratio = (1.0 + rho) / (1.0 - rho);

    (calm_energy, ratio * ratio)
}

/// The host twin of the quick estimate, `(quick_v, quick_area)`.
///
/// `centre` and `neighbour` are blur 1.0 guides.
pub(crate) fn host_quick_noise(
    centre: &Plane,
    neighbour: &Plane,
    camera: &Affine,
    quantile: f32,
) -> (f32, f32) {
    let quick_grid = PassGrid::for_level(centre.width, centre.height, &QUICK_LEVEL);
    let block = QUICK_LEVEL.block as i32;
    let radius = QUICK_LEVEL.radius as i32;
    let side = 2 * radius + 1;
    let inverse_pixels = 1.0f32 / (block * block) as f32;

    let mut per_pixel = Vec::with_capacity(quick_grid.blocks() as usize);
    for block_y in 0..quick_grid.blocks_y {
        for block_x in 0..quick_grid.blocks_x {
            let (origin_x, origin_y) = quick_grid.block_origin(block_x, block_y);
            let centre_x = (block_x * QUICK_LEVEL.step + QUICK_LEVEL.step / 2) as f32;
            let centre_y = (block_y * QUICK_LEVEL.step + QUICK_LEVEL.step / 2) as f32;
            let start = camera_vector(camera, centre_x, centre_y, centre);

            let mut best = NO_COST;
            for offset in 0..side * side {
                let candidate_x = start[0] + offset % side - radius;
                let candidate_y = start[1] + offset / side - radius;

                let mut ssd = 0.0f32;
                for pixel_y in 0..block {
                    for pixel_x in 0..block {
                        let reference = centre.at(origin_x + pixel_x, origin_y + pixel_y);
                        let moved_x = origin_x + candidate_x + pixel_x;
                        let moved_y = origin_y + candidate_y + pixel_y;
                        let moved = neighbour.at(moved_x, moved_y);
                        let difference = moved - reference;
                        ssd = difference.mul_add(difference, ssd);
                    }
                }

                if ssd < best {
                    best = ssd;
                }
            }

            per_pixel.push(best * inverse_pixels * 0.5);
        }
    }

    let quick_v = linear_quantile(&per_pixel, quantile);

    let area_grid = PassGrid::for_level(centre.width, centre.height, &AREA_LEVEL);
    let mut blocks = Vec::with_capacity(area_grid.blocks() as usize);
    for block_y in 0..area_grid.blocks_y {
        for block_x in 0..area_grid.blocks_x {
            let origin = area_grid.block_origin(block_x, block_y);
            let centre_x = (block_x * AREA_LEVEL.step + AREA_LEVEL.step / 2) as f32;
            let centre_y = (block_y * AREA_LEVEL.step + AREA_LEVEL.step / 2) as f32;
            let vector = camera_vector(camera, centre_x, centre_y, centre);
            let entry = block_stats(centre, neighbour, origin, vector, AREA_LEVEL.block);
            blocks.push(entry);
        }
    }

    let (_, quick_area) = calm_stats(&blocks);

    (quick_v, quick_area)
}

/// The host twin of the level-3 measurement, `(v, area)`, from the level-3 field.
///
/// `centre` and `neighbour` are blur 1.0 guides.
pub(crate) fn host_level3_stats(centre: &Plane, neighbour: &Plane, field: &VectorField) -> (f32, f32) {
    let level = &LEVELS[LEVELS.len() - 1];
    let grid = PassGrid::for_level(centre.width, centre.height, level);

    let mut blocks = Vec::with_capacity(grid.blocks() as usize);
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            let origin = grid.block_origin(block_x, block_y);
            let vector = field.at(block_x as i32, block_y as i32);
            let entry = block_stats(centre, neighbour, origin, vector, level.block);
            blocks.push(entry);
        }
    }

    let (calm_energy, area) = calm_stats(&blocks);

    (calm_energy * 0.5, area)
}
