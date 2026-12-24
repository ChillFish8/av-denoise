use super::{
    Affine,
    COARSE_AREA_SHARE,
    COARSE_V_SHARE,
    NO_COST,
    NO_MATCH_COST,
    Plane,
    VectorField,
    block_samples,
    candidate_ssd,
    deviation_weight,
    deviation_weight_scaled,
    scaled_camera_vector,
};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{COARSE_SCALE, LevelSpec, PassParams};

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
pub(super) struct WindowSearch<'a> {
    pub(super) neighbour: &'a Plane,
    pub(super) samples: &'a [f32],
    pub(super) origin: (i32, i32),
    pub(super) block: u32,
    pub(super) radius: i32,
    pub(super) predictor: [i32; 2],
    pub(super) weight: f32,
}

impl WindowSearch<'_> {
    /// The winning vector and its SSD, or the predictor and [NO_MATCH_COST] when nothing compares.
    pub(super) fn run(&self, starts: &[[i32; 2]]) -> ([i32; 2], f32) {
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
