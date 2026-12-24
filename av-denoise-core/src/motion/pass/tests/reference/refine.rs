use super::search::WindowSearch;
use super::{LK_NARROW, LK_WIDE, Plane, VectorField, block_samples, candidate_ssd, deviation_weight};
use crate::motion::pass::constants::UNRELATED_PART;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVEL3, LevelSpec, PassParams, V_FLOOR};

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
fn is_motion_edge(field: &VectorField, block_x: i32, block_y: i32, edge_px: u32) -> bool {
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
