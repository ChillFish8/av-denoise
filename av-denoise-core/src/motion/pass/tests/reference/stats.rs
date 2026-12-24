use super::{Affine, MAX_RHO, NO_COST, Plane, VectorField, camera_vector};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::LEVELS;
use crate::motion::pass::stats::{AREA_LEVEL, QUICK_LEVEL};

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
