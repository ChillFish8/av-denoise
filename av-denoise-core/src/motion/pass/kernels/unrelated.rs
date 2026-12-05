use cubecl::prelude::*;

use super::search::clamp_position;

/// Units in one cube of [pass_unrelated_energy], a power of two.
pub const UNRELATED_UNITS: u32 = 256;

/// The side of the square parts [pass_unrelated_energy] also measures each block in.
pub const UNRELATED_PART: u32 = 8;

/// Halving rounds that reduce [UNRELATED_UNITS] partial sums to one.
const UNRELATED_ROUNDS: u32 = UNRELATED_UNITS.trailing_zeros();

const _: () = assert!(UNRELATED_UNITS.is_power_of_two());

/// Writes what each block's match would cost against unrelated content.
///
/// That is the centre block's squared deviation from its mean, plus the same for the neighbour
/// block moved by the block's vector, plus the pixel count times the squared gap between the two
/// means. `out_part_energies` takes the least of the same energy over the block's
/// [UNRELATED_PART] square parts. One cube of [UNRELATED_UNITS] units runs per block of the level's
/// grid, and `block` is a multiple of 16 no larger than 128. Samples past the guide's edges repeat
/// the edge.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the kernel binds both guides, the vectors, both outputs and the level's shape"
)]
pub fn pass_unrelated_energy(
    centre: &[f32],
    neighbour: &[f32],
    vectors: &[i32],
    out_energies: &mut [f32],
    out_part_energies: &mut [f32],
    width: u32,
    height: u32,
    #[comptime] block: u32,
    #[comptime] step: u32,
) {
    let block_x = CUBE_POS_X;
    let block_y = CUBE_POS_Y;
    let blocks_x = CUBE_COUNT_X;
    let unit = UNIT_POS_X;
    let block_index = block_y * blocks_x + block_x;

    let pixel_count = comptime!((block * block) as f32);
    let inverse_pixels = comptime!(1.0f32 / (block * block) as f32);
    let unit_pixels = comptime!(block * block / UNRELATED_UNITS);
    let part_units = comptime!(UNRELATED_PART * UNRELATED_PART / (block * block / UNRELATED_UNITS));
    let part_count = comptime!((block / UNRELATED_PART) * (block / UNRELATED_PART));
    let inverse_part_pixels = comptime!(1.0f32 / (UNRELATED_PART * UNRELATED_PART) as f32);
    let unit_pixel_count = comptime!((block * block / UNRELATED_UNITS) as f32);
    let margin = comptime!(((block - step) / 2) as i32);
    let origin_x = (block_x * step) as i32 - margin;
    let origin_y = (block_y * step) as i32 - margin;
    let vector_index = (block_index * 2) as usize;
    let moved_x = origin_x + vectors[vector_index];
    let moved_y = origin_y + vectors[vector_index + 1];

    let mut centre_sums = Shared::<[f32]>::new_slice(UNRELATED_UNITS as usize);
    let mut moved_sums = Shared::<[f32]>::new_slice(UNRELATED_UNITS as usize);
    let mut part_sums = Shared::<[f32]>::new_slice(UNRELATED_UNITS as usize);
    let mut part_least = Shared::<[f32]>::new_slice(UNRELATED_UNITS as usize);
    let slot = unit as usize;
    let first_pixel = unit * unit_pixels;

    let mut centre_total = 0.0f32;
    let mut moved_total = 0.0f32;
    for offset in 0..unit_pixels {
        let pixel = first_pixel + offset;
        let pixel_x = part_major_x(pixel, block);
        let pixel_y = part_major_y(pixel, block);
        centre_total += sample(centre, origin_x + pixel_x, origin_y + pixel_y, width, height);
        moved_total += sample(neighbour, moved_x + pixel_x, moved_y + pixel_y, width, height);
    }

    centre_sums[slot] = centre_total;
    moved_sums[slot] = moved_total;

    sync_cube();

    let lead = (unit / part_units * part_units) as usize;
    let mut centre_part_total = 0.0f32;
    let mut moved_part_total = 0.0f32;
    for member in 0..part_units {
        centre_part_total += centre_sums[lead + member as usize];
        moved_part_total += moved_sums[lead + member as usize];
    }

    let centre_part_mean = centre_part_total * inverse_part_pixels;
    let moved_part_mean = moved_part_total * inverse_part_pixels;

    sync_cube();

    reduce_pair(&mut centre_sums, &mut moved_sums, unit);

    let centre_mean = centre_sums[0] * inverse_pixels;
    let moved_mean = moved_sums[0] * inverse_pixels;

    sync_cube();

    let part_gap = centre_part_mean - moved_part_mean;
    let mut centre_spread = 0.0f32;
    let mut moved_spread = 0.0f32;
    let mut part_spread = unit_pixel_count * part_gap * part_gap;
    for spread_offset in 0..unit_pixels {
        let pixel = first_pixel + spread_offset;
        let pixel_x = part_major_x(pixel, block);
        let pixel_y = part_major_y(pixel, block);
        let centre_value = sample(centre, origin_x + pixel_x, origin_y + pixel_y, width, height);
        let moved_value = sample(neighbour, moved_x + pixel_x, moved_y + pixel_y, width, height);
        let centre_deviation = centre_value - centre_mean;
        let moved_deviation = moved_value - moved_mean;
        let centre_part_deviation = centre_value - centre_part_mean;
        let moved_part_deviation = moved_value - moved_part_mean;
        centre_spread += centre_deviation * centre_deviation;
        moved_spread += moved_deviation * moved_deviation;
        part_spread += centre_part_deviation * centre_part_deviation;
        part_spread += moved_part_deviation * moved_part_deviation;
    }

    centre_sums[slot] = centre_spread;
    moved_sums[slot] = moved_spread;
    part_sums[slot] = part_spread;

    sync_cube();

    let holds_part = unit < part_count;
    let part = select(holds_part, unit, 0u32);
    let part_first = (part * part_units) as usize;
    let mut part_energy = 0.0f32;
    for member in 0..part_units {
        part_energy += part_sums[part_first + member as usize];
    }

    part_least[slot] = select(holds_part, part_energy, f32::MAX);

    sync_cube();

    reduce_pair(&mut centre_sums, &mut moved_sums, unit);
    reduce_least(&mut part_least, unit);

    if unit == 0 {
        let mean_gap = centre_mean - moved_mean;
        let gap_energy = pixel_count * mean_gap * mean_gap;
        out_energies[block_index as usize] = centre_sums[0] + moved_sums[0] + gap_energy;
        out_part_energies[block_index as usize] = part_least[0];
    }
}

/// The column in its block of the `pixel`th pixel when the block is read part by part.
#[cube]
fn part_major_x(pixel: u32, #[comptime] block: u32) -> i32 {
    let part_pixels = comptime!(UNRELATED_PART * UNRELATED_PART);
    let parts_across = comptime!(block / UNRELATED_PART);
    let part = pixel / part_pixels;
    let within = pixel % part_pixels;

    ((part % parts_across) * UNRELATED_PART + within % UNRELATED_PART) as i32
}

/// The row in its block of the `pixel`th pixel when the block is read part by part.
#[cube]
fn part_major_y(pixel: u32, #[comptime] block: u32) -> i32 {
    let part_pixels = comptime!(UNRELATED_PART * UNRELATED_PART);
    let parts_across = comptime!(block / UNRELATED_PART);
    let part = pixel / part_pixels;
    let within = pixel % part_pixels;

    ((part / parts_across) * UNRELATED_PART + within / UNRELATED_PART) as i32
}

/// The `plane` sample at `(x, y)`, clamped to the plane.
#[cube]
fn sample(plane: &[f32], x: i32, y: i32, width: u32, height: u32) -> f32 {
    let clamped_x = clamp_position(x, width);
    let clamped_y = clamp_position(y, height);

    plane[(clamped_y * width + clamped_x) as usize]
}

/// Sums both arrays of [UNRELATED_UNITS] partials into their first slot.
#[cube]
fn reduce_pair(first: &mut Shared<[f32]>, second: &mut Shared<[f32]>, unit: u32) {
    let slot = unit as usize;

    #[unroll]
    for round in 0..UNRELATED_ROUNDS {
        let stride = comptime!(UNRELATED_UNITS >> (round + 1));
        if unit < stride {
            let partner = slot + stride as usize;
            first[slot] += first[partner];
            second[slot] += second[partner];
        }

        sync_cube();
    }
}

/// Moves the least of [UNRELATED_UNITS] values into the first slot.
#[cube]
fn reduce_least(values: &mut Shared<[f32]>, unit: u32) {
    let slot = unit as usize;

    #[unroll]
    for round in 0..UNRELATED_ROUNDS {
        let stride = comptime!(UNRELATED_UNITS >> (round + 1));
        if unit < stride {
            let partner = values[slot + stride as usize];
            let current = values[slot];
            values[slot] = select(partner < current, partner, current);
        }

        sync_cube();
    }
}
