use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::common::clamp_position;
use crate::helpers::{ffma, read_unchecked, sync_cube, unroll, write_unchecked};

/// Units in one workgroup of [pass_unrelated_energy], a power of two.
const UNRELATED_UNITS: u32 = 256;

/// The side of the square parts each block is also measured in.
const UNRELATED_PART: u32 = 8;

/// The side of a level-1 block in pixels.
const BLOCK: u32 = 64;

/// The pixels between neighbouring level-1 blocks.
const STEP: u32 = 32;

/// The pixels each unit reads of its block.
const UNIT_PIXELS: u32 = BLOCK * BLOCK / UNRELATED_UNITS;

/// The units that read one part.
const PART_UNITS: u32 = UNRELATED_PART * UNRELATED_PART / UNIT_PIXELS;

/// The parts of one block.
const PART_COUNT: u32 = (BLOCK / UNRELATED_PART) * (BLOCK / UNRELATED_PART);

/// The pixels of one block, as a float.
const PIXEL_COUNT: f32 = (BLOCK * BLOCK) as f32;

/// The pixels each unit reads, as a float.
const UNIT_PIXEL_COUNT: f32 = UNIT_PIXELS as f32;

const _: () = assert!(
    UNRELATED_UNITS.trailing_zeros() == 8,
    "the reductions halve over 8 unrolled rounds"
);
const _: () = assert!(
    (BLOCK * BLOCK).is_power_of_two() && UNRELATED_PART.is_power_of_two(),
    "the means multiply by exact reciprocals"
);
const _: () = assert!(
    PART_UNITS * UNIT_PIXELS == UNRELATED_PART * UNRELATED_PART,
    "whole units cover each part"
);
const _: () = assert!(PART_COUNT <= UNRELATED_UNITS, "one unit holds each part's energy");

/// Push constants for [pass_unrelated_energy].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct UnrelatedEnergyParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
}

/// Where one block and its moved twin sit on their guides.
#[derive(Copy, Clone)]
struct BlockPair {
    /// The x of the centre block's top-left pixel.
    origin_x: i32,
    /// The y of the centre block's top-left pixel.
    origin_y: i32,
    /// The x of the neighbour block's top-left pixel.
    moved_x: i32,
    /// The y of the neighbour block's top-left pixel.
    moved_y: i32,
    /// The guides' width in pixels.
    width: u32,
    /// The guides' height in pixels.
    height: u32,
}

/// The centre and neighbour samples of one pixel of a block pair.
#[derive(Copy, Clone)]
struct PixelPair {
    /// The centre guide's sample.
    centre: f32,
    /// The neighbour guide's sample.
    moved: f32,
}

/// Writes what each level-1 block's match would cost against unrelated content.
///
/// That is the centre block's squared deviation from its mean, plus the same for the neighbour
/// block moved by the block's vector, plus the pixel count times the squared gap between the two
/// means. `out_part_energies` takes the least of the same energy over the block's
/// [UNRELATED_PART] square parts. One workgroup runs per block. Samples past the guide's edges
/// repeat the edge.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_unrelated_energy(
    #[spirv(workgroup_id)] block_id: UVec3,
    #[spirv(num_workgroups)] grid: UVec3,
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(push_constant)] params: &UnrelatedEnergyParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_energies: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_part_energies: &mut [f32],
    #[spirv(workgroup)] centre_sums: &mut [f32; 256],
    #[spirv(workgroup)] moved_sums: &mut [f32; 256],
    #[spirv(workgroup)] part_sums: &mut [f32; 256],
    #[spirv(workgroup)] part_least: &mut [f32; 256],
) {
    let block_x = block_id.x;
    let block_y = block_id.y;
    let block_index = block_y * grid.x + block_x;
    let inverse_pixels = const { 1.0 / (BLOCK * BLOCK) as f32 };
    let inverse_part_pixels = const { 1.0 / (UNRELATED_PART * UNRELATED_PART) as f32 };
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;
    let vector_index = block_index * 2;
    let vector_x = read_unchecked(vectors, vector_index);
    let vector_y = read_unchecked(vectors, vector_index + 1);
    let pair = BlockPair {
        origin_x,
        origin_y,
        moved_x: origin_x + vector_x,
        moved_y: origin_y + vector_y,
        width: params.width,
        height: params.height,
    };
    let first_pixel = unit * UNIT_PIXELS;

    // Each plane's samples are read in a run of their own, so the loads share a descriptor and
    // can issue as one clause.
    let mut centre_total = 0.0_f32;
    let mut centre_offset = 0;
    loop {
        let pixel = first_pixel + centre_offset;
        let centre_sample = block_sample(centre, pair.origin_x, pair.origin_y, pair, pixel);
        centre_total += centre_sample;
        centre_offset += 1;

        if centre_offset >= UNIT_PIXELS {
            break;
        }
    }

    let mut moved_total = 0.0_f32;
    let mut moved_offset = 0;
    loop {
        let pixel = first_pixel + moved_offset;
        let moved_sample = block_sample(neighbour, pair.moved_x, pair.moved_y, pair, pixel);
        moved_total += moved_sample;
        moved_offset += 1;

        if moved_offset >= UNIT_PIXELS {
            break;
        }
    }

    write_unchecked(centre_sums, unit, centre_total);
    write_unchecked(moved_sums, unit, moved_total);

    sync_cube();

    let lead = unit / PART_UNITS * PART_UNITS;
    let mut centre_part_total = 0.0_f32;
    let mut moved_part_total = 0.0_f32;
    let mut member = 0;
    loop {
        let centre_member = read_unchecked(centre_sums, lead + member);
        let moved_member = read_unchecked(moved_sums, lead + member);
        centre_part_total += centre_member;
        moved_part_total += moved_member;
        member += 1;

        if member >= PART_UNITS {
            break;
        }
    }

    let centre_part_mean = centre_part_total * inverse_part_pixels;
    let moved_part_mean = moved_part_total * inverse_part_pixels;

    sync_cube();

    reduce_pair(centre_sums, moved_sums, unit);

    let centre_whole = read_unchecked(centre_sums, 0);
    let moved_whole = read_unchecked(moved_sums, 0);
    let centre_mean = centre_whole * inverse_pixels;
    let moved_mean = moved_whole * inverse_pixels;

    sync_cube();

    let part_gap = centre_part_mean - moved_part_mean;
    let scaled_gap = UNIT_PIXEL_COUNT * part_gap;
    let mut part_spread = scaled_gap * part_gap;
    let mut centre_spread = 0.0_f32;
    let mut moved_spread = 0.0_f32;
    let mut spread_offset = 0;
    loop {
        let pixel = first_pixel + spread_offset;
        let samples = pixel_pair(centre, neighbour, pair, pixel);
        let centre_deviation = samples.centre - centre_mean;
        let moved_deviation = samples.moved - moved_mean;
        let centre_part_deviation = samples.centre - centre_part_mean;
        let moved_part_deviation = samples.moved - moved_part_mean;
        centre_spread = ffma(centre_deviation, centre_deviation, centre_spread);
        moved_spread = ffma(moved_deviation, moved_deviation, moved_spread);
        part_spread = ffma(centre_part_deviation, centre_part_deviation, part_spread);
        part_spread = ffma(moved_part_deviation, moved_part_deviation, part_spread);
        spread_offset += 1;

        if spread_offset >= UNIT_PIXELS {
            break;
        }
    }

    write_unchecked(centre_sums, unit, centre_spread);
    write_unchecked(moved_sums, unit, moved_spread);
    write_unchecked(part_sums, unit, part_spread);

    sync_cube();

    let holds_part = unit < PART_COUNT;
    let part = if holds_part { unit } else { 0 };
    let part_first = part * PART_UNITS;
    let mut part_energy = 0.0_f32;
    let mut part_member = 0;
    loop {
        let member_energy = read_unchecked(part_sums, part_first + part_member);
        part_energy += member_energy;
        part_member += 1;

        if part_member >= PART_UNITS {
            break;
        }
    }

    let least_candidate = if holds_part { part_energy } else { f32::MAX };
    write_unchecked(part_least, unit, least_candidate);

    sync_cube();

    reduce_pair(centre_sums, moved_sums, unit);
    reduce_least(part_least, unit);

    if unit == 0 {
        let mean_gap = centre_mean - moved_mean;
        let scaled_mean_gap = PIXEL_COUNT * mean_gap;
        let centre_energy = read_unchecked(centre_sums, 0);
        let moved_energy = read_unchecked(moved_sums, 0);
        let spread_energy = centre_energy + moved_energy;
        let energy = ffma(scaled_mean_gap, mean_gap, spread_energy);
        let least = read_unchecked(part_least, 0);

        write_unchecked(out_energies, block_index, energy);
        write_unchecked(out_part_energies, block_index, least);
    }
}

/// The centre and neighbour samples of the `pixel`th pixel of `pair`, read part by part.
#[inline(always)]
fn pixel_pair(centre: &[f32], neighbour: &[f32], pair: BlockPair, pixel: u32) -> PixelPair {
    let centre_sample = block_sample(centre, pair.origin_x, pair.origin_y, pair, pixel);
    let moved_sample = block_sample(neighbour, pair.moved_x, pair.moved_y, pair, pixel);

    PixelPair {
        centre: centre_sample,
        moved: moved_sample,
    }
}

/// The `plane` sample of the `pixel`th pixel of the block at `(base_x, base_y)`, read part by part.
#[inline(always)]
fn block_sample(plane: &[f32], base_x: i32, base_y: i32, pair: BlockPair, pixel: u32) -> f32 {
    let pixel_x = part_major_x(pixel);
    let pixel_y = part_major_y(pixel);
    let sample_x = base_x + pixel_x;
    let sample_y = base_y + pixel_y;

    sample(plane, sample_x, sample_y, pair.width, pair.height)
}

/// The column in its block of the `pixel`th pixel when the block is read part by part.
#[inline(always)]
fn part_major_x(pixel: u32) -> i32 {
    let part_pixels = UNRELATED_PART * UNRELATED_PART;
    let parts_across = BLOCK / UNRELATED_PART;
    let part = pixel / part_pixels;
    let within = pixel % part_pixels;
    let part_column = part % parts_across;

    (part_column * UNRELATED_PART + within % UNRELATED_PART) as i32
}

/// The row in its block of the `pixel`th pixel when the block is read part by part.
#[inline(always)]
fn part_major_y(pixel: u32) -> i32 {
    let part_pixels = UNRELATED_PART * UNRELATED_PART;
    let parts_across = BLOCK / UNRELATED_PART;
    let part = pixel / part_pixels;
    let within = pixel % part_pixels;
    let part_row = part / parts_across;

    (part_row * UNRELATED_PART + within / UNRELATED_PART) as i32
}

/// The `plane` sample at `(x, y)`, clamped to the plane.
#[inline(always)]
fn sample(plane: &[f32], x: i32, y: i32, width: u32, height: u32) -> f32 {
    let clamped_x = clamp_position(x, width);
    let clamped_y = clamp_position(y, height);

    read_unchecked(plane, clamped_y * width + clamped_x)
}

/// Sums both arrays of [UNRELATED_UNITS] partials into their first slot.
#[inline(always)]
fn reduce_pair(first: &mut [f32; 256], second: &mut [f32; 256], unit: u32) {
    unroll!(ROUND in 0..8 => {
        const STRIDE: u32 = UNRELATED_UNITS >> (ROUND + 1);

        if unit < STRIDE {
            let partner = unit + STRIDE;
            let first_own = read_unchecked(first, unit);
            let first_partner = read_unchecked(first, partner);
            let first_total = first_own + first_partner;
            write_unchecked(first, unit, first_total);

            let second_own = read_unchecked(second, unit);
            let second_partner = read_unchecked(second, partner);
            let second_total = second_own + second_partner;
            write_unchecked(second, unit, second_total);
        }

        sync_cube();
    });
}

/// Moves the least of [UNRELATED_UNITS] values into the first slot.
#[inline(always)]
fn reduce_least(values: &mut [f32; 256], unit: u32) {
    unroll!(ROUND in 0..8 => {
        const STRIDE: u32 = UNRELATED_UNITS >> (ROUND + 1);

        if unit < STRIDE {
            let partner = read_unchecked(values, unit + STRIDE);
            let current = read_unchecked(values, unit);
            let least = if partner < current { partner } else { current };
            write_unchecked(values, unit, least);
        }

        sync_cube();
    });
}
