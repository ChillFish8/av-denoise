use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    ffma,
    plane_min_f32,
    plane_shuffle_xor,
    plane_sum,
    read_unchecked,
    sclamp,
    sync_cube,
    unroll,
    write_unchecked,
};

/// Units in one workgroup of [pass_unrelated_energy], a power of two.
const UNRELATED_UNITS: u32 = 256;

/// Subgroups one workgroup may span, covering 256 threads down to a subgroup width of 8.
const MAX_PLANES: usize = (UNRELATED_UNITS / 8) as usize;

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

/// The pixels of one block, as a float.
const PIXEL_COUNT: f32 = (BLOCK * BLOCK) as f32;

/// The pixels each unit reads, as a float.
const UNIT_PIXEL_COUNT: f32 = UNIT_PIXELS as f32;

const _: () = assert!(
    (BLOCK * BLOCK).is_power_of_two() && UNRELATED_PART.is_power_of_two(),
    "the means multiply by exact reciprocals"
);
const _: () = assert!(
    UNIT_PIXELS == 16 && PART_UNITS == 4 && UNRELATED_PART == 8,
    "each unit reads two 8-pixel rows and four units cover each part"
);

/// Push constants for [pass_unrelated_energy].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct UnrelatedEnergyParams {
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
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
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &UnrelatedEnergyParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] centre: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] neighbour: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_energies: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_part_energies: &mut [f32],
    #[spirv(workgroup)] centre_planes: &mut [f32; MAX_PLANES],
    #[spirv(workgroup)] moved_planes: &mut [f32; MAX_PLANES],
    #[spirv(workgroup)] spread_centre_planes: &mut [f32; MAX_PLANES],
    #[spirv(workgroup)] spread_moved_planes: &mut [f32; MAX_PLANES],
    #[spirv(workgroup)] part_least_planes: &mut [f32; MAX_PLANES],
) {
    let block_x = block_id.x;
    let block_y = block_id.y;
    let block_index = block_y * grid.x + block_x;
    let width = params.width;
    let height = params.height;
    let last_x = width as i32 - 1;
    let last_y = height as i32 - 1;
    let inverse_pixels = const { 1.0 / (BLOCK * BLOCK) as f32 };
    let inverse_part_pixels = const { 1.0 / (UNRELATED_PART * UNRELATED_PART) as f32 };
    let margin = ((BLOCK - STEP) / 2) as i32;
    let origin_x = (block_x * STEP) as i32 - margin;
    let origin_y = (block_y * STEP) as i32 - margin;
    let vector_index = block_index * 2;
    let vector_x = read_unchecked(vectors, vector_index);
    let vector_y = read_unchecked(vectors, vector_index + 1);
    let moved_x = origin_x + vector_x;
    let moved_y = origin_y + vector_y;

    let part = unit / PART_UNITS;
    let member = unit % PART_UNITS;
    let parts_across = BLOCK / UNRELATED_PART;
    let part_col = part % parts_across;
    let part_row = part / parts_across;
    let local_x0 = (part_col * UNRELATED_PART) as i32;
    let local_y0 = (part_row * UNRELATED_PART + member * 2) as i32;

    // Each plane's samples are read in a run of their own and kept in registers for the spread pass.
    let mut centre_pixels = [0.0_f32; UNIT_PIXELS as usize];
    let mut centre_total = 0.0_f32;
    unroll!(ROW in 0..2 => {
        let sample_y = sclamp(origin_y + local_y0 + ROW as i32, 0, last_y) as u32;
        let row_base = sample_y * width;

        unroll!(COL in 0..8 => {
            let sample_x = sclamp(origin_x + local_x0 + COL as i32, 0, last_x) as u32;
            let sample = read_unchecked(centre, row_base + sample_x);
            write_unchecked(&mut centre_pixels, ROW * 8 + COL, sample);
            centre_total += sample;
        });
    });

    let mut moved_pixels = [0.0_f32; UNIT_PIXELS as usize];
    let mut moved_total = 0.0_f32;
    unroll!(ROW in 0..2 => {
        let sample_y = sclamp(moved_y + local_y0 + ROW as i32, 0, last_y) as u32;
        let row_base = sample_y * width;

        unroll!(COL in 0..8 => {
            let sample_x = sclamp(moved_x + local_x0 + COL as i32, 0, last_x) as u32;
            let sample = read_unchecked(neighbour, row_base + sample_x);
            write_unchecked(&mut moved_pixels, ROW * 8 + COL, sample);
            moved_total += sample;
        });
    });

    let centre_pair = centre_total + plane_shuffle_xor(centre_total, 1);
    let centre_part_total = centre_pair + plane_shuffle_xor(centre_pair, 2);
    let moved_pair = moved_total + plane_shuffle_xor(moved_total, 1);
    let moved_part_total = moved_pair + plane_shuffle_xor(moved_pair, 2);
    let centre_part_mean = centre_part_total * inverse_part_pixels;
    let moved_part_mean = moved_part_total * inverse_part_pixels;

    let plane = unit / plane_dim;
    let planes = UNRELATED_UNITS / plane_dim;
    let plane_centre = plane_sum(centre_total);
    let plane_moved = plane_sum(moved_total);
    if plane_lane == 0 {
        write_unchecked(centre_planes, plane, plane_centre);
        write_unchecked(moved_planes, plane, plane_moved);
    }

    sync_cube();

    let mut centre_whole = 0.0_f32;
    let mut moved_whole = 0.0_f32;
    let mut plane_index = 0;
    loop {
        centre_whole += read_unchecked(centre_planes, plane_index);
        moved_whole += read_unchecked(moved_planes, plane_index);
        plane_index += 1;

        if plane_index >= planes {
            break;
        }
    }

    let centre_mean = centre_whole * inverse_pixels;
    let moved_mean = moved_whole * inverse_pixels;

    let part_gap = centre_part_mean - moved_part_mean;
    let scaled_gap = UNIT_PIXEL_COUNT * part_gap;
    let mut part_spread = scaled_gap * part_gap;
    let mut centre_spread = 0.0_f32;
    let mut moved_spread = 0.0_f32;
    unroll!(PIXEL in 0..16 => {
        let centre_sample = read_unchecked(&centre_pixels, PIXEL);
        let moved_sample = read_unchecked(&moved_pixels, PIXEL);
        let centre_deviation = centre_sample - centre_mean;
        let moved_deviation = moved_sample - moved_mean;
        let centre_part_deviation = centre_sample - centre_part_mean;
        let moved_part_deviation = moved_sample - moved_part_mean;
        centre_spread = ffma(centre_deviation, centre_deviation, centre_spread);
        moved_spread = ffma(moved_deviation, moved_deviation, moved_spread);
        part_spread = ffma(centre_part_deviation, centre_part_deviation, part_spread);
        part_spread = ffma(moved_part_deviation, moved_part_deviation, part_spread);
    });

    let part_energy_pair = part_spread + plane_shuffle_xor(part_spread, 1);
    let part_energy = part_energy_pair + plane_shuffle_xor(part_energy_pair, 2);

    let plane_centre_spread = plane_sum(centre_spread);
    let plane_moved_spread = plane_sum(moved_spread);
    let plane_part_least = plane_min_f32(part_energy);
    if plane_lane == 0 {
        write_unchecked(spread_centre_planes, plane, plane_centre_spread);
        write_unchecked(spread_moved_planes, plane, plane_moved_spread);
        write_unchecked(part_least_planes, plane, plane_part_least);
    }

    sync_cube();

    if unit == 0 {
        let mut centre_energy = 0.0_f32;
        let mut moved_energy = 0.0_f32;
        let mut least = f32::MAX;
        let mut plane_index = 0;

        loop {
            centre_energy += read_unchecked(spread_centre_planes, plane_index);
            moved_energy += read_unchecked(spread_moved_planes, plane_index);
            let candidate = read_unchecked(part_least_planes, plane_index);
            if candidate < least {
                least = candidate;
            }

            plane_index += 1;

            if plane_index >= planes {
                break;
            }
        }

        let mean_gap = centre_mean - moved_mean;
        let scaled_mean_gap = PIXEL_COUNT * mean_gap;
        let spread_energy = centre_energy + moved_energy;
        let energy = ffma(scaled_mean_gap, mean_gap, spread_energy);

        write_unchecked(out_energies, block_index, energy);
        write_unchecked(out_part_energies, block_index, least);
    }
}
