use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{CB, CR, FIELDS};
use crate::helpers::{read_unchecked, write_unchecked};
use crate::noise::{CELL_SIZE, NOISE_BLOCK};

/// The values each block of colour means holds, luma then Cb then Cr.
const COLOUR_MEAN_FIELDS: u32 = 3;

/// The Cb and Cr code of a neutral grey.
const CHROMA_CENTRE: f32 = 128.0;

/// The cells along one side of a noise block.
const CELLS_PER_BLOCK: u32 = NOISE_BLOCK / CELL_SIZE;

/// Push constants for [scene_cell_colour].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellColourParams {
    pub cells_x: u32,
    pub cells_y: u32,
    pub blocks_x: u32,
}

/// Writes each cell's Cb and Cr in 8-bit codes from the means of the 16x16 block holding it.
///
/// `means` holds [COLOUR_MEAN_FIELDS] values per block of a `blocks_x` wide grid, with chroma
/// centred on 0. Each thread reads for a clamped cell before its bounds check, so the descriptors
/// load ahead of any branch. The grid holds at least one cell.
#[spirv(compute(threads(64)))]
pub fn scene_cell_colour(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &CellColourParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] means: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] readings: &mut [f32],
) {
    let cells = params.cells_x * params.cells_y;
    let cell = global_id.x;
    let source_cell = cell.min(cells - 1);

    let cell_x = source_cell % params.cells_x;
    let cell_y = source_cell / params.cells_x;
    let block_x = cell_x / CELLS_PER_BLOCK;
    let block_y = cell_y / CELLS_PER_BLOCK;
    let block = block_y * params.blocks_x + block_x;
    let mean_base = block * COLOUR_MEAN_FIELDS;
    let blue_mean = read_unchecked(means, mean_base + 1);
    let red_mean = read_unchecked(means, mean_base + 2);

    if cell < cells {
        let reading_base = cell * FIELDS;
        write_unchecked(readings, reading_base + CB, blue_mean + CHROMA_CENTRE);
        write_unchecked(readings, reading_base + CR, red_mean + CHROMA_CENTRE);
    }
}
