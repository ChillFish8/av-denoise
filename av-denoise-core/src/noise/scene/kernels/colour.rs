use cubecl::prelude::*;

use crate::noise::colour::{COLOUR_CHROMA_CENTRE, COLOUR_MEAN_FIELDS};
use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS};

/// Units in one cube of [scene_cell_colour], one per cell.
pub const COLOUR_UNITS: u32 = 64;

/// The cells along one side of a 16x16 noise block.
const CELLS_PER_BLOCK: u32 = 2;

/// Writes each cell's Cb and Cr in 8-bit codes from the means of the 16x16 block holding it.
///
/// `means` holds [COLOUR_MEAN_FIELDS] values per block of a `blocks_x` wide grid, with chroma
/// centred on 0.
#[cube(launch_unchecked)]
pub fn scene_cell_colour(means: &[f32], readings: &mut [f32], cells_x: u32, cells_y: u32, blocks_x: u32) {
    let cell = ABSOLUTE_POS_X;
    if cell >= cells_x * cells_y {
        terminate!();
    }

    let cell_x = cell % cells_x;
    let cell_y = cell / cells_x;
    let block_x = cell_x / CELLS_PER_BLOCK;
    let block_y = cell_y / CELLS_PER_BLOCK;
    let block = block_y * blocks_x + block_x;
    let mean_base = (block * COLOUR_MEAN_FIELDS) as usize;
    let reading_base = (cell * FIELDS) as usize;

    readings[reading_base + CB as usize] = means[mean_base + 1] + COLOUR_CHROMA_CENTRE;
    readings[reading_base + CR as usize] = means[mean_base + 2] + COLOUR_CHROMA_CENTRE;
}
