use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{CB, CR, FIELDS, LUMA};
use crate::helpers::{read_unchecked, write_unchecked};
use crate::noise::{CELL_SIZE, CHROMA_CENTRE, COLOUR_MEAN_FIELDS, NOISE_BLOCK};

/// The cells along one side of a noise block.
const CELLS_PER_BLOCK: u32 = NOISE_BLOCK / CELL_SIZE;

/// Push constants for [scene_cell_colour].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellColourParams {
    /// The cell columns of the frame.
    pub cells_x: u32,
    /// The cell rows of the frame.
    pub cells_y: u32,
    /// The block columns of the means grid.
    pub blocks_x: u32,
    /// Non-zero when the kernel also writes each block's luma mean.
    pub write_luma: u32,
}

/// Writes each cell's Cb and Cr in 8-bit codes from the means of the 16x16 block holding it.
///
/// `means` holds [COLOUR_MEAN_FIELDS] values per block of a `blocks_x` wide grid, with chroma
/// centred on 0. When `write_luma` is non-zero, it also writes the block's luma mean. Each thread
/// reads for a clamped cell before its bounds check, so the descriptors load ahead of any branch.
/// The grid holds at least one cell.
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
    let luma_mean = read_unchecked(means, mean_base);
    let blue_mean = read_unchecked(means, mean_base + 1);
    let red_mean = read_unchecked(means, mean_base + 2);

    if cell < cells {
        let reading_base = cell * FIELDS;
        if params.write_luma != 0 {
            write_unchecked(readings, reading_base + LUMA, luma_mean);
        }
        write_unchecked(readings, reading_base + CB, blue_mean + CHROMA_CENTRE);
        write_unchecked(readings, reading_base + CR, red_mean + CHROMA_CENTRE);
    }
}

/// Fused dual-channel variant of [scene_cell_colour] that reads `means` once and writes both
/// `readings_cb` and `readings_cr` in a single dispatch.
#[spirv(compute(threads(64)))]
pub fn scene_cell_colour_c2(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &CellColourParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] means: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] readings_cb: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] readings_cr: &mut [f32],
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
    let luma_mean = read_unchecked(means, mean_base);
    let blue_mean = read_unchecked(means, mean_base + 1);
    let red_mean = read_unchecked(means, mean_base + 2);

    if cell < cells {
        let reading_base = cell * FIELDS;
        let cb_code = blue_mean + CHROMA_CENTRE;
        let cr_code = red_mean + CHROMA_CENTRE;
        if params.write_luma != 0 {
            write_unchecked(readings_cb, reading_base + LUMA, luma_mean);
            write_unchecked(readings_cr, reading_base + LUMA, luma_mean);
        }
        write_unchecked(readings_cb, reading_base + CB, cb_code);
        write_unchecked(readings_cb, reading_base + CR, cr_code);
        write_unchecked(readings_cr, reading_base + CB, cb_code);
        write_unchecked(readings_cr, reading_base + CR, cr_code);
    }
}
