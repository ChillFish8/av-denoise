use super::reading::SPECTRUM_BANDS;

/// The side of one spectrum cell in pixels.
pub(crate) const SPECTRUM_CELL: u32 = 8;

/// The words each cell keeps, its AC energy then its energy in each band.
pub(crate) const SPECTRUM_CELL_WORDS: u32 = SPECTRUM_BANDS + 1;

/// Threads in one cube of `noise_spectrum_cells`, eight lanes per cell.
pub(crate) const SPECTRUM_CUBE_THREADS: u32 = 256;

/// Cells one cube of `noise_spectrum_cells` transforms.
pub(crate) const SPECTRUM_CUBE_CELLS: u32 = SPECTRUM_CUBE_THREADS / SPECTRUM_CELL;

/// The whole 8x8 cells of a `width` by `height` plane.
pub(crate) const fn spectrum_cells(width: u32, height: u32) -> u32 {
    let cells_x = width / SPECTRUM_CELL;
    let cells_y = height / SPECTRUM_CELL;

    cells_x * cells_y
}
