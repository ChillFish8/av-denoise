use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::select::{clear_batch, order_key, out_words, resolve_queries, select_result};
use super::{LAST_ROW_PASS, READING_BANDS, READING_FLAT_CUT, READING_WORDS, SPECTRUM_BANDS};
use crate::helpers::{
    fsqrt,
    plane_shuffle_xor,
    read_unchecked,
    sync_cube,
    udiv_unchecked,
    unroll,
    urem_unchecked,
    write_unchecked,
};
use crate::shared::dct8::dct8_reg_fwd;
use crate::shared::transpose::transpose8_shuffle;
use crate::sized::sized_entries;

/// The side of one spectrum cell in pixels.
const SPECTRUM_CELL: u32 = 8;

/// The words each cell keeps, its AC energy then its energy in each band.
const SPECTRUM_CELL_WORDS: u32 = SPECTRUM_BANDS + 1;

/// Threads in one [noise_spectrum_cells] workgroup, eight lanes per cell.
const SPECTRUM_CUBE_THREADS: u32 = 256;

/// Cells one [noise_spectrum_cells] workgroup transforms.
const SPECTRUM_CUBE_CELLS: u32 = SPECTRUM_CUBE_THREADS / SPECTRUM_CELL;

const _: () = assert!(
    SPECTRUM_CELL == 8,
    "the bit shifts and 8-lane shuffles assume 8x8 cells"
);

/// Threads of the finish that sum the selected cells.
const SPECTRUM_SUM_THREADS: u32 = 256;

/// Shared floats of the finish, one cell's words per summing thread.
const PARTIAL_FLOATS: usize = (SPECTRUM_SUM_THREADS * SPECTRUM_CELL_WORDS) as usize;

/// The tags of the spectrum batch, one for every cell.
const SPECTRUM_TAGS: u32 = 1;

/// The queries of the spectrum batch, the lower quartile of the AC energy.
const SPECTRUM_QUERIES: u32 = 1;

/// Shared words of the finish's published slot.
const SPECTRUM_OUT: usize = out_words(SPECTRUM_QUERIES);

/// Push constants for the spectrum entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SpectrumParams {
    /// The ring slot of the frame, and the reading slot the finish writes.
    pub slot: u32,
}

/// Transforms each whole 8x8 luma cell of the frame in `slot` and keys its AC energy into the
/// spectrum batch.
///
/// Eight lanes take one cell through an orthonormal 2D DCT. Each cell writes its AC energy and its
/// energy in each band `u + v` from 1 to 14 to `cells`, then its AC energy's order key with tag 0 to
/// the batch. Every thread also clears its grid-stride share of the batch's histogram and state.
///
/// The dispatch must hold one workgroup per 32 cells, and at least one. Lanes past the last cell
/// read pixel 0 and drop it, so the input descriptor loads ahead of any branch.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn noise_spectrum_cells(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &SpectrumParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] cells: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] keys: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tags: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] histogram: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] state: &mut [u32],
) {
    let raw_cells_x = width >> 3;
    let cells_x = raw_cells_x.max(1);
    let cells_y = height >> 3;
    let cell_count = raw_cells_x * cells_y;
    let lanes = cell_count.max(1);
    let workgroups = lanes.div_ceil(SPECTRUM_CUBE_CELLS);

    let stride = workgroups * SPECTRUM_CUBE_THREADS;
    let first = workgroup_id.x * SPECTRUM_CUBE_THREADS + thread_id;
    clear_batch::<SPECTRUM_TAGS, SPECTRUM_QUERIES>(histogram, state, first, stride);

    let group = thread_id >> 3;
    let sub = thread_id & (SPECTRUM_CELL - 1);
    let cell = workgroup_id.x * SPECTRUM_CUBE_CELLS + group;
    let in_frame = cell < cell_count;
    let cell_x = urem_unchecked(cell, cells_x);
    let cell_y = udiv_unchecked(cell, cells_x);
    let column = cell_x * SPECTRUM_CELL + sub;
    let first_row = cell_y * SPECTRUM_CELL;

    let mut values = [0.0_f32; SPECTRUM_CELL as usize];
    unroll!(ROW in 0..8 => {
        let y = first_row + ROW;
        let pixel = (params.slot * height + y) * width + column;
        let source = if in_frame { pixel } else { 0 };
        let sample = read_unchecked(input, source);
        values[ROW as usize] = if in_frame { sample } else { 0.0 };
    });

    dct8_reg_fwd(&mut values);
    transpose8_shuffle(&mut values, sub);
    dct8_reg_fwd(&mut values);

    let mut sq0 = [0.0_f32; 8];
    unroll!(I in 0..8 => {
        let coefficient = values[I as usize];
        sq0[I as usize] = coefficient * coefficient;
    });

    // Fold anti-diagonal band sums `sub + i` across the 8-lane cell with 3 XOR stages.
    let mut sq1 = [0.0_f32; 9];
    sq1[0] = sq0[0];
    unroll!(I in 0..7 => {
        let partner = plane_shuffle_xor(sq0[I as usize], 1);
        sq1[(I + 1) as usize] = sq0[(I + 1) as usize] + partner;
    });
    sq1[8] = plane_shuffle_xor(sq0[7], 1);

    let mut sq2 = [0.0_f32; 11];
    sq2[0] = sq1[0];
    sq2[1] = sq1[1];
    unroll!(I in 0..7 => {
        let partner = plane_shuffle_xor(sq1[I as usize], 2);
        sq2[(I + 2) as usize] = sq1[(I + 2) as usize] + partner;
    });
    sq2[9] = plane_shuffle_xor(sq1[7], 2);
    sq2[10] = plane_shuffle_xor(sq1[8], 2);

    let mut bands = [0.0_f32; SPECTRUM_CELL_WORDS as usize];
    bands[0] = sq2[0];
    bands[1] = sq2[1];
    bands[2] = sq2[2];
    bands[3] = sq2[3];
    unroll!(I in 0..7 => {
        let partner = plane_shuffle_xor(sq2[I as usize], 4);
        bands[(I + 4) as usize] = sq2[(I + 4) as usize] + partner;
    });
    bands[11] = plane_shuffle_xor(sq2[7], 4);
    bands[12] = plane_shuffle_xor(sq2[8], 4);
    bands[13] = plane_shuffle_xor(sq2[9], 4);
    bands[14] = plane_shuffle_xor(sq2[10], 4);

    if in_frame & (sub == 0) {
        let base = cell * SPECTRUM_CELL_WORDS;
        let mut ac = 0.0_f32;

        unroll!(BAND in 1..15 => {
            let energy = bands[BAND as usize];
            write_unchecked(cells, base + BAND, energy);
            ac += energy;
        });

        let key = order_key(ac);
        write_unchecked(cells, base, ac);
        write_unchecked(keys, cell, key);
        write_unchecked(tags, cell, 0);
    }
}

/// Writes the band rms of the cells at or below the lower quartile of the AC energy into the band
/// words of `slot`'s reading, and that cut into its flat cut word.
///
/// A band's rms is the root of its mean coefficient square over those cells. A frame with no whole
/// cell writes 0 into every band word and the flat cut. The workgroup takes `CUBE_THREADS` threads,
/// the first 256 of which sum the cells.
///
/// Each summing thread reads its first cell from a clamped index before the bounds check, so the
/// cells descriptor loads ahead of the loop. The last digit never reads `queries` or `tag_ranges`,
/// so they come last and the compiled entries bind only the first four buffers.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
fn noise_spectrum_finish<const CUBE_THREADS: usize>(
    thread_id: u32,
    params: &SpectrumParams,
    cell_count: u32,
    cells: &[f32],
    histogram: &[i32],
    state: &[u32],
    readings: &mut [f32],
    queries: &[u32],
    tag_ranges: &[u32],
    wanted: &mut [u32; SPECTRUM_QUERIES as usize],
    out: &mut [u32; SPECTRUM_OUT],
    partials: &mut [f32; PARTIAL_FLOATS],
    sums: &mut [u32; CUBE_THREADS],
) {
    if thread_id == 0 {
        write_unchecked(wanted, 0, 0);
    }

    sync_cube();

    resolve_queries::<
        CUBE_THREADS,
        SPECTRUM_TAGS,
        SPECTRUM_QUERIES,
        { SPECTRUM_QUERIES as usize },
        SPECTRUM_OUT,
    >(
        thread_id,
        histogram,
        0,
        state,
        queries,
        tag_ranges,
        wanted,
        SPECTRUM_QUERIES,
        LAST_ROW_PASS,
        out,
        sums,
    );

    let (threshold, count) = select_result(out, 0);
    let selecting = count > 0;

    if thread_id < SPECTRUM_SUM_THREADS {
        let mut cell_sums = [0.0_f32; SPECTRUM_CELL_WORDS as usize];
        let last_cell = cell_count.max(1) - 1;
        let first_cell = thread_id.min(last_cell);
        let mut ac = read_unchecked(cells, first_cell * SPECTRUM_CELL_WORDS);

        // Word 0 counts the selected cells, in place of their AC energy.
        let mut cell = thread_id;
        if cell < cell_count {
            loop {
                let base = cell * SPECTRUM_CELL_WORDS;

                if selecting & (ac <= threshold) {
                    cell_sums[0] += 1.0;

                    unroll!(BAND in 1..15 => {
                        cell_sums[BAND as usize] += read_unchecked(cells, base + BAND);
                    });
                }

                cell += SPECTRUM_SUM_THREADS;

                if cell >= cell_count {
                    break;
                }

                ac = read_unchecked(cells, cell * SPECTRUM_CELL_WORDS);
            }
        }

        unroll!(WORD in 0..15 => {
            write_unchecked(partials, thread_id * SPECTRUM_CELL_WORDS + WORD, cell_sums[WORD as usize]);
        });
    }

    sync_cube();

    if thread_id < SPECTRUM_BANDS {
        let band = thread_id + 1;
        let mut selected = 0.0_f32;
        let mut energy = 0.0_f32;

        let mut partial = 0;
        loop {
            let base = partial * SPECTRUM_CELL_WORDS;
            selected += read_unchecked(partials, base);
            energy += read_unchecked(partials, base + band);
            partial += 1;

            if partial >= SPECTRUM_SUM_THREADS {
                break;
            }
        }

        // The band holds one coefficient per `(u, v)` pair with `u + v` equal to it.
        let coefficients = (band + 1).min(2 * SPECTRUM_CELL - 1 - band);
        let coefficient_count = coefficients as f32;
        let samples = selected * coefficient_count;
        let divisor = if samples > 0.0 { samples } else { 1.0 };
        let rms = fsqrt(energy / divisor);

        let word = params.slot * READING_WORDS + READING_BANDS + thread_id;
        write_unchecked(readings, word, rms);
    }

    if thread_id == 0 {
        let cut = if selecting { threshold } else { 0.0 };
        let word = params.slot * READING_WORDS + READING_FLAT_CUT;
        write_unchecked(readings, word, cut);
    }
}

/// Emits one `noise_spectrum_finish` entry per workgroup size, with `sums` sized to it.
macro_rules! finish_entries {
    ($($threads:literal),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                noise_spectrum_finish(
                    #[spirv(local_invocation_index)] thread_id: u32,
                    #[spirv(push_constant)] params: &SpectrumParams,
                    #[spirv(spec_constant(id = 0))] cell_count: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] cells: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] histogram: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] state: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] readings: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] queries: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] tag_ranges: &[u32],
                    #[spirv(workgroup)] wanted: &mut [u32; SPECTRUM_QUERIES as usize],
                    #[spirv(workgroup)] out: &mut [u32; SPECTRUM_OUT],
                    #[spirv(workgroup)] partials: &mut [f32; PARTIAL_FLOATS],
                    #[spirv(workgroup)] sums: &mut [u32; $threads],
                ),
                [($threads, $threads, $threads)],
            );
        )*
    };
}

finish_entries!(256, 1024);
