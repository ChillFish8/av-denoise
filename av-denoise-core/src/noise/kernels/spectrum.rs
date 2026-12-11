use cubecl::prelude::*;

use super::select::{clear_batch, order_key, resolve_queries, select_result};
use crate::collab::constants::dct8_basis;
use crate::noise::reading::{
    READING_BANDS,
    READING_FLAT_CUT,
    READING_WORDS,
    SPECTRUM_BANDS,
    SPECTRUM_QUERIES,
    SPECTRUM_TAGS,
};
use crate::noise::select::SELECT_SLOT_WORDS;

/// The side of one spectrum cell in pixels.
pub(crate) const SPECTRUM_CELL: u32 = 8;
/// The words each cell keeps, its AC energy then its energy in each band.
pub(crate) const SPECTRUM_CELL_WORDS: u32 = SPECTRUM_BANDS + 1;
/// Threads in one cube of [noise_spectrum_cells], eight lanes per cell.
pub(crate) const SPECTRUM_CUBE_THREADS: u32 = 256;
/// Cells one cube of [noise_spectrum_cells] transforms.
pub(crate) const SPECTRUM_CUBE_CELLS: u32 = SPECTRUM_CUBE_THREADS / SPECTRUM_CELL;
/// Threads of [noise_spectrum_finish] that sum the selected cells.
const SPECTRUM_SUM_THREADS: u32 = 256;
/// The floats one 8-lane group's transpose region takes.
const TRANSPOSE_REGION: u32 = 65;

/// The whole 8x8 cells of a `width` by `height` plane.
pub(crate) const fn spectrum_cells(width: u32, height: u32) -> u32 {
    let cells_x = width / SPECTRUM_CELL;
    let cells_y = height / SPECTRUM_CELL;

    cells_x * cells_y
}

#[cube]
fn dct8_reg_fwd(line: &mut [f32]) {
    let mut pair_sums = Array::<f32>::new(4usize);
    let mut pair_diffs = Array::<f32>::new(4usize);
    #[unroll]
    for k in 0..4u32 {
        let low = line[k as usize];
        let high = line[comptime!(7 - k) as usize];
        pair_sums[k as usize] = low + high;
        pair_diffs[k as usize] = low - high;
    }

    #[unroll]
    for m in 0..4u32 {
        let even_row = comptime!(2 * m);
        let odd_row = comptime!(2 * m + 1);
        let mut even_sum = 0.0f32;
        let mut odd_sum = 0.0f32;
        #[unroll]
        for k in 0..4u32 {
            let even_tap = comptime!(dct8_basis(even_row, k) as f32);
            let odd_tap = comptime!(dct8_basis(odd_row, k) as f32);
            even_sum += pair_sums[k as usize] * even_tap;
            odd_sum += pair_diffs[k as usize] * odd_tap;
        }

        line[even_row as usize] = even_sum;
        line[odd_row as usize] = odd_sum;
    }
}

#[cube]
fn transpose8(buf: &mut Shared<[f32]>, v: &mut [f32], sub: u32, slot: u32) {
    let region_start = slot * 65u32;
    #[unroll]
    for i in 0..8u32 {
        buf[(region_start + i * 8u32 + sub) as usize] = v[i as usize];
    }
    sync_cube();

    #[unroll]
    for i in 0..8u32 {
        v[i as usize] = buf[(region_start + sub * 8u32 + i) as usize];
    }
    sync_cube();
}

/// Transforms each whole 8x8 luma cell of the frame in `slot` and keys its AC energy into the
/// spectrum batch.
///
/// Eight lanes take one cell through an orthonormal 2D DCT. Each cell writes its AC energy and its
/// energy in each band `u + v` from 1 to 14 to `cells`, then its AC energy's order key with tag 0 to
/// the batch. Every thread also clears its grid-stride share of the batch's histogram and state.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding or a comptime shape"
)]
pub fn noise_spectrum_cells(
    input: &[f32],
    cells: &mut [f32],
    keys: &mut [u32],
    tags: &mut [u32],
    histogram: &mut [i32],
    state: &mut [u32],
    slot: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] channels: u32,
) {
    let cells_x = comptime!(u32::max(width / SPECTRUM_CELL, 1));
    let cell_count = comptime!(spectrum_cells(width, height));
    let region_floats = comptime!(SPECTRUM_CUBE_CELLS * TRANSPOSE_REGION);
    let mut transpose = Shared::<[f32]>::new_slice(region_floats as usize);

    let stride = CUBE_COUNT_X * CUBE_DIM_X;
    let first = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
    clear_batch(histogram, state, first, stride, SPECTRUM_TAGS, SPECTRUM_QUERIES);

    let group = UNIT_POS_X / SPECTRUM_CELL;
    let sub = UNIT_POS_X % SPECTRUM_CELL;
    let cell = CUBE_POS_X * SPECTRUM_CUBE_CELLS + group;
    let in_frame = cell < cell_count;
    let column = (cell % cells_x) * SPECTRUM_CELL + sub;
    let first_row = (cell / cells_x) * SPECTRUM_CELL;

    let mut line = Array::<f32>::new(SPECTRUM_CELL as usize);
    let values = line.as_mut_slice();

    #[unroll]
    for row in 0..SPECTRUM_CELL {
        let y = first_row + row;
        let pixel = (slot * height + y) * width + column;
        let mut sample = 0.0f32;

        if in_frame {
            sample = input[(pixel * channels) as usize];
        }

        values[row as usize] = sample;
    }

    dct8_reg_fwd(values);
    transpose8(&mut transpose, values, sub, group);
    dct8_reg_fwd(values);

    let region_start = group * TRANSPOSE_REGION;

    #[unroll]
    for i in 0..SPECTRUM_CELL {
        let coefficient = values[i as usize];
        transpose[(region_start + sub * SPECTRUM_CELL + i) as usize] = coefficient * coefficient;
    }

    sync_cube();

    if in_frame && sub == 0 {
        let mut bands = Array::<f32>::new(SPECTRUM_CELL_WORDS as usize);

        #[unroll]
        for band in 0..SPECTRUM_CELL_WORDS {
            bands[band as usize] = 0.0f32;
        }

        // Each lane wrote its coefficients at `(sub, i)`, and the band of either order is `sub + i`.
        #[unroll]
        for lane in 0..SPECTRUM_CELL {
            #[unroll]
            for i in 0..SPECTRUM_CELL {
                let band = comptime!(lane + i);
                let energy = transpose[(region_start + lane * SPECTRUM_CELL + i) as usize];
                bands[band as usize] += energy;
            }
        }

        let base = cell * SPECTRUM_CELL_WORDS;
        let mut ac = 0.0f32;

        #[unroll]
        for band in 1..SPECTRUM_CELL_WORDS {
            let energy = bands[band as usize];
            cells[(base + band) as usize] = energy;
            ac += energy;
        }

        cells[base as usize] = ac;
        keys[cell as usize] = order_key(ac);
        tags[cell as usize] = 0u32;
    }
}

/// Writes the band rms of the cells at or below the lower quartile of the AC energy into the band
/// words of `slot`'s reading, and that cut into its flat cut word.
///
/// A band's rms is the root of its mean coefficient square over those cells. Picking the flattest
/// cells reads white noise at about 0.89 of its sigma. A frame with no whole cell writes 0 into
/// every band word and the flat cut. The cube takes
/// [resolve_cube_threads](crate::noise::select::resolve_cube_threads) threads.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding or a comptime shape"
)]
pub fn noise_spectrum_finish(
    cells: &[f32],
    histogram: &[i32],
    state: &[u32],
    queries: &[u32],
    tag_ranges: &[u32],
    readings: &mut [f32],
    slot: u32,
    #[comptime] cell_count: u32,
    #[comptime] cube_threads: u32,
) {
    let thread = UNIT_POS_X;
    let partial_floats = comptime!(SPECTRUM_SUM_THREADS * SPECTRUM_CELL_WORDS);
    let mut wanted = Shared::<[u32]>::new_slice(SPECTRUM_QUERIES as usize);
    let out_words = comptime!(SPECTRUM_QUERIES * SELECT_SLOT_WORDS);
    let mut out = Shared::<[u32]>::new_slice(out_words as usize);
    let mut partials = Shared::<[f32]>::new_slice(partial_floats as usize);

    if thread == 0 {
        wanted[0] = 0u32;
    }

    sync_cube();

    resolve_queries(
        histogram,
        0u32,
        state,
        queries,
        tag_ranges,
        &wanted,
        SPECTRUM_QUERIES,
        2u32,
        &mut out,
        SPECTRUM_TAGS,
        SPECTRUM_QUERIES,
        cube_threads,
    );

    let (threshold, count) = select_result(&out, 0u32);
    let selecting = count > 0u32;

    if thread < SPECTRUM_SUM_THREADS {
        let mut sums = Array::<f32>::new(SPECTRUM_CELL_WORDS as usize);

        #[unroll]
        for word in 0..SPECTRUM_CELL_WORDS {
            sums[word as usize] = 0.0f32;
        }

        // Word 0 counts the selected cells, in place of their AC energy.
        let mut cell = thread;
        while cell < cell_count {
            let base = cell * SPECTRUM_CELL_WORDS;
            let ac = cells[base as usize];

            if selecting && ac <= threshold {
                sums[0usize] += 1.0f32;

                #[unroll]
                for band in 1..SPECTRUM_CELL_WORDS {
                    sums[band as usize] += cells[(base + band) as usize];
                }
            }

            cell += SPECTRUM_SUM_THREADS;
        }

        #[unroll]
        for word in 0..SPECTRUM_CELL_WORDS {
            partials[(thread * SPECTRUM_CELL_WORDS + word) as usize] = sums[word as usize];
        }
    }

    sync_cube();

    if thread < SPECTRUM_BANDS {
        let band = thread + 1;
        let mut selected = 0.0f32;
        let mut energy = 0.0f32;

        for partial in 0..SPECTRUM_SUM_THREADS {
            let base = partial * SPECTRUM_CELL_WORDS;
            selected += partials[base as usize];
            energy += partials[(base + band) as usize];
        }

        // The band holds one coefficient per `(u, v)` pair with `u + v` equal to it.
        let coefficients = u32::min(band + 1, 2 * SPECTRUM_CELL - 1 - band);
        let coefficient_count = f32::cast_from(coefficients);
        let samples = selected * coefficient_count;
        let divisor = select(samples > 0.0f32, samples, 1.0f32);
        let rms = f32::sqrt(energy / divisor);

        readings[(slot * READING_WORDS + READING_BANDS + thread) as usize] = rms;
    }

    if thread == 0 {
        let cut = select(selecting, threshold, 0.0f32);
        readings[(slot * READING_WORDS + READING_FLAT_CUT) as usize] = cut;
    }
}
