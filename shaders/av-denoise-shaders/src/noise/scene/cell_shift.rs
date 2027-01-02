use core::f32::consts::PI;

use crate::helpers::{ffma, fsin, read_unchecked, sclamp, sync_cube, unroll, write_unchecked};
use crate::noise::CELL_SIZE;

/// Threads in one scene cell reading workgroup, one per pixel of a cell.
pub(super) const CELL_UNITS: u32 = CELL_SIZE * CELL_SIZE;

/// Pixels either side of a cell on its shift tile.
pub(super) const SHIFT_MARGIN: u32 = 8;

/// The side of the shift tile, odd so the phase shift keeps the samples real.
pub(super) const SHIFT_TILE: u32 = CELL_SIZE + 2 * SHIFT_MARGIN + 1;

/// The pixels of one shift tile.
pub(super) const TILE_PIXELS: u32 = SHIFT_TILE * SHIFT_TILE;

/// Samples of the tile's rows once shifted along x, kept only in the cell's columns.
const ROW_PIXELS: u32 = SHIFT_TILE * CELL_SIZE;

/// The first word of the shift filter's taps, which follow the shifted rows in one array.
const TAPS_BASE: u32 = ROW_PIXELS;

/// The shared words of the shifted rows and the taps.
pub(super) const ROW_WORDS: usize = (ROW_PIXELS + CELL_UNITS) as usize;

/// Taps of the shift filter along one axis, one per distance from a tile pixel to a cell pixel.
pub(super) const SHIFT_TAPS: u32 = SHIFT_TILE + CELL_SIZE - 1;

/// The distance of tap 0 below the tap whose distance is 0.
const TAP_CENTRE: f32 = (SHIFT_TILE - 1 - SHIFT_MARGIN) as f32;

/// The scale from a plane's values between 0 and 1 to 8-bit codes.
pub(super) const CODE_SCALE: f32 = 255.0;

/// Distances below this read the shift filter's limit of 1 at 0.
const TAP_EPSILON: f32 = 1.0e-6;

const _: () = assert!(
    2 * SHIFT_TAPS == CELL_UNITS,
    "each thread computes one tap of one axis"
);

/// Where a member's shift tile starts and the sub-pixel offset it is shifted by.
#[derive(Copy, Clone)]
pub(super) struct MemberPlace {
    pub(super) tile_x: i32,
    pub(super) tile_y: i32,
    pub(super) offset_x: f32,
    pub(super) offset_y: f32,
}

impl MemberPlace {
    pub(super) const ZERO: MemberPlace = MemberPlace {
        tile_x: 0,
        tile_y: 0,
        offset_x: 0.0,
        offset_y: 0.0,
    };
}

/// The shared memory one member's phase shift works in.
pub(super) struct ShiftScratch<'a> {
    pub(super) tile: &'a mut [f32; TILE_PIXELS as usize],
    pub(super) rows: &'a mut [f32; ROW_WORDS],
}

/// The size of a plane and the side of its shift tile.
#[derive(Copy, Clone)]
pub(super) struct ShiftFrame {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) channel_stride: u32,
    pub(super) channel_offset: u32,
    pub(super) tile_size: f32,
}

/// Clamps `value` to a position between 0 and `limit - 1`.
#[inline(always)]
pub(super) fn clamp_to(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let clamped = sclamp(value, 0, last);

    clamped as u32
}

/// The weight of a periodic sinc on a tile of `tile_size` pixels at `distance`.
#[inline(always)]
fn periodic_sinc(distance: f32, tile_size: f32) -> f32 {
    let angle = PI * distance;
    let numerator = fsin(angle);
    let tile_angle = angle / tile_size;
    let tile_sine = fsin(tile_angle);
    let denominator = tile_size * tile_sine;
    let near_zero = distance.abs() < TAP_EPSILON;
    let safe_denominator = if near_zero { 1.0 } else { denominator };
    let ratio = numerator / safe_denominator;

    if near_zero { 1.0 } else { ratio }
}

/// Convolves one staged `25x25` shift tile using the taps already written at `rows[TAPS_BASE..]`.
#[inline(always)]
fn convolve_staged_tile(tile: &[f32; TILE_PIXELS as usize], rows: &mut [f32; ROW_WORDS], unit: u32) -> f32 {
    // Each lane filters three rows with one set of horizontal taps. The first eight lanes also
    // cover the 25th row of the odd-sized shift tile.
    let first_row_base = (unit >> 3) * SHIFT_TILE;
    let column = unit & (CELL_SIZE - 1);
    let mut sums = [0.0_f32; 4];

    unroll!(SOURCE in 0..25 => {
        let weight = read_unchecked(rows, TAPS_BASE + column + SHIFT_TILE - 1 - SOURCE);
        unroll!(ROW in 0..4 => {
            if ROW < 3 || unit < CELL_SIZE {
                let index = first_row_base + ROW * CELL_SIZE * SHIFT_TILE + SOURCE;
                let value = read_unchecked(tile, index);
                sums[ROW as usize] = ffma(value, weight, sums[ROW as usize]);
            }
        });
    });

    unroll!(ROW in 0..4 => {
        if ROW < 3 || unit < CELL_SIZE {
            write_unchecked(rows, unit + ROW * CELL_UNITS, sums[ROW as usize]);
        }
    });

    sync_cube();

    let row = unit >> 3;
    let mut total = 0.0_f32;

    unroll!(SOURCE in 0..25 => {
        let tap = TAPS_BASE + SHIFT_TAPS + row + SHIFT_TILE - 1 - SOURCE;
        let weight = read_unchecked(rows, tap);
        let value = read_unchecked(rows, SOURCE * CELL_SIZE + column);
        total = ffma(value, weight, total);
    });

    // Every thread has read the tile and taps before the next member overwrites them.
    sync_cube();

    total
}

/// The sample at this thread's pixel of a member's cell, moved to `place` and phase shifted.
#[inline(always)]
pub(super) fn shifted_sample(
    plane: &[f32],
    scratch: &mut ShiftScratch,
    unit: u32,
    place: MemberPlace,
    frame: ShiftFrame,
) -> f32 {
    let zero_x = place.offset_x.abs() < TAP_EPSILON;
    let zero_y = place.offset_y.abs() < TAP_EPSILON;
    if zero_x & zero_y {
        let local_x = (unit & (CELL_SIZE - 1)) as i32;
        let local_y = (unit >> 3) as i32;
        let sample_x = clamp_to(place.tile_x + SHIFT_MARGIN as i32 + local_x, frame.width);
        let sample_y = clamp_to(place.tile_y + SHIFT_MARGIN as i32 + local_y, frame.height);
        let pixel_index = sample_y * frame.width + sample_x;
        let source = pixel_index * frame.channel_stride + frame.channel_offset;
        let value = read_unchecked(plane, source);

        return value * CODE_SCALE;
    }

    let along_y = unit >= SHIFT_TAPS;
    let tap = unit & (SHIFT_TAPS - 1);
    let offset = if along_y { place.offset_y } else { place.offset_x };
    let distance = tap as f32 - TAP_CENTRE + offset;
    let weight = periodic_sinc(distance, frame.tile_size);
    write_unchecked(scratch.rows, TAPS_BASE + unit, weight);

    // Each half of the workgroup stages a contiguous row. Clamp x once and advance the two rows
    // independently down the tile.
    let tile_x = unit & (SHIFT_TAPS - 1);
    if tile_x < SHIFT_TILE {
        let sample_x = clamp_to(place.tile_x + tile_x as i32, frame.width);
        let col_offset = sample_x * frame.channel_stride + frame.channel_offset;
        let row_stride = frame.width * frame.channel_stride;
        let first_row = unit / SHIFT_TAPS;
        unroll!(PAIR in 0..13 => {
            let row = first_row + PAIR * 2;
            if row < SHIFT_TILE {
                let sample_y = clamp_to(place.tile_y + row as i32, frame.height);
                let value = read_unchecked(plane, sample_y * row_stride + col_offset);
                write_unchecked(scratch.tile, row * SHIFT_TILE + tile_x, value * CODE_SCALE);
            }
        });
    }

    sync_cube();

    convolve_staged_tile(scratch.tile, scratch.rows, unit)
}

/// Phase-shifts both interleaved chroma channels (`Cb`, `Cr`) of one member cell, computing the
/// shift taps and reading the interleaved tile once.
#[inline(always)]
pub(super) fn shifted_sample_c2(
    plane: &[f32],
    tile_cb: &mut [f32; TILE_PIXELS as usize],
    tile_cr: &mut [f32; TILE_PIXELS as usize],
    rows: &mut [f32; ROW_WORDS],
    unit: u32,
    place: MemberPlace,
    frame: ShiftFrame,
) -> (f32, f32) {
    let zero_x = place.offset_x.abs() < TAP_EPSILON;
    let zero_y = place.offset_y.abs() < TAP_EPSILON;
    if zero_x & zero_y {
        let local_x = (unit & (CELL_SIZE - 1)) as i32;
        let local_y = (unit >> 3) as i32;
        let sample_x = clamp_to(place.tile_x + SHIFT_MARGIN as i32 + local_x, frame.width);
        let sample_y = clamp_to(place.tile_y + SHIFT_MARGIN as i32 + local_y, frame.height);
        let source = (sample_y * frame.width + sample_x) * 2;
        let cb = read_unchecked(plane, source) * CODE_SCALE;
        let cr = read_unchecked(plane, source + 1) * CODE_SCALE;

        return (cb, cr);
    }

    let along_y = unit >= SHIFT_TAPS;
    let tap = unit & (SHIFT_TAPS - 1);
    let offset = if along_y { place.offset_y } else { place.offset_x };
    let distance = tap as f32 - TAP_CENTRE + offset;
    let weight = periodic_sinc(distance, frame.tile_size);
    write_unchecked(rows, TAPS_BASE + unit, weight);

    // Each half of the workgroup stages a contiguous row. Clamp x once and advance the two rows
    // independently down the tile.
    let tile_x = unit & (SHIFT_TAPS - 1);
    if tile_x < SHIFT_TILE {
        let sample_x = clamp_to(place.tile_x + tile_x as i32, frame.width);
        let col_offset = sample_x * 2;
        let row_stride = frame.width * 2;
        let first_row = unit / SHIFT_TAPS;
        unroll!(PAIR in 0..13 => {
            let row = first_row + PAIR * 2;
            if row < SHIFT_TILE {
                let sample_y = clamp_to(place.tile_y + row as i32, frame.height);
                let source = sample_y * row_stride + col_offset;
                let cb_value = read_unchecked(plane, source);
                let cr_value = read_unchecked(plane, source + 1);
                let dst = row * SHIFT_TILE + tile_x;
                write_unchecked(tile_cb, dst, cb_value * CODE_SCALE);
                write_unchecked(tile_cr, dst, cr_value * CODE_SCALE);
            }
        });
    }

    sync_cube();

    let cb = convolve_staged_tile(tile_cb, rows, unit);
    let cr = convolve_staged_tile(tile_cr, rows, unit);

    (cb, cr)
}
