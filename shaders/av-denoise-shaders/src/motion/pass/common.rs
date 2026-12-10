use crate::helpers::{clamp_fast, ffloor, ffma, read_unchecked, to_i32_fast, write_unchecked};
use crate::motion::AFFINE_WORDS;

/// Units in one workgroup of the block searches, a power of two.
pub(super) const SEARCH_UNITS: u32 = 128;

const _: () = assert!(SEARCH_UNITS.is_power_of_two());

/// A whole-pixel motion vector.
#[derive(Copy, Clone)]
pub(super) struct LevelVector {
    /// The motion along x.
    pub dx: i32,
    /// The motion along y.
    pub dy: i32,
}

/// Clamps `value` to a position between 0 and `limit - 1`.
#[inline(always)]
pub(super) fn clamp_position(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let capped = value.min(last);
    let clamped = capped.max(0);

    clamped as u32
}

/// Loads the `BLOCK` square at `(origin_x, origin_y)` of `plane` into `samples` in row order,
/// clamped to the plane.
///
/// The [SEARCH_UNITS] units of the workgroup stride over the samples from their own `unit`.
#[inline(always)]
pub(super) fn stage_block<const BLOCK: u32, const PIXELS: usize>(
    unit: u32,
    plane: &[f32],
    samples: &mut [f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) {
    const { assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel") };

    let block_pixels = BLOCK * BLOCK;
    let mut pixel = unit;
    if pixel < block_pixels {
        loop {
            let pixel_x = (pixel % BLOCK) as i32;
            let pixel_y = (pixel / BLOCK) as i32;
            let sample_x = clamp_position(origin_x + pixel_x, width);
            let sample_y = clamp_position(origin_y + pixel_y, height);
            let sample = read_unchecked(plane, sample_y * width + sample_x);
            write_unchecked(samples, pixel, sample);
            pixel += SEARCH_UNITS;

            if pixel >= block_pixels {
                break;
            }
        }
    }
}

/// The SSD between the staged `BLOCK` square and the `plane` block at `(origin_x, origin_y)`,
/// clamped to the plane and summed in row order.
#[inline(always)]
pub(super) fn block_ssd<const BLOCK: u32, const PIXELS: usize>(
    plane: &[f32],
    samples: &[f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    const { assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel") };

    // A row loop counted from 0 unrolls fully on RADV. The zero start then folds away, so the first
    // two squares meet in one add, which fuses them in the other order and changes the last bit.
    // Counting rows from the block's own origin keeps the loop and its running sum, so every square
    // fuses onto the sum in row order.
    let end_y = origin_y + BLOCK as i32;
    let mut ssd = 0.0_f32;
    let mut row_y = origin_y;
    let mut staged_row = 0;
    loop {
        let sample_y = clamp_position(row_y, height);
        let row_base = sample_y * width;

        let mut pixel_x = 0;
        loop {
            let sample_x = clamp_position(origin_x + pixel_x as i32, width);
            let moved = read_unchecked(plane, row_base + sample_x);
            let staged = read_unchecked(samples, staged_row + pixel_x);
            let difference = moved - staged;
            ssd = ffma(difference, difference, ssd);
            pixel_x += 1;

            if pixel_x >= BLOCK {
                break;
            }
        }

        row_y += 1;
        staged_row += BLOCK;

        if row_y >= end_y {
            break;
        }
    }

    ssd
}

/// The camera's motion at the centre of block `(block_x, block_y)` of a grid `STEP` pixels apart,
/// rounded and capped to the frame.
#[inline(always)]
pub(super) fn camera_vector<const STEP: u32>(
    camera: &[f32],
    camera_index: u32,
    block_x: u32,
    block_y: u32,
    width: u32,
    height: u32,
) -> LevelVector {
    let base = camera_index * AFFINE_WORDS;
    let m00 = read_unchecked(camera, base);
    let m01 = read_unchecked(camera, base + 1);
    let m10 = read_unchecked(camera, base + 2);
    let m11 = read_unchecked(camera, base + 3);
    let tx = read_unchecked(camera, base + 4);
    let ty = read_unchecked(camera, base + 5);

    let half_step = STEP / 2;
    let centre_x = (block_x * STEP + half_step) as f32;
    let centre_y = (block_y * STEP + half_step) as f32;

    let across_x = m01 * centre_y;
    let along_x = ffma(m00, centre_x, across_x);
    let mapped_x = along_x + tx;
    let across_y = m11 * centre_y;
    let along_y = ffma(m10, centre_x, across_y);
    let mapped_y = along_y + ty;

    let level_dx = mapped_x - centre_x;
    let level_dy = mapped_y - centre_y;

    let limit_x = width as f32;
    let limit_y = height as f32;
    let capped_dx = clamp_fast(level_dx, -limit_x, limit_x);
    let capped_dy = clamp_fast(level_dy, -limit_y, limit_y);

    // `floor(x + 0.5)` rounds halves the same way on every backend.
    let rounded_dx = ffloor(capped_dx + 0.5);
    let rounded_dy = ffloor(capped_dy + 0.5);

    LevelVector {
        dx: to_i32_fast(rounded_dx),
        dy: to_i32_fast(rounded_dy),
    }
}
