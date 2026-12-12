use crate::helpers::{clamp_fast, ffloor, ffma, read_unchecked, sclamp, to_i32_fast, write_unchecked};
use crate::motion::AFFINE_WORDS;

/// Units in one workgroup of the block searches, a power of two.
pub(super) const SEARCH_UNITS: u32 = 128;

/// Maximum subgroups one workgroup can span across 16-wide Intel and 32/64-wide AMD, NVIDIA, Apple.
pub(super) const MAX_PLANES: usize = (SEARCH_UNITS / 16) as usize;

const _: () = assert!(SEARCH_UNITS.is_power_of_two());

/// The cost every unit's search starts from, above any SSD.
pub(super) const UNSEARCHED_COST: f32 = 1.0e30;

/// The candidate index every unit's search starts from, after every candidate.
pub(super) const UNSEARCHED_INDEX: u32 = u32::MAX;

/// The SSD a block writes when no candidate has a comparable cost, such as on NaN input.
pub(super) const NO_MATCH_COST: f32 = f32::MAX;

/// The most starts one window search takes.
pub(super) const MAX_STARTS: usize = 4;

const _: () = assert!(MAX_STARTS == 4, "the start dedupe unrolls over four starts");

/// A whole-pixel motion vector.
#[derive(Copy, Clone)]
pub(super) struct LevelVector {
    /// The motion along x.
    pub dx: i32,
    /// The motion along y.
    pub dy: i32,
}

/// Subgroup geometry for one workgroup thread.
#[derive(Copy, Clone)]
pub(super) struct SubgroupInfo {
    /// The thread's index within the workgroup.
    pub unit: u32,
    /// The subgroup index within the workgroup.
    pub plane: u32,
    /// The lane index within the subgroup.
    pub plane_lane: u32,
    /// The number of subgroups in the workgroup.
    pub planes: u32,
}

/// Clamps `value` to a position between 0 and `limit - 1`.
#[inline(always)]
pub(super) fn clamp_position(value: i32, limit: u32) -> u32 {
    let last = limit as i32 - 1;
    let clamped = sclamp(value, 0, last);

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
    let _ = stage_block_and_sum::<BLOCK, PIXELS>(unit, plane, samples, origin_x, origin_y, width, height);
}

/// Loads the `BLOCK` square at `(origin_x, origin_y)` of `plane` into `samples` and returns this
/// thread's sample sum.
#[inline(always)]
pub(super) fn stage_block_and_sum<const BLOCK: u32, const PIXELS: usize>(
    unit: u32,
    plane: &[f32],
    samples: &mut [f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
) -> f32 {
    const { assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel") };

    let block_pixels = BLOCK * BLOCK;
    let mut total = 0.0_f32;
    let mut pixel = unit;
    if pixel < block_pixels {
        loop {
            let pixel_x = (pixel % BLOCK) as i32;
            let pixel_y = (pixel / BLOCK) as i32;
            let sample_x = clamp_position(origin_x + pixel_x, width);
            let sample_y = clamp_position(origin_y + pixel_y, height);
            let sample = read_unchecked(plane, sample_y * width + sample_x);
            write_unchecked(samples, pixel, sample);
            total += sample;
            pixel += SEARCH_UNITS;

            if pixel >= block_pixels {
                break;
            }
        }
    }

    total
}

/// Sums the first `planes` subgroup partial values in shared memory.
#[inline(always)]
pub(super) fn sum_planes(values: &[f32; MAX_PLANES], planes: u32) -> f32 {
    let mut sum = read_unchecked(values, 0);
    let mut plane = 1_u32;
    while plane < planes {
        let value = read_unchecked(values, plane);
        sum += value;
        plane += 1;
    }

    sum
}

/// The SSD between the staged `BLOCK` square and the `plane` block at `(origin_x, origin_y)`,
/// clamped to the plane and summed in row order.
///
/// With `ROW_BASED` the row loop counts from `loop_base`, a host word that is always 0, and
/// otherwise it counts from `origin_y` and ignores `loop_base`. A `loop_base` within `BLOCK - 1`
/// of `u32::MAX` wraps the counter's end and stops the sum after one row.
#[inline(always)]
pub(super) fn block_ssd<const BLOCK: u32, const PIXELS: usize, const ROW_BASED: bool>(
    plane: &[f32],
    samples: &[f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    loop_base: u32,
) -> f32 {
    const {
        assert!(PIXELS == (BLOCK * BLOCK) as usize, "one sample per block pixel");
        assert!(BLOCK.is_multiple_of(4), "block width is a multiple of four");
    };

    let fits_left = origin_x >= 0;
    let fits_top = origin_y >= 0;
    let fits_right = origin_x + BLOCK as i32 <= width as i32;
    let fits_bottom = origin_y + BLOCK as i32 <= height as i32;
    let inside = fits_left & fits_top & fits_right & fits_bottom;

    if inside {
        block_ssd_interior::<BLOCK, PIXELS, ROW_BASED>(
            plane,
            samples,
            origin_x as u32,
            origin_y as u32,
            width,
            loop_base,
        )
    } else {
        block_ssd_clamped::<BLOCK, PIXELS, ROW_BASED>(
            plane, samples, origin_x, origin_y, width, height, loop_base,
        )
    }
}

/// Computes the SSD of an interior block without border clamping, unrolled four pixels wide.
#[inline(always)]
fn block_ssd_interior<const BLOCK: u32, const PIXELS: usize, const ROW_BASED: bool>(
    plane: &[f32],
    samples: &[f32; PIXELS],
    origin_x: u32,
    origin_y: u32,
    width: u32,
    loop_base: u32,
) -> f32 {
    let end_y = origin_y + BLOCK;
    let end_row = loop_base + BLOCK;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut row_y = origin_y;
    let mut plane_row = origin_y * width + origin_x;
    let mut staged_row = 0_u32;
    loop {
        let mut pixel_x = 0_u32;
        loop {
            let moved0 = read_unchecked(plane, plane_row + pixel_x);
            let moved1 = read_unchecked(plane, plane_row + pixel_x + 1);
            let moved2 = read_unchecked(plane, plane_row + pixel_x + 2);
            let moved3 = read_unchecked(plane, plane_row + pixel_x + 3);
            let staged0 = read_unchecked(samples, staged_row + pixel_x);
            let staged1 = read_unchecked(samples, staged_row + pixel_x + 1);
            let staged2 = read_unchecked(samples, staged_row + pixel_x + 2);
            let staged3 = read_unchecked(samples, staged_row + pixel_x + 3);
            let diff0 = moved0 - staged0;
            let diff1 = moved1 - staged1;
            let diff2 = moved2 - staged2;
            let diff3 = moved3 - staged3;
            ssd = ffma(diff0, diff0, ssd);
            ssd = ffma(diff1, diff1, ssd);
            ssd = ffma(diff2, diff2, ssd);
            ssd = ffma(diff3, diff3, ssd);
            pixel_x += 4;

            if pixel_x >= BLOCK {
                break;
            }
        }

        plane_row += width;
        staged_row += BLOCK;
        row_y += 1;

        if ROW_BASED {
            row += 1;
        }

        let finished = if ROW_BASED { row >= end_row } else { row_y >= end_y };
        if finished {
            break;
        }
    }

    ssd
}

/// Computes the SSD of a block that touches or crosses the plane border, repeating edge samples.
#[inline(always)]
fn block_ssd_clamped<const BLOCK: u32, const PIXELS: usize, const ROW_BASED: bool>(
    plane: &[f32],
    samples: &[f32; PIXELS],
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    loop_base: u32,
) -> f32 {
    let end_y = origin_y + BLOCK as i32;
    let end_row = loop_base + BLOCK;
    let mut ssd = 0.0_f32;
    let mut row = loop_base;
    let mut row_y = origin_y;
    let mut staged_row = 0_u32;
    loop {
        let sample_y = clamp_position(row_y, height);
        let row_base = sample_y * width;

        let mut pixel_x = 0_u32;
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

        if ROW_BASED {
            row += 1;
        }

        let finished = if ROW_BASED { row >= end_row } else { row_y >= end_y };
        if finished {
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
    scaled_camera_vector::<STEP, 1>(camera, camera_index, block_x, block_y, width, height)
}

/// The camera's motion at the centre of block `(block_x, block_y)` of a guide `SCALE` times
/// coarser than the frame, in the guide's pixels, rounded and capped to the guide.
///
/// The grid's blocks sit `STEP` guide pixels apart.
#[inline(always)]
pub(super) fn scaled_camera_vector<const STEP: u32, const SCALE: u32>(
    camera: &[f32],
    camera_index: u32,
    block_x: u32,
    block_y: u32,
    width: u32,
    height: u32,
) -> LevelVector {
    const {
        assert!(
            SCALE.is_power_of_two(),
            "the guide's motion multiplies by an exact reciprocal"
        )
    };

    let base = camera_index * AFFINE_WORDS;
    let m00 = read_unchecked(camera, base);
    let m01 = read_unchecked(camera, base + 1);
    let m10 = read_unchecked(camera, base + 2);
    let m11 = read_unchecked(camera, base + 3);
    let tx = read_unchecked(camera, base + 4);
    let ty = read_unchecked(camera, base + 5);

    let half_step = STEP / 2;
    let mut centre_x = (block_x * STEP + half_step) as f32;
    let mut centre_y = (block_y * STEP + half_step) as f32;
    if SCALE > 1 {
        centre_x *= SCALE as f32;
        centre_y *= SCALE as f32;
    }

    let across_x = m01 * centre_y;
    let along_x = ffma(m00, centre_x, across_x);
    let mapped_x = along_x + tx;
    let across_y = m11 * centre_y;
    let along_y = ffma(m10, centre_x, across_y);
    let mapped_y = along_y + ty;

    let mut level_dx = mapped_x - centre_x;
    let mut level_dy = mapped_y - centre_y;
    if SCALE > 1 {
        let inverse_scale = const { 1.0 / SCALE as f32 };
        level_dx *= inverse_scale;
        level_dy *= inverse_scale;
    }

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

/// What the deviation penalty of a block search reads besides the block.
#[derive(Copy, Clone)]
pub(super) struct PenaltyInputs {
    /// The grain variance per pixel.
    pub v: f32,
    /// The grain area, how many pixels one grain clump spans.
    pub area: f32,
    /// The penalty's scale on a flat block.
    pub lambda_flat: f32,
    /// The texture ratio at which the scale halves.
    pub ratio_knee: f32,
    /// The least scale.
    pub lambda_min: f32,
}
