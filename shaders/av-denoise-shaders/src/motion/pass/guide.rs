use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{ffma, read_unchecked, unroll, write_unchecked};
use crate::sized::sized_entries;

/// The side of the square of guide samples one coarse sample averages.
const COARSE_FACTOR: u32 = 4;

/// The reciprocal of the samples in one coarse square, an exact power of two.
const INVERSE_COARSE_AREA: f32 = 1.0 / 16.0;

const _: () = assert!(
    COARSE_FACTOR * COARSE_FACTOR == 16,
    "the downsample unrolls a 4 by 4 square"
);

/// Push constants for the guide blurs.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GuideParams {
    /// The plane width in pixels.
    pub width: u32,
    /// The plane height in pixels.
    pub height: u32,
}

/// Push constants for [pass_downsample].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct DownsampleParams {
    /// The guide width in pixels.
    pub width: u32,
    /// The guide height in pixels.
    pub height: u32,
    /// The coarse guide width in samples.
    pub coarse_width: u32,
    /// The coarse guide height in samples.
    pub coarse_height: u32,
}

/// Blurs each row of `plane` with `weights`, repeating the edge sample past the plane's edges.
fn pass_guide_rows<const RADIUS: u32>(
    global_id: UVec3,
    params: &GuideParams,
    plane: &[f32],
    weights: &[f32],
    rows: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    let width = params.width;

    if (x >= width) | (y >= params.height) {
        return;
    }

    let taps = 2 * RADIUS + 1;
    let last_x = width as i32 - 1;
    let row_base = y * width;
    let first_x = x as i32 - RADIUS as i32;
    let mut total = 0.0_f32;
    let mut tap = 0;

    loop {
        let tap_x = first_x + tap as i32;
        let capped_x = tap_x.min(last_x);
        let clamped_x = capped_x.max(0) as u32;
        let weight = read_unchecked(weights, tap);
        let sample = read_unchecked(plane, row_base + clamped_x);
        total = ffma(weight, sample, total);
        tap += 1;

        if tap >= taps {
            break;
        }
    }

    write_unchecked(rows, row_base + x, total);
}

/// Blurs each column of `rows` with `weights`, repeating the edge sample past the plane's edges.
///
/// `rows` is the output of the matching row blur.
fn pass_guide_cols<const RADIUS: u32>(
    global_id: UVec3,
    params: &GuideParams,
    rows: &[f32],
    weights: &[f32],
    guide: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    let width = params.width;
    let height = params.height;

    if (x >= width) | (y >= height) {
        return;
    }

    let taps = 2 * RADIUS + 1;
    let last_y = height as i32 - 1;
    let first_y = y as i32 - RADIUS as i32;
    let mut total = 0.0_f32;
    let mut tap = 0;

    loop {
        let tap_y = first_y + tap as i32;
        let capped_y = tap_y.min(last_y);
        let clamped_y = capped_y.max(0) as u32;
        let weight = read_unchecked(weights, tap);
        let sample = read_unchecked(rows, clamped_y * width + x);
        total = ffma(weight, sample, total);
        tap += 1;

        if tap >= taps {
            break;
        }
    }

    write_unchecked(guide, y * width + x, total);
}

sized_entries!(
    pass_guide_rows(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(push_constant)] params: &GuideParams,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] rows: &mut [f32],
    ),
    [(r6, (16, 16), 6), (r5, (16, 16), 5), (r3, (16, 16), 3)],
);

sized_entries!(
    pass_guide_cols(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(push_constant)] params: &GuideParams,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] rows: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] guide: &mut [f32],
    ),
    [(r6, (16, 16), 6), (r5, (16, 16), 5), (r3, (16, 16), 3)],
);

/// Averages each 4 by 4 square of `plane` into one sample of `coarse`.
///
/// One unit runs per coarse sample. A square past the plane's edges repeats the edge sample. The
/// square is summed in row order.
#[spirv(compute(threads(16, 16)))]
pub fn pass_downsample(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &DownsampleParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] coarse: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    let coarse_width = params.coarse_width;

    if (x >= coarse_width) | (y >= params.coarse_height) {
        return;
    }

    let width = params.width;
    let last_x = width as i32 - 1;
    let last_y = params.height as i32 - 1;
    let mut total = 0.0_f32;

    unroll!(ROW in 0..4 => {
        let source_y = (y * COARSE_FACTOR + ROW) as i32;
        let clamped_y = source_y.min(last_y) as u32;
        let row_base = clamped_y * width;

        unroll!(COLUMN in 0..4 => {
            let source_x = (x * COARSE_FACTOR + COLUMN) as i32;
            let clamped_x = source_x.min(last_x) as u32;
            total += read_unchecked(plane, row_base + clamped_x);
        });
    });

    let average = total * INVERSE_COARSE_AREA;
    write_unchecked(coarse, y * coarse_width + x, average);
}
