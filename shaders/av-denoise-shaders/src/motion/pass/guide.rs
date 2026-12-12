use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{ffma, read_unchecked, sclamp, sync_cube, unroll, write_unchecked};
use crate::sized::sized_entries;

/// The side of one square workgroup of the guide blurs.
const GUIDE_TILE_SIDE: u32 = 16;

/// The shared elements of one guide blur tile for `radius`.
const fn guide_tile_area(radius: u32) -> usize {
    (GUIDE_TILE_SIDE * (GUIDE_TILE_SIDE + 2 * radius)) as usize
}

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
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a push constant or a shared array"
)]
fn pass_guide_rows<const RADIUS: u32, const TILE_AREA: usize>(
    global_id: UVec3,
    local_id: UVec3,
    workgroup_id: UVec3,
    params: &GuideParams,
    plane: &[f32],
    weights: &[f32],
    rows: &mut [f32],
    tile: &mut [f32; TILE_AREA],
) {
    const {
        assert!(
            TILE_AREA == guide_tile_area(RADIUS),
            "the shared tile holds 16 rows with left and right halos"
        );
        assert!(
            2 * RADIUS <= GUIDE_TILE_SIDE,
            "two loads per thread cover the row halo"
        );
    };

    let x = global_id.x;
    let y = global_id.y;
    let local_x = local_id.x;
    let local_y = local_id.y;
    let width = params.width;
    let height = params.height;
    let last_x = width as i32 - 1;
    let last_y = height as i32 - 1;
    let tile_width = GUIDE_TILE_SIDE + 2 * RADIUS;
    let clamped_y = sclamp(y as i32, 0, last_y) as u32;
    let source_row = clamped_y * width;
    let tile_row = local_y * tile_width;
    let tile_x0 = (workgroup_id.x * GUIDE_TILE_SIDE) as i32 - RADIUS as i32;

    let first_x = sclamp(tile_x0 + local_x as i32, 0, last_x) as u32;
    let first_sample = read_unchecked(plane, source_row + first_x);
    write_unchecked(tile, tile_row + local_x, first_sample);

    let second_col = local_x + GUIDE_TILE_SIDE;
    if second_col < tile_width {
        let second_x = sclamp(tile_x0 + second_col as i32, 0, last_x) as u32;
        let second_sample = read_unchecked(plane, source_row + second_x);
        write_unchecked(tile, tile_row + second_col, second_sample);
    }

    sync_cube();

    if (x < width) & (y < height) {
        let taps = 2 * RADIUS + 1;
        let mut total = 0.0_f32;
        let mut tap = 0;

        loop {
            let weight = read_unchecked(weights, tap);
            let sample = read_unchecked(tile, tile_row + local_x + tap);
            total = ffma(weight, sample, total);
            tap += 1;

            if tap >= taps {
                break;
            }
        }

        write_unchecked(rows, y * width + x, total);
    }
}

/// Blurs each column of `rows` with `weights`, repeating the edge sample past the plane's edges.
///
/// `rows` is the output of the matching row blur.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a push constant or a shared array"
)]
fn pass_guide_cols<const RADIUS: u32, const TILE_AREA: usize>(
    global_id: UVec3,
    local_id: UVec3,
    workgroup_id: UVec3,
    params: &GuideParams,
    rows: &[f32],
    weights: &[f32],
    guide: &mut [f32],
    tile: &mut [f32; TILE_AREA],
) {
    const {
        assert!(
            TILE_AREA == guide_tile_area(RADIUS),
            "the shared tile holds 16 columns with top and bottom halos"
        );
        assert!(
            2 * RADIUS <= GUIDE_TILE_SIDE,
            "two loads per thread cover the column halo"
        );
    };

    let x = global_id.x;
    let y = global_id.y;
    let local_x = local_id.x;
    let local_y = local_id.y;
    let width = params.width;
    let height = params.height;
    let last_x = width as i32 - 1;
    let last_y = height as i32 - 1;
    let tile_height = GUIDE_TILE_SIDE + 2 * RADIUS;
    let clamped_x = sclamp(x as i32, 0, last_x) as u32;
    let tile_y0 = (workgroup_id.y * GUIDE_TILE_SIDE) as i32 - RADIUS as i32;

    let first_y = sclamp(tile_y0 + local_y as i32, 0, last_y) as u32;
    let first_sample = read_unchecked(rows, first_y * width + clamped_x);
    write_unchecked(tile, local_y * GUIDE_TILE_SIDE + local_x, first_sample);

    let second_row = local_y + GUIDE_TILE_SIDE;
    if second_row < tile_height {
        let second_y = sclamp(tile_y0 + second_row as i32, 0, last_y) as u32;
        let second_sample = read_unchecked(rows, second_y * width + clamped_x);
        write_unchecked(tile, second_row * GUIDE_TILE_SIDE + local_x, second_sample);
    }

    sync_cube();

    if (x < width) & (y < height) {
        let taps = 2 * RADIUS + 1;
        let mut total = 0.0_f32;
        let mut tap = 0;

        loop {
            let weight = read_unchecked(weights, tap);
            let sample = read_unchecked(tile, (local_y + tap) * GUIDE_TILE_SIDE + local_x);
            total = ffma(weight, sample, total);
            tap += 1;

            if tap >= taps {
                break;
            }
        }

        write_unchecked(guide, y * width + x, total);
    }
}

/// Emits one guide blur entry per `(suffix, radius)` row.
macro_rules! guide_blur_entries {
    ($fn:ident, $input:ident, $output:ident, $(($suffix:ident, $radius:literal)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a push constant or a shared array"
                )]
                $fn(
                    #[spirv(global_invocation_id)] global_id: UVec3,
                    #[spirv(local_invocation_id)] local_id: UVec3,
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(push_constant)] params: &GuideParams,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] $input: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] weights: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] $output: &mut [f32],
                    #[spirv(workgroup)] tile: &mut [f32; guide_tile_area($radius)],
                ),
                [($suffix, (16, 16), $radius, { guide_tile_area($radius) })],
            );
        )*
    };
}

guide_blur_entries!(pass_guide_rows, plane, rows, (r6, 6), (r5, 5), (r3, 3));
guide_blur_entries!(pass_guide_cols, rows, guide, (r6, 6), (r5, 5), (r3, 3));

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
