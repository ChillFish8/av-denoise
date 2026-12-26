use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::helpers::{Line, read_clamped_line, read_line};
use crate::helpers::{fexp, ffma, read_unchecked, sync_cube, udiv_unchecked, unroll, write_unchecked};
use crate::sized::sized_entries;

/// The workgroup width of the bilateral kernel, in threads.
const BLOCK_X: u32 = 32;

/// The workgroup height of the bilateral kernel, in threads.
const BLOCK_Y: u32 = 8;

/// The threads of one workgroup.
const THREADS: u32 = BLOCK_X * BLOCK_Y;

/// The words of the tile, the block plus `radius` pixels on every side at `channels` words per
/// pixel.
pub(crate) const fn bilateral_tile_words(radius: u32, channels: u32) -> usize {
    let side_x = BLOCK_X + 2 * radius;
    let side_y = BLOCK_Y + 2 * radius;

    (side_x * side_y * channels) as usize
}

const _: () = assert!(
    bilateral_tile_words(6, 1) == 880 && bilateral_tile_words(6, 2) == 1760,
    "the r6 tiles hold 880 and 1760 words"
);

const _: () = assert!(
    bilateral_tile_words(22, 1) == 3952 && bilateral_tile_words(22, 2) == 7904,
    "the r22 tiles hold 3952 and 7904 words"
);

/// Push constants for the `nlm_bilateral` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BilateralParams {
    /// The ring slot read and written.
    pub frame: u32,
    /// The spatial term `1 / (2 * sigma_s^2)`.
    pub inv_two_sigma_s_sq: f32,
    /// The range term `1 / (2 * sigma_r^2)`.
    pub inv_two_sigma_r_sq: f32,
}

/// Where a workgroup's tile sits in the frame and how its threads fill it.
#[derive(Copy, Clone)]
struct TileFill {
    /// The frame column of the tile's first pixel, past the left edge near it.
    start_x: i32,
    /// The frame row of the tile's first pixel, past the top edge near it.
    start_y: i32,
    /// The pixels in one tile row.
    width: u32,
    /// The pixels in the whole tile.
    elems: u32,
    /// The thread's index in the workgroup, the first tile pixel it fills.
    thread_id: u32,
    /// The ring slot read.
    frame: u32,
}

#[inline(always)]
fn store_line<const CH: u32, const WORDS: usize>(tile: &mut [f32; WORDS], index: u32, line: Line) {
    let first_word = index * CH;
    write_unchecked(tile, first_word, line.first);

    if CH == 2 {
        write_unchecked(tile, first_word + 1, line.second);
    }
}

#[inline(always)]
fn load_line<const CH: u32, const WORDS: usize>(tile: &[f32; WORDS], index: u32) -> Line {
    let first_word = index * CH;
    let first = read_unchecked(tile, first_word);
    let mut second = 0.0;
    if CH == 2 {
        second = read_unchecked(tile, first_word + 1);
    }

    Line { first, second }
}

/// Fills the tile of a block whose tile lies inside the frame, with no clamping.
#[inline(always)]
fn fill_interior<const CH: u32, const WORDS: usize>(
    input: &[f32],
    tile: &mut [f32; WORDS],
    fill: TileFill,
    width: u32,
    height: u32,
) {
    let mut index = fill.thread_id;
    if index >= fill.elems {
        return;
    }

    loop {
        let tile_y = udiv_unchecked(index, fill.width);
        let tile_x = index - tile_y * fill.width;
        let source_x = (fill.start_x + tile_x as i32) as u32;
        let source_y = (fill.start_y + tile_y as i32) as u32;
        let line = read_line::<CH>(input, source_x, source_y, fill.frame, width, height);
        store_line::<CH, WORDS>(tile, index, line);
        index += THREADS;

        if index >= fill.elems {
            break;
        }
    }
}

/// Fills the tile of a block near the frame edges, each pixel clamped to the frame.
#[inline(always)]
fn fill_clamped<const CH: u32, const WORDS: usize>(
    input: &[f32],
    tile: &mut [f32; WORDS],
    fill: TileFill,
    width: u32,
    height: u32,
) {
    let mut index = fill.thread_id;
    if index >= fill.elems {
        return;
    }

    loop {
        let tile_y = udiv_unchecked(index, fill.width);
        let tile_x = index - tile_y * fill.width;
        let source_x = fill.start_x + tile_x as i32;
        let source_y = fill.start_y + tile_y as i32;
        let line = read_clamped_line::<CH>(input, source_x, source_y, fill.frame, width, height);
        store_line::<CH, WORDS>(tile, index, line);
        index += THREADS;

        if index >= fill.elems {
            break;
        }
    }
}

/// The sum of the squared lane differences, in the shape RADV gives CubeCL's sum.
///
/// Chroma fuses the first square into the second.
#[inline(always)]
fn range_sq<const CH: u32>(diff: Line) -> f32 {
    if CH == 1 {
        return diff.first * diff.first;
    }

    let second_sq = diff.second * diff.second;
    ffma(diff.first, diff.first, second_sq)
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is the tile, a coordinate, a weight term or a running sum"
)]
fn accumulate_tap<const CH: u32, const WORDS: usize>(
    tile: &[f32; WORDS],
    slot: u32,
    center: Line,
    dx: i32,
    dy_sq: i32,
    params: &BilateralParams,
    weighted_first: &mut f32,
    weighted_second: &mut f32,
    weight_sum: &mut f32,
) {
    let neighbour = load_line::<CH, WORDS>(tile, slot);
    let diff = neighbour - center;
    let range = range_sq::<CH>(diff);

    let distance_sq = dx * dx + dy_sq;
    let spatial = distance_sq as f32 * params.inv_two_sigma_s_sq;
    let exponent = ffma(range, params.inv_two_sigma_r_sq, spatial);
    let negated = -exponent;
    let weight = fexp(negated);

    *weighted_first = ffma(neighbour.first, weight, *weighted_first);
    if CH == 2 {
        *weighted_second = ffma(neighbour.second, weight, *weighted_second);
    }
    *weight_sum += weight;
}

/// A bilateral prefilter that blurs a frame without crossing edges.
///
/// Each neighbour is weighted by `exp(-(dx^2 + dy^2) * inv_two_sigma_s_sq - range_sq *
/// inv_two_sigma_r_sq)`, so a neighbour across an edge adds almost nothing. The workgroup caches
/// its block plus `radius` pixels on every side in a tile sized for the entry's largest radius.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
fn nlm_bilateral<const CH: u32, const WORDS: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    params: &BilateralParams,
    width: u32,
    height: u32,
    radius: u32,
    input: &[f32],
    output: &mut [f32],
    tile: &mut [f32; WORDS],
) {
    let tile_width = BLOCK_X + 2 * radius;
    let tile_height = BLOCK_Y + 2 * radius;
    let left = workgroup_id.x * BLOCK_X;
    let top = workgroup_id.y * BLOCK_Y;
    let start_x = left as i32 - radius as i32;
    let start_y = top as i32 - radius as i32;
    let end_x = start_x + tile_width as i32;
    let end_y = start_y + tile_height as i32;
    let interior = (start_x >= 0) & (end_x <= width as i32) & (start_y >= 0) & (end_y <= height as i32);

    let fill = TileFill {
        start_x,
        start_y,
        width: tile_width,
        elems: tile_width * tile_height,
        thread_id: local_id.y * BLOCK_X + local_id.x,
        frame: params.frame,
    };

    if interior {
        fill_interior::<CH, WORDS>(input, tile, fill, width, height);
    } else {
        fill_clamped::<CH, WORDS>(input, tile, fill, width, height);
    }

    sync_cube();

    let x = left + local_id.x;
    let y = top + local_id.y;
    if (x >= width) | (y >= height) {
        return;
    }

    let center_x = local_id.x + radius;
    let center_y = local_id.y + radius;
    let center_index = center_y * tile_width + center_x;
    let center = load_line::<CH, WORDS>(tile, center_index);

    let side = 2 * radius + 1;
    let mut weight_sum = 0.0_f32;
    let mut weighted_first = 0.0_f32;
    let mut weighted_second = 0.0_f32;
    let mut offset_y = 0;

    loop {
        let dy = offset_y as i32 - radius as i32;
        let dy_sq = dy * dy;
        let row_start = (local_id.y + offset_y) * tile_width + local_id.x;
        let mut offset_x = 0;

        while offset_x + 4 <= side {
            unroll!(LANE in 0..4 => {
                let col = offset_x + LANE;
                let dx = col as i32 - radius as i32;
                accumulate_tap::<CH, WORDS>(
                    tile,
                    row_start + col,
                    center,
                    dx,
                    dy_sq,
                    params,
                    &mut weighted_first,
                    &mut weighted_second,
                    &mut weight_sum,
                );
            });
            offset_x += 4;
        }

        while offset_x < side {
            let dx = offset_x as i32 - radius as i32;
            accumulate_tap::<CH, WORDS>(
                tile,
                row_start + offset_x,
                center,
                dx,
                dy_sq,
                params,
                &mut weighted_first,
                &mut weighted_second,
                &mut weight_sum,
            );
            offset_x += 1;
        }

        offset_y += 1;

        if offset_y >= side {
            break;
        }
    }

    let inv_weight_sum = 1.0 / weight_sum;
    let pixel = (params.frame * height + y) * width + x;
    let first_word = pixel * CH;
    let first = weighted_first * inv_weight_sum;
    write_unchecked(output, first_word, first);

    if CH == 2 {
        let second = weighted_second * inv_weight_sum;
        write_unchecked(output, first_word + 1, second);
    }
}

/// Emits one `nlm_bilateral` entry per `(suffix, channels, radius)` row, its tile sized for
/// `radius`.
macro_rules! bilateral_entries {
    ($(($suffix:ident, $channels:literal, $radius:literal)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                nlm_bilateral(
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_id)] local_id: UVec3,
                    #[spirv(push_constant)] params: &BilateralParams,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(spec_constant(id = 2))] radius: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
                    #[spirv(workgroup)] tile: &mut [f32; bilateral_tile_words($radius, $channels)],
                ),
                [($suffix, (32, 8), $channels, { bilateral_tile_words($radius, $channels) })],
            );
        )*
    };
}

bilateral_entries!(
    (c1_r2, 1, 2),
    (c1_r4, 1, 4),
    (c1_r6, 1, 6),
    (c1_r9, 1, 9),
    (c1_r13, 1, 13),
    (c1_r17, 1, 17),
    (c1_r22, 1, 22),
    (c2_r2, 2, 2),
    (c2_r4, 2, 4),
    (c2_r6, 2, 6),
    (c2_r9, 2, 9),
    (c2_r13, 2, 13),
    (c2_r17, 2, 17),
    (c2_r22, 2, 22),
);
