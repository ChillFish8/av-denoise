use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{fmin, read_unchecked, unroll, write_unchecked};
use crate::sized::sized_entries;

/// The most luma blocks a chroma block covers along one axis.
const MAX_COVERS: u32 = 3;

const _: () = assert!(
    MAX_COVERS == 3,
    "the footprint unrolls 3 by 3 blocks and the median 9 candidates"
);

/// The block grids of both planes and the words between their fields.
#[derive(Copy, Clone)]
struct MapGrid {
    /// Luma blocks along a row.
    luma_blocks_x: u32,
    /// Luma blocks along a column.
    luma_blocks_y: u32,
    /// Pixels between neighbouring luma blocks.
    luma_step: u32,
    /// Words between two luma fields.
    luma_stride: u32,
    /// Chroma blocks along a row.
    chroma_blocks_x: u32,
    /// Chroma blocks along a column.
    chroma_blocks_y: u32,
    /// Pixels between neighbouring chroma blocks.
    chroma_step: u32,
    /// Words between two chroma fields.
    chroma_stride: u32,
}

/// The luma blocks one chroma block reads, clamped to the luma grid.
#[derive(Copy, Clone)]
struct Footprint {
    /// The first luma column read.
    first_col: u32,
    /// The first luma row read.
    first_row: u32,
    /// The last luma column inside the grid.
    last_col: u32,
    /// The last luma row inside the grid.
    last_row: u32,
}

/// The footprint of the chroma block at `block_col` and `block_row`.
///
/// It starts at the luma block under the chroma block's origin and reaches `COVERS_X` by
/// `COVERS_Y` blocks, clamped so the first block is always inside the grid.
#[inline(always)]
fn footprint<const SHIFT_X: u32, const SHIFT_Y: u32, const COVERS_X: u32, const COVERS_Y: u32>(
    grid: &MapGrid,
    block_col: u32,
    block_row: u32,
) -> Footprint {
    let origin_x = (block_col * grid.chroma_step) << SHIFT_X;
    let origin_y = (block_row * grid.chroma_step) << SHIFT_Y;
    let start_col = origin_x / grid.luma_step;
    let start_row = origin_y / grid.luma_step;
    let reach_col = start_col + (COVERS_X - 1);
    let reach_row = start_row + (COVERS_Y - 1);
    let last_col = reach_col.min(grid.luma_blocks_x - 1);
    let last_row = reach_row.min(grid.luma_blocks_y - 1);

    Footprint {
        first_col: start_col.min(last_col),
        first_row: start_row.min(last_row),
        last_col,
        last_row,
    }
}

/// Divides a vector component by `1 << SHIFT`, rounding half away from zero.
#[inline(always)]
fn scale_down<const SHIFT: u32>(value: i32) -> i32 {
    let mut scaled = value;

    if SHIFT > 0 {
        let factor = 1_i32 << SHIFT;
        let half = factor >> 1;
        let magnitude = if value < 0 { -value } else { value };
        let rounded = (magnitude + half) / factor;
        scaled = if value < 0 { -rounded } else { rounded };
    }

    scaled
}

/// Picks the lower median of the `live` entries of `values`.
///
/// Each entry is ranked by counting how many live entries sit below it, so no sorting is needed.
#[inline(always)]
fn lower_median<const CANDIDATES: usize>(
    values: &[i32; CANDIDATES],
    live: &[u32; CANDIDATES],
    count: u32,
) -> i32 {
    const { assert!(CANDIDATES <= (MAX_COVERS * MAX_COVERS) as usize) };

    let candidates = CANDIDATES as u32;
    let middle = (count - 1) / 2;
    let mut median = read_unchecked(values, 0);

    unroll!(CANDIDATE in 0..9 => {
        if CANDIDATE < candidates {
            let value = read_unchecked(values, CANDIDATE);
            let mut below = 0_u32;
            let mut equal = 0_u32;

            unroll!(OTHER in 0..9 => {
                if OTHER < candidates {
                    let other = read_unchecked(values, OTHER);
                    let other_live = read_unchecked(live, OTHER);
                    let is_below = u32::from(other < value);
                    let is_equal = u32::from(other == value);
                    below += other_live * is_below;
                    equal += other_live * is_equal;
                }
            });

            let is_live = read_unchecked(live, CANDIDATE) == 1;
            let is_median = is_live & (below <= middle) & (middle < below + equal);
            if is_median {
                median = value;
            }
        }
    });

    median
}

/// Maps luma motion fields onto the chroma block grid.
///
/// One thread builds one chroma block. It takes the luma blocks inside the area the chroma block
/// covers on the luma plane, clamped to the luma grid, and keeps the per-component lower median of
/// their vectors. The median is then divided by the subsampling, rounding half away from zero.
///
/// Fields are `(x, y)` pairs of `i32`, laid out block by block, one field per workgroup layer.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[inline(always)]
fn mc_map_luma_fields<
    const SHIFT_X: u32,
    const SHIFT_Y: u32,
    const COVERS_X: u32,
    const COVERS_Y: u32,
    const CANDIDATES: usize,
>(
    global_id: UVec3,
    luma_blocks_x: u32,
    luma_blocks_y: u32,
    luma_step: u32,
    luma_stride: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
    chroma_step: u32,
    chroma_stride: u32,
    luma_field: &[i32],
    chroma_field: &mut [i32],
) {
    const { assert!(COVERS_X <= MAX_COVERS && COVERS_Y <= MAX_COVERS) };
    const { assert!(CANDIDATES == (COVERS_X * COVERS_Y) as usize) };

    let grid = MapGrid {
        luma_blocks_x,
        luma_blocks_y,
        luma_step,
        luma_stride,
        chroma_blocks_x,
        chroma_blocks_y,
        chroma_step,
        chroma_stride,
    };
    let block_col = global_id.x;
    let block_row = global_id.y;
    let field = global_id.z;
    let area = footprint::<SHIFT_X, SHIFT_Y, COVERS_X, COVERS_Y>(&grid, block_col, block_row);

    if (block_col >= grid.chroma_blocks_x) | (block_row >= grid.chroma_blocks_y) {
        return;
    }

    let field_base = field * grid.luma_stride;
    let mut vectors_x = [0_i32; CANDIDATES];
    let mut vectors_y = [0_i32; CANDIDATES];
    let mut live = [0_u32; CANDIDATES];
    let mut count = 0_u32;

    unroll!(ROW_OFFSET in 0..3 => {
        if ROW_OFFSET < COVERS_Y {
            unroll!(COL_OFFSET in 0..3 => {
                if COL_OFFSET < COVERS_X {
                    let index = ROW_OFFSET * COVERS_X + COL_OFFSET;
                    let col = area.first_col + COL_OFFSET;
                    let row = area.first_row + ROW_OFFSET;
                    let inside = u32::from((col <= area.last_col) & (row <= area.last_row));
                    let clamped_col = col.min(area.last_col);
                    let clamped_row = row.min(area.last_row);
                    let block = clamped_row * grid.luma_blocks_x + clamped_col;
                    let source = field_base + block * 2;
                    let vector_x = read_unchecked(luma_field, source);
                    let vector_y = read_unchecked(luma_field, source + 1);

                    write_unchecked(&mut vectors_x, index, vector_x);
                    write_unchecked(&mut vectors_y, index, vector_y);
                    write_unchecked(&mut live, index, inside);
                    count += inside;
                }
            });
        }
    });

    let median_x = lower_median(&vectors_x, &live, count);
    let median_y = lower_median(&vectors_y, &live, count);
    let scaled_x = scale_down::<SHIFT_X>(median_x);
    let scaled_y = scale_down::<SHIFT_Y>(median_y);

    let block = block_row * grid.chroma_blocks_x + block_col;
    let target = field * grid.chroma_stride + block * 2;
    write_unchecked(chroma_field, target, scaled_x);
    write_unchecked(chroma_field, target + 1, scaled_y);
}

/// Maps luma block confidences onto the chroma block grid.
///
/// One thread builds one chroma block from the luma blocks [mc_map_luma_fields] reads, and keeps
/// the lowest of their confidences.
///
/// Confidences are one `f32` per block, one field per workgroup layer.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[inline(always)]
fn mc_map_luma_confidence<
    const SHIFT_X: u32,
    const SHIFT_Y: u32,
    const COVERS_X: u32,
    const COVERS_Y: u32,
>(
    global_id: UVec3,
    luma_blocks_x: u32,
    luma_blocks_y: u32,
    luma_step: u32,
    luma_stride: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
    chroma_step: u32,
    chroma_stride: u32,
    luma_confidence: &[f32],
    chroma_confidence: &mut [f32],
) {
    const { assert!(COVERS_X <= MAX_COVERS && COVERS_Y <= MAX_COVERS) };

    let grid = MapGrid {
        luma_blocks_x,
        luma_blocks_y,
        luma_step,
        luma_stride,
        chroma_blocks_x,
        chroma_blocks_y,
        chroma_step,
        chroma_stride,
    };
    let block_col = global_id.x;
    let block_row = global_id.y;
    let field = global_id.z;
    let area = footprint::<SHIFT_X, SHIFT_Y, COVERS_X, COVERS_Y>(&grid, block_col, block_row);

    if (block_col >= grid.chroma_blocks_x) | (block_row >= grid.chroma_blocks_y) {
        return;
    }

    let field_base = field * grid.luma_stride;
    let mut lowest = 1.0_f32;

    unroll!(ROW_OFFSET in 0..3 => {
        if ROW_OFFSET < COVERS_Y {
            unroll!(COL_OFFSET in 0..3 => {
                if COL_OFFSET < COVERS_X {
                    let col = area.first_col + COL_OFFSET;
                    let row = area.first_row + ROW_OFFSET;
                    let clamped_col = col.min(area.last_col);
                    let clamped_row = row.min(area.last_row);
                    let block = clamped_row * grid.luma_blocks_x + clamped_col;
                    let confidence = read_unchecked(luma_confidence, field_base + block);
                    lowest = fmin(lowest, confidence);
                }
            });
        }
    });

    let block = block_row * grid.chroma_blocks_x + block_col;
    let target = field * grid.chroma_stride + block;
    write_unchecked(chroma_confidence, target, lowest);
}

/// Picks the lower median of the `live` `f32` entries of `values`.
///
/// Each entry is ranked by counting how many live entries sit below it, so no sorting is needed.
#[inline(always)]
fn lower_median_f32<const CANDIDATES: usize>(
    values: &[f32; CANDIDATES],
    live: &[u32; CANDIDATES],
    count: u32,
) -> f32 {
    const { assert!(CANDIDATES <= (MAX_COVERS * MAX_COVERS) as usize) };

    let candidates = CANDIDATES as u32;
    let middle = (count - 1) / 2;
    let mut median = read_unchecked(values, 0);

    unroll!(CANDIDATE in 0..9 => {
        if CANDIDATE < candidates {
            let value = read_unchecked(values, CANDIDATE);
            let mut below = 0_u32;
            let mut equal = 0_u32;

            unroll!(OTHER in 0..9 => {
                if OTHER < candidates {
                    let other = read_unchecked(values, OTHER);
                    let other_live = read_unchecked(live, OTHER);
                    let is_below = u32::from(other < value);
                    let is_equal = u32::from(other == value);
                    below += other_live * is_below;
                    equal += other_live * is_equal;
                }
            });

            let is_live = read_unchecked(live, CANDIDATE) == 1;
            let is_median = is_live & (below <= middle) & (middle < below + equal);
            if is_median {
                median = value;
            }
        }
    });

    median
}

/// Maps luma sub-pixel motion fields onto the chroma block grid.
///
/// One thread builds one chroma block from the luma blocks inside its footprint, keeps the
/// per-component lower median of their sub-pixel vectors, and divides each component by the
/// subsampling factor `1 << SHIFT`.
///
/// Fields are `(x, y)` pairs of `f32`, laid out block by block, one field per workgroup layer.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[inline(always)]
fn mc_map_luma_subpixel<
    const SHIFT_X: u32,
    const SHIFT_Y: u32,
    const COVERS_X: u32,
    const COVERS_Y: u32,
    const CANDIDATES: usize,
>(
    global_id: UVec3,
    luma_blocks_x: u32,
    luma_blocks_y: u32,
    luma_step: u32,
    luma_stride: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
    chroma_step: u32,
    chroma_stride: u32,
    luma_subpixel: &[f32],
    chroma_subpixel: &mut [f32],
) {
    const { assert!(COVERS_X <= MAX_COVERS && COVERS_Y <= MAX_COVERS) };
    const { assert!(CANDIDATES == (COVERS_X * COVERS_Y) as usize) };

    let grid = MapGrid {
        luma_blocks_x,
        luma_blocks_y,
        luma_step,
        luma_stride,
        chroma_blocks_x,
        chroma_blocks_y,
        chroma_step,
        chroma_stride,
    };
    let block_col = global_id.x;
    let block_row = global_id.y;
    let field = global_id.z;
    let area = footprint::<SHIFT_X, SHIFT_Y, COVERS_X, COVERS_Y>(&grid, block_col, block_row);

    if (block_col >= grid.chroma_blocks_x) | (block_row >= grid.chroma_blocks_y) {
        return;
    }

    let field_base = field * grid.luma_stride;
    let mut vectors_x = [0.0_f32; CANDIDATES];
    let mut vectors_y = [0.0_f32; CANDIDATES];
    let mut live = [0_u32; CANDIDATES];
    let mut count = 0_u32;

    unroll!(ROW_OFFSET in 0..3 => {
        if ROW_OFFSET < COVERS_Y {
            unroll!(COL_OFFSET in 0..3 => {
                if COL_OFFSET < COVERS_X {
                    let index = ROW_OFFSET * COVERS_X + COL_OFFSET;
                    let col = area.first_col + COL_OFFSET;
                    let row = area.first_row + ROW_OFFSET;
                    let inside = u32::from((col <= area.last_col) & (row <= area.last_row));
                    let clamped_col = col.min(area.last_col);
                    let clamped_row = row.min(area.last_row);
                    let block = clamped_row * grid.luma_blocks_x + clamped_col;
                    let source = field_base + block * 2;
                    let vector_x = read_unchecked(luma_subpixel, source);
                    let vector_y = read_unchecked(luma_subpixel, source + 1);

                    write_unchecked(&mut vectors_x, index, vector_x);
                    write_unchecked(&mut vectors_y, index, vector_y);
                    write_unchecked(&mut live, index, inside);
                    count += inside;
                }
            });
        }
    });

    let median_x = lower_median_f32(&vectors_x, &live, count);
    let median_y = lower_median_f32(&vectors_y, &live, count);
    let scale_x = 1.0 / (1_u32 << SHIFT_X) as f32;
    let scale_y = 1.0 / (1_u32 << SHIFT_Y) as f32;
    let scaled_x = median_x * scale_x;
    let scaled_y = median_y * scale_y;

    let block = block_row * grid.chroma_blocks_x + block_col;
    let target = field * grid.chroma_stride + block * 2;
    write_unchecked(chroma_subpixel, target, scaled_x);
    write_unchecked(chroma_subpixel, target + 1, scaled_y);
}

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    mc_map_luma_subpixel(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(spec_constant(id = 0))] luma_blocks_x: u32,
        #[spirv(spec_constant(id = 1))] luma_blocks_y: u32,
        #[spirv(spec_constant(id = 2))] luma_step: u32,
        #[spirv(spec_constant(id = 3))] luma_stride: u32,
        #[spirv(spec_constant(id = 4))] chroma_blocks_x: u32,
        #[spirv(spec_constant(id = 5))] chroma_blocks_y: u32,
        #[spirv(spec_constant(id = 6))] chroma_step: u32,
        #[spirv(spec_constant(id = 7))] chroma_stride: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma_subpixel: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] chroma_subpixel: &mut [f32],
    ),
    [
        (yuv444, (8, 8), 0, 0, 1, 1, 1),
        (yuv422, (8, 8), 1, 0, 3, 1, 3),
        (yuv420, (8, 8), 1, 1, 3, 3, 9),
    ],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    mc_map_luma_fields(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(spec_constant(id = 0))] luma_blocks_x: u32,
        #[spirv(spec_constant(id = 1))] luma_blocks_y: u32,
        #[spirv(spec_constant(id = 2))] luma_step: u32,
        #[spirv(spec_constant(id = 3))] luma_stride: u32,
        #[spirv(spec_constant(id = 4))] chroma_blocks_x: u32,
        #[spirv(spec_constant(id = 5))] chroma_blocks_y: u32,
        #[spirv(spec_constant(id = 6))] chroma_step: u32,
        #[spirv(spec_constant(id = 7))] chroma_stride: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma_field: &[i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] chroma_field: &mut [i32],
    ),
    [
        (yuv444, (8, 8), 0, 0, 1, 1, 1),
        (yuv422, (8, 8), 1, 0, 3, 1, 3),
        (yuv420, (8, 8), 1, 1, 3, 3, 9),
    ],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    mc_map_luma_confidence(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(spec_constant(id = 0))] luma_blocks_x: u32,
        #[spirv(spec_constant(id = 1))] luma_blocks_y: u32,
        #[spirv(spec_constant(id = 2))] luma_step: u32,
        #[spirv(spec_constant(id = 3))] luma_stride: u32,
        #[spirv(spec_constant(id = 4))] chroma_blocks_x: u32,
        #[spirv(spec_constant(id = 5))] chroma_blocks_y: u32,
        #[spirv(spec_constant(id = 6))] chroma_step: u32,
        #[spirv(spec_constant(id = 7))] chroma_stride: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma_confidence: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] chroma_confidence: &mut [f32],
    ),
    [
        (yuv444, (8, 8), 0, 0, 1, 1),
        (yuv422, (8, 8), 1, 0, 3, 1),
        (yuv420, (8, 8), 1, 1, 3, 3),
    ],
);
