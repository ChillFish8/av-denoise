use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{
    fmax,
    fmin,
    median9_f32,
    median9_i32,
    read_unchecked,
    sort9_f32,
    sort9_i32,
    unroll,
    write_unchecked,
};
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

/// Picks the lower median of the `live` entries of `values` using a branchless sorting network.
#[inline(always)]
fn lower_median<const CANDIDATES: usize>(
    values: &[i32; CANDIDATES],
    live: &[u32; CANDIDATES],
    count: u32,
) -> i32 {
    const { assert!(CANDIDATES == 1 || CANDIDATES == 3 || CANDIDATES == 9) };

    if CANDIDATES == 1 {
        return read_unchecked(values, 0);
    }

    if CANDIDATES == 3 {
        let mut v0 = if read_unchecked(live, 0) != 0 { read_unchecked(values, 0) } else { i32::MAX };
        let mut v1 = if read_unchecked(live, 1) != 0 { read_unchecked(values, 1) } else { i32::MAX };
        let mut v2 = if read_unchecked(live, 2) != 0 { read_unchecked(values, 2) } else { i32::MAX };
        let lo01 = v0.min(v1);
        let hi01 = v0.max(v1);
        v0 = lo01;
        v1 = hi01;
        let lo12 = v1.min(v2);
        let hi12 = v1.max(v2);
        v1 = lo12;
        v2 = hi12;
        let lo01b = v0.min(v1);
        let hi01b = v0.max(v1);
        v0 = lo01b;
        v1 = hi01b;
        let _ = v2;

        return if count <= 2 { v0 } else { v1 };
    }

    let mut padded = [i32::MAX; 9];
    unroll!(CANDIDATE in 0..9 => {
        if read_unchecked(live, CANDIDATE) != 0 {
            write_unchecked(&mut padded, CANDIDATE, read_unchecked(values, CANDIDATE));
        }
    });

    if count == 9 {
        return median9_i32(padded);
    }

    let sorted = sort9_i32(padded);
    let middle = (count - 1) / 2;
    let mut median = sorted[0];
    if middle == 1 {
        median = sorted[1];
    }
    if middle == 2 {
        median = sorted[2];
    }
    if middle == 3 {
        median = sorted[3];
    }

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

/// Picks the lower median of the `live` `f32` entries of `values` using a branchless sorting network.
#[inline(always)]
fn lower_median_f32<const CANDIDATES: usize>(
    values: &[f32; CANDIDATES],
    live: &[u32; CANDIDATES],
    count: u32,
) -> f32 {
    const { assert!(CANDIDATES == 1 || CANDIDATES == 3 || CANDIDATES == 9) };

    if CANDIDATES == 1 {
        return read_unchecked(values, 0);
    }

    if CANDIDATES == 3 {
        let mut v0 = if read_unchecked(live, 0) != 0 { read_unchecked(values, 0) } else { f32::INFINITY };
        let mut v1 = if read_unchecked(live, 1) != 0 { read_unchecked(values, 1) } else { f32::INFINITY };
        let mut v2 = if read_unchecked(live, 2) != 0 { read_unchecked(values, 2) } else { f32::INFINITY };
        let lo01 = fmin(v0, v1);
        let hi01 = fmax(v0, v1);
        v0 = lo01;
        v1 = hi01;
        let lo12 = fmin(v1, v2);
        let hi12 = fmax(v1, v2);
        v1 = lo12;
        v2 = hi12;
        let lo01b = fmin(v0, v1);
        let hi01b = fmax(v0, v1);
        v0 = lo01b;
        v1 = hi01b;
        let _ = v2;

        return if count <= 2 { v0 } else { v1 };
    }

    let mut padded = [f32::INFINITY; 9];
    unroll!(CANDIDATE in 0..9 => {
        if read_unchecked(live, CANDIDATE) != 0 {
            write_unchecked(&mut padded, CANDIDATE, read_unchecked(values, CANDIDATE));
        }
    });

    if count == 9 {
        return median9_f32(padded);
    }

    let sorted = sort9_f32(padded);
    let middle = (count - 1) / 2;
    let mut median = sorted[0];
    if middle == 1 {
        median = sorted[1];
    }
    if middle == 2 {
        median = sorted[2];
    }
    if middle == 3 {
        median = sorted[3];
    }

    median
}

/// Fused window mapping: maps luma motion vectors, confidence planes, and optional sub-pixel
/// motion fields onto the chroma block grid in a single dispatch.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[inline(always)]
fn mc_map_luma_window_impl<
    const HAS_SUBPIXEL: bool,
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
    luma_vec_stride: u32,
    luma_conf_stride: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
    chroma_step: u32,
    chroma_vec_stride: u32,
    chroma_conf_stride: u32,
    luma_field: &[i32],
    chroma_field: &mut [i32],
    luma_confidence: &[f32],
    chroma_confidence: &mut [f32],
    luma_subpixel: &[f32],
    chroma_subpixel: &mut [f32],
) {
    const { assert!(COVERS_X <= MAX_COVERS && COVERS_Y <= MAX_COVERS) };
    const { assert!(CANDIDATES == (COVERS_X * COVERS_Y) as usize) };

    let grid = MapGrid {
        luma_blocks_x,
        luma_blocks_y,
        luma_step,
        luma_stride: luma_vec_stride,
        chroma_blocks_x,
        chroma_blocks_y,
        chroma_step,
        chroma_stride: chroma_vec_stride,
    };
    let block_col = global_id.x;
    let block_row = global_id.y;
    let field = global_id.z;
    let area = footprint::<SHIFT_X, SHIFT_Y, COVERS_X, COVERS_Y>(&grid, block_col, block_row);

    if (block_col >= grid.chroma_blocks_x) | (block_row >= grid.chroma_blocks_y) {
        return;
    }

    let vec_base = field * luma_vec_stride;
    let conf_base = field * luma_conf_stride;
    let mut vectors_x = [0_i32; CANDIDATES];
    let mut vectors_y = [0_i32; CANDIDATES];
    let mut sub_x = [0.0_f32; CANDIDATES];
    let mut sub_y = [0.0_f32; CANDIDATES];
    let mut live = [0_u32; CANDIDATES];
    let mut count = 0_u32;
    let mut lowest_conf = 1.0_f32;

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
                    let vec_source = vec_base + block * 2;
                    let vector_x = read_unchecked(luma_field, vec_source);
                    let vector_y = read_unchecked(luma_field, vec_source + 1);
                    let confidence = read_unchecked(luma_confidence, conf_base + block);

                    write_unchecked(&mut vectors_x, index, vector_x);
                    write_unchecked(&mut vectors_y, index, vector_y);
                    write_unchecked(&mut live, index, inside);
                    lowest_conf = fmin(lowest_conf, confidence);
                    count += inside;

                    if HAS_SUBPIXEL {
                        let sx = read_unchecked(luma_subpixel, vec_source);
                        let sy = read_unchecked(luma_subpixel, vec_source + 1);
                        write_unchecked(&mut sub_x, index, sx);
                        write_unchecked(&mut sub_y, index, sy);
                    }
                }
            });
        }
    });

    let median_x = lower_median(&vectors_x, &live, count);
    let median_y = lower_median(&vectors_y, &live, count);
    let scaled_x = scale_down::<SHIFT_X>(median_x);
    let scaled_y = scale_down::<SHIFT_Y>(median_y);

    let block = block_row * grid.chroma_blocks_x + block_col;
    let vec_target = field * chroma_vec_stride + block * 2;
    let conf_target = field * chroma_conf_stride + block;
    write_unchecked(chroma_field, vec_target, scaled_x);
    write_unchecked(chroma_field, vec_target + 1, scaled_y);
    write_unchecked(chroma_confidence, conf_target, lowest_conf);

    if HAS_SUBPIXEL {
        let sub_med_x = lower_median_f32(&sub_x, &live, count);
        let sub_med_y = lower_median_f32(&sub_y, &live, count);
        let scale_x = 1.0 / (1_u32 << SHIFT_X) as f32;
        let scale_y = 1.0 / (1_u32 << SHIFT_Y) as f32;
        write_unchecked(chroma_subpixel, vec_target, sub_med_x * scale_x);
        write_unchecked(chroma_subpixel, vec_target + 1, sub_med_y * scale_y);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[inline(always)]
fn mc_map_luma_window<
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
    luma_vec_stride: u32,
    luma_conf_stride: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
    chroma_step: u32,
    chroma_vec_stride: u32,
    chroma_conf_stride: u32,
    luma_field: &[i32],
    chroma_field: &mut [i32],
    luma_confidence: &[f32],
    chroma_confidence: &mut [f32],
) {
    let mut dummy_out = [0.0_f32; 1];
    mc_map_luma_window_impl::<false, SHIFT_X, SHIFT_Y, COVERS_X, COVERS_Y, CANDIDATES>(
        global_id,
        luma_blocks_x,
        luma_blocks_y,
        luma_step,
        luma_vec_stride,
        luma_conf_stride,
        chroma_blocks_x,
        chroma_blocks_y,
        chroma_step,
        chroma_vec_stride,
        chroma_conf_stride,
        luma_field,
        chroma_field,
        luma_confidence,
        chroma_confidence,
        &[0.0_f32; 1],
        &mut dummy_out,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[inline(always)]
fn mc_map_luma_window_subpixel<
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
    luma_vec_stride: u32,
    luma_conf_stride: u32,
    chroma_blocks_x: u32,
    chroma_blocks_y: u32,
    chroma_step: u32,
    chroma_vec_stride: u32,
    chroma_conf_stride: u32,
    luma_field: &[i32],
    chroma_field: &mut [i32],
    luma_confidence: &[f32],
    chroma_confidence: &mut [f32],
    luma_subpixel: &[f32],
    chroma_subpixel: &mut [f32],
) {
    mc_map_luma_window_impl::<true, SHIFT_X, SHIFT_Y, COVERS_X, COVERS_Y, CANDIDATES>(
        global_id,
        luma_blocks_x,
        luma_blocks_y,
        luma_step,
        luma_vec_stride,
        luma_conf_stride,
        chroma_blocks_x,
        chroma_blocks_y,
        chroma_step,
        chroma_vec_stride,
        chroma_conf_stride,
        luma_field,
        chroma_field,
        luma_confidence,
        chroma_confidence,
        luma_subpixel,
        chroma_subpixel,
    );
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

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin or a spec constant"
    )]
    mc_map_luma_window(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(spec_constant(id = 0))] luma_blocks_x: u32,
        #[spirv(spec_constant(id = 1))] luma_blocks_y: u32,
        #[spirv(spec_constant(id = 2))] luma_step: u32,
        #[spirv(spec_constant(id = 3))] luma_vec_stride: u32,
        #[spirv(spec_constant(id = 4))] luma_conf_stride: u32,
        #[spirv(spec_constant(id = 5))] chroma_blocks_x: u32,
        #[spirv(spec_constant(id = 6))] chroma_blocks_y: u32,
        #[spirv(spec_constant(id = 7))] chroma_step: u32,
        #[spirv(spec_constant(id = 8))] chroma_vec_stride: u32,
        #[spirv(spec_constant(id = 9))] chroma_conf_stride: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma_field: &[i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] chroma_field: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] luma_confidence: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] chroma_confidence: &mut [f32],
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
    mc_map_luma_window_subpixel(
        #[spirv(global_invocation_id)] global_id: UVec3,
        #[spirv(spec_constant(id = 0))] luma_blocks_x: u32,
        #[spirv(spec_constant(id = 1))] luma_blocks_y: u32,
        #[spirv(spec_constant(id = 2))] luma_step: u32,
        #[spirv(spec_constant(id = 3))] luma_vec_stride: u32,
        #[spirv(spec_constant(id = 4))] luma_conf_stride: u32,
        #[spirv(spec_constant(id = 5))] chroma_blocks_x: u32,
        #[spirv(spec_constant(id = 6))] chroma_blocks_y: u32,
        #[spirv(spec_constant(id = 7))] chroma_step: u32,
        #[spirv(spec_constant(id = 8))] chroma_vec_stride: u32,
        #[spirv(spec_constant(id = 9))] chroma_conf_stride: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma_field: &[i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] chroma_field: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] luma_confidence: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] chroma_confidence: &mut [f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] luma_subpixel: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] chroma_subpixel: &mut [f32],
    ),
    [
        (yuv444, (8, 8), 0, 0, 1, 1, 1),
        (yuv422, (8, 8), 1, 0, 3, 1, 3),
        (yuv420, (8, 8), 1, 1, 3, 3, 9),
    ],
);
