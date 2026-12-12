use spirv_std::spirv;

use super::{
    BAND_BOTTOM,
    BAND_LEFT,
    BAND_RIGHT,
    BAND_TOP,
    CONTRAST_HALF_WEIGHT,
    FIT_THREADS,
    block_contrast,
};
use crate::helpers::{read_unchecked, sync_cube_storage, write_unchecked};

/// The highest contrast a still block may have and still count toward a bar.
///
/// Letterbox bars are flat, so their blocks match equally well everywhere. A still block with
/// detail belongs to the picture.
const BAR_MAX_CONTRAST: f32 = CONTRAST_HALF_WEIGHT;

/// The brightest mean sample, normalised, a still block may have and still count toward a bar.
const BAR_MAX_LUMA: f32 = 32.0 / 255.0;

/// The least share of moving blocks, in eighths, in the row or column just inside a bar.
const BAND_EDGE_EIGHTHS: u32 = 7;

/// The most two opposite bars may differ in length, in block lines.
const BAND_PAIR_SLACK: u32 = 2;

/// Finds static letterbox and pillarbox bars in a pair field.
///
/// A bar is a run of block rows, or columns, whose vectors are all zero, starting at the frame's
/// edge and no longer than a third of the lines. The line just past it must move in almost every
/// block, and the opposite edge must hold a bar of nearly the same length. One workgroup writes
/// the four band words to `bands`.
///
/// `sad` holds each block's winning SAD, then `means_offset` words later its window mean SAD, and
/// as far again its mean sample. A still block belongs to a bar only when it is flat, at most
/// [BAR_MAX_CONTRAST], and dark, at most [BAR_MAX_LUMA].
///
/// Each block row's count of blocks in the picture goes to `lines`, then each block column's after
/// `blocks_y` words. Every launch writes all `blocks_x + blocks_y` words before reading any.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn mc_fit_bands(
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] blksize: u32,
    #[spirv(spec_constant(id = 3))] step: u32,
    #[spirv(spec_constant(id = 4))] blocks_x: u32,
    #[spirv(spec_constant(id = 5))] blocks_y: u32,
    #[spirv(spec_constant(id = 6))] means_offset: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sad: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bands: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] lines: &mut [u32],
) {
    // Rows and columns 1 up to the last one fully inside the frame are counted.
    let inside_height = minus_or_zero(height, blksize);
    let inside_width = minus_or_zero(width, blksize);
    let inside_rows = inside_height / step;
    let inside_cols = inside_width / step;
    let interior_rows = minus_or_zero(blocks_y, 2);
    let interior_cols = minus_or_zero(blocks_x, 2);
    let last_row = inside_rows.min(interior_rows);
    let last_col = inside_cols.min(interior_cols);
    let counted = (last_row >= 1) & (last_col >= 1);
    let source = BlockSource {
        field,
        sad,
        means_offset,
    };

    let mut row = thread_id;
    if row < blocks_y {
        loop {
            let mut moving = 0;
            if (row >= 1) & (row <= last_row) {
                let first = row * blocks_x + 1;
                moving = source.count_in_picture(first, 1, last_col);
            }

            write_unchecked(lines, row, moving);
            row += FIT_THREADS;

            if row >= blocks_y {
                break;
            }
        }
    }

    let mut col = thread_id;
    if col < blocks_x {
        loop {
            let mut moving = 0;
            if (col >= 1) & (col <= last_col) {
                let first = blocks_x + col;
                moving = source.count_in_picture(first, blocks_x, last_row);
            }

            write_unchecked(lines, blocks_y + col, moving);
            col += FIT_THREADS;

            if col >= blocks_x {
                break;
            }
        }
    }

    sync_cube_storage();

    if thread_id != 0 {
        return;
    }

    let mut top = 0;
    let mut bottom = 0;
    let mut left = 0;
    let mut right = 0;

    if counted {
        let counts: &[u32] = lines;
        let rows = BandLines {
            lines: counts,
            base: 0,
            last: last_row,
            width: last_col,
        };
        let cols = BandLines {
            lines: counts,
            base: blocks_y,
            last: last_col,
            width: last_row,
        };
        top = rows.leading_band(1, true);
        bottom = rows.leading_band(last_row, false);
        left = cols.leading_band(1, true);
        right = cols.leading_band(last_col, false);
    }

    let rows_paired = bands_pair(top, bottom);
    let cols_paired = bands_pair(left, right);

    // Without a bar the bounds sit outside the counted rows and columns.
    let top_end = 1 + top;
    let bottom_start = last_row + 1 - bottom;
    let left_end = 1 + left;
    let right_start = last_col + 1 - right;
    let top_word = if rows_paired { top_end } else { 0 };
    let bottom_word = if rows_paired { bottom_start } else { blocks_y };
    let left_word = if cols_paired { left_end } else { 0 };
    let right_word = if cols_paired { right_start } else { blocks_x };

    write_unchecked(bands, BAND_TOP, top_word);
    write_unchecked(bands, BAND_BOTTOM, bottom_word);
    write_unchecked(bands, BAND_LEFT, left_word);
    write_unchecked(bands, BAND_RIGHT, right_word);
}

/// The per-block inputs the bar search reads.
struct BlockSource<'a> {
    /// The older-to-newer field, two `i32` per block.
    field: &'a [i32],
    /// The winning SADs, then the window mean SADs and the mean samples.
    sad: &'a [f32],
    /// The words between the three SAD records.
    means_offset: u32,
}

impl BlockSource<'_> {
    /// How many of the `count` blocks from `first`, `stride` blocks apart, are in the picture.
    #[inline(always)]
    fn count_in_picture(&self, first: u32, stride: u32, count: u32) -> u32 {
        let mut moving = 0;
        if count == 0 {
            return moving;
        }

        let mut taken = 0;
        let mut block = first;
        loop {
            moving += self.in_picture(block);
            block += stride;
            taken += 1;

            if taken >= count {
                break;
            }
        }

        moving
    }

    /// 1 when the block cannot be part of a bar, because it moves, holds detail or is not dark.
    #[inline(always)]
    fn in_picture(&self, block: u32) -> u32 {
        let mvx = read_unchecked(self.field, block * 2);
        let mvy = read_unchecked(self.field, block * 2 + 1);
        let moving = (mvx != 0) | (mvy != 0);

        let best_sad = read_unchecked(self.sad, block);
        let mean_sad = read_unchecked(self.sad, self.means_offset + block);
        let luma = read_unchecked(self.sad, 2 * self.means_offset + block);
        let contrast = block_contrast(best_sad, mean_sad);
        let detailed = contrast > BAR_MAX_CONTRAST;
        let bright = luma > BAR_MAX_LUMA;
        let in_picture = moving | detailed | bright;

        u32::from(in_picture)
    }
}

/// One direction's line counts, as the bar search walks them.
struct BandLines<'a> {
    /// Every line count of both directions.
    lines: &'a [u32],
    /// The word of this direction's line 0.
    base: u32,
    /// The last counted line, the first being 1.
    last: u32,
    /// The blocks each counted line holds.
    width: u32,
}

impl BandLines<'_> {
    /// The length of the bar of still lines from line `start` inward, or 0 when it is not a bar.
    ///
    /// The walk goes up from `start` when `upward` is set and down otherwise. A bar is at most a
    /// third of the lines, and the line just past it moves in at least [BAND_EDGE_EIGHTHS] eighths
    /// of its blocks.
    #[inline(always)]
    fn leading_band(&self, start: u32, upward: bool) -> u32 {
        let mut steps = 0;
        loop {
            let line = band_line(start, steps, upward);
            let moving = read_unchecked(self.lines, self.base + line);
            let still = (steps < self.last) & (moving == 0);

            if !still {
                break;
            }

            steps += 1;
        }

        let edge = band_line(start, steps, upward);
        let edge_moving = read_unchecked(self.lines, self.base + edge);
        let short = steps * 3 <= self.last;
        let edge_ok = (steps < self.last) & (edge_moving * 8 >= BAND_EDGE_EIGHTHS * self.width);
        let is_bar = (steps > 0) & short & edge_ok;

        if is_bar { steps } else { 0 }
    }
}

/// The line `steps` lines from `start`, upward or downward.
#[inline(always)]
fn band_line(start: u32, steps: u32, upward: bool) -> u32 {
    if upward { start + steps } else { start - steps }
}

/// Whether two opposite bars are both present and within [BAND_PAIR_SLACK] lines of each other.
#[inline(always)]
fn bands_pair(first: u32, second: u32) -> bool {
    let longer = first.max(second);
    let shorter = first.min(second);

    (shorter > 0) & (longer - shorter <= BAND_PAIR_SLACK)
}

/// `value - amount`, or 0 when `amount` is larger.
#[inline(always)]
fn minus_or_zero(value: u32, amount: u32) -> u32 {
    let raised = value.max(amount);

    raised - amount
}
