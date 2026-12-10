use crate::helpers::{clamp_fast, ffloor, ffma, read_unchecked, to_i32_fast};
use crate::motion::AFFINE_WORDS;

/// A search centre in a level's pixels.
#[derive(Copy, Clone)]
pub(super) struct BlockVector {
    /// The motion along x.
    pub dx: i32,
    /// The motion along y.
    pub dy: i32,
}

/// The best offset one search window found, with its SAD.
#[derive(Copy, Clone)]
pub(super) struct WindowBest {
    /// The winning SAD.
    pub sad: f32,
    /// The mean SAD over every offset of the window, or 0 when it was not measured.
    pub mean: f32,
    /// The winning motion along x.
    pub dx: i32,
    /// The winning motion along y.
    pub dy: i32,
}

/// The motion a neighbour's camera model predicts at a block's centre, rounded to whole pixels.
///
/// `predictions` holds [AFFINE_WORDS] words per neighbour, mapping a full-resolution point in the
/// centre frame to the neighbour. The block is measured on a level `SCALE` times smaller, and so is
/// the result. A result is capped to the level's size, so a wild model cannot overflow.
#[inline(always)]
pub(super) fn model_displacement<const BLKSIZE: u32, const SCALE: u32>(
    predictions: &[f32],
    neighbour_index: u32,
    block_origin_x: i32,
    block_origin_y: i32,
    level_width: u32,
    level_height: u32,
) -> BlockVector {
    let base = neighbour_index * AFFINE_WORDS;
    let m00 = read_unchecked(predictions, base);
    let m01 = read_unchecked(predictions, base + 1);
    let m10 = read_unchecked(predictions, base + 2);
    let m11 = read_unchecked(predictions, base + 3);
    let tx = read_unchecked(predictions, base + 4);
    let ty = read_unchecked(predictions, base + 5);

    let scale = SCALE as f32;
    let half_block = (BLKSIZE / 2) as i32;
    let level_centre_x = (block_origin_x + half_block) as f32;
    let level_centre_y = (block_origin_y + half_block) as f32;
    let centre_x = level_centre_x * scale;
    let centre_y = level_centre_y * scale;

    let across_x = m01 * centre_y;
    let along_x = ffma(m00, centre_x, across_x);
    let mapped_x = along_x + tx;
    let across_y = m11 * centre_y;
    let along_y = ffma(m10, centre_x, across_y);
    let mapped_y = along_y + ty;

    let level_dx = (mapped_x - centre_x) / scale;
    let level_dy = (mapped_y - centre_y) / scale;

    let limit_x = level_width as f32;
    let limit_y = level_height as f32;
    let capped_dx = clamp_fast(level_dx, -limit_x, limit_x);
    let capped_dy = clamp_fast(level_dy, -limit_y, limit_y);

    // `floor(x + 0.5)` rounds halves the same way on every backend.
    let rounded_dx = ffloor(capped_dx + 0.5);
    let rounded_dy = ffloor(capped_dy + 0.5);

    BlockVector {
        dx: to_i32_fast(rounded_dx),
        dy: to_i32_fast(rounded_dy),
    }
}

/// Whether neighbour `neighbour_index`'s camera model moves anything.
///
/// A neighbour without a model composes to an exact identity, which adds no search centre.
#[inline(always)]
pub(super) fn predicts_motion(predictions: &[f32], neighbour_index: u32) -> bool {
    let base = neighbour_index * AFFINE_WORDS;
    let m00 = read_unchecked(predictions, base);
    let m01 = read_unchecked(predictions, base + 1);
    let m10 = read_unchecked(predictions, base + 2);
    let m11 = read_unchecked(predictions, base + 3);
    let tx = read_unchecked(predictions, base + 4);
    let ty = read_unchecked(predictions, base + 5);

    let scales = (m00 != 1.0) | (m11 != 1.0);
    let shears = (m01 != 0.0) | (m10 != 0.0);
    let shifts = (tx != 0.0) | (ty != 0.0);

    scales | shears | shifts
}

/// The search centre the camera model adds, or `seed` when it adds no window.
///
/// An identity model adds no window. Nor does a model whose point lies within `RADIUS` of `seed`
/// on both axes, since the seed's window already holds that point.
#[inline(always)]
pub(super) fn model_centre<const RADIUS: u32>(
    model: BlockVector,
    seed: BlockVector,
    moves: bool,
) -> BlockVector {
    let reach = RADIUS as i32;
    let gap_x = (model.dx - seed.dx).abs();
    let gap_y = (model.dy - seed.dy).abs();
    let outside = (gap_x > reach) | (gap_y > reach);
    let adds_window = moves & outside;

    let dx = if adds_window { model.dx } else { seed.dx };
    let dy = if adds_window { model.dy } else { seed.dy };

    BlockVector { dx, dy }
}
