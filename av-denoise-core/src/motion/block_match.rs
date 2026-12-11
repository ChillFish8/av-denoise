use super::MotionCtx;
use super::pyramid::{level_dims, pyramid_level_offset, pyramid_slot_pixels};

/// The smallest pyramid level the coarse pass searches, and how its blocks map onto the fine grid.
pub(crate) struct CoarseLevel {
    /// The level's width in pixels.
    pub width: u32,
    /// The level's height in pixels.
    pub height: u32,
    /// Where the level starts in the pyramid, in values.
    pub level_offset: u32,
    /// The values between frame slots on the level.
    pub slot_pixels: u32,
    /// 2 raised to the level.
    pub scale: u32,
    /// The side of one coarse block in pixels.
    pub blksize: u32,
    /// The pixels between coarse blocks.
    pub step: u32,
    /// Coarse blocks along x.
    pub blocks_x: u32,
    /// Coarse blocks along y.
    pub blocks_y: u32,
}

/// The coarse level of a search over `frame_count` pyramid slots, or `None` with a single level.
pub(crate) fn coarse_level(
    motion_ctx: &MotionCtx,
    width: u32,
    height: u32,
    frame_count: u32,
) -> Option<CoarseLevel> {
    if motion_ctx.pyramid_levels <= 1 {
        return None;
    }

    let level = motion_ctx.pyramid_levels - 1;
    let (level_width, level_height) = level_dims(width, height, level);
    let level_offset = pyramid_level_offset(width, height, frame_count, level, motion_ctx.align);
    let slot_pixels = pyramid_slot_pixels(width, height, level, motion_ctx.align);
    let scale = 1u32 << level;
    // A coarse block covers the same content as a fine block scaled down by `scale`.
    let content_blksize = (motion_ctx.blksize / scale).max(2);
    let blksize = content_blksize * motion_ctx.coarse_block_factor;
    let step = (motion_ctx.step / scale).max(1);

    Some(CoarseLevel {
        width: level_width,
        height: level_height,
        level_offset,
        slot_pixels,
        scale,
        blksize,
        step,
        blocks_x: level_width.div_ceil(step).max(1),
        blocks_y: level_height.div_ceil(step).max(1),
    })
}
