use super::params::{FINE, LevelSpec};
use crate::engine::align::StorageAlign;
use crate::motion::{MotionCompensationMode, MotionCtx, MotionEstimation};

/// The block grid of one level over a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PassGrid {
    pub width: u32,
    pub height: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    block: u32,
    step: u32,
}

impl PassGrid {
    pub(crate) fn for_level(width: u32, height: u32, level: &LevelSpec) -> Self {
        Self {
            width,
            height,
            blocks_x: width.div_ceil(level.step).max(1),
            blocks_y: height.div_ceil(level.step).max(1),
            block: level.block,
            step: level.step,
        }
    }

    pub(crate) fn blocks(&self) -> u64 {
        u64::from(self.blocks_x) * u64::from(self.blocks_y)
    }

    /// The top left pixel of a block, which may lie outside the frame.
    ///
    /// Blocks overlap by half and are centred on their step cell.
    #[cfg(test)]
    pub(crate) fn block_origin(&self, block_x: u32, block_y: u32) -> (i32, i32) {
        let margin = ((self.block - self.step) / 2) as i32;
        let origin_x = (block_x * self.step) as i32 - margin;
        let origin_y = (block_y * self.step) as i32 - margin;

        (origin_x, origin_y)
    }
}

/// A block-match geometry on the fine grid of a `width` by `height` plane, searching `radius`.
///
/// Its blocks start at their step cell, 2 pixels after [PassGrid::block_origin] places the pass's
/// blocks. So each block covers 6 of the 8 pixels per axis that collab applies its vector to, and
/// matches the 8 by 8 cell the grain export reads. Its fields share the ring's layout.
pub(crate) fn fine_motion_ctx(width: u32, height: u32, radius: u32, align: StorageAlign) -> MotionCtx {
    let mode = MotionCompensationMode::Mvtools {
        blksize: FINE.block,
        overlap: FINE.block - FINE.step,
        search_radius: radius,
        max_search_escalation: radius,
        pyramid_levels: 1,
        estimation: MotionEstimation::Direct,
    };
    let ctx = MotionCtx::new(mode, width, height, align);
    let ctx = ctx.expect("a block-match mode always has a geometry");

    ctx.single_level(radius)
}
