use super::params::LevelSpec;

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
    pub(crate) fn block_origin(&self, block_x: u32, block_y: u32) -> (i32, i32) {
        let margin = ((self.block - self.step) / 2) as i32;
        let origin_x = (block_x * self.step) as i32 - margin;
        let origin_y = (block_y * self.step) as i32 - margin;

        (origin_x, origin_y)
    }
}
