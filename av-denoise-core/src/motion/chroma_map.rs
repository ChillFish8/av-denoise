use super::MotionCtx;

/// Threads along each side of the square workgroup that maps chroma blocks.
pub(crate) const MAP_THREADS: u32 = 8;

/// The chroma subsampling of a frame, as a power of two per axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Subsampling {
    pub shift_x: u32,
    pub shift_y: u32,
}

/// A motion field's block grid and the `i32` stride between its fields.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FieldLayout {
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub step: u32,
    pub blksize: u32,
    pub stride: u32,
}

impl FieldLayout {
    /// The layout of the neighbour fields of a motion window.
    pub(crate) fn window(ctx: &MotionCtx) -> Self {
        Self {
            blocks_x: ctx.blocks_x,
            blocks_y: ctx.blocks_y,
            step: ctx.step,
            blksize: ctx.blksize,
            stride: ctx.mv_stride(),
        }
    }
}

/// The luma blocks a chroma block covers along each axis.
pub(crate) fn covers(luma: FieldLayout, chroma: FieldLayout, subsampling: Subsampling) -> (u32, u32) {
    let area_x = chroma.blksize << subsampling.shift_x;
    let area_y = chroma.blksize << subsampling.shift_y;
    let covers_x = area_x.saturating_sub(luma.blksize) / luma.step + 1;
    let covers_y = area_y.saturating_sub(luma.blksize) / luma.step + 1;

    (covers_x, covers_y)
}
