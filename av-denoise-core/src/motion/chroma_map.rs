use cubecl::prelude::*;
use cubecl::server::Handle;

use super::MotionCtx;
use super::kernels::{mc_map_luma_confidence, mc_map_luma_fields};

/// Threads along each side of the square workgroup that maps chroma blocks.
const MAP_THREADS: u32 = 8;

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

    /// The layout of the two directions of a look-ahead pair.
    pub(crate) fn pair(ctx: &MotionCtx) -> Self {
        Self {
            stride: ctx.pair_direction_stride(),
            ..Self::window(ctx)
        }
    }

    /// The byte offset of field `index`.
    pub(crate) fn field_byte_offset(&self, index: u32) -> u64 {
        let words = u64::from(index * self.stride);

        words * size_of::<i32>() as u64
    }
}

/// The luma blocks a chroma block covers along each axis.
fn covers(luma: FieldLayout, chroma: FieldLayout, subsampling: Subsampling) -> (u32, u32) {
    let area_x = chroma.blksize << subsampling.shift_x;
    let area_y = chroma.blksize << subsampling.shift_y;
    let covers_x = area_x.saturating_sub(luma.blksize) / luma.step + 1;
    let covers_y = area_y.saturating_sub(luma.blksize) / luma.step + 1;

    (covers_x, covers_y)
}

/// Maps `fields` luma motion fields onto the chroma block grid.
pub(crate) fn map_luma_fields(
    client: &Client,
    luma_field: &Handle,
    luma: FieldLayout,
    chroma_field: &Handle,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) {
    let (covers_x, covers_y) = covers(luma, chroma, subsampling);
    let cubes_x = chroma.blocks_x.div_ceil(MAP_THREADS);
    let cubes_y = chroma.blocks_y.div_ceil(MAP_THREADS);
    let grid = CubeCount::new_3d(cubes_x, cubes_y, fields);
    let dim = CubeDim::new_2d(MAP_THREADS, MAP_THREADS);
    let luma_len = (fields * luma.stride) as usize;
    let chroma_len = (fields * chroma.stride) as usize;

    unsafe {
        mc_map_luma_fields::launch_unchecked(
            client,
            grid,
            dim,
            BufferArg::from_raw_parts(luma_field.clone(), luma_len),
            BufferArg::from_raw_parts(chroma_field.clone(), chroma_len),
            luma.blocks_x,
            luma.blocks_y,
            luma.step,
            luma.stride,
            chroma.blocks_x,
            chroma.blocks_y,
            chroma.step,
            chroma.stride,
            subsampling.shift_x,
            subsampling.shift_y,
            covers_x,
            covers_y,
        );
    }
}

/// The confidence planes one side of [map_luma_confidence] reads or writes.
pub(crate) struct ConfidencePlanes<'a> {
    pub planes: &'a Handle,
    pub layout: FieldLayout,
    /// `f32` values between two neighbours' planes.
    pub stride: u32,
}

/// Maps `fields` planes of luma block confidence onto the chroma block grid.
pub(crate) fn map_luma_confidence(
    client: &Client,
    luma: ConfidencePlanes,
    chroma: ConfidencePlanes,
    subsampling: Subsampling,
    fields: u32,
) {
    let (covers_x, covers_y) = covers(luma.layout, chroma.layout, subsampling);
    let cubes_x = chroma.layout.blocks_x.div_ceil(MAP_THREADS);
    let cubes_y = chroma.layout.blocks_y.div_ceil(MAP_THREADS);
    let grid = CubeCount::new_3d(cubes_x, cubes_y, fields);
    let dim = CubeDim::new_2d(MAP_THREADS, MAP_THREADS);
    let luma_len = (fields * luma.stride) as usize;
    let chroma_len = (fields * chroma.stride) as usize;

    unsafe {
        let luma_arg = BufferArg::from_raw_parts(luma.planes.clone(), luma_len);
        let chroma_arg = BufferArg::from_raw_parts(chroma.planes.clone(), chroma_len);

        mc_map_luma_confidence::launch_unchecked(
            client,
            grid,
            dim,
            luma_arg,
            chroma_arg,
            luma.layout.blocks_x,
            luma.layout.blocks_y,
            luma.layout.step,
            luma.stride,
            chroma.layout.blocks_x,
            chroma.layout.blocks_y,
            chroma.layout.step,
            chroma.stride,
            subsampling.shift_x,
            subsampling.shift_y,
            covers_x,
            covers_y,
        );
    }
}
