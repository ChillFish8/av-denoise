use crate::helpers::{read_unchecked, write_unchecked};
use crate::nlmeans::helpers::{Line, read_clamped_line, read_line};

/// The distance tile of one workgroup and the expanded centre tile around it.
#[derive(Copy, Clone)]
pub(crate) struct TileLayout {
    /// The patch radius, the halo of the distance tile on every side.
    pub patch_radius: u32,
    /// The search radius, the extra halo of the expanded tile on every side.
    pub search_radius: u32,
    /// The distance tile's width, the block plus its halo.
    pub tile_width: u32,
    /// The distance tile's elements.
    pub tile_elems: u32,
    /// The distance tile's elements outside the block's own pixels.
    pub halo_elems: u32,
    /// The expanded tile's width.
    pub expanded_width: u32,
    /// The expanded tile's height.
    pub expanded_height: u32,
    /// The expanded tile's elements.
    pub expanded_elems: u32,
    /// The frame column of the distance tile's first element, which may lie past the left edge.
    pub tile_x0: i32,
    /// The frame row of the distance tile's first element, which may lie past the top edge.
    pub tile_y0: i32,
}

impl TileLayout {
    /// The tiles of workgroup `group_x`, `group_y` on a `BX` by `BY` block.
    #[inline(always)]
    pub(crate) fn new<const BX: u32, const BY: u32>(
        group_x: u32,
        group_y: u32,
        patch_radius: u32,
        search_radius: u32,
    ) -> TileLayout {
        let patch_halo = 2 * patch_radius;
        let tile_width = BX + patch_halo;
        let tile_height = BY + patch_halo;
        let tile_elems = tile_width * tile_height;
        let expanded_width = tile_width + 2 * search_radius;
        let expanded_height = tile_height + 2 * search_radius;
        let block_x0 = (group_x * BX) as i32;
        let block_y0 = (group_y * BY) as i32;

        TileLayout {
            patch_radius,
            search_radius,
            tile_width,
            tile_elems,
            halo_elems: tile_elems - BX * BY,
            expanded_width,
            expanded_height,
            expanded_elems: expanded_width * expanded_height,
            tile_x0: block_x0 - patch_radius as i32,
            tile_y0: block_y0 - patch_radius as i32,
        }
    }

    /// The expanded tile's first column in the frame.
    #[inline(always)]
    pub(crate) fn expanded_x0(&self) -> i32 {
        self.tile_x0 - self.search_radius as i32
    }

    /// The expanded tile's first row in the frame.
    #[inline(always)]
    pub(crate) fn expanded_y0(&self) -> i32 {
        self.tile_y0 - self.search_radius as i32
    }

    /// The expanded tile's element under distance tile element `tile_x`, `tile_y`.
    #[inline(always)]
    pub(crate) fn centre_index(&self, tile_x: u32, tile_y: u32) -> u32 {
        let row = tile_y + self.search_radius;
        let column = tile_x + self.search_radius;

        row * self.expanded_width + column
    }
}

/// The threads of one workgroup and this thread's place among them.
#[derive(Copy, Clone)]
pub(crate) struct Threads {
    /// This thread's row-major index in the workgroup.
    pub id: u32,
    /// The threads in the workgroup.
    pub count: u32,
}

/// The size of the frames a window kernel reads.
#[derive(Copy, Clone)]
pub(crate) struct FrameSize {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
}

/// The distance tile element that halo slot `halo` writes.
///
/// The halo is the tile outside the block's own pixels. Its slots run in row-major order, so the
/// top rows come first, then the left and right columns beside the block, then the bottom rows.
#[inline(always)]
pub(crate) fn halo_slot_index<const BX: u32, const BY: u32>(halo: u32, layout: TileLayout) -> u32 {
    let patch_radius = layout.patch_radius;
    let top_count = patch_radius * layout.tile_width;
    // A zero patch radius has no halo, and the floor of 1 keeps its divisions defined.
    let side_width = (2 * patch_radius).max(1);
    let side_count = BY * 2 * patch_radius;
    let bottom_start = (BY + patch_radius) * layout.tile_width;

    let side = halo.max(top_count) - top_count;
    let side_row = side / side_width + patch_radius;
    let side_column = side % side_width;
    let shifted_column = if side_column < patch_radius {
        side_column
    } else {
        side_column + BX
    };
    let side_index = side_row * layout.tile_width + shifted_column;
    let bottom = side.max(side_count) - side_count;
    let bottom_index = bottom_start + bottom;

    let in_top = halo < top_count;
    let in_side = side < side_count;
    let below_top_index = if in_side { side_index } else { bottom_index };

    if in_top { halo } else { below_top_index }
}

/// Whether the expanded tile, and so every read of the block, lies inside the frame.
#[inline(always)]
pub(crate) fn expanded_interior(layout: TileLayout, frame: FrameSize) -> bool {
    let expanded_x0 = layout.expanded_x0();
    let expanded_y0 = layout.expanded_y0();
    let right = expanded_x0 + layout.expanded_width as i32;
    let bottom = expanded_y0 + layout.expanded_height as i32;

    let left_inside = expanded_x0 >= 0;
    let top_inside = expanded_y0 >= 0;
    let right_inside = right <= frame.width as i32;
    let bottom_inside = bottom <= frame.height as i32;

    left_inside & top_inside & right_inside & bottom_inside
}

/// Reads element `index` of a tile of `CH` interleaved words per pixel.
#[inline(always)]
pub(crate) fn read_tile_line<const CH: u32, const N: usize>(tile: &[f32; N], index: u32) -> Line {
    let first_word = index * CH;
    let first = read_unchecked(tile, first_word);
    let mut second = 0.0;
    if CH == 2 {
        second = read_unchecked(tile, first_word + 1);
    }

    Line { first, second }
}

/// Writes `line` to element `index` of a tile of `CH` interleaved words per pixel.
#[inline(always)]
fn write_tile_line<const CH: u32, const N: usize>(tile: &mut [f32; N], index: u32, line: Line) {
    let first_word = index * CH;
    write_unchecked(tile, first_word, line.first);
    if CH == 2 {
        write_unchecked(tile, first_word + 1, line.second);
    }
}

/// Caches the expanded tile of slot `frame` in `tile`, row-major over its width.
///
/// When the expanded tile lies inside the frame the reads skip clamping. Every thread of the
/// workgroup must call it.
///
/// The expanded tile holds at least one element per thread, so each thread's first read is clamped
/// and unguarded. That loads the descriptor of `frames` once, ahead of any later loop.
#[inline(always)]
pub(crate) fn fill_center_tile<const CH: u32, const N: usize>(
    frames: &[f32],
    tile: &mut [f32; N],
    layout: TileLayout,
    frame: u32,
    threads: Threads,
    size: FrameSize,
) {
    let interior = expanded_interior(layout, size);
    let expanded_x0 = layout.expanded_x0();
    let expanded_y0 = layout.expanded_y0();
    let mut index = threads.id;

    let first_x = expanded_x0 + (index % layout.expanded_width) as i32;
    let first_y = expanded_y0 + (index / layout.expanded_width) as i32;
    let first_line = read_clamped_line::<CH>(frames, first_x, first_y, frame, size.width, size.height);
    write_tile_line::<CH, N>(tile, index, first_line);
    index += threads.count;

    if index >= layout.expanded_elems {
        return;
    }

    if interior {
        loop {
            let source_x = expanded_x0 + (index % layout.expanded_width) as i32;
            let source_y = expanded_y0 + (index / layout.expanded_width) as i32;
            let line = read_line::<CH>(
                frames,
                source_x as u32,
                source_y as u32,
                frame,
                size.width,
                size.height,
            );
            write_tile_line::<CH, N>(tile, index, line);
            index += threads.count;

            if index >= layout.expanded_elems {
                break;
            }
        }
    } else {
        loop {
            let source_x = expanded_x0 + (index % layout.expanded_width) as i32;
            let source_y = expanded_y0 + (index / layout.expanded_width) as i32;
            let line = read_clamped_line::<CH>(frames, source_x, source_y, frame, size.width, size.height);
            write_tile_line::<CH, N>(tile, index, line);
            index += threads.count;

            if index >= layout.expanded_elems {
                break;
            }
        }
    }
}
