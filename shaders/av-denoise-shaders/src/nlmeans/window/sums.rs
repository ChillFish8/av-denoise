use super::fill::{Threads, TileLayout};
use crate::helpers::{read_unchecked, write_unchecked};

/// Sums one pixel's `(2 * patch_radius + 1)^2` patch of distances straight from `tile`, row by row.
#[inline(always)]
pub(crate) fn direct_patch_sum<const N: usize>(
    tile: &[f32; N],
    local_x: u32,
    local_y: u32,
    layout: TileLayout,
) -> f32 {
    let patch_size = 2 * layout.patch_radius + 1;
    let mut patch_sum = 0.0_f32;
    let mut offset_y = 0;

    loop {
        let row_start = (local_y + offset_y) * layout.tile_width + local_x;
        let mut offset_x = 0;

        loop {
            let distance = read_unchecked(tile, row_start + offset_x);
            patch_sum += distance;
            offset_x += 1;

            if offset_x >= patch_size {
                break;
            }
        }

        offset_y += 1;

        if offset_y >= patch_size {
            break;
        }
    }

    patch_sum
}

/// Writes each tile row's sums of `2 * patch_radius + 1` neighbouring distances into `row_sums`.
///
/// `row_sums` holds `BY + 2 * patch_radius` rows of `BX` sums, one per pixel column of the block.
/// Every thread of the workgroup must call it, and the workgroup syncs before any thread reads
/// `row_sums`.
#[inline(always)]
pub(crate) fn row_sums<const BX: u32, const BY: u32, const N: usize, const M: usize>(
    tile: &[f32; N],
    row_sums: &mut [f32; M],
    threads: Threads,
    layout: TileLayout,
) {
    const {
        assert!(BX.is_power_of_two());
    }

    let shift = const { BX.trailing_zeros() };
    let mask = const { BX - 1 };
    let count = (BY + 2 * layout.patch_radius) * BX;
    let taps = 2 * layout.patch_radius + 1;
    let mut index = threads.id;

    if index >= count {
        return;
    }

    loop {
        let row = index >> shift;
        let column = index & mask;
        let start = row * layout.tile_width + column;
        let mut sum = 0.0_f32;
        let mut tap = 0;

        loop {
            let distance = read_unchecked(tile, start + tap);
            sum += distance;
            tap += 1;

            if tap >= taps {
                break;
            }
        }

        write_unchecked(row_sums, index, sum);
        index += threads.count;

        if index >= count {
            break;
        }
    }
}

/// Sums `2 * patch_radius + 1` row sums down the pixel's column, which completes its patch sum.
#[inline(always)]
pub(crate) fn column_sum<const BX: u32, const M: usize>(
    row_sums: &[f32; M],
    local_x: u32,
    local_y: u32,
    patch_radius: u32,
) -> f32 {
    let taps = 2 * patch_radius + 1;
    let mut sum = 0.0_f32;
    let mut tap = 0;

    loop {
        let index = (local_y + tap) * BX + local_x;
        let row_sum = read_unchecked(row_sums, index);
        sum += row_sum;
        tap += 1;

        if tap >= taps {
            break;
        }
    }

    sum
}

/// One pixel's patch sum, from the row sums when `SEPARABLE` is set, otherwise from `tile`.
#[inline(always)]
pub(crate) fn patch_sum<const BX: u32, const SEPARABLE: bool, const N: usize, const M: usize>(
    tile: &[f32; N],
    row_sums: &[f32; M],
    local_x: u32,
    local_y: u32,
    layout: TileLayout,
) -> f32 {
    if SEPARABLE {
        return column_sum::<BX, M>(row_sums, local_x, local_y, layout.patch_radius);
    }

    direct_patch_sum::<N>(tile, local_x, local_y, layout)
}
