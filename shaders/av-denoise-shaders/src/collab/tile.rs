use super::distance::Search;
use crate::helpers::{unroll, write_unchecked};

/// Loads the workgroup's centre tile of `tile_width` by `tile_height` pixels from
/// `(origin_x, origin_y)` into `tile`.
///
/// Every thread loads a strided share with coordinates clamped to the frame. The caller must
/// synchronise the workgroup before reading `tile`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or tile dimension"
)]
pub fn load_centre_tile<S: Search, const C: u32, const N: usize>(
    ring: &[f32],
    search_ring: &[S::Elem],
    tile: &mut [S::Elem; N],
    origin_x: u32,
    origin_y: u32,
    centre_slot: u32,
    tile_width: u32,
    tile_height: u32,
    width: u32,
    height: u32,
    local_id: u32,
    lanes: u32,
) {
    let pixels = tile_width * tile_height;
    let last_x = width - 1;
    let last_y = height - 1;
    let mut index = local_id;

    if index < pixels {
        loop {
            let tile_x = index % tile_width;
            let tile_y = index / tile_width;
            let wanted_x = origin_x + tile_x;
            let wanted_y = origin_y + tile_y;
            let source_x = wanted_x.min(last_x);
            let source_y = wanted_y.min(last_y);
            let stride = S::pixel_elems::<C>();
            let first_lane = index * stride;
            let pixel = S::read_pixel::<C>(ring, search_ring, source_x, source_y, centre_slot, width, height);

            unroll!(CH in 0..2 => {
                if CH < stride {
                    write_unchecked(tile, first_lane + CH, pixel[CH as usize]);
                }
            });

            index += lanes;
            if index >= pixels {
                break;
            }
        }
    }
}

/// One lane's share of the distance to the candidate at `(column, row)` inside `tile`.
#[inline(always)]
pub fn tile_partial<S: Search, const C: u32, const N: usize>(
    tile: &[S::Elem; N],
    current: &[f32; 16],
    reference: &S::Reference,
    column: u32,
    row: u32,
    tile_width: u32,
) -> f32 {
    S::tile_partial::<C, N>(tile, current, reference, column, row, tile_width)
}
