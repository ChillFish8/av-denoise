use super::PATCH_SIZE;
use super::plane_ops::plane_ssd_reduce8;
use crate::helpers::{ffma, read_unchecked, unroll};

/// Compile-time search precision strategy for candidate patch scoring.
pub trait Search {
    /// Element stored in the search ring, centre tile and sliding window.
    type Elem: Copy + Default;

    /// Packed reference column used for scoring.
    type Reference: Copy;

    /// Packs the reference column `current` for candidate scoring.
    fn pack<const C: u32>(current: &[f32; 16]) -> Self::Reference;

    /// One lane's squared difference against the candidate column at `(x, y)` in `slot`.
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a buffer, position or frame shape"
    )]
    fn partial<const C: u32>(
        ring: &[f32],
        search_ring: &[Self::Elem],
        current: &[f32; 16],
        reference: &Self::Reference,
        x: u32,
        y: u32,
        slot: u32,
        sub: u32,
        width: u32,
        height: u32,
    ) -> f32;

    /// Reads one pixel's channels at `(x, y)` in `slot` into a 2-element array.
    fn read_pixel<const C: u32>(
        ring: &[f32],
        search_ring: &[Self::Elem],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
    ) -> [Self::Elem; 2];

    /// One lane's squared difference against the candidate column in `tile`.
    fn tile_partial<const C: u32, const N: usize>(
        tile: &[Self::Elem; N],
        current: &[f32; 16],
        reference: &Self::Reference,
        column: u32,
        row: u32,
        tile_width: u32,
    ) -> f32;

    /// One lane's squared difference against the eight rows in `window`.
    fn window_partial<const C: u32>(
        window: &[[Self::Elem; 2]; 8],
        current: &[f32; 16],
        reference: &Self::Reference,
    ) -> f32;
}

/// Full-precision f32 candidate scoring reading directly from the f32 frame ring.
pub struct F32Search;

impl Search for F32Search {
    type Elem = f32;
    type Reference = ();

    #[inline(always)]
    fn pack<const C: u32>(_current: &[f32; 16]) -> Self::Reference {}

    #[inline(always)]
    fn partial<const C: u32>(
        ring: &[f32],
        _search_ring: &[f32],
        current: &[f32; 16],
        _reference: &(),
        x: u32,
        y: u32,
        slot: u32,
        sub: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let mut partial = 0.0_f32;
        let col_x = x + sub;
        let slot_base = slot * height;

        unroll!(R in 0..8 => {
            let row_y = y + R;
            let pixel_base = ((slot_base + row_y) * width + col_x) * C;

            unroll!(CH in 0..2 => {
                if CH < C {
                    let cur = current[(R * C + CH) as usize];
                    let sample = read_unchecked(ring, pixel_base + CH);
                    let diff = cur - sample;
                    partial = ffma(diff, diff, partial);
                }
            });
        });

        partial
    }

    #[inline(always)]
    fn read_pixel<const C: u32>(
        ring: &[f32],
        _search_ring: &[f32],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
    ) -> [f32; 2] {
        let mut out = [0.0_f32; 2];
        let pixel_base = ((slot * height + y) * width + x) * C;

        unroll!(CH in 0..2 => {
            if CH < C {
                out[CH as usize] = read_unchecked(ring, pixel_base + CH);
            }
        });

        out
    }

    #[inline(always)]
    fn tile_partial<const C: u32, const N: usize>(
        tile: &[f32; N],
        current: &[f32; 16],
        _reference: &(),
        column: u32,
        row: u32,
        tile_width: u32,
    ) -> f32 {
        let mut partial = 0.0_f32;

        unroll!(R in 0..8 => {
            let first_lane = ((row + R) * tile_width + column) * C;

            unroll!(CH in 0..2 => {
                if CH < C {
                    let cur = current[(R * C + CH) as usize];
                    let sample = read_unchecked(tile, first_lane + CH);
                    let diff = cur - sample;
                    partial = ffma(diff, diff, partial);
                }
            });
        });

        partial
    }

    #[inline(always)]
    fn window_partial<const C: u32>(window: &[[f32; 2]; 8], current: &[f32; 16], _reference: &()) -> f32 {
        let mut partial = 0.0_f32;

        unroll!(R in 0..8 => {
            let line = window[R as usize];

            unroll!(CH in 0..2 => {
                if CH < C {
                    let cur = current[(R * C + CH) as usize];
                    let diff = cur - line[CH as usize];
                    partial = ffma(diff, diff, partial);
                }
            });
        });

        partial
    }
}

/// The scaled distance from the reference patch to the candidate at `(x, y)` in `slot`.
///
/// Every lane of the 8-lane group must call this, even when the result is discarded.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, position or frame shape"
)]
pub fn candidate_distance<S: Search, const C: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    current: &[f32; 16],
    reference: &S::Reference,
    x: u32,
    y: u32,
    slot: u32,
    sub: u32,
    scale: f32,
    width: u32,
    height: u32,
) -> f32 {
    let partial = S::partial::<C>(
        ring,
        search_ring,
        current,
        reference,
        x,
        y,
        slot,
        sub,
        width,
        height,
    );
    let distance = plane_ssd_reduce8(partial);

    distance * scale
}

const _: () = assert!(PATCH_SIZE == 8, "unrolled distance loops assume PATCH_SIZE == 8");
