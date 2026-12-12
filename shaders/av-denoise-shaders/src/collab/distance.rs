use super::PATCH_SIZE;
use super::plane_ops::plane_ssd_reduce8;
use crate::helpers::{
    Half2,
    ffma,
    fma_f16x2,
    half2_from_bits,
    pack_f16x2,
    read_unchecked,
    sub_f16x2,
    sum_f16x2_to_f32,
    unroll,
};

/// Compile-time search precision strategy for candidate patch scoring.
pub trait Search {
    /// Element stored in the search ring, centre tile and sliding window.
    type Elem: Copy + Default;

    /// Packed reference column used for scoring.
    type Reference: Copy;

    /// Number of `Elem` values stored per pixel in the centre tile.
    fn pixel_elems<const C: u32>() -> u32;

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
    fn pixel_elems<const C: u32>() -> u32 {
        C
    }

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

/// Half-precision luma candidate scoring using packed `v2half` arithmetic.
///
/// Packs row `r` with `r + 4` into four `Half2` pairs, scores four packed FMA pairs and widens
/// both accumulator lanes to `f32` before adding.
pub struct F16LumaSearch;

impl Search for F16LumaSearch {
    type Elem = f16;
    type Reference = [Half2; 4];

    #[inline(always)]
    fn pixel_elems<const C: u32>() -> u32 {
        1
    }

    #[inline(always)]
    fn pack<const C: u32>(current: &[f32; 16]) -> Self::Reference {
        let mut packed = [Half2::ZERO; 4];

        unroll!(R in 0..4 => {
            let lo = current[R as usize] as f16;
            let hi = current[(R + 4) as usize] as f16;
            packed[R as usize] = pack_f16x2(lo, hi);
        });

        packed
    }

    #[inline(always)]
    fn partial<const C: u32>(
        _ring: &[f32],
        search_ring: &[f16],
        _current: &[f32; 16],
        reference: &[Half2; 4],
        x: u32,
        y: u32,
        slot: u32,
        sub: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let col_x = x + sub;
        let slot_base = slot * height;
        let mut acc = Half2::ZERO;

        unroll!(R in 0..4 => {
            let top_idx = (slot_base + y + R) * width + col_x;
            let bottom_idx = (slot_base + y + R + 4) * width + col_x;
            let top = read_unchecked(search_ring, top_idx);
            let bottom = read_unchecked(search_ring, bottom_idx);
            let candidate = pack_f16x2(top, bottom);
            let diff = sub_f16x2(reference[R as usize], candidate);
            acc = fma_f16x2(diff, diff, acc);
        });

        sum_f16x2_to_f32(acc)
    }

    #[inline(always)]
    fn read_pixel<const C: u32>(
        _ring: &[f32],
        search_ring: &[f16],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
    ) -> [f16; 2] {
        let pixel_idx = (slot * height + y) * width + x;
        let sample = read_unchecked(search_ring, pixel_idx);
        [sample, 0.0_f16]
    }

    #[inline(always)]
    fn tile_partial<const C: u32, const N: usize>(
        tile: &[f16; N],
        _current: &[f32; 16],
        reference: &[Half2; 4],
        column: u32,
        row: u32,
        tile_width: u32,
    ) -> f32 {
        let mut acc = Half2::ZERO;

        unroll!(R in 0..4 => {
            let top_idx = (row + R) * tile_width + column;
            let bottom_idx = (row + R + 4) * tile_width + column;
            let top = read_unchecked(tile, top_idx);
            let bottom = read_unchecked(tile, bottom_idx);
            let candidate = pack_f16x2(top, bottom);
            let diff = sub_f16x2(reference[R as usize], candidate);
            acc = fma_f16x2(diff, diff, acc);
        });

        sum_f16x2_to_f32(acc)
    }

    #[inline(always)]
    fn window_partial<const C: u32>(
        window: &[[f16; 2]; 8],
        _current: &[f32; 16],
        reference: &[Half2; 4],
    ) -> f32 {
        let mut acc = Half2::ZERO;

        unroll!(R in 0..4 => {
            let top = window[R as usize][0];
            let bottom = window[(R + 4) as usize][0];
            let candidate = pack_f16x2(top, bottom);
            let diff = sub_f16x2(reference[R as usize], candidate);
            acc = fma_f16x2(diff, diff, acc);
        });

        sum_f16x2_to_f32(acc)
    }
}

/// Half-precision chroma candidate scoring using 32-bit packed loads and `v2half` arithmetic.
///
/// Each chroma pixel `(u, v)` is loaded as one 32-bit word holding two contiguous `f16` values,
/// scored across eight packed FMA pairs and widened to `f32` before adding.
pub struct F16ChromaSearch;

impl Search for F16ChromaSearch {
    type Elem = u32;
    type Reference = [Half2; 8];

    #[inline(always)]
    fn pixel_elems<const C: u32>() -> u32 {
        1
    }

    #[inline(always)]
    fn pack<const C: u32>(current: &[f32; 16]) -> Self::Reference {
        let mut packed = [Half2::ZERO; 8];

        unroll!(R in 0..8 => {
            let first = current[(R * 2) as usize] as f16;
            let second = current[(R * 2 + 1) as usize] as f16;
            packed[R as usize] = pack_f16x2(first, second);
        });

        packed
    }

    #[inline(always)]
    fn partial<const C: u32>(
        _ring: &[f32],
        search_ring: &[u32],
        _current: &[f32; 16],
        reference: &[Half2; 8],
        x: u32,
        y: u32,
        slot: u32,
        sub: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let col_x = x + sub;
        let slot_base = slot * height;
        let mut acc = Half2::ZERO;

        unroll!(R in 0..8 => {
            let pixel_idx = (slot_base + y + R) * width + col_x;
            let word = read_unchecked(search_ring, pixel_idx);
            let candidate = half2_from_bits(word);
            let diff = sub_f16x2(reference[R as usize], candidate);
            acc = fma_f16x2(diff, diff, acc);
        });

        sum_f16x2_to_f32(acc)
    }

    #[inline(always)]
    fn read_pixel<const C: u32>(
        _ring: &[f32],
        search_ring: &[u32],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
    ) -> [u32; 2] {
        let pixel_idx = (slot * height + y) * width + x;
        let word = read_unchecked(search_ring, pixel_idx);
        [word, 0_u32]
    }

    #[inline(always)]
    fn tile_partial<const C: u32, const N: usize>(
        tile: &[u32; N],
        _current: &[f32; 16],
        reference: &[Half2; 8],
        column: u32,
        row: u32,
        tile_width: u32,
    ) -> f32 {
        let mut acc = Half2::ZERO;

        unroll!(R in 0..8 => {
            let pixel_idx = (row + R) * tile_width + column;
            let word = read_unchecked(tile, pixel_idx);
            let candidate = half2_from_bits(word);
            let diff = sub_f16x2(reference[R as usize], candidate);
            acc = fma_f16x2(diff, diff, acc);
        });

        sum_f16x2_to_f32(acc)
    }

    #[inline(always)]
    fn window_partial<const C: u32>(
        window: &[[u32; 2]; 8],
        _current: &[f32; 16],
        reference: &[Half2; 8],
    ) -> f32 {
        let mut acc = Half2::ZERO;

        unroll!(R in 0..8 => {
            let word = window[R as usize][0];
            let candidate = half2_from_bits(word);
            let diff = sub_f16x2(reference[R as usize], candidate);
            acc = fma_f16x2(diff, diff, acc);
        });

        sum_f16x2_to_f32(acc)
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
