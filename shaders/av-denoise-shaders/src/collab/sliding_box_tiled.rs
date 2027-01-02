use spirv_std::glam::UVec3;

use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search};
use super::grain_distance::{grain_share_unit, lag_zero_share};
use super::motion_members::MotionGrid;
use super::sliding_box::{finish_sliding_box_group, sliding_box_edge_centre, BoxSearch};
use super::sliding_box_exchange::sliding_box_tiled_interior_centre;
use super::sliding_box_grid::finish_sliding_box_group_from_tile;
use super::split_search::SearchPush;
use super::{channel_scale, MAX_K, MEMBER_WORDS, PATCH_SIZE, STEP};
use crate::helpers::{
    ffma,
    fma_f16x2,
    half2_from_bits,
    half2_to_bits,
    half2_to_f32x2,
    pack_f16x2,
    read_unchecked,
    sub_f16x2,
    sum_f16x2_to_f32,
    unpack_f16x2,
    unroll,
    write_unchecked,
    Half2,
};
use crate::noise::GRAIN_LAGS;

/// Largest spatial radius supported by the LDS-tiled sliding-box search.
pub const BOX_TILED_MAX_RADIUS: u32 = 9;

/// Consecutive `dx` offsets scored per workgroup barrier.
pub const BOX_TILED_BATCH: u32 = 4;

/// Words in the cooperatively staged luma grain autocovariance table (`GRAIN_LAGS^2`).
pub(super) const BOX_GRAIN_TILE_WORDS: usize = (GRAIN_LAGS * GRAIN_LAGS) as usize;

/// Signed grain lag table side.
const LAGS: i32 = GRAIN_LAGS as i32;

/// Precision-specific candidate-tile loading and 4-offset sub-block scoring.
pub(super) trait TiledBoxSearch<const C: u32>: BoxSearch {
    /// Element stored in the workgroup candidate tile (`u32` `f16x2` pairs for `F16LumaSearch`).
    type TileElem: Copy;

    /// Per-thread register cache of the 4x4 reference sub-block.
    type RefCache: Copy;

    /// Horizontal candidate samples for one row of a 4-offset horizontal batch.
    type CandRow: Copy;

    /// Cooperatively loads the `active_w x active_h` candidate tile from `(tile_x0, tile_y0)`
    /// and zero-pads trailing columns up to `CAND_STRIDE`.
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a buffer, tile coordinate or frame dimension"
    )]
    fn load_cand_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32, const THREADS: u32>(
        ring: &[f32],
        search_ring: &[Self::Elem],
        cand_tile: &mut [Self::TileElem; CAND_ELEMS],
        tile_x0: u32,
        tile_y0: u32,
        active_w: u32,
        active_h: u32,
        centre_slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    );

    /// Loads this thread's 4x4 reference sub-block from `cand_tile` at `(ref_lx, ref_ly)`.
    fn load_ref_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[Self::TileElem; CAND_ELEMS],
        ref_lx: u32,
        ref_ly: u32,
    ) -> Self::RefCache;

    /// Loads horizontal candidate samples at `(cand_lx_base, cand_y)` for a 4-offset batch.
    fn load_cand_row<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[Self::TileElem; CAND_ELEMS],
        cand_lx_base: u32,
        cand_y: u32,
    ) -> Self::CandRow;

    /// Accumulates one row of 4-offset squared differences for reference row `REF_ROW` into `acc`.
    fn accumulate_row<const REF_ROW: u32>(
        ref_cache: &Self::RefCache,
        cand_row: &Self::CandRow,
        acc: [f32; 4],
    ) -> [f32; 4];

    /// Scores an 8x8 interior anchor in `cand_tile` at `(anchor_lx, anchor_ly)` against a temporal
    /// candidate at `(bx, by)` in `b_slot`.
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a buffer, tile coordinate or frame dimension"
    )]
    fn patch_ssd_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        ring: &[f32],
        search_ring: &[Self::Elem],
        cand_tile: &[Self::TileElem; CAND_ELEMS],
        anchor_lx: u32,
        anchor_ly: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32;
}

/// Advances `(cur_x, cur_y)` by `step_x + step_y * active_w` without integer division.
#[inline(always)]
fn advance_tile_coord(cur_x: &mut u32, cur_y: &mut u32, step_x: u32, step_y: u32, active_w: u32) {
    let next_x = *cur_x + step_x;
    let wrap = next_x >= active_w;
    *cur_x = if wrap { next_x - active_w } else { next_x };
    *cur_y += step_y + u32::from(wrap);
}

/// Cooperatively loads `active_w x active_h` elements in 4-load batches without inner-loop division
/// and zero-pads trailing columns up to `CAND_STRIDE`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, tile coordinate or frame dimension"
)]
fn load_cand_tile_batched<T: Copy, const CAND_ELEMS: usize, const CAND_STRIDE: u32, const THREADS: u32>(
    src: &[T],
    cand_tile: &mut [T; CAND_ELEMS],
    tile_x0: u32,
    tile_y0: u32,
    active_w: u32,
    active_h: u32,
    centre_slot: u32,
    width: u32,
    height: u32,
    lid: u32,
    zero: T,
) {
    let total = active_w * active_h;
    let slot_base = centre_slot * height;
    let stride4 = 4 * THREADS;
    let step_y = THREADS / active_w;
    let step_x = THREADS - step_y * active_w;
    let mut cur_y = lid / active_w;
    let mut cur_x = lid - cur_y * active_w;
    let mut index = lid;

    if index + 3 * THREADS < total {
        loop {
            let mut samples = [zero; 4];
            let mut tile_indices = [0_u32; 4];

            unroll!(K in 0..4 => {
                let global_x = tile_x0 + cur_x;
                let global_y = tile_y0 + cur_y;
                let ring_index = (slot_base + global_y) * width + global_x;
                samples[K as usize] = read_unchecked(src, ring_index);
                tile_indices[K as usize] = cur_y * CAND_STRIDE + cur_x;
                advance_tile_coord(&mut cur_x, &mut cur_y, step_x, step_y, active_w);
            });

            unroll!(K in 0..4 => {
                write_unchecked(cand_tile, tile_indices[K as usize], samples[K as usize]);
            });

            index += stride4;
            if index + 3 * THREADS >= total {
                break;
            }
        }
    }

    if index < total {
        loop {
            let global_x = tile_x0 + cur_x;
            let global_y = tile_y0 + cur_y;
            let ring_index = (slot_base + global_y) * width + global_x;
            let sample = read_unchecked(src, ring_index);
            let tile_index = cur_y * CAND_STRIDE + cur_x;
            write_unchecked(cand_tile, tile_index, sample);
            advance_tile_coord(&mut cur_x, &mut cur_y, step_x, step_y, active_w);

            index += THREADS;
            if index >= total {
                break;
            }
        }
    }

    let pad_w = (active_w + 3).min(CAND_STRIDE);
    let pad_cols = pad_w - active_w;

    if pad_cols > 0 {
        let pad_total = pad_cols * active_h;
        let pad_step_y = THREADS / pad_cols;
        let pad_step_x = THREADS - pad_step_y * pad_cols;
        let mut pad_y = lid / pad_cols;
        let mut pad_x = lid - pad_y * pad_cols;
        let mut pad_index = lid;

        if pad_index < pad_total {
            loop {
                let tile_index = pad_y * CAND_STRIDE + active_w + pad_x;
                write_unchecked(cand_tile, tile_index, zero);
                advance_tile_coord(&mut pad_x, &mut pad_y, pad_step_x, pad_step_y, pad_cols);

                pad_index += THREADS;
                if pad_index >= pad_total {
                    break;
                }
            }
        }
    }
}

/// Accumulates one single-channel row of 4-offset squared differences into `acc`.
#[inline(always)]
fn accumulate_luma_row<const REF_ROW: u32>(
    ref_cache: &[f32; 16],
    cand_row: &[f32; 7],
    mut acc: [f32; 4],
) -> [f32; 4] {
    unroll!(COL in 0..4 => {
        let ref_val = ref_cache[(REF_ROW * 4 + COL) as usize];

        unroll!(B in 0..4 => {
            let cand_val = cand_row[(COL + B) as usize];
            let diff = ref_val - cand_val;
            acc[B as usize] = ffma(diff, diff, acc[B as usize]);
        });
    });

    acc
}

impl TiledBoxSearch<1> for F32Search {
    type TileElem = f32;
    type RefCache = [f32; 16];
    type CandRow = [f32; 7];

    #[inline(always)]
    fn load_cand_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32, const THREADS: u32>(
        ring: &[f32],
        _search_ring: &[f32],
        cand_tile: &mut [f32; CAND_ELEMS],
        tile_x0: u32,
        tile_y0: u32,
        active_w: u32,
        active_h: u32,
        centre_slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) {
        load_cand_tile_batched::<f32, CAND_ELEMS, CAND_STRIDE, THREADS>(
            ring,
            cand_tile,
            tile_x0,
            tile_y0,
            active_w,
            active_h,
            centre_slot,
            width,
            height,
            lid,
            0.0_f32,
        );
    }

    #[inline(always)]
    fn load_ref_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[f32; CAND_ELEMS],
        ref_lx: u32,
        ref_ly: u32,
    ) -> [f32; 16] {
        let mut cache = [0.0_f32; 16];

        unroll!(R in 0..4 => {
            let row_base = (ref_ly + R) * CAND_STRIDE + ref_lx;

            unroll!(COL in 0..4 => {
                let sample = read_unchecked(cand_tile, row_base + COL);
                cache[(R * 4 + COL) as usize] = sample;
            });
        });

        cache
    }

    #[inline(always)]
    fn load_cand_row<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[f32; CAND_ELEMS],
        cand_lx_base: u32,
        cand_y: u32,
    ) -> [f32; 7] {
        let row_base = cand_y * CAND_STRIDE + cand_lx_base;
        let mut cand_row = [0.0_f32; 7];

        unroll!(K in 0..7 => {
            cand_row[K as usize] = read_unchecked(cand_tile, row_base + K);
        });

        cand_row
    }

    #[inline(always)]
    fn accumulate_row<const REF_ROW: u32>(
        ref_cache: &[f32; 16],
        cand_row: &[f32; 7],
        acc: [f32; 4],
    ) -> [f32; 4] {
        accumulate_luma_row::<REF_ROW>(ref_cache, cand_row, acc)
    }

    #[inline(always)]
    fn patch_ssd_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        ring: &[f32],
        _search_ring: &[f32],
        cand_tile: &[f32; CAND_ELEMS],
        anchor_lx: u32,
        anchor_ly: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let b_base = b_slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..8 => {
            let a_row = (anchor_ly + R) * CAND_STRIDE + anchor_lx;
            let b_row = (b_base + by + R) * width + bx;

            unroll!(COL in 0..8 => {
                let a_val = read_unchecked(cand_tile, a_row + COL);
                let b_val = read_unchecked(ring, b_row + COL);
                let diff = a_val - b_val;
                acc = ffma(diff, diff, acc);
            });
        });

        acc
    }
}

impl TiledBoxSearch<1> for F16LumaSearch {
    type TileElem = u32;
    type RefCache = [f16; 16];
    type CandRow = [Half2; 6];

    #[inline(always)]
    fn load_cand_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32, const THREADS: u32>(
        _ring: &[f32],
        search_ring: &[f16],
        cand_tile: &mut [u32; CAND_ELEMS],
        tile_x0: u32,
        tile_y0: u32,
        active_w: u32,
        active_h: u32,
        centre_slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) {
        let stride_words = CAND_STRIDE >> 1;
        let active_words = (active_w + 1) >> 1;
        let total = active_words * active_h;
        let slot_base = centre_slot * height;
        let stride4 = 4 * THREADS;
        let step_y = THREADS / active_words;
        let step_x = THREADS - step_y * active_words;
        let mut cur_y = lid / active_words;
        let mut cur_x = lid - cur_y * active_words;
        let mut index = lid;

        if index + 3 * THREADS < total {
            loop {
                let mut words = [0_u32; 4];
                let mut tile_indices = [0_u32; 4];

                unroll!(K in 0..4 => {
                    let lx0 = cur_x << 1;
                    let global_y = tile_y0 + cur_y;
                    let row_base = (slot_base + global_y) * width + tile_x0 + lx0;
                    let lo = read_unchecked(search_ring, row_base);
                    let hi = if lx0 + 1 < active_w {
                        read_unchecked(search_ring, row_base + 1)
                    } else {
                        0.0_f16
                    };
                    words[K as usize] = half2_to_bits(pack_f16x2(lo, hi));
                    tile_indices[K as usize] = cur_y * stride_words + cur_x;
                    advance_tile_coord(&mut cur_x, &mut cur_y, step_x, step_y, active_words);
                });

                unroll!(K in 0..4 => {
                    write_unchecked(cand_tile, tile_indices[K as usize], words[K as usize]);
                });

                index += stride4;
                if index + 3 * THREADS >= total {
                    break;
                }
            }
        }

        if index < total {
            loop {
                let lx0 = cur_x << 1;
                let global_y = tile_y0 + cur_y;
                let row_base = (slot_base + global_y) * width + tile_x0 + lx0;
                let lo = read_unchecked(search_ring, row_base);
                let hi = if lx0 + 1 < active_w {
                    read_unchecked(search_ring, row_base + 1)
                } else {
                    0.0_f16
                };
                let packed = half2_to_bits(pack_f16x2(lo, hi));
                write_unchecked(cand_tile, cur_y * stride_words + cur_x, packed);
                advance_tile_coord(&mut cur_x, &mut cur_y, step_x, step_y, active_words);

                index += THREADS;
                if index >= total {
                    break;
                }
            }
        }

        let pad_words = (active_words + 2).min(stride_words);
        let pad_cols = pad_words - active_words;

        if pad_cols > 0 {
            let pad_total = pad_cols * active_h;
            let pad_step_y = THREADS / pad_cols;
            let pad_step_x = THREADS - pad_step_y * pad_cols;
            let mut pad_y = lid / pad_cols;
            let mut pad_x = lid - pad_y * pad_cols;
            let mut pad_index = lid;

            if pad_index < pad_total {
                loop {
                    let tile_index = pad_y * stride_words + active_words + pad_x;
                    write_unchecked(cand_tile, tile_index, 0_u32);
                    advance_tile_coord(&mut pad_x, &mut pad_y, pad_step_x, pad_step_y, pad_cols);

                    pad_index += THREADS;
                    if pad_index >= pad_total {
                        break;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn load_ref_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[u32; CAND_ELEMS],
        ref_lx: u32,
        ref_ly: u32,
    ) -> [f16; 16] {
        let stride_words = CAND_STRIDE >> 1;
        let word_base = ref_lx >> 1;
        let odd = (ref_lx & 1) != 0;
        let mut cache = [0.0_f16; 16];

        unroll!(R in 0..4 => {
            let row_base = (ref_ly + R) * stride_words + word_base;
            let (p0, p1) = unpack_f16x2(half2_from_bits(read_unchecked(cand_tile, row_base)));
            let (p2, p3) = unpack_f16x2(half2_from_bits(read_unchecked(cand_tile, row_base + 1)));
            let (p4, _) = unpack_f16x2(half2_from_bits(read_unchecked(cand_tile, row_base + 2)));
            let base = (R * 4) as usize;
            cache[base] = if odd { p1 } else { p0 };
            cache[base + 1] = if odd { p2 } else { p1 };
            cache[base + 2] = if odd { p3 } else { p2 };
            cache[base + 3] = if odd { p4 } else { p3 };
        });

        cache
    }

    #[inline(always)]
    fn load_cand_row<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[u32; CAND_ELEMS],
        cand_lx_base: u32,
        cand_y: u32,
    ) -> [Half2; 6] {
        let stride_words = CAND_STRIDE >> 1;
        let word_base = cand_lx_base >> 1;
        let odd = (cand_lx_base & 1) != 0;
        let row_base = cand_y * stride_words + word_base;

        let (p0, p1) = unpack_f16x2(half2_from_bits(read_unchecked(cand_tile, row_base)));
        let (p2, p3) = unpack_f16x2(half2_from_bits(read_unchecked(cand_tile, row_base + 1)));
        let (p4, p5) = unpack_f16x2(half2_from_bits(read_unchecked(cand_tile, row_base + 2)));
        let (p6, p7) = unpack_f16x2(half2_from_bits(read_unchecked(cand_tile, row_base + 3)));

        if odd {
            [
                pack_f16x2(p1, p2),
                pack_f16x2(p2, p3),
                pack_f16x2(p3, p4),
                pack_f16x2(p4, p5),
                pack_f16x2(p5, p6),
                pack_f16x2(p6, p7),
            ]
        } else {
            [
                pack_f16x2(p0, p1),
                pack_f16x2(p1, p2),
                pack_f16x2(p2, p3),
                pack_f16x2(p3, p4),
                pack_f16x2(p4, p5),
                pack_f16x2(p5, p6),
            ]
        }
    }

    #[inline(always)]
    fn accumulate_row<const REF_ROW: u32>(
        ref_cache: &[f16; 16],
        cand_row: &[Half2; 6],
        acc: [f32; 4],
    ) -> [f32; 4] {
        let mut row01 = Half2::ZERO;
        let mut row23 = Half2::ZERO;

        unroll!(COL in 0..4 => {
            let ref_val = ref_cache[(REF_ROW * 4 + COL) as usize];
            let ref_pair = pack_f16x2(ref_val, ref_val);

            let diff01 = sub_f16x2(ref_pair, cand_row[COL as usize]);
            row01 = fma_f16x2(diff01, diff01, row01);

            let diff23 = sub_f16x2(ref_pair, cand_row[(COL + 2) as usize]);
            row23 = fma_f16x2(diff23, diff23, row23);
        });

        let (sum0, sum1) = half2_to_f32x2(row01);
        let (sum2, sum3) = half2_to_f32x2(row23);
        [acc[0] + sum0, acc[1] + sum1, acc[2] + sum2, acc[3] + sum3]
    }

    #[inline(always)]
    fn patch_ssd_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        _ring: &[f32],
        search_ring: &[f16],
        cand_tile: &[u32; CAND_ELEMS],
        anchor_lx: u32,
        anchor_ly: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let stride_words = CAND_STRIDE >> 1;
        let word_base = anchor_lx >> 1;
        let w4_offset = (word_base + 4).min(stride_words - 1);
        let odd = (anchor_lx & 1) != 0;
        let b_base = b_slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..8 => {
            let row_start = (anchor_ly + R) * stride_words;
            let a_row = row_start + word_base;
            let (p0, p1) = half2_to_f32x2(half2_from_bits(read_unchecked(cand_tile, a_row)));
            let (p2, p3) = half2_to_f32x2(half2_from_bits(read_unchecked(cand_tile, a_row + 1)));
            let (p4, p5) = half2_to_f32x2(half2_from_bits(read_unchecked(cand_tile, a_row + 2)));
            let (p6, p7) = half2_to_f32x2(half2_from_bits(read_unchecked(cand_tile, a_row + 3)));
            let (p8, _) = half2_to_f32x2(half2_from_bits(read_unchecked(cand_tile, row_start + w4_offset)));
            let a_vals = if odd {
                [p1, p2, p3, p4, p5, p6, p7, p8]
            } else {
                [p0, p1, p2, p3, p4, p5, p6, p7]
            };

            let b_row = (b_base + by + R) * width + bx;

            unroll!(COL in 0..8 => {
                let a_val = a_vals[COL as usize];
                let b_val = read_unchecked(search_ring, b_row + COL) as f32;
                let diff = a_val - b_val;
                acc = ffma(diff, diff, acc);
            });
        });

        acc
    }
}

impl TiledBoxSearch<2> for F16ChromaSearch {
    type TileElem = u32;
    type RefCache = [Half2; 16];
    type CandRow = [Half2; 7];

    #[inline(always)]
    fn load_cand_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32, const THREADS: u32>(
        _ring: &[f32],
        search_ring: &[u32],
        cand_tile: &mut [u32; CAND_ELEMS],
        tile_x0: u32,
        tile_y0: u32,
        active_w: u32,
        active_h: u32,
        centre_slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) {
        load_cand_tile_batched::<u32, CAND_ELEMS, CAND_STRIDE, THREADS>(
            search_ring,
            cand_tile,
            tile_x0,
            tile_y0,
            active_w,
            active_h,
            centre_slot,
            width,
            height,
            lid,
            0_u32,
        );
    }

    #[inline(always)]
    fn load_ref_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[u32; CAND_ELEMS],
        ref_lx: u32,
        ref_ly: u32,
    ) -> [Half2; 16] {
        let mut cache = [Half2::ZERO; 16];

        unroll!(R in 0..4 => {
            let row_base = (ref_ly + R) * CAND_STRIDE + ref_lx;

            unroll!(COL in 0..4 => {
                let packed_word = read_unchecked(cand_tile, row_base + COL);
                cache[(R * 4 + COL) as usize] = half2_from_bits(packed_word);
            });
        });

        cache
    }

    #[inline(always)]
    fn load_cand_row<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[u32; CAND_ELEMS],
        cand_lx_base: u32,
        cand_y: u32,
    ) -> [Half2; 7] {
        let row_base = cand_y * CAND_STRIDE + cand_lx_base;
        let mut cand_row = [Half2::ZERO; 7];

        unroll!(K in 0..7 => {
            let cand_word = read_unchecked(cand_tile, row_base + K);
            cand_row[K as usize] = half2_from_bits(cand_word);
        });

        cand_row
    }

    #[inline(always)]
    fn accumulate_row<const REF_ROW: u32>(
        ref_cache: &[Half2; 16],
        cand_row: &[Half2; 7],
        acc: [f32; 4],
    ) -> [f32; 4] {
        let mut row_acc = [Half2::ZERO; 4];

        unroll!(COL in 0..4 => {
            let ref_pair = ref_cache[(REF_ROW * 4 + COL) as usize];

            unroll!(B in 0..4 => {
                let diff = sub_f16x2(ref_pair, cand_row[(COL + B) as usize]);
                row_acc[B as usize] = fma_f16x2(diff, diff, row_acc[B as usize]);
            });
        });

        [
            acc[0] + sum_f16x2_to_f32(row_acc[0]),
            acc[1] + sum_f16x2_to_f32(row_acc[1]),
            acc[2] + sum_f16x2_to_f32(row_acc[2]),
            acc[3] + sum_f16x2_to_f32(row_acc[3]),
        ]
    }

    #[inline(always)]
    fn patch_ssd_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        _ring: &[f32],
        search_ring: &[u32],
        cand_tile: &[u32; CAND_ELEMS],
        anchor_lx: u32,
        anchor_ly: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let b_base = b_slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..8 => {
            let a_row = (anchor_ly + R) * CAND_STRIDE + anchor_lx;
            let b_row = (b_base + by + R) * width + bx;

            unroll!(COL in 0..8 => {
                let a_word = read_unchecked(cand_tile, a_row + COL);
                let b_word = read_unchecked(search_ring, b_row + COL);
                let a_pair = half2_from_bits(a_word);
                let b_pair = half2_from_bits(b_word);
                let (a0, a1) = half2_to_f32x2(a_pair);
                let (b0, b1) = half2_to_f32x2(b_pair);
                let d0 = a0 - b0;
                let d1 = a1 - b1;
                acc = ffma(d0, d0, acc);
                acc = ffma(d1, d1, acc);
            });
        });

        acc
    }
}

/// Inserts `(dist, packed)` into a sorted per-thread top-8 list.
#[inline(always)]
pub(super) fn insert_top8(best_d: &mut [f32; 8], best_pos: &mut [u32; 8], dist: f32, packed: u32) {
    let mut carry_d = dist;
    let mut carry_pos = packed;

    unroll!(K in 0..8 => {
        let index = K as usize;
        let held_d = best_d[index];
        let held_pos = best_pos[index];
        let smaller = carry_d < held_d;

        best_d[index] = if smaller { carry_d } else { held_d };
        best_pos[index] = if smaller { carry_pos } else { held_pos };
        carry_d = if smaller { held_d } else { carry_d };
        carry_pos = if smaller { held_pos } else { carry_pos };
    });
    let _ = (carry_d, carry_pos);
}

/// Largest power of two up to `MAX_K` that does not exceed `n_live`.
#[inline(always)]
pub(super) fn power_of_two_k(n_live: u32) -> u32 {
    let mut k_use = 1_u32;
    let mut next_k = 2_u32;

    if (next_k <= n_live) & (next_k <= MAX_K) {
        loop {
            k_use = next_k;
            next_k *= 2;
            if (next_k > n_live) | (next_k > MAX_K) {
                break;
            }
        }
    }

    k_use
}

/// Uniform grain correction factors `(col_unit, lagged)` for offset `(dx, dy)`.
#[inline(always)]
pub(super) fn uniform_grain_offset<const GRAIN_TILE: usize>(
    dx: i32,
    dy: i32,
    autocov: &[f32; GRAIN_TILE],
    grain_unit: f32,
) -> (f32, f32) {
    let abs_x = if dx < 0 { -dx } else { dx };
    let abs_y = if dy < 0 { -dy } else { dy };

    if (abs_x >= LAGS) | (abs_y >= LAGS) {
        return (0.0, 0.0);
    }

    let row_offset = abs_y as u32 * GRAIN_LAGS;
    let lagged = read_unchecked(autocov, row_offset + abs_x as u32);
    (grain_unit, lagged)
}

/// Whether workgroup `(bx, by)` qualifies for the LDS-tiled interior fast path.
#[inline(always)]
fn is_interior_box_dims<const REFS_X: u32, const REFS_Y: u32, const SUB_X: u32>(
    bx: u32,
    by: u32,
    spatial_radius: u32,
    width: u32,
    height: u32,
    refs_x: u32,
    refs_y: u32,
) -> bool {
    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let ref_w = SUB_X * STEP;
    let ref_h = (REFS_Y + 1) * STEP;
    let x0 = bx * REFS_X * STEP;
    let y0 = by * REFS_Y * STEP;
    let last_ref_x = (bx * REFS_X + (REFS_X - 1)) * STEP;
    let last_ref_y = (by * REFS_Y + (REFS_Y - 1)) * STEP;

    let inside_x = (x0 >= spatial_radius)
        & (x0 + ref_w + spatial_radius <= width)
        & (last_ref_x <= max_x)
        & (bx * REFS_X + REFS_X <= refs_x);
    let inside_y = (y0 >= spatial_radius)
        & (y0 + ref_h + spatial_radius <= height)
        & (last_ref_y <= max_y)
        & (by * REFS_Y + REFS_Y <= refs_y);

    (spatial_radius <= BOX_TILED_MAX_RADIUS) & inside_x & inside_y
}

/// Searches the centre frame for one tiled sliding-box thread, taking the interior or edge path.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, coordinate, or precomputed search parameter"
)]
fn resolve_tiled_member_count<
    const C: u32,
    S: TiledBoxSearch<C>,
    const REFS_X: u32,
    const REFS_Y: u32,
    const SUB_X: u32,
    const THREADS: u32,
    const CAND_STRIDE: u32,
    const CAND_ELEMS: usize,
    const SUB_BUF: usize,
    const GRAIN_TILE: usize,
    const ROW_EXCHANGE: u32,
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    cand_tile: &mut [S::TileElem; CAND_ELEMS],
    sub_buf: &mut [f32; SUB_BUF],
    grain_tile: &mut [f32; GRAIN_TILE],
    grain_autocov: &[f32],
    bx: u32,
    by: u32,
    lid: u32,
    tx: u32,
    ty: u32,
    ref_ix: u32,
    ref_iy: u32,
    max_x: u32,
    max_y: u32,
    centre_slot: u32,
    width: u32,
    height: u32,
    spatial_radius: u32,
    scale: f32,
    grain_unit: f32,
    grain_zero: f32,
    grain_on: bool,
    interior: bool,
    live: bool,
    member_pos: &mut [u32; 8],
) -> u32 {
    if interior {
        let x0 = bx * REFS_X * STEP;
        let y0 = by * REFS_Y * STEP;
        return sliding_box_tiled_interior_centre::<
            C,
            S,
            REFS_X,
            REFS_Y,
            SUB_X,
            THREADS,
            CAND_STRIDE,
            CAND_ELEMS,
            SUB_BUF,
            GRAIN_TILE,
            ROW_EXCHANGE,
        >(
            ring,
            search_ring,
            cand_tile,
            sub_buf,
            grain_tile,
            grain_autocov,
            x0,
            y0,
            lid,
            tx,
            ty,
            centre_slot,
            width,
            height,
            spatial_radius,
            scale,
            grain_unit,
            grain_zero,
            grain_on,
            member_pos,
        );
    }

    if !live {
        return 0;
    }

    let ref_x_raw = ref_ix * STEP;
    let ref_y_raw = ref_iy * STEP;
    let ref_x = ref_x_raw.min(max_x);
    let ref_y = ref_y_raw.min(max_y);
    sliding_box_edge_centre::<S, C>(
        ring,
        search_ring,
        grain_autocov,
        ref_x,
        ref_y,
        centre_slot,
        width,
        height,
        spatial_radius,
        scale,
        grain_unit,
        grain_zero,
        grain_on,
        member_pos,
    )
}

/// Shared body for tiled sliding-box `collab_search` compute entry points.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
pub(super) fn collab_search_box_tiled_body<
    const C: u32,
    S: TiledBoxSearch<C>,
    const REFS_X: u32,
    const REFS_Y: u32,
    const SUB_X: u32,
    const THREADS: u32,
    const CAND_STRIDE: u32,
    const CAND_ELEMS: usize,
    const SUB_BUF: usize,
    const GRAIN_TILE: usize,
    const ROW_EXCHANGE: u32,
>(
    local_id: UVec3,
    group_id: UVec3,
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    grain_autocov: &[f32],
    members: &mut [u32],
    cand_tile: &mut [S::TileElem; CAND_ELEMS],
    sub_buf: &mut [f32; SUB_BUF],
    grain_tile: &mut [f32; GRAIN_TILE],
    push: &SearchPush,
    radius: u32,
    grid_frames: u32,
    mv_stride: u32,
    conf_stride: u32,
    blk_step: u32,
    blksize: u32,
    blocks_x: u32,
    blocks_y: u32,
    width: u32,
    height: u32,
    refs_x: u32,
    refs_y: u32,
    spatial_radius: u32,
    grain_matching: u32,
) {
    let lid = local_id.x;
    let tx = lid % SUB_X;
    let ty = lid / SUB_X;
    let bx = group_id.x;
    let by = group_id.y;

    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let grain_on = (C == 1) & (grain_matching != 0);
    let scale = channel_scale(C);
    let grain_unit = grain_share_unit(scale);
    let grain_zero = lag_zero_share(grain_autocov, grain_unit, grain_on);

    let motion = MotionGrid {
        radius,
        mv_stride,
        conf_stride,
        blk_step,
        blksize,
        blocks_x,
        blocks_y,
    };

    let ref_ix = bx * REFS_X + tx;
    let ref_iy = by * REFS_Y + ty;
    let is_ref = (tx < REFS_X) & (ty < REFS_Y);
    let live = is_ref & (ref_ix < refs_x) & (ref_iy < refs_y);

    let interior =
        is_interior_box_dims::<REFS_X, REFS_Y, SUB_X>(bx, by, spatial_radius, width, height, refs_x, refs_y);
    let mut member_pos = [0_u32; 8];

    let k_use = resolve_tiled_member_count::<
        C,
        S,
        REFS_X,
        REFS_Y,
        SUB_X,
        THREADS,
        CAND_STRIDE,
        CAND_ELEMS,
        SUB_BUF,
        GRAIN_TILE,
        ROW_EXCHANGE,
    >(
        ring,
        search_ring,
        cand_tile,
        sub_buf,
        grain_tile,
        grain_autocov,
        bx,
        by,
        lid,
        tx,
        ty,
        ref_ix,
        ref_iy,
        max_x,
        max_y,
        push.centre_slot,
        width,
        height,
        spatial_radius,
        scale,
        grain_unit,
        grain_zero,
        grain_on,
        interior,
        live,
        &mut member_pos,
    );

    if live {
        let group_word = if interior {
            let tile_x0 = bx * REFS_X * STEP - spatial_radius;
            let tile_y0 = by * REFS_Y * STEP - spatial_radius;
            finish_sliding_box_group_from_tile::<C, S, CAND_ELEMS, CAND_STRIDE>(
                ring,
                search_ring,
                cand_tile,
                mv_field,
                confidence,
                neighbour_slots,
                tile_x0,
                tile_y0,
                scale,
                push.c_min,
                grid_frames,
                width,
                height,
                motion,
                k_use,
                &mut member_pos,
            )
        } else {
            finish_sliding_box_group::<S, C>(
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                push.centre_slot,
                scale,
                push.c_min,
                grid_frames,
                width,
                height,
                motion,
                k_use,
                &mut member_pos,
            )
        };

        let ref_idx = ref_iy * refs_x + ref_ix;
        let first_word = ref_idx * MEMBER_WORDS;

        unroll!(M in 0..8 => {
            write_unchecked(members, first_word + M, member_pos[M as usize]);
        });
        write_unchecked(members, first_word + MAX_K, group_word);
    }
}
