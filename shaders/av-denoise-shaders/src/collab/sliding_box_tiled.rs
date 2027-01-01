use spirv_std::glam::UVec3;

use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search};
use super::grain_distance::{grain_share_unit, lag_zero_share};
use super::group::pack_pos_t;
use super::motion_members::MotionGrid;
use super::sliding_box::{BoxSearch, finish_sliding_box_group, sliding_box_edge_centre};
use super::sliding_box_grid::finish_sliding_box_group_from_tile;
use super::split_search::SearchPush;
use super::{MAX_K, MEMBER_WORDS, PATCH_SIZE, STEP, UNFILLED_DISTANCE, channel_scale};
use crate::helpers::{
    ffma,
    half2_from_bits,
    half2_to_f32x2,
    plane_shuffle_down_f32,
    read_unchecked,
    sync_cube,
    unroll,
    write_unchecked,
};
use crate::noise::GRAIN_LAGS;

/// Largest spatial radius supported by the LDS-tiled sliding-box search.
pub const BOX_TILED_MAX_RADIUS: u32 = 9;

/// Consecutive `dx` offsets scored per workgroup barrier.
pub const BOX_TILED_BATCH: u32 = 4;

/// Signed grain lag table side.
const LAGS: i32 = GRAIN_LAGS as i32;

/// Unpacked `f32` register cache of a 4x4 chroma reference sub-block.
#[derive(Clone, Copy)]
pub(super) struct ChromaRefCache {
    u: [f32; 16],
    v: [f32; 16],
}

/// Seven unpacked horizontal chroma candidate samples for one row of a 4-offset batch.
#[derive(Clone, Copy)]
pub(super) struct ChromaCandRow {
    u: [f32; 7],
    v: [f32; 7],
}

/// Precision-specific candidate-tile loading and 4-offset sub-block scoring.
pub(super) trait TiledBoxSearch<const C: u32>: BoxSearch {
    /// Per-thread register cache of the 4x4 reference sub-block.
    type RefCache: Copy;

    /// Seven horizontal candidate samples for one row of a 4-offset horizontal batch.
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
        cand_tile: &mut [Self::Elem; CAND_ELEMS],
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
        cand_tile: &[Self::Elem; CAND_ELEMS],
        ref_lx: u32,
        ref_ly: u32,
    ) -> Self::RefCache;

    /// Loads seven consecutive horizontal candidate samples at `(cand_lx_base, cand_y)`.
    fn load_cand_row<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[Self::Elem; CAND_ELEMS],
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
        cand_tile: &[Self::Elem; CAND_ELEMS],
        anchor_lx: u32,
        anchor_ly: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32;
}

/// Cooperatively loads `active_w x active_h` elements in 4-load batches and zero-pads trailing
/// columns up to `CAND_STRIDE`.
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
    let mut index = lid;

    if index + 3 * THREADS < total {
        loop {
            let mut samples = [zero; 4];
            let mut tile_indices = [0_u32; 4];

            unroll!(K in 0..4 => {
                let current = index + K * THREADS;
                let local_y = current / active_w;
                let local_x = current - local_y * active_w;
                let global_x = tile_x0 + local_x;
                let global_y = tile_y0 + local_y;
                let ring_index = (slot_base + global_y) * width + global_x;
                samples[K as usize] = read_unchecked(src, ring_index);
                tile_indices[K as usize] = local_y * CAND_STRIDE + local_x;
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
            let local_y = index / active_w;
            let local_x = index - local_y * active_w;
            let global_x = tile_x0 + local_x;
            let global_y = tile_y0 + local_y;
            let ring_index = (slot_base + global_y) * width + global_x;
            let sample = read_unchecked(src, ring_index);
            let tile_index = local_y * CAND_STRIDE + local_x;
            write_unchecked(cand_tile, tile_index, sample);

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
        let mut pad_index = lid;

        if pad_index < pad_total {
            loop {
                let local_y = pad_index / pad_cols;
                let local_x = active_w + (pad_index - local_y * pad_cols);
                let tile_index = local_y * CAND_STRIDE + local_x;
                write_unchecked(cand_tile, tile_index, zero);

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
    type RefCache = [f32; 16];
    type CandRow = [f32; 7];

    #[inline(always)]
    fn load_cand_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32, const THREADS: u32>(
        _ring: &[f32],
        search_ring: &[f16],
        cand_tile: &mut [f16; CAND_ELEMS],
        tile_x0: u32,
        tile_y0: u32,
        active_w: u32,
        active_h: u32,
        centre_slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) {
        load_cand_tile_batched::<f16, CAND_ELEMS, CAND_STRIDE, THREADS>(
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
            0.0_f16,
        );
    }

    #[inline(always)]
    fn load_ref_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[f16; CAND_ELEMS],
        ref_lx: u32,
        ref_ly: u32,
    ) -> [f32; 16] {
        let mut cache = [0.0_f32; 16];

        unroll!(R in 0..4 => {
            let row_base = (ref_ly + R) * CAND_STRIDE + ref_lx;

            unroll!(COL in 0..4 => {
                let sample = read_unchecked(cand_tile, row_base + COL) as f32;
                cache[(R * 4 + COL) as usize] = sample;
            });
        });

        cache
    }

    #[inline(always)]
    fn load_cand_row<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[f16; CAND_ELEMS],
        cand_lx_base: u32,
        cand_y: u32,
    ) -> [f32; 7] {
        let row_base = cand_y * CAND_STRIDE + cand_lx_base;
        let mut cand_row = [0.0_f32; 7];

        unroll!(K in 0..7 => {
            cand_row[K as usize] = read_unchecked(cand_tile, row_base + K) as f32;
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
        _ring: &[f32],
        search_ring: &[f16],
        cand_tile: &[f16; CAND_ELEMS],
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
                let a_val = read_unchecked(cand_tile, a_row + COL) as f32;
                let b_val = read_unchecked(search_ring, b_row + COL) as f32;
                let diff = a_val - b_val;
                acc = ffma(diff, diff, acc);
            });
        });

        acc
    }
}

impl TiledBoxSearch<2> for F16ChromaSearch {
    type RefCache = ChromaRefCache;
    type CandRow = ChromaCandRow;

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
    ) -> ChromaRefCache {
        let mut ref_u = [0.0_f32; 16];
        let mut ref_v = [0.0_f32; 16];

        unroll!(R in 0..4 => {
            let row_base = (ref_ly + R) * CAND_STRIDE + ref_lx;

            unroll!(COL in 0..4 => {
                let packed_word = read_unchecked(cand_tile, row_base + COL);
                let ref_pair = half2_from_bits(packed_word);
                let (val_u, val_v) = half2_to_f32x2(ref_pair);
                let index = (R * 4 + COL) as usize;
                ref_u[index] = val_u;
                ref_v[index] = val_v;
            });
        });

        ChromaRefCache { u: ref_u, v: ref_v }
    }

    #[inline(always)]
    fn load_cand_row<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[u32; CAND_ELEMS],
        cand_lx_base: u32,
        cand_y: u32,
    ) -> ChromaCandRow {
        let row_base = cand_y * CAND_STRIDE + cand_lx_base;
        let mut cand_u = [0.0_f32; 7];
        let mut cand_v = [0.0_f32; 7];

        unroll!(K in 0..7 => {
            let cand_word = read_unchecked(cand_tile, row_base + K);
            let cand_pair = half2_from_bits(cand_word);
            let (val_u, val_v) = half2_to_f32x2(cand_pair);
            cand_u[K as usize] = val_u;
            cand_v[K as usize] = val_v;
        });

        ChromaCandRow { u: cand_u, v: cand_v }
    }

    #[inline(always)]
    fn accumulate_row<const REF_ROW: u32>(
        ref_cache: &ChromaRefCache,
        cand_row: &ChromaCandRow,
        mut acc: [f32; 4],
    ) -> [f32; 4] {
        unroll!(COL in 0..4 => {
            let ref_index = (REF_ROW * 4 + COL) as usize;
            let ref_u = ref_cache.u[ref_index];
            let ref_v = ref_cache.v[ref_index];

            unroll!(B in 0..4 => {
                let offset = (COL + B) as usize;
                let diff_u = ref_u - cand_row.u[offset];
                let diff_v = ref_v - cand_row.v[offset];
                let next = ffma(diff_u, diff_u, acc[B as usize]);
                acc[B as usize] = ffma(diff_v, diff_v, next);
            });
        });

        acc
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
fn insert_top8(best_d: &mut [f32; 8], best_pos: &mut [u32; 8], dist: f32, packed: u32) {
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
fn power_of_two_k(n_live: u32) -> u32 {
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
fn uniform_grain_offset(dx: i32, dy: i32, autocov: &[f32], grain_unit: f32) -> (f32, f32) {
    let abs_x = if dx < 0 { -dx } else { dx };
    let inside_x = abs_x < LAGS;
    let col_offset = abs_x.min(LAGS - 1) as u32;
    let col_unit = if inside_x { grain_unit } else { 0.0 };

    let abs_y = if dy < 0 { -dy } else { dy };
    let inside_y = abs_y < LAGS;
    let row_offset = abs_y.min(LAGS - 1) as u32 * GRAIN_LAGS;
    let table_value = read_unchecked(autocov, row_offset + col_offset);
    let lagged = if inside_y { table_value } else { 0.0 };

    (col_unit, lagged)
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

/// Runs the LDS-tiled interior centre search with 4-`dx` batching and double-buffered `sub_buf`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, coordinate or search parameter"
)]
fn sliding_box_tiled_interior_centre<
    const C: u32,
    S: TiledBoxSearch<C>,
    const REFS_X: u32,
    const REFS_Y: u32,
    const SUB_X: u32,
    const THREADS: u32,
    const CAND_STRIDE: u32,
    const CAND_ELEMS: usize,
    const SUB_BUF: usize,
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    cand_tile: &mut [S::Elem; CAND_ELEMS],
    sub_buf: &mut [f32; SUB_BUF],
    grain_autocov: &[f32],
    x0: u32,
    y0: u32,
    lid: u32,
    tx: u32,
    ty: u32,
    centre_slot: u32,
    width: u32,
    height: u32,
    spatial_radius: u32,
    scale: f32,
    grain_unit: f32,
    grain_zero: f32,
    grain_on: bool,
    best_pos: &mut [u32; 8],
) -> u32 {
    let ref_w = SUB_X * STEP;
    let ref_h = (REFS_Y + 1) * STEP;
    let tile_x0 = x0 - spatial_radius;
    let tile_y0 = y0 - spatial_radius;
    let active_w = ref_w + 2 * spatial_radius;
    let active_h = ref_h + 2 * spatial_radius;

    S::load_cand_tile::<CAND_ELEMS, CAND_STRIDE, THREADS>(
        ring,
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
    );
    sync_cube();

    let ref_lx = spatial_radius + tx * STEP;
    let ref_ly = spatial_radius + ty * STEP;
    let ref_cache = S::load_ref_from_tile::<CAND_ELEMS, CAND_STRIDE>(cand_tile, ref_lx, ref_ly);

    let is_ref = (tx < REFS_X) & (ty < REFS_Y);
    let ref_x = x0 + tx * STEP;
    let ref_y = y0 + ty * STEP;

    let mut best_d = [UNFILLED_DISTANCE; 8];
    let radius_i32 = spatial_radius as i32;
    let span = 2 * spatial_radius + 1;
    let sub_slice = REFS_Y * SUB_X;
    let mut batch_iter = 0_u32;
    let mut dx_base = 0_u32;

    if dx_base < span {
        loop {
            let cand_lx_base = tx * STEP + dx_base;
            let cand_y0 = ty * STEP;
            let mut row0 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(cand_tile, cand_lx_base, cand_y0);
            let mut row1 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(cand_tile, cand_lx_base, cand_y0 + 1);
            let mut row2 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(cand_tile, cand_lx_base, cand_y0 + 2);
            let mut dy_step = 0_u32;

            if dy_step < span {
                loop {
                    let dy = dy_step as i32 - radius_i32;
                    let cand_ref_y = (ref_y as i32 + dy) as u32;
                    let bank = (batch_iter & 1) * (BOX_TILED_BATCH * sub_slice);

                    let acc = S::accumulate_row::<0>(&ref_cache, &row0, [0.0_f32; 4]);
                    row0 = row1;
                    let acc = S::accumulate_row::<1>(&ref_cache, &row0, acc);
                    row1 = row2;
                    let acc = S::accumulate_row::<2>(&ref_cache, &row1, acc);
                    row2 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(
                        cand_tile,
                        cand_lx_base,
                        cand_y0 + dy_step + 3,
                    );
                    let ssds = S::accumulate_row::<3>(&ref_cache, &row2, acc);

                    let mut pair_sums = [0.0_f32; 4];

                    unroll!(B in 0..4 => {
                        let b_index = B as usize;
                        let right = plane_shuffle_down_f32(ssds[b_index], 1);
                        pair_sums[b_index] = ssds[b_index] + right;
                    });

                    if ty > 0 {
                        let write_offset = lid - SUB_X;

                        unroll!(B in 0..4 => {
                            let slot = bank + B * sub_slice + write_offset;
                            write_unchecked(sub_buf, slot, pair_sums[B as usize]);
                        });
                    }
                    sync_cube();

                    unroll!(B in 0..4 => {
                        let dx_step = dx_base + B;

                        if dx_step < span {
                            let dx = dx_step as i32 - radius_i32;
                            let (col_unit, lagged) = if grain_on {
                                uniform_grain_offset(dx, dy, grain_autocov, grain_unit)
                            } else {
                                (0.0, 0.0)
                            };
                            let is_self = (dx == 0) & (dy == 0);

                            if is_ref {
                                let slot = bank + B * sub_slice + lid;
                                let below = read_unchecked(sub_buf, slot);
                                let raw_ssd = pair_sums[B as usize] + below;
                                let scored = raw_ssd * scale;

                                let corrected = if grain_on {
                                    let unshared = scored - grain_zero;
                                    ffma(col_unit, lagged, unshared)
                                } else {
                                    scored
                                };
                                let dist = if is_self { -1.0e38_f32 } else { corrected };

                                if dist < best_d[7] {
                                    let cand_ref_x = (ref_x as i32 + dx) as u32;
                                    let packed = pack_pos_t(cand_ref_x, cand_ref_y, 0);
                                    insert_top8(&mut best_d, best_pos, dist, packed);
                                }
                            }
                        }
                    });

                    batch_iter += 1;
                    dy_step += 1;
                    if dy_step >= span {
                        break;
                    }
                }
            }

            dx_base += BOX_TILED_BATCH;
            if dx_base >= span {
                break;
            }
        }
    }

    let n_live = span * span;
    power_of_two_k(n_live)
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
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    cand_tile: &mut [S::Elem; CAND_ELEMS],
    sub_buf: &mut [f32; SUB_BUF],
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
        >(
            ring,
            search_ring,
            cand_tile,
            sub_buf,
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
    cand_tile: &mut [S::Elem; CAND_ELEMS],
    sub_buf: &mut [f32; SUB_BUF],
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

    let k_use =
        resolve_tiled_member_count::<C, S, REFS_X, REFS_Y, SUB_X, THREADS, CAND_STRIDE, CAND_ELEMS, SUB_BUF>(
            ring,
            search_ring,
            cand_tile,
            sub_buf,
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
