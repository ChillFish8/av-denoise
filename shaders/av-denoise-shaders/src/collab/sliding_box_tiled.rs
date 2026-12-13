use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search};
use super::grain_distance::{grain_share_unit, lag_zero_share};
use super::group::pack_pos_t;
use super::motion_members::MotionGrid;
use super::sliding_box::{BoxSearch, finish_sliding_box_group, sliding_box_edge_centre};
use super::split_search::SearchPush;
use super::{MAX_K, MEMBER_WORDS, PATCH_SIZE, STEP, UNFILLED_DISTANCE, channel_scale};
use crate::helpers::{
    ffma,
    half2_from_bits,
    half2_to_f32x2,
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

/// Reference patches per 64-thread workgroup along the horizontal axis.
const BOX_TILED_REFS_X: u32 = 7;

/// Reference patches per 64-thread workgroup along the vertical axis.
const BOX_TILED_REFS_Y: u32 = 7;

/// Sub-blocks per 64-thread workgroup along the horizontal axis.
const BOX_TILED_SUB_X: u32 = BOX_TILED_REFS_X + 1;

/// Threads per 64-thread tiled sliding-box workgroup.
const BOX_TILED_THREADS: u32 = BOX_TILED_SUB_X * (BOX_TILED_REFS_Y + 1);

/// Padded row stride in pixels of the 64-thread candidate tile.
const BOX_TILED_CAND_STRIDE: u32 = 52;

/// Height in pixels of the 64-thread candidate tile at [BOX_TILED_MAX_RADIUS].
const BOX_TILED_CAND_HEIGHT: u32 = (BOX_TILED_REFS_Y + 1) * STEP + 2 * BOX_TILED_MAX_RADIUS;

/// Elements in the 64-thread candidate tile for `pixel_elems` elements per pixel.
const fn box_tiled_cand_elems(pixel_elems: u32) -> usize {
    (BOX_TILED_CAND_STRIDE * BOX_TILED_CAND_HEIGHT * pixel_elems) as usize
}

/// Double-buffered 4-offset sub-block SSD floats for one 64-thread workgroup.
const BOX_TILED_SUB_BUF_FLOATS: usize = (2 * BOX_TILED_BATCH * BOX_TILED_THREADS) as usize;

/// Signed grain lag table side.
const LAGS: i32 = GRAIN_LAGS as i32;

const _: () = assert!(
    BOX_TILED_THREADS == 64
        && BOX_TILED_CAND_HEIGHT == 50
        && box_tiled_cand_elems(1) == 2600
        && BOX_TILED_SUB_BUF_FLOATS == 512,
    "64-thread tiled sliding-box assumes 7x7 refs, 52x50 candidate tile and 512-float sub_buf"
);

/// Precision-specific candidate-tile loading and 4-offset sub-block scoring.
pub(super) trait TiledBoxSearch<const C: u32>: BoxSearch {
    /// Per-thread register cache of the 4x4 reference sub-block.
    type RefCache: Copy;

    /// Cooperatively loads the `active_w x active_h` candidate tile from `(tile_x0, tile_y0)`.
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

    /// Scores four consecutive horizontal candidate sub-blocks starting at `(cand_lx_base, cand_ly)`.
    fn subblock_ssd_4x<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[Self::Elem; CAND_ELEMS],
        ref_cache: &Self::RefCache,
        ref_lx: u32,
        ref_ly: u32,
        cand_lx_base: u32,
        cand_ly: u32,
        active_w: u32,
    ) -> [f32; 4];
}

impl TiledBoxSearch<1> for F32Search {
    type RefCache = [f32; 16];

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
        let total = active_w * active_h;
        let slot_base = centre_slot * height;
        let mut index = lid;

        if index < total {
            loop {
                let local_y = index / active_w;
                let local_x = index - local_y * active_w;
                let global_x = tile_x0 + local_x;
                let global_y = tile_y0 + local_y;
                let ring_index = (slot_base + global_y) * width + global_x;
                let sample = read_unchecked(ring, ring_index);
                let tile_index = local_y * CAND_STRIDE + local_x;
                write_unchecked(cand_tile, tile_index, sample);

                index += THREADS;
                if index >= total {
                    break;
                }
            }
        }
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
    fn subblock_ssd_4x<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[f32; CAND_ELEMS],
        ref_cache: &[f32; 16],
        _ref_lx: u32,
        _ref_ly: u32,
        cand_lx_base: u32,
        cand_ly: u32,
        active_w: u32,
    ) -> [f32; 4] {
        let max_col = active_w - 1;
        let mut acc = [0.0_f32; 4];

        unroll!(R in 0..4 => {
            let row_base = (cand_ly + R) * CAND_STRIDE;
            let mut cand_row = [0.0_f32; 7];

            unroll!(K in 0..7 => {
                let col = (cand_lx_base + K).min(max_col);
                cand_row[K as usize] = read_unchecked(cand_tile, row_base + col);
            });

            unroll!(COL in 0..4 => {
                let ref_val = ref_cache[(R * 4 + COL) as usize];

                unroll!(B in 0..4 => {
                    let cand_val = cand_row[(COL + B) as usize];
                    let diff = ref_val - cand_val;
                    acc[B as usize] = ffma(diff, diff, acc[B as usize]);
                });
            });
        });

        acc
    }
}

impl TiledBoxSearch<2> for F32Search {
    type RefCache = ();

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
        let total = active_w * active_h;
        let slot_base = centre_slot * height;
        let mut index = lid;

        if index < total {
            loop {
                let local_y = index / active_w;
                let local_x = index - local_y * active_w;
                let global_x = tile_x0 + local_x;
                let global_y = tile_y0 + local_y;
                let pixel_base = ((slot_base + global_y) * width + global_x) * 2;
                let sample_u = read_unchecked(ring, pixel_base);
                let sample_v = read_unchecked(ring, pixel_base + 1);
                let tile_base = (local_y * CAND_STRIDE + local_x) * 2;
                write_unchecked(cand_tile, tile_base, sample_u);
                write_unchecked(cand_tile, tile_base + 1, sample_v);

                index += THREADS;
                if index >= total {
                    break;
                }
            }
        }
    }

    #[inline(always)]
    fn load_ref_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        _cand_tile: &[f32; CAND_ELEMS],
        _ref_lx: u32,
        _ref_ly: u32,
    ) {
    }

    #[inline(always)]
    fn subblock_ssd_4x<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[f32; CAND_ELEMS],
        _ref_cache: &(),
        ref_lx: u32,
        ref_ly: u32,
        cand_lx_base: u32,
        cand_ly: u32,
        active_w: u32,
    ) -> [f32; 4] {
        let max_col = active_w - 1;
        let mut acc = [0.0_f32; 4];

        unroll!(R in 0..4 => {
            let cand_row_base = (cand_ly + R) * CAND_STRIDE;
            let ref_row_base = (ref_ly + R) * CAND_STRIDE + ref_lx;
            let mut cand_u = [0.0_f32; 7];
            let mut cand_v = [0.0_f32; 7];

            unroll!(K in 0..7 => {
                let col = (cand_lx_base + K).min(max_col);
                let pixel_base = (cand_row_base + col) * 2;
                cand_u[K as usize] = read_unchecked(cand_tile, pixel_base);
                cand_v[K as usize] = read_unchecked(cand_tile, pixel_base + 1);
            });

            unroll!(COL in 0..4 => {
                let ref_base = (ref_row_base + COL) * 2;
                let ref_u = read_unchecked(cand_tile, ref_base);
                let ref_v = read_unchecked(cand_tile, ref_base + 1);

                unroll!(B in 0..4 => {
                    let offset = (COL + B) as usize;
                    let diff_u = ref_u - cand_u[offset];
                    let diff_v = ref_v - cand_v[offset];
                    let next = ffma(diff_u, diff_u, acc[B as usize]);
                    acc[B as usize] = ffma(diff_v, diff_v, next);
                });
            });
        });

        acc
    }
}

impl TiledBoxSearch<1> for F16LumaSearch {
    type RefCache = [f32; 16];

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
        let total = active_w * active_h;
        let slot_base = centre_slot * height;
        let mut index = lid;

        if index < total {
            loop {
                let local_y = index / active_w;
                let local_x = index - local_y * active_w;
                let global_x = tile_x0 + local_x;
                let global_y = tile_y0 + local_y;
                let ring_index = (slot_base + global_y) * width + global_x;
                let sample = read_unchecked(search_ring, ring_index);
                let tile_index = local_y * CAND_STRIDE + local_x;
                write_unchecked(cand_tile, tile_index, sample);

                index += THREADS;
                if index >= total {
                    break;
                }
            }
        }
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
    fn subblock_ssd_4x<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[f16; CAND_ELEMS],
        ref_cache: &[f32; 16],
        _ref_lx: u32,
        _ref_ly: u32,
        cand_lx_base: u32,
        cand_ly: u32,
        active_w: u32,
    ) -> [f32; 4] {
        let max_col = active_w - 1;
        let mut acc = [0.0_f32; 4];

        unroll!(R in 0..4 => {
            let row_base = (cand_ly + R) * CAND_STRIDE;
            let mut cand_row = [0.0_f32; 7];

            unroll!(K in 0..7 => {
                let col = (cand_lx_base + K).min(max_col);
                cand_row[K as usize] = read_unchecked(cand_tile, row_base + col) as f32;
            });

            unroll!(COL in 0..4 => {
                let ref_val = ref_cache[(R * 4 + COL) as usize];

                unroll!(B in 0..4 => {
                    let cand_val = cand_row[(COL + B) as usize];
                    let diff = ref_val - cand_val;
                    acc[B as usize] = ffma(diff, diff, acc[B as usize]);
                });
            });
        });

        acc
    }
}

impl TiledBoxSearch<2> for F16ChromaSearch {
    type RefCache = [u32; 16];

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
        let total = active_w * active_h;
        let slot_base = centre_slot * height;
        let mut index = lid;

        if index < total {
            loop {
                let local_y = index / active_w;
                let local_x = index - local_y * active_w;
                let global_x = tile_x0 + local_x;
                let global_y = tile_y0 + local_y;
                let ring_index = (slot_base + global_y) * width + global_x;
                let packed_word = read_unchecked(search_ring, ring_index);
                let tile_index = local_y * CAND_STRIDE + local_x;
                write_unchecked(cand_tile, tile_index, packed_word);

                index += THREADS;
                if index >= total {
                    break;
                }
            }
        }
    }

    #[inline(always)]
    fn load_ref_from_tile<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[u32; CAND_ELEMS],
        ref_lx: u32,
        ref_ly: u32,
    ) -> [u32; 16] {
        let mut cache = [0_u32; 16];

        unroll!(R in 0..4 => {
            let row_base = (ref_ly + R) * CAND_STRIDE + ref_lx;

            unroll!(COL in 0..4 => {
                let packed_word = read_unchecked(cand_tile, row_base + COL);
                cache[(R * 4 + COL) as usize] = packed_word;
            });
        });

        cache
    }

    #[inline(always)]
    fn subblock_ssd_4x<const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
        cand_tile: &[u32; CAND_ELEMS],
        ref_cache: &[u32; 16],
        _ref_lx: u32,
        _ref_ly: u32,
        cand_lx_base: u32,
        cand_ly: u32,
        active_w: u32,
    ) -> [f32; 4] {
        let max_col = active_w - 1;
        let mut acc = [0.0_f32; 4];

        unroll!(R in 0..4 => {
            let row_base = (cand_ly + R) * CAND_STRIDE;
            let mut cand_u = [0.0_f32; 7];
            let mut cand_v = [0.0_f32; 7];

            unroll!(K in 0..7 => {
                let col = (cand_lx_base + K).min(max_col);
                let cand_word = read_unchecked(cand_tile, row_base + col);
                let cand_pair = half2_from_bits(cand_word);
                let (val_u, val_v) = half2_to_f32x2(cand_pair);
                cand_u[K as usize] = val_u;
                cand_v[K as usize] = val_v;
            });

            unroll!(COL in 0..4 => {
                let ref_word = ref_cache[(R * 4 + COL) as usize];
                let ref_pair = half2_from_bits(ref_word);
                let (ref_u, ref_v) = half2_to_f32x2(ref_pair);

                unroll!(B in 0..4 => {
                    let offset = (COL + B) as usize;
                    let diff_u = ref_u - cand_u[offset];
                    let diff_v = ref_v - cand_v[offset];
                    let next = ffma(diff_u, diff_u, acc[B as usize]);
                    acc[B as usize] = ffma(diff_v, diff_v, next);
                });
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
    let mut batch_iter = 0_u32;
    let mut dy_step = 0_u32;

    if dy_step < span {
        loop {
            let dy = dy_step as i32 - radius_i32;
            let cand_ly = ty * STEP + dy_step;
            let cand_ref_y = (ref_y as i32 + dy) as u32;
            let mut dx_base = 0_u32;

            if dx_base < span {
                loop {
                    let bank = (batch_iter & 1) * (BOX_TILED_BATCH * THREADS);
                    let cand_lx_base = tx * STEP + dx_base;

                    let ssds = S::subblock_ssd_4x::<CAND_ELEMS, CAND_STRIDE>(
                        cand_tile,
                        &ref_cache,
                        ref_lx,
                        ref_ly,
                        cand_lx_base,
                        cand_ly,
                        active_w,
                    );

                    unroll!(B in 0..4 => {
                        write_unchecked(sub_buf, bank + B * THREADS + lid, ssds[B as usize]);
                    });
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
                                let slot = bank + B * THREADS;
                                let s00 = read_unchecked(sub_buf, slot + lid);
                                let s01 = read_unchecked(sub_buf, slot + lid + 1);
                                let s10 = read_unchecked(sub_buf, slot + lid + SUB_X);
                                let s11 = read_unchecked(sub_buf, slot + lid + SUB_X + 1);
                                let raw_ssd = (s00 + s01) + (s10 + s11);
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
                    dx_base += BOX_TILED_BATCH;
                    if dx_base >= span {
                        break;
                    }
                }
            }

            dy_step += 1;
            if dy_step >= span {
                break;
            }
        }
    }

    let n_live = span * span;
    power_of_two_k(n_live)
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

    let k_use = if interior {
        let x0 = bx * REFS_X * STEP;
        let y0 = by * REFS_Y * STEP;
        sliding_box_tiled_interior_centre::<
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
            push.centre_slot,
            width,
            height,
            spatial_radius,
            scale,
            grain_unit,
            grain_zero,
            grain_on,
            &mut member_pos,
        )
    } else if live {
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
            push.centre_slot,
            width,
            height,
            spatial_radius,
            scale,
            grain_unit,
            grain_zero,
            grain_on,
            &mut member_pos,
        )
    } else {
        0
    };

    if live {
        let group_word = finish_sliding_box_group::<S, C>(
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
        );

        let ref_idx = ref_iy * refs_x + ref_ix;
        let first_word = ref_idx * MEMBER_WORDS;

        unroll!(M in 0..8 => {
            write_unchecked(members, first_word + M, member_pos[M as usize]);
        });
        write_unchecked(members, first_word + MAX_K, group_word);
    }
}

/// Emits one 64-thread f32 LDS-tiled sliding-box `collab_search` compute entry point.
macro_rules! f32_box_tiled_entry {
    ($name:ident, $channels:literal, $cand_elems:expr) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(64)))]
        pub fn $name(
            #[spirv(local_invocation_id)] local_id: UVec3,
            #[spirv(workgroup_id)] group_id: UVec3,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mv_field: &[i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] confidence: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] neighbour_slots: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] grain_autocov: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] members: &mut [u32],
            #[spirv(workgroup)] cand_tile: &mut [f32; $cand_elems],
            #[spirv(workgroup)] sub_buf: &mut [f32; BOX_TILED_SUB_BUF_FLOATS],
            #[spirv(push_constant)] push: &SearchPush,
            #[spirv(spec_constant(id = 0, default = 2))] radius: u32,
            #[spirv(spec_constant(id = 1, default = 4))] grid_frames: u32,
            #[spirv(spec_constant(id = 2, default = 1))] mv_stride: u32,
            #[spirv(spec_constant(id = 3, default = 1))] conf_stride: u32,
            #[spirv(spec_constant(id = 4, default = 8))] blk_step: u32,
            #[spirv(spec_constant(id = 5, default = 16))] blksize: u32,
            #[spirv(spec_constant(id = 6, default = 1))] blocks_x: u32,
            #[spirv(spec_constant(id = 7, default = 1))] blocks_y: u32,
            #[spirv(spec_constant(id = 8, default = 64))] width: u32,
            #[spirv(spec_constant(id = 9, default = 64))] height: u32,
            #[spirv(spec_constant(id = 10, default = 1))] refs_x: u32,
            #[spirv(spec_constant(id = 11, default = 9))] spatial_radius: u32,
            #[spirv(spec_constant(id = 15, default = 0))] grain_matching: u32,
            #[spirv(spec_constant(id = 16, default = 1))] refs_y: u32,
        ) {
            collab_search_box_tiled_body::<
                $channels,
                F32Search,
                BOX_TILED_REFS_X,
                BOX_TILED_REFS_Y,
                BOX_TILED_SUB_X,
                BOX_TILED_THREADS,
                BOX_TILED_CAND_STRIDE,
                { $cand_elems },
                BOX_TILED_SUB_BUF_FLOATS,
            >(
                local_id,
                group_id,
                ring,
                ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                cand_tile,
                sub_buf,
                push,
                radius,
                grid_frames,
                mv_stride,
                conf_stride,
                blk_step,
                blksize,
                blocks_x,
                blocks_y,
                width,
                height,
                refs_x,
                refs_y,
                spatial_radius,
                grain_matching,
            );
        }
    };
}

/// Emits one 64-thread f16 LDS-tiled sliding-box `collab_search` compute entry point.
macro_rules! f16_box_tiled_entry {
    ($name:ident, $search:ty, $elem:ty, $channels:literal, $cand_elems:expr) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(64)))]
        pub fn $name(
            #[spirv(local_invocation_id)] local_id: UVec3,
            #[spirv(workgroup_id)] group_id: UVec3,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] search_ring: &[$elem],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &[i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] confidence: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] neighbour_slots: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] grain_autocov: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] members: &mut [u32],
            #[spirv(workgroup)] cand_tile: &mut [$elem; $cand_elems],
            #[spirv(workgroup)] sub_buf: &mut [f32; BOX_TILED_SUB_BUF_FLOATS],
            #[spirv(push_constant)] push: &SearchPush,
            #[spirv(spec_constant(id = 0, default = 2))] radius: u32,
            #[spirv(spec_constant(id = 1, default = 4))] grid_frames: u32,
            #[spirv(spec_constant(id = 2, default = 1))] mv_stride: u32,
            #[spirv(spec_constant(id = 3, default = 1))] conf_stride: u32,
            #[spirv(spec_constant(id = 4, default = 8))] blk_step: u32,
            #[spirv(spec_constant(id = 5, default = 16))] blksize: u32,
            #[spirv(spec_constant(id = 6, default = 1))] blocks_x: u32,
            #[spirv(spec_constant(id = 7, default = 1))] blocks_y: u32,
            #[spirv(spec_constant(id = 8, default = 64))] width: u32,
            #[spirv(spec_constant(id = 9, default = 64))] height: u32,
            #[spirv(spec_constant(id = 10, default = 1))] refs_x: u32,
            #[spirv(spec_constant(id = 11, default = 9))] spatial_radius: u32,
            #[spirv(spec_constant(id = 15, default = 0))] grain_matching: u32,
            #[spirv(spec_constant(id = 16, default = 1))] refs_y: u32,
        ) {
            collab_search_box_tiled_body::<
                $channels,
                $search,
                BOX_TILED_REFS_X,
                BOX_TILED_REFS_Y,
                BOX_TILED_SUB_X,
                BOX_TILED_THREADS,
                BOX_TILED_CAND_STRIDE,
                { $cand_elems },
                BOX_TILED_SUB_BUF_FLOATS,
            >(
                local_id,
                group_id,
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                cand_tile,
                sub_buf,
                push,
                radius,
                grid_frames,
                mv_stride,
                conf_stride,
                blk_step,
                blksize,
                blocks_x,
                blocks_y,
                width,
                height,
                refs_x,
                refs_y,
                spatial_radius,
                grain_matching,
            );
        }
    };
}

f32_box_tiled_entry!(collab_search_box_tiled_c1_f32_r9, 1, box_tiled_cand_elems(1));
f32_box_tiled_entry!(collab_search_box_tiled_c2_f32_r9, 2, box_tiled_cand_elems(2));
f16_box_tiled_entry!(
    collab_search_box_tiled_c1_f16_r9,
    F16LumaSearch,
    f16,
    1,
    box_tiled_cand_elems(1)
);
f16_box_tiled_entry!(
    collab_search_box_tiled_c2_f16_r9,
    F16ChromaSearch,
    u32,
    2,
    box_tiled_cand_elems(1)
);
