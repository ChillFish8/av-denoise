use super::centre::pin_self_match;
use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search, Search};
use super::grain_distance::grain_corrected_distance;
use super::group::{clamp_top_left, pack_pos_t};
use super::motion_members::{MotionGrid, is_held_coordinate, nearest_block};
use super::search::GROUP_USES_GRID;
use super::{MAX_K, PATCH_SIZE, STEP, UNFILLED_DISTANCE};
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

/// Reference patches per workgroup along each axis in the sliding-box search.
pub const BOX_REFS_SIDE: u32 = 7;

/// Sub-blocks of 4x4 pixels per workgroup along each axis.
pub const BOX_SUB_SIDE: u32 = BOX_REFS_SIDE + 1;

/// Threads per sliding-box workgroup, one per 4x4 sub-block.
pub const BOX_THREADS: u32 = BOX_SUB_SIDE * BOX_SUB_SIDE;

/// Side in pixels of the staged reference tile.
pub const BOX_TILE_SIDE: u32 = BOX_SUB_SIDE * STEP;

/// Double-buffered sub-block SSD floats shared across one workgroup.
pub const BOX_SUB_BUF_FLOATS: usize = (BOX_THREADS * 2) as usize;

/// Elements in the staged 32x32 reference tile for `pixel_elems` elements per pixel.
pub const fn box_ref_tile_elems(pixel_elems: u32) -> usize {
    (BOX_TILE_SIDE * BOX_TILE_SIDE * pixel_elems) as usize
}

/// Signed grain lag table side.
const LAGS: i32 = GRAIN_LAGS as i32;

const _: () = assert!(
    BOX_REFS_SIDE == 7 && BOX_THREADS == 64 && BOX_TILE_SIDE == 32 && BOX_SUB_BUF_FLOATS == 128,
    "sliding_box assumes a 7x7 grid of 8x8 patches at step 4 over an 8x8 sub-block grid"
);

/// Precision-specific 4x4 sub-block and 8x8 patch scoring for the sliding-box search.
pub trait BoxSearch: Search {
    /// Loads thread `lid`'s 4x4 reference sub-block at `(x, y)` in `slot` into `ref_tile`.
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a buffer, coordinate or frame dimension"
    )]
    fn load_ref_subblock<const C: u32, const REF_TILE: usize>(
        ring: &[f32],
        search_ring: &[Self::Elem],
        ref_tile: &mut [Self::Elem; REF_TILE],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    );

    /// Scores thread `lid`'s staged 4x4 reference sub-block against the candidate at `(cand_x, cand_y)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a buffer, coordinate or frame dimension"
    )]
    fn subblock_ssd<const C: u32, const REF_TILE: usize>(
        ring: &[f32],
        search_ring: &[Self::Elem],
        ref_tile: &[Self::Elem; REF_TILE],
        cand_x: u32,
        cand_y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) -> f32;

    /// Scores one full 8x8 patch at `(ax, ay)` in `a_slot` against `(bx, by)` in `b_slot`.
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a buffer, coordinate or frame dimension"
    )]
    fn patch_ssd<const C: u32>(
        ring: &[f32],
        search_ring: &[Self::Elem],
        ax: u32,
        ay: u32,
        a_slot: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32;
}

impl BoxSearch for F32Search {
    #[inline(always)]
    fn load_ref_subblock<const C: u32, const REF_TILE: usize>(
        ring: &[f32],
        _search_ring: &[f32],
        ref_tile: &mut [f32; REF_TILE],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) {
        let slot_base = slot * height;

        unroll!(R in 0..4 => {
            let row_base = (slot_base + y + R) * width + x;

            unroll!(COL in 0..4 => {
                let pixel_base = (row_base + COL) * C;
                let sub_idx = R * 4 + COL;

                unroll!(CH in 0..2 => {
                    if CH < C {
                        let sample = read_unchecked(ring, pixel_base + CH);
                        let tile_idx = (sub_idx * C + CH) * BOX_THREADS + lid;
                        write_unchecked(ref_tile, tile_idx, sample);
                    }
                });
            });
        });
    }

    #[inline(always)]
    fn subblock_ssd<const C: u32, const REF_TILE: usize>(
        ring: &[f32],
        _search_ring: &[f32],
        ref_tile: &[f32; REF_TILE],
        cand_x: u32,
        cand_y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) -> f32 {
        let slot_base = slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..4 => {
            let row_base = (slot_base + cand_y + R) * width + cand_x;

            unroll!(COL in 0..4 => {
                let pixel_base = (row_base + COL) * C;
                let sub_idx = R * 4 + COL;

                unroll!(CH in 0..2 => {
                    if CH < C {
                        let tile_idx = (sub_idx * C + CH) * BOX_THREADS + lid;
                        let ref_val = read_unchecked(ref_tile, tile_idx);
                        let cand_val = read_unchecked(ring, pixel_base + CH);
                        let diff = ref_val - cand_val;
                        acc = ffma(diff, diff, acc);
                    }
                });
            });
        });

        acc
    }

    #[inline(always)]
    fn patch_ssd<const C: u32>(
        ring: &[f32],
        _search_ring: &[f32],
        ax: u32,
        ay: u32,
        a_slot: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let a_base = a_slot * height;
        let b_base = b_slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..8 => {
            let a_row = (a_base + ay + R) * width + ax;
            let b_row = (b_base + by + R) * width + bx;

            unroll!(COL in 0..8 => {
                let a_pixel = (a_row + COL) * C;
                let b_pixel = (b_row + COL) * C;

                unroll!(CH in 0..2 => {
                    if CH < C {
                        let a_val = read_unchecked(ring, a_pixel + CH);
                        let b_val = read_unchecked(ring, b_pixel + CH);
                        let diff = a_val - b_val;
                        acc = ffma(diff, diff, acc);
                    }
                });
            });
        });

        acc
    }
}

impl BoxSearch for F16LumaSearch {
    #[inline(always)]
    fn load_ref_subblock<const C: u32, const REF_TILE: usize>(
        _ring: &[f32],
        search_ring: &[f16],
        ref_tile: &mut [f16; REF_TILE],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) {
        let slot_base = slot * height;

        unroll!(R in 0..4 => {
            let row_base = (slot_base + y + R) * width + x;

            unroll!(COL in 0..4 => {
                let sample = read_unchecked(search_ring, row_base + COL);
                let tile_idx = (R * 4 + COL) * BOX_THREADS + lid;
                write_unchecked(ref_tile, tile_idx, sample);
            });
        });
    }

    #[inline(always)]
    fn subblock_ssd<const C: u32, const REF_TILE: usize>(
        _ring: &[f32],
        search_ring: &[f16],
        ref_tile: &[f16; REF_TILE],
        cand_x: u32,
        cand_y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) -> f32 {
        let slot_base = slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..4 => {
            let row_base = (slot_base + cand_y + R) * width + cand_x;

            unroll!(COL in 0..4 => {
                let tile_idx = (R * 4 + COL) * BOX_THREADS + lid;
                let ref_val = read_unchecked(ref_tile, tile_idx) as f32;
                let cand_val = read_unchecked(search_ring, row_base + COL) as f32;
                let diff = ref_val - cand_val;
                acc = ffma(diff, diff, acc);
            });
        });

        acc
    }

    #[inline(always)]
    fn patch_ssd<const C: u32>(
        _ring: &[f32],
        search_ring: &[f16],
        ax: u32,
        ay: u32,
        a_slot: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let a_base = a_slot * height;
        let b_base = b_slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..8 => {
            let a_row = (a_base + ay + R) * width + ax;
            let b_row = (b_base + by + R) * width + bx;

            unroll!(COL in 0..8 => {
                let a_val = read_unchecked(search_ring, a_row + COL) as f32;
                let b_val = read_unchecked(search_ring, b_row + COL) as f32;
                let diff = a_val - b_val;
                acc = ffma(diff, diff, acc);
            });
        });

        acc
    }
}

impl BoxSearch for F16ChromaSearch {
    #[inline(always)]
    fn load_ref_subblock<const C: u32, const REF_TILE: usize>(
        _ring: &[f32],
        search_ring: &[u32],
        ref_tile: &mut [u32; REF_TILE],
        x: u32,
        y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) {
        let slot_base = slot * height;

        unroll!(R in 0..4 => {
            let row_base = (slot_base + y + R) * width + x;

            unroll!(COL in 0..4 => {
                let word = read_unchecked(search_ring, row_base + COL);
                let tile_idx = (R * 4 + COL) * BOX_THREADS + lid;
                write_unchecked(ref_tile, tile_idx, word);
            });
        });
    }

    #[inline(always)]
    fn subblock_ssd<const C: u32, const REF_TILE: usize>(
        _ring: &[f32],
        search_ring: &[u32],
        ref_tile: &[u32; REF_TILE],
        cand_x: u32,
        cand_y: u32,
        slot: u32,
        width: u32,
        height: u32,
        lid: u32,
    ) -> f32 {
        let slot_base = slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..4 => {
            let row_base = (slot_base + cand_y + R) * width + cand_x;

            unroll!(COL in 0..4 => {
                let tile_idx = (R * 4 + COL) * BOX_THREADS + lid;
                let ref_word = read_unchecked(ref_tile, tile_idx);
                let cand_word = read_unchecked(search_ring, row_base + COL);
                let ref_pair = half2_from_bits(ref_word);
                let cand_pair = half2_from_bits(cand_word);
                let (r0, r1) = half2_to_f32x2(ref_pair);
                let (s0, s1) = half2_to_f32x2(cand_pair);
                let d0 = r0 - s0;
                let d1 = r1 - s1;
                acc = ffma(d0, d0, acc);
                acc = ffma(d1, d1, acc);
            });
        });

        acc
    }

    #[inline(always)]
    fn patch_ssd<const C: u32>(
        _ring: &[f32],
        search_ring: &[u32],
        ax: u32,
        ay: u32,
        a_slot: u32,
        bx: u32,
        by: u32,
        b_slot: u32,
        width: u32,
        height: u32,
    ) -> f32 {
        let a_base = a_slot * height;
        let b_base = b_slot * height;
        let mut acc = 0.0_f32;

        unroll!(R in 0..8 => {
            let a_row = (a_base + ay + R) * width + ax;
            let b_row = (b_base + by + R) * width + bx;

            unroll!(COL in 0..8 => {
                let a_word = read_unchecked(search_ring, a_row + COL);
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

/// Whether every reference in workgroup `(bx, by)` lies inside the 2D interior fast path.
///
/// The result is uniform across all 64 lanes of the workgroup.
#[inline(always)]
pub fn is_interior_box(bx: u32, by: u32, spatial_radius: u32, width: u32, height: u32) -> bool {
    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let x0 = bx * BOX_REFS_SIDE * STEP;
    let y0 = by * BOX_REFS_SIDE * STEP;
    let last_ref_x = (bx * BOX_REFS_SIDE + (BOX_REFS_SIDE - 1)) * STEP;
    let last_ref_y = (by * BOX_REFS_SIDE + (BOX_REFS_SIDE - 1)) * STEP;

    let inside_x =
        (x0 >= spatial_radius) & (x0 + BOX_TILE_SIDE + spatial_radius <= width) & (last_ref_x <= max_x);
    let inside_y =
        (y0 >= spatial_radius) & (y0 + BOX_TILE_SIDE + spatial_radius <= height) & (last_ref_y <= max_y);

    inside_x & inside_y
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

/// Runs the interior 7x7 offset-major sliding-box centre search.
///
/// Every lane of the 64-thread workgroup must enter together when [is_interior_box] holds.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, coordinate or search parameter"
)]
pub fn sliding_box_interior_centre<S: BoxSearch, const C: u32, const REF_TILE: usize>(
    ring: &[f32],
    search_ring: &[S::Elem],
    ref_tile: &mut [S::Elem; REF_TILE],
    sub_buf: &mut [f32; BOX_SUB_BUF_FLOATS],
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
    let sub_x = x0 + tx * STEP;
    let sub_y = y0 + ty * STEP;
    S::load_ref_subblock::<C, REF_TILE>(
        ring,
        search_ring,
        ref_tile,
        sub_x,
        sub_y,
        centre_slot,
        width,
        height,
        lid,
    );

    let is_ref = (tx < BOX_REFS_SIDE) & (ty < BOX_REFS_SIDE);
    let ref_x = sub_x;
    let ref_y = sub_y;

    let mut best_d = [UNFILLED_DISTANCE; 8];
    let radius_i32 = spatial_radius as i32;
    let span = 2 * spatial_radius + 1;
    let mut iter = 0_u32;
    let mut dy_step = 0_u32;

    if dy_step < span {
        loop {
            let dy = dy_step as i32 - radius_i32;
            let cand_sub_y = (sub_y as i32 + dy) as u32;
            let cand_ref_y = (ref_y as i32 + dy) as u32;
            let mut dx_step = 0_u32;

            if dx_step < span {
                loop {
                    let dx = dx_step as i32 - radius_i32;
                    let cand_sub_x = (sub_x as i32 + dx) as u32;
                    let bank = (iter & 1) * BOX_THREADS;

                    let sub_ssd = S::subblock_ssd::<C, REF_TILE>(
                        ring,
                        search_ring,
                        ref_tile,
                        cand_sub_x,
                        cand_sub_y,
                        centre_slot,
                        width,
                        height,
                        lid,
                    );
                    write_unchecked(sub_buf, bank + lid, sub_ssd);
                    sync_cube();

                    let (col_unit, lagged) = if grain_on {
                        uniform_grain_offset(dx, dy, grain_autocov, grain_unit)
                    } else {
                        (0.0, 0.0)
                    };
                    let is_self = (dx == 0) & (dy == 0);

                    if is_ref {
                        let s00 = read_unchecked(sub_buf, bank + lid);
                        let s01 = read_unchecked(sub_buf, bank + lid + 1);
                        let s10 = read_unchecked(sub_buf, bank + lid + BOX_SUB_SIDE);
                        let s11 = read_unchecked(sub_buf, bank + lid + BOX_SUB_SIDE + 1);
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

                    iter += 1;
                    dx_step += 1;
                    if dx_step >= span {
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

/// Runs the serial per-reference direct 8x8 centre search for edge workgroups.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, coordinate or search parameter"
)]
pub fn sliding_box_edge_centre<S: BoxSearch, const C: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    grain_autocov: &[f32],
    ref_x: u32,
    ref_y: u32,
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
    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let radius_i32 = spatial_radius as i32;
    let left = clamp_top_left(ref_x as i32 - radius_i32, max_x);
    let right = clamp_top_left(ref_x as i32 + radius_i32, max_x);
    let top = clamp_top_left(ref_y as i32 - radius_i32, max_y);
    let bottom = clamp_top_left(ref_y as i32 + radius_i32, max_y);

    let mut best_d = [UNFILLED_DISTANCE; 8];
    let mut candidate_y = top;

    if candidate_y <= bottom {
        loop {
            let dy = candidate_y as i32 - ref_y as i32;
            let mut candidate_x = left;

            if candidate_x <= right {
                loop {
                    let raw_ssd = S::patch_ssd::<C>(
                        ring,
                        search_ring,
                        ref_x,
                        ref_y,
                        centre_slot,
                        candidate_x,
                        candidate_y,
                        centre_slot,
                        width,
                        height,
                    );
                    let scored = raw_ssd * scale;

                    let corrected = if grain_on {
                        let dx = candidate_x as i32 - ref_x as i32;
                        grain_corrected_distance(scored, dx, dy, grain_autocov, grain_unit, grain_zero)
                    } else {
                        scored
                    };
                    let dist = pin_self_match(corrected, true, candidate_x, candidate_y, ref_x, ref_y);

                    if dist < best_d[7] {
                        let packed = pack_pos_t(candidate_x, candidate_y, 0);
                        insert_top8(&mut best_d, best_pos, dist, packed);
                    }

                    candidate_x += 1;
                    if candidate_x > right {
                        break;
                    }
                }
            }

            candidate_y += 1;
            if candidate_y > bottom {
                break;
            }
        }
    }

    let rect_w = right - left + 1;
    let rect_h = bottom - top + 1;
    let n_live = rect_w * rect_h;
    power_of_two_k(n_live)
}

/// Serial per-thread temporal volume grid builder for `GRID` frames per volume (2 or 4).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, motion grid parameter or search state"
)]
fn fill_volume_grid_serial<S: BoxSearch, const C: u32, const GRID: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    centre_slot: u32,
    scale: f32,
    c_min: f32,
    width: u32,
    height: u32,
    motion: MotionGrid,
    member_pos: &mut [u32; 8],
    k_use: u32,
) -> bool {
    if k_use != MAX_K {
        return false;
    }

    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let n_neighbours = 2 * motion.radius;
    let volumes = MAX_K / GRID;
    let tail = GRID - 1;

    let mut grid_pos = [0_u32; 8];
    let mut use_grid = true;

    unroll!(VOLUME in 0..4 => {
        if VOLUME < volumes && use_grid {
            let first = VOLUME * GRID;
            let next_first = first + 1;

            let anchor_packed = member_pos[VOLUME as usize];
            let anchor_x = anchor_packed & 0x1FFF;
            let anchor_y = (anchor_packed >> 13) & 0x1FFF;
            grid_pos[first as usize] = anchor_packed;

            let block_x = nearest_block(anchor_x, motion.blocks_x, motion.blk_step, motion.blksize);
            let block_y = nearest_block(anchor_y, motion.blocks_y, motion.blk_step, motion.blksize);
            let block = block_y * motion.blocks_x + block_x;

            let mut vol_d = [UNFILLED_DISTANCE; 3];
            let mut t = 0_u32;

            if t < n_neighbours {
                loop {
                    let slot = read_unchecked(neighbour_slots, t);
                    let packed_t = t + 1;

                    let conf_idx = t * motion.conf_stride + block;
                    let block_confidence = read_unchecked(confidence, conf_idx);
                    let mv_idx = t * motion.mv_stride + block * 2;
                    let mv_x = read_unchecked(mv_field, mv_idx);
                    let mv_y = read_unchecked(mv_field, mv_idx + 1);
                    let moved_x = anchor_x as i32 + mv_x;
                    let moved_y = anchor_y as i32 + mv_y;
                    let candidate_x = clamp_top_left(moved_x, max_x);
                    let candidate_y = clamp_top_left(moved_y, max_y);
                    let packed = pack_pos_t(candidate_x, candidate_y, packed_t);
                    let held = is_held_coordinate(packed, &grid_pos, next_first);
                    let live = (block_confidence >= c_min) & !held;

                    if live {
                        let raw_ssd = S::patch_ssd::<C>(
                            ring,
                            search_ring,
                            anchor_x,
                            anchor_y,
                            centre_slot,
                            candidate_x,
                            candidate_y,
                            slot,
                            width,
                            height,
                        );
                        let mut carry_d = raw_ssd * scale;
                        let mut carry_pos = packed;

                        unroll!(J in 0..3 => {
                            if J < tail {
                                let d_idx = J as usize;
                                let p_idx = (next_first + J) as usize;
                                let held_d = vol_d[d_idx];
                                let held_pos = grid_pos[p_idx];
                                let smaller = carry_d < held_d;

                                vol_d[d_idx] = if smaller { carry_d } else { held_d };
                                grid_pos[p_idx] = if smaller { carry_pos } else { held_pos };
                                carry_d = if smaller { held_d } else { carry_d };
                                carry_pos = if smaller { held_pos } else { carry_pos };
                            }
                        });
                        let _ = (carry_d, carry_pos);
                    }

                    t += 1;
                    if t >= n_neighbours {
                        break;
                    }
                }
            }

            let last_tail = (tail - 1) as usize;
            let filled = vol_d[last_tail] < UNFILLED_DISTANCE;
            use_grid &= filled;
        }
    });

    if use_grid {
        unroll!(M in 0..8 => {
            member_pos[M as usize] = grid_pos[M as usize];
        });
    }

    use_grid
}

/// Completes a sliding-box reference's temporal volume search and returns its encoded group word.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, motion grid parameter or search state"
)]
pub fn finish_sliding_box_group<S: BoxSearch, const C: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    centre_slot: u32,
    scale: f32,
    c_min: f32,
    grid_frames: u32,
    width: u32,
    height: u32,
    motion: MotionGrid,
    k_use: u32,
    member_pos: &mut [u32; 8],
) -> u32 {
    let use_grid = if grid_frames == 2 {
        fill_volume_grid_serial::<S, C, 2>(
            ring,
            search_ring,
            mv_field,
            confidence,
            neighbour_slots,
            centre_slot,
            scale,
            c_min,
            width,
            height,
            motion,
            member_pos,
            k_use,
        )
    } else {
        fill_volume_grid_serial::<S, C, 4>(
            ring,
            search_ring,
            mv_field,
            confidence,
            neighbour_slots,
            centre_slot,
            scale,
            c_min,
            width,
            height,
            motion,
            member_pos,
            k_use,
        )
    };

    let final_k = if use_grid { MAX_K } else { k_use };
    let grid_flag = if use_grid { GROUP_USES_GRID } else { 0 };
    final_k | grid_flag
}
