use super::group::pack_pos_t;
use super::sliding_box_tiled::{
    insert_top8,
    power_of_two_k,
    uniform_grain_offset,
    TiledBoxSearch,
    BOX_GRAIN_TILE_WORDS,
    BOX_TILED_BATCH,
};
use super::{STEP, UNFILLED_DISTANCE};
use crate::helpers::{ffma, plane_shuffle_down_f32, read_unchecked, sync_cube, unroll, write_unchecked};

/// Generic 2-row `dy`-batched exchange using full `REFS_Y * SUB_X` `sub_buf` (works on 16-wide+).
pub(super) const ROW_EXCHANGE_GENERIC_2ROW: u32 = 0;

/// Wave32 2-row `dy`-batched exchange: even `ty` uses `plane_shuffle_down(16)`, odd `ty` uses 3-seam `sub_buf`.
pub(super) const ROW_EXCHANGE_WAVE32_2ROW: u32 = 1;

/// Wave64 single-wave `8x8` exchange: all rows exchange via `plane_shuffle_down(8)` with 0 loop barriers.
pub(super) const ROW_EXCHANGE_WAVE64_SINGLE_WAVE: u32 = 2;

/// Advances the 3-row sliding candidate window by one row and computes the 4-offset horizontal-pair SSDs.
#[inline(always)]
fn step_row_pair_sums<const C: u32, S: TiledBoxSearch<C>, const CAND_ELEMS: usize, const CAND_STRIDE: u32>(
    cand_tile: &[S::TileElem; CAND_ELEMS],
    ref_cache: &S::RefCache,
    row0: &mut S::CandRow,
    row1: &mut S::CandRow,
    row2: &mut S::CandRow,
    cand_lx_base: u32,
    cand_y_next: u32,
) -> [f32; 4] {
    let acc = S::accumulate_row::<0>(ref_cache, row0, [0.0_f32; 4]);
    *row0 = *row1;
    let acc = S::accumulate_row::<1>(ref_cache, row0, acc);
    *row1 = *row2;
    let acc = S::accumulate_row::<2>(ref_cache, row1, acc);
    *row2 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(cand_tile, cand_lx_base, cand_y_next);
    let ssds = S::accumulate_row::<3>(ref_cache, row2, acc);

    let mut pair_sums = [0.0_f32; 4];

    unroll!(B in 0..4 => {
        let b_index = B as usize;
        let right = plane_shuffle_down_f32(ssds[b_index], 1);
        pair_sums[b_index] = ssds[b_index] + right;
    });

    pair_sums
}

/// Writes one row's cross-subgroup seam `pair_sums` into `sub_buf` and returns intra-wave `below` values.
#[inline(always)]
fn publish_row_seams<const ROW_EXCHANGE: u32, const SUB_X: u32, const SUB_BUF: usize>(
    sub_buf: &mut [f32; SUB_BUF],
    pair_sums: &[f32; 4],
    slot_base: u32,
    seam_slice: u32,
    lid: u32,
    tx: u32,
    ty: u32,
) -> [f32; 4] {
    let mut below_wave = [0.0_f32; 4];

    if ROW_EXCHANGE == ROW_EXCHANGE_WAVE32_2ROW {
        unroll!(B in 0..4 => {
            below_wave[B as usize] = plane_shuffle_down_f32(pair_sums[B as usize], SUB_X);
        });

        if (ty >= 2) & ((ty & 1) == 0) {
            let seam = (ty >> 1) - 1;
            let write_offset = seam * SUB_X + tx;

            unroll!(B in 0..4 => {
                let slot = slot_base + B * seam_slice + write_offset;
                write_unchecked(sub_buf, slot, pair_sums[B as usize]);
            });
        }
    } else if ty > 0 {
        let write_offset = lid - SUB_X;

        unroll!(B in 0..4 => {
            let slot = slot_base + B * seam_slice + write_offset;
            write_unchecked(sub_buf, slot, pair_sums[B as usize]);
        });
    }

    below_wave
}

/// Scores one `dy` row across a 4-`dx` batch and inserts qualifying candidates into `(best_d, best_pos)`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a scoring input, coordinate or top-8 accumulator"
)]
fn score_row_batch<
    const ROW_EXCHANGE: u32,
    const SUB_X: u32,
    const SUB_BUF: usize,
    const GRAIN_TILE: usize,
>(
    sub_buf: &[f32; SUB_BUF],
    grain_tile: &[f32; GRAIN_TILE],
    pair_sums: &[f32; 4],
    below_wave: &[f32; 4],
    slot_base: u32,
    seam_slice: u32,
    lid: u32,
    tx: u32,
    ty: u32,
    dx_base: u32,
    dy: i32,
    span: u32,
    radius_i32: i32,
    ref_x: u32,
    ref_y: u32,
    is_ref: bool,
    scale: f32,
    grain_unit: f32,
    grain_zero: f32,
    grain_on: bool,
    best_d: &mut [f32; 8],
    best_pos: &mut [u32; 8],
) {
    let cand_ref_y = (ref_y as i32 + dy) as u32;

    unroll!(B in 0..4 => {
        let dx_step = dx_base + B;

        if dx_step < span {
            let dx = dx_step as i32 - radius_i32;
            let (col_unit, lagged) = if grain_on {
                uniform_grain_offset(dx, dy, grain_tile, grain_unit)
            } else {
                (0.0, 0.0)
            };
            let is_self = (dx == 0) & (dy == 0);

            if is_ref {
                let b_index = B as usize;
                let below = if ROW_EXCHANGE == ROW_EXCHANGE_WAVE64_SINGLE_WAVE {
                    below_wave[b_index]
                } else if ROW_EXCHANGE == ROW_EXCHANGE_WAVE32_2ROW {
                    if (ty & 1) == 0 {
                        below_wave[b_index]
                    } else {
                        let seam = ty >> 1;
                        let slot = slot_base + B * seam_slice + seam * SUB_X + tx;
                        read_unchecked(sub_buf, slot)
                    }
                } else {
                    let slot = slot_base + B * seam_slice + lid;
                    read_unchecked(sub_buf, slot)
                };

                let raw_ssd = pair_sums[b_index] + below;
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
                    insert_top8(best_d, best_pos, dist, packed);
                }
            }
        }
    });
}

/// Runs the LDS-tiled interior centre search with subgroup-aware row exchange and 2-row `dy` batching.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, coordinate or search parameter"
)]
pub(super) fn sliding_box_tiled_interior_centre<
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

    if grain_on {
        let grain_words = BOX_GRAIN_TILE_WORDS as u32;
        let mut grain_idx = lid;

        if grain_idx < grain_words {
            loop {
                let sample = read_unchecked(grain_autocov, grain_idx);
                write_unchecked(grain_tile, grain_idx, sample);

                grain_idx += THREADS;
                if grain_idx >= grain_words {
                    break;
                }
            }
        }
    }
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
    let seam_rows = if ROW_EXCHANGE == ROW_EXCHANGE_WAVE32_2ROW {
        3_u32
    } else {
        REFS_Y
    };
    let seam_slice = seam_rows * SUB_X;
    let row_slot_stride = BOX_TILED_BATCH * seam_slice;
    let bank_stride = 2 * row_slot_stride;
    let mut pair_iter = 0_u32;
    let mut dx_base = 0_u32;

    if dx_base < span {
        loop {
            let cand_lx_base = tx * STEP + dx_base;
            let cand_y0 = ty * STEP;
            let mut row0 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(cand_tile, cand_lx_base, cand_y0);
            let mut row1 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(cand_tile, cand_lx_base, cand_y0 + 1);
            let mut row2 = S::load_cand_row::<CAND_ELEMS, CAND_STRIDE>(cand_tile, cand_lx_base, cand_y0 + 2);

            if ROW_EXCHANGE == ROW_EXCHANGE_WAVE64_SINGLE_WAVE {
                let mut dy_step = 0_u32;

                if dy_step < span {
                    loop {
                        let dy = dy_step as i32 - radius_i32;
                        let pair_sums = step_row_pair_sums::<C, S, CAND_ELEMS, CAND_STRIDE>(
                            cand_tile,
                            &ref_cache,
                            &mut row0,
                            &mut row1,
                            &mut row2,
                            cand_lx_base,
                            cand_y0 + dy_step + 3,
                        );

                        let mut below_wave = [0.0_f32; 4];

                        unroll!(B in 0..4 => {
                            below_wave[B as usize] = plane_shuffle_down_f32(pair_sums[B as usize], SUB_X);
                        });

                        score_row_batch::<ROW_EXCHANGE, SUB_X, SUB_BUF, GRAIN_TILE>(
                            sub_buf,
                            grain_tile,
                            &pair_sums,
                            &below_wave,
                            0,
                            0,
                            lid,
                            tx,
                            ty,
                            dx_base,
                            dy,
                            span,
                            radius_i32,
                            ref_x,
                            ref_y,
                            is_ref,
                            scale,
                            grain_unit,
                            grain_zero,
                            grain_on,
                            &mut best_d,
                            best_pos,
                        );

                        dy_step += 1;
                        if dy_step >= span {
                            break;
                        }
                    }
                }
            } else {
                // `span = 2 * spatial_radius + 1` is always odd: run `(span - 1) / 2` paired rows
                // (1 `sync_cube` per pair) followed by a single-row epilogue for `dy_step = span - 1`.
                let paired_end = span - 1;
                let mut dy_step = 0_u32;

                if dy_step < paired_end {
                    loop {
                        let bank = (pair_iter & 1) * bank_stride;
                        let slot0_base = bank;
                        let slot1_base = bank + row_slot_stride;

                        let pair_sums0 = step_row_pair_sums::<C, S, CAND_ELEMS, CAND_STRIDE>(
                            cand_tile,
                            &ref_cache,
                            &mut row0,
                            &mut row1,
                            &mut row2,
                            cand_lx_base,
                            cand_y0 + dy_step + 3,
                        );
                        let below_wave0 = publish_row_seams::<ROW_EXCHANGE, SUB_X, SUB_BUF>(
                            sub_buf,
                            &pair_sums0,
                            slot0_base,
                            seam_slice,
                            lid,
                            tx,
                            ty,
                        );

                        let pair_sums1 = step_row_pair_sums::<C, S, CAND_ELEMS, CAND_STRIDE>(
                            cand_tile,
                            &ref_cache,
                            &mut row0,
                            &mut row1,
                            &mut row2,
                            cand_lx_base,
                            cand_y0 + dy_step + 4,
                        );
                        let below_wave1 = publish_row_seams::<ROW_EXCHANGE, SUB_X, SUB_BUF>(
                            sub_buf,
                            &pair_sums1,
                            slot1_base,
                            seam_slice,
                            lid,
                            tx,
                            ty,
                        );

                        sync_cube();

                        let dy0 = dy_step as i32 - radius_i32;
                        score_row_batch::<ROW_EXCHANGE, SUB_X, SUB_BUF, GRAIN_TILE>(
                            sub_buf,
                            grain_tile,
                            &pair_sums0,
                            &below_wave0,
                            slot0_base,
                            seam_slice,
                            lid,
                            tx,
                            ty,
                            dx_base,
                            dy0,
                            span,
                            radius_i32,
                            ref_x,
                            ref_y,
                            is_ref,
                            scale,
                            grain_unit,
                            grain_zero,
                            grain_on,
                            &mut best_d,
                            best_pos,
                        );

                        let dy1 = (dy_step + 1) as i32 - radius_i32;
                        score_row_batch::<ROW_EXCHANGE, SUB_X, SUB_BUF, GRAIN_TILE>(
                            sub_buf,
                            grain_tile,
                            &pair_sums1,
                            &below_wave1,
                            slot1_base,
                            seam_slice,
                            lid,
                            tx,
                            ty,
                            dx_base,
                            dy1,
                            span,
                            radius_i32,
                            ref_x,
                            ref_y,
                            is_ref,
                            scale,
                            grain_unit,
                            grain_zero,
                            grain_on,
                            &mut best_d,
                            best_pos,
                        );

                        pair_iter += 1;
                        dy_step += 2;
                        if dy_step >= paired_end {
                            break;
                        }
                    }
                }

                // Single-row epilogue for `dy_step = span - 1`.
                let epilogue_bank = (pair_iter & 1) * bank_stride;
                let pair_sums_last = step_row_pair_sums::<C, S, CAND_ELEMS, CAND_STRIDE>(
                    cand_tile,
                    &ref_cache,
                    &mut row0,
                    &mut row1,
                    &mut row2,
                    cand_lx_base,
                    cand_y0 + paired_end + 3,
                );
                let below_wave_last = publish_row_seams::<ROW_EXCHANGE, SUB_X, SUB_BUF>(
                    sub_buf,
                    &pair_sums_last,
                    epilogue_bank,
                    seam_slice,
                    lid,
                    tx,
                    ty,
                );
                sync_cube();

                let dy_last = paired_end as i32 - radius_i32;
                score_row_batch::<ROW_EXCHANGE, SUB_X, SUB_BUF, GRAIN_TILE>(
                    sub_buf,
                    grain_tile,
                    &pair_sums_last,
                    &below_wave_last,
                    epilogue_bank,
                    seam_slice,
                    lid,
                    tx,
                    ty,
                    dx_base,
                    dy_last,
                    span,
                    radius_i32,
                    ref_x,
                    ref_y,
                    is_ref,
                    scale,
                    grain_unit,
                    grain_zero,
                    grain_on,
                    &mut best_d,
                    best_pos,
                );

                pair_iter += 1;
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
