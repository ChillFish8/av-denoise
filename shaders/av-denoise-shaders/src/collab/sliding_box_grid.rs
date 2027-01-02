use super::group::{clamp_top_left, pack_pos_t};
use super::motion_members::{is_held_coordinate, nearest_block, MotionGrid};
use super::search::GROUP_USES_GRID;
use super::sliding_box_tiled::TiledBoxSearch;
use super::{MAX_K, PATCH_SIZE, UNFILLED_DISTANCE};
use crate::helpers::{read_unchecked, unroll};

/// Serial per-thread temporal volume grid builder reading interior centre anchors from `cand_tile`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, motion grid parameter or search state"
)]
fn fill_volume_grid_from_tile<
    const C: u32,
    S: TiledBoxSearch<C>,
    const CAND_ELEMS: usize,
    const CAND_STRIDE: u32,
    const GRID: u32,
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    cand_tile: &[S::TileElem; CAND_ELEMS],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    tile_x0: u32,
    tile_y0: u32,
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
            let anchor_lx = anchor_x - tile_x0;
            let anchor_ly = anchor_y - tile_y0;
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
                        let raw_ssd = S::patch_ssd_from_tile::<CAND_ELEMS, CAND_STRIDE>(
                            ring,
                            search_ring,
                            cand_tile,
                            anchor_lx,
                            anchor_ly,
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

/// Completes an interior tiled sliding-box reference's temporal volume search using LDS anchors.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, motion grid parameter or search state"
)]
pub(super) fn finish_sliding_box_group_from_tile<
    const C: u32,
    S: TiledBoxSearch<C>,
    const CAND_ELEMS: usize,
    const CAND_STRIDE: u32,
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    cand_tile: &[S::TileElem; CAND_ELEMS],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    tile_x0: u32,
    tile_y0: u32,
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
        fill_volume_grid_from_tile::<C, S, CAND_ELEMS, CAND_STRIDE, 2>(
            ring,
            search_ring,
            cand_tile,
            mv_field,
            confidence,
            neighbour_slots,
            tile_x0,
            tile_y0,
            scale,
            c_min,
            width,
            height,
            motion,
            member_pos,
            k_use,
        )
    } else {
        fill_volume_grid_from_tile::<C, S, CAND_ELEMS, CAND_STRIDE, 4>(
            ring,
            search_ring,
            cand_tile,
            mv_field,
            confidence,
            neighbour_slots,
            tile_x0,
            tile_y0,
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
