use super::distance::{Search, candidate_distance};
use super::group::{clamp_top_left, pack_pos_t};
use super::{PATCH_SIZE, UNFILLED_DISTANCE};
use crate::helpers::{plane_any, read_unchecked, udiv_unchecked, unroll};

/// Motion field layout parameters for temporal member placement.
#[derive(Clone, Copy)]
pub struct MotionGrid {
    /// Temporal radius in frames.
    pub radius: u32,
    /// Words between consecutive neighbours in `mv_field`.
    pub mv_stride: u32,
    /// Words between consecutive neighbours in `confidence`.
    pub conf_stride: u32,
    /// Motion block step in pixels.
    pub blk_step: u32,
    /// Motion block side in pixels.
    pub blksize: u32,
    /// Motion blocks across the frame.
    pub blocks_x: u32,
    /// Motion blocks down the frame.
    pub blocks_y: u32,
}

/// Whether `coordinate` already appears in `held[..first]`.
#[inline(always)]
pub fn is_held_coordinate(coordinate: u32, held: &[u32; 8], first: u32) -> bool {
    let mut held_any = false;

    unroll!(K in 0..8 => {
        if K < first {
            let matches = held[K as usize] == coordinate;
            held_any |= matches;
        }
    });

    held_any
}

/// The motion block whose centre lies nearest `patch_start` on one axis.
#[inline(always)]
pub fn nearest_block(patch_start: u32, blocks: u32, blk_step: u32, blksize: u32) -> u32 {
    let patch_centre = patch_start + PATCH_SIZE / 2;
    let block_offset = blksize / 2 - blk_step / 2;
    let shifted = patch_centre + blk_step / 2;
    let clamped_shift = shifted.max(block_offset);
    let block = clamped_shift - block_offset;
    let index = udiv_unchecked(block, blk_step);
    let last = blocks - 1;

    index.min(last)
}

/// Builds one temporal volume's neighbour members by following the nearest motion block.
///
/// The `tail` closest valid neighbour frames land in `member_d` and `member_pos` at
/// `first..first + tail`, ascending. Every lane of the group scores every neighbour so the
/// distance reduction sees the whole group.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, anchor state or motion grid parameter"
)]
pub fn place_motion_members<S: Search, const C: u32>(
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    anchor: &[f32; 16],
    anchor_x: u32,
    anchor_y: u32,
    sub: u32,
    scale: f32,
    c_min: f32,
    width: u32,
    height: u32,
    first: u32,
    tail: u32,
    motion: MotionGrid,
    member_d: &mut [f32; 8],
    member_pos: &mut [u32; 8],
) {
    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let n_neighbours = 2 * motion.radius;
    let reference = S::pack::<C>(anchor);

    let block_x = nearest_block(anchor_x, motion.blocks_x, motion.blk_step, motion.blksize);
    let block_y = nearest_block(anchor_y, motion.blocks_y, motion.blk_step, motion.blksize);
    let block = block_y * motion.blocks_x + block_x;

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
            let held = is_held_coordinate(packed, member_pos, first);
            let live = (block_confidence >= c_min) & !held;

            let frame_d = if plane_any(live) {
                let scored = candidate_distance::<S, C>(
                    ring,
                    search_ring,
                    anchor,
                    &reference,
                    candidate_x,
                    candidate_y,
                    slot,
                    sub,
                    scale,
                    width,
                    height,
                );
                if live { scored } else { UNFILLED_DISTANCE }
            } else {
                UNFILLED_DISTANCE
            };

            let mut carry_d = frame_d;
            let mut carry_pos = packed;

            unroll!(J in 0..3 => {
                if J < tail {
                    let slot_index = (first + J) as usize;
                    let held_d = member_d[slot_index];
                    let held_pos = member_pos[slot_index];
                    let smaller = carry_d < held_d;

                    member_d[slot_index] = if smaller { carry_d } else { held_d };
                    member_pos[slot_index] = if smaller { carry_pos } else { held_pos };
                    carry_d = if smaller { held_d } else { carry_d };
                    carry_pos = if smaller { held_pos } else { carry_pos };
                }
            });
            let _ = (carry_d, carry_pos);

            t += 1;
            if t >= n_neighbours {
                break;
            }
        }
    }
}
