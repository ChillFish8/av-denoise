use cubecl::prelude::*;

use super::distance::{candidate_distance, pack_reference};
use super::shape::SearchShape;
use crate::collab::PATCH_SIZE;
use crate::collab::kernels::group::{clamp_top_left, pack_pos_t};
use crate::collab::kernels::plane_ops::UNFILLED_DISTANCE;

/// Whether `coordinate` is one of the held members' coordinates in `held`.
#[cube]
pub(crate) fn is_held_coordinate(coordinate: u32, held: &[u32], #[comptime] first: u32) -> bool {
    let mut held_any = false;

    #[unroll]
    for k in 0..first {
        let matches = held[k as usize] == coordinate;
        held_any = held_any || matches;
    }

    held_any
}

/// The fine block whose centre lies nearest a patch starting at `patch_start` on one axis.
///
/// Block `b` starts half a step before `b * blk_step`, so its centre sits at
/// `b * blk_step + blk_step / 2` when `blksize` is twice the step.
#[cube]
pub(crate) fn nearest_block(
    patch_start: u32,
    blocks: u32,
    #[comptime] blk_step: u32,
    #[comptime] blksize: u32,
) -> u32 {
    let patch_centre = patch_start + comptime!(PATCH_SIZE / 2);
    let block_offset = comptime!(blksize / 2 - blk_step / 2);
    let shifted = patch_centre + comptime!(blk_step / 2);
    let block = u32::max(shifted, block_offset) - block_offset;

    u32::min(block / blk_step, blocks - 1)
}

/// Builds one volume's frames, the anchor patch moved along each neighbour's motion.
///
/// A neighbour's member is the anchor plus the whole-pixel vector of the block nearest the anchor,
/// with no search around it. The `tail` closest of those per-frame members land in `member_d` and
/// `member_pos` at `first..first + tail`, ascending. A slot no frame filled keeps the
/// [UNFILLED_DISTANCE](crate::collab::kernels::plane_ops::UNFILLED_DISTANCE) it starts with.
///
/// A block below `c_min` gives no member, and neither does a position already held in
/// `member_pos[..first]`, so no patch enters the group twice. Every lane of the plane scores every
/// neighbour, so the distance's shuffles always see the whole plane.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer or comptime shape the kernel binds"
)]
pub(crate) fn place_motion_members<S: Float, N: Size>(
    ring: &[Vector<f32, N>],
    search_ring: &[Vector<S, N>],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    anchor: &[f32],
    anchor_x: u32,
    anchor_y: u32,
    sub: u32,
    scale: f32,
    c_min: f32,
    member_d: &mut [f32],
    member_pos: &mut [u32],
    #[comptime] first: u32,
    #[comptime] tail: u32,
    #[comptime] radius: u32,
    #[comptime] mv_stride: u32,
    #[comptime] conf_stride: u32,
    #[comptime] blk_step: u32,
    #[comptime] blksize: u32,
    #[comptime] blocks_x: u32,
    #[comptime] blocks_y: u32,
    #[comptime] shape: SearchShape,
) {
    let max_x = comptime!(shape.width - PATCH_SIZE);
    let max_y = comptime!(shape.height - PATCH_SIZE);
    let n_neighbours = comptime!(2 * radius);
    let reference = pack_reference::<S>(anchor, shape);

    let block_x = nearest_block(anchor_x, blocks_x, blk_step, blksize);
    let block_y = nearest_block(anchor_y, blocks_y, blk_step, blksize);
    let block = block_y * blocks_x + block_x;

    let mut t = 0u32;
    while t < n_neighbours {
        let slot = neighbour_slots[t as usize];
        let packed_t = t + 1u32;

        let block_confidence = confidence[(t * conf_stride + block) as usize];
        let mv_index = (t * mv_stride + block * 2u32) as usize;
        let moved_x = anchor_x as i32 + mv_field[mv_index];
        let moved_y = anchor_y as i32 + mv_field[mv_index + 1];
        let candidate_x = clamp_top_left(moved_x, max_x);
        let candidate_y = clamp_top_left(moved_y, max_y);
        let packed = pack_pos_t(candidate_x, candidate_y, packed_t);
        let held = is_held_coordinate(packed, &*member_pos, first);
        let live = block_confidence >= c_min && !held;

        let scored = candidate_distance(
            ring,
            search_ring,
            anchor,
            reference.as_slice(),
            candidate_x,
            candidate_y,
            slot,
            sub,
            scale,
            shape,
        );
        let frame_d = select(live, scored, UNFILLED_DISTANCE);

        // The frame's member joins the volume's ascending list and pushes the worst out.
        let mut carry_d = frame_d;
        let mut carry_pos = packed;
        #[unroll]
        for j in 0..tail {
            let slot_index = comptime!(first + j) as usize;
            let held_d = member_d[slot_index];
            let held_pos = member_pos[slot_index];
            let smaller = carry_d < held_d;
            member_d[slot_index] = select(smaller, carry_d, held_d);
            member_pos[slot_index] = select(smaller, carry_pos, held_pos);
            carry_d = select(smaller, held_d, carry_d);
            carry_pos = select(smaller, held_pos, carry_pos);
        }

        t += 1u32;
    }
}
