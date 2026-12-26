use spirv_std::glam::UVec3;

use super::grain_distance::{grain_share_unit, lag_zero_share};
use super::motion_members::MotionGrid;
use super::sliding_box::{
    BOX_REFS_SIDE,
    BOX_SUB_BUF_FLOATS,
    BoxSearch,
    finish_sliding_box_group,
    is_interior_box,
    sliding_box_edge_centre,
    sliding_box_interior_centre,
};
use super::split_search::SearchPush;
use super::{MAX_K, MEMBER_WORDS, PATCH_SIZE, STEP, channel_scale};
use crate::helpers::{unroll, write_unchecked};

/// Searches the centre frame for one sliding-box thread, taking the tiled interior path or edge path.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, coordinate, or precomputed search parameter"
)]
fn resolve_box_member_count<S: BoxSearch, const C: u32, const REF_TILE: usize>(
    ring: &[f32],
    search_ring: &[S::Elem],
    ref_tile: &mut [S::Elem; REF_TILE],
    sub_buf: &mut [f32; BOX_SUB_BUF_FLOATS],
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
        let x0 = bx * BOX_REFS_SIDE * STEP;
        let y0 = by * BOX_REFS_SIDE * STEP;
        return sliding_box_interior_centre::<S, C, REF_TILE>(
            ring,
            search_ring,
            ref_tile,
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

/// Shared body for every offset-major 7x7 sliding-box `collab_search` entry point.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
pub(super) fn collab_search_box_body<S: BoxSearch, const C: u32, const REF_TILE: usize>(
    local_id: UVec3,
    group_id: UVec3,
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    grain_autocov: &[f32],
    members: &mut [u32],
    ref_tile: &mut [S::Elem; REF_TILE],
    sub_buf: &mut [f32; BOX_SUB_BUF_FLOATS],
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
    let tx = lid & 7;
    let ty = lid >> 3;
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

    let ref_ix = bx * BOX_REFS_SIDE + tx;
    let ref_iy = by * BOX_REFS_SIDE + ty;
    let is_ref = (tx < BOX_REFS_SIDE) & (ty < BOX_REFS_SIDE);
    let live = is_ref & (ref_ix < refs_x) & (ref_iy < refs_y);

    let interior = is_interior_box(bx, by, spatial_radius, width, height);
    let mut member_pos = [0_u32; 8];

    let k_use = resolve_box_member_count::<S, C, REF_TILE>(
        ring,
        search_ring,
        ref_tile,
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
