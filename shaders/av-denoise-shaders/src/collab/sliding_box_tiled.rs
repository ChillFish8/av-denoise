use spirv_std::glam::UVec3;

use super::centre::{CENTRE_GLOBAL, SearchCursor, SearchShape, WALK_UNIFORM, centre_search, pin_self_match};
use super::distance::Search;
use super::grain_distance::{grain_corrected_distance, grain_share_unit, lag_zero_share};
use super::group::pack_pos_t;
use super::motion_members::MotionGrid;
use super::plane_ops::{group_base, ranks_before};
use super::search::{finish_search_group, load_reference_column};
use super::split_search::SearchPush;
use super::tile::load_centre_tile;
use super::{
    BASELINE_GROUPS,
    GROUP_LANES,
    MAX_K,
    MEMBER_WORDS,
    PATCH_SIZE,
    STEP,
    UNFILLED_DISTANCE,
    channel_scale,
};
use crate::helpers::{plane_shuffle_down_f32, read_unchecked, sync_cube, unroll, write_unchecked};

/// Largest spatial radius supported by the tiled wide search.
pub const BOX_TILED_MAX_RADIUS: u32 = 9;

/// Inserts `(dist, packed)` into a sorted per-thread top-8 list.
#[inline(always)]
fn insert_top8(best_d: &mut [f32; 8], best_pos: &mut [u32; 8], dist: f32, packed: u32) {
    let mut carry_d = dist;
    let mut carry_pos = packed;

    unroll!(K in 0..8 => {
        let index = K as usize;
        let held_d = best_d[index];
        let held_pos = best_pos[index];
        let smaller = ranks_before(carry_d, carry_pos, held_d, held_pos);

        best_d[index] = if smaller { carry_d } else { held_d };
        best_pos[index] = if smaller { carry_pos } else { held_pos };
        carry_d = if smaller { held_d } else { carry_d };
        carry_pos = if smaller { held_pos } else { carry_pos };
    });
    let _ = (carry_d, carry_pos);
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

/// Exact centre search: every thread represents two adjacent columns of an
/// eight-row patch. The next three threads' two-column totals complete the reference.
/// Unlike four-by-four box sums, this retains the original ordered column
/// accumulation (including half rounding) and the exact reduction tree.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn sliding_box_tiled_interior_centre<
    const C: u32,
    S: Search,
    const REFS_X: u32,
    const REFS_Y: u32,
    const SUB_X: u32,
    const THREADS: u32,
    const CAND_STRIDE: u32,
    const CAND_ELEMS: usize,
>(
    ring: &[f32],
    search_ring: &[S::Elem],
    cand_tile: &mut [S::Elem; CAND_ELEMS],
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
) {
    const {
        assert!(CAND_STRIDE >= SUB_X * STEP + 2 * BOX_TILED_MAX_RADIUS);
        assert!(THREADS == SUB_X * 2 * REFS_Y);
    };
    let tile_x0 = x0 - spatial_radius;
    let tile_y0 = y0 - spatial_radius;
    let active_w = SUB_X * STEP + 2 * spatial_radius;
    let active_h = (REFS_Y + 1) * STEP + 2 * spatial_radius;
    load_centre_tile::<S, C, CAND_ELEMS>(
        ring,
        search_ring,
        cand_tile,
        tile_x0,
        tile_y0,
        centre_slot,
        active_w,
        active_h,
        width,
        height,
        lid,
        THREADS,
    );
    sync_cube();

    let span = 2 * spatial_radius + 1;
    if ty >= REFS_Y {
        return;
    }
    let ref_x = x0 + tx * STEP;
    let ref_y = y0 + ty * STEP;
    let pair_lane = lid & 1;
    let sub = pair_lane * 2;
    let c0 = load_reference_column::<C>(ring, ref_x, ref_y, centre_slot, sub, width, height);
    let c1 = load_reference_column::<C>(ring, ref_x, ref_y, centre_slot, sub + 1, width, height);
    let r0 = S::pack::<C>(&c0);
    let r1 = S::pack::<C>(&c1);
    let mut best_d = [UNFILLED_DISTANCE; 8];
    let reach = spatial_radius as i32;
    let is_ref = (tx < REFS_X) & (pair_lane == 0);

    let mut dy_step = 0;
    while dy_step < span {
        let row = ty * STEP + dy_step;
        let dy = dy_step as i32 - reach;
        let mut dx_step = 0;
        while dx_step < span {
            let col = tx * STEP + sub + dx_step;
            let p0 = S::tile_partial::<C, CAND_ELEMS>(cand_tile, &c0, &r0, col, row, active_w);
            let p1 = S::tile_partial::<C, CAND_ELEMS>(cand_tile, &c1, &r1, col + 1, row, active_w);
            let pair = p0 + p1;
            let p_next = plane_shuffle_down_f32(pair, 1);
            let p_next2 = plane_shuffle_down_f32(pair, 2);
            let p_next3 = plane_shuffle_down_f32(pair, 3);
            if is_ref {
                let dx = dx_step as i32 - reach;
                let x = (ref_x as i32 + dx) as u32;
                let y = (ref_y as i32 + dy) as u32;
                let raw = ((pair + p_next) + (p_next2 + p_next3)) * scale;
                let corrected = if grain_on {
                    grain_corrected_distance(raw, dx, dy, grain_autocov, grain_unit, grain_zero)
                } else {
                    raw
                };
                let dist = pin_self_match(corrected, true, x, y, ref_x, ref_y);
                let packed = pack_pos_t(x, y, 0);
                if ranks_before(dist, packed, best_d[7], best_pos[7]) {
                    insert_top8(&mut best_d, best_pos, dist, packed);
                }
            }
            dx_step += 1;
        }
        dy_step += 1;
    }
}

/// Shared body for tiled sliding-box `collab_search` compute entry points.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
pub(super) fn collab_search_box_tiled_body<
    const C: u32,
    S: Search,
    const REFS_X: u32,
    const REFS_Y: u32,
    const SUB_X: u32,
    const THREADS: u32,
    const CAND_STRIDE: u32,
    const CAND_ELEMS: usize,
    const CENTRE_WORDS: usize,
>(
    local_id: UVec3,
    group_id: UVec3,
    subgroup_lane: u32,
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    grain_autocov: &[f32],
    members: &mut [u32],
    cand_tile: &mut [S::Elem; CAND_ELEMS],
    centre_members: &mut [u32; CENTRE_WORDS],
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
    let tx = (lid % (SUB_X * 2)) / 2;
    let ty = lid / (SUB_X * 2);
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

    let interior =
        is_interior_box_dims::<REFS_X, REFS_Y, SUB_X>(bx, by, spatial_radius, width, height, refs_x, refs_y);
    let span = 2 * spatial_radius + 1;

    if interior {
        let x0 = bx * REFS_X * STEP;
        let y0 = by * REFS_Y * STEP;
        let mut best_pos = [0_u32; 8];
        sliding_box_tiled_interior_centre::<C, S, REFS_X, REFS_Y, SUB_X, THREADS, CAND_STRIDE, CAND_ELEMS>(
            ring,
            search_ring,
            cand_tile,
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
            &mut best_pos,
        );

        if (tx < REFS_X) & (ty < REFS_Y) & ((lid & 1) == 0) {
            let first = (ty * REFS_X + tx) * MAX_K;
            unroll!(M in 0..8 => {
                write_unchecked(centre_members, first + M, best_pos[M as usize]);
            });
        }
        sync_cube();
    }

    // Repartition into the ordinary eight-lane patch groups. This reuses the
    // original edge and temporal search, including its exact subgroup reduction,
    // instead of serially approximating the rank on wide boundary groups.
    let group = lid / GROUP_LANES;
    let sub = lid % GROUP_LANES;
    let base = group_base(subgroup_lane);
    let groups = THREADS / GROUP_LANES;
    let count = REFS_X * REFS_Y;
    let batches = count.div_ceil(groups);
    let mut batch = 0_u32;

    while batch < batches {
        let local = batch * groups + group;
        let safe_local = local.min(count - 1);
        let ref_ix = bx * REFS_X + safe_local % REFS_X;
        let ref_iy = by * REFS_Y + safe_local / REFS_X;
        let live = (local < count) & (ref_ix < refs_x) & (ref_iy < refs_y);
        let ix = ref_ix.min(refs_x - 1);
        let iy = ref_iy.min(refs_y - 1);
        let rx = (ix * STEP).min(max_x);
        let ry = (iy * STEP).min(max_y);
        let cursor = SearchCursor {
            rx,
            ry,
            tile_x0: 0,
            tile_y0: 0,
            centre_slot: push.centre_slot,
            sub,
            base,
            scale,
            grain_unit,
            grain_zero,
            local_id: lid,
        };
        let current = load_reference_column::<C>(ring, rx, ry, push.centre_slot, sub, width, height);
        let mut best_pos = 0_u32;
        let n_live = if interior {
            best_pos = read_unchecked(centre_members, safe_local * MAX_K + sub);
            span * span
        } else {
            let mut best_d = UNFILLED_DISTANCE;
            let dummy_tile = [S::Elem::default(); 1];
            let mut dummy_grain = [0.0_f32; 1];
            let shape = SearchShape {
                width,
                height,
                spatial_radius,
                walk: WALK_UNIFORM,
                centre: CENTRE_GLOBAL,
                batched: false,
                grain_matching: grain_on,
            };
            centre_search::<S, C, BASELINE_GROUPS, 1, 1, false>(
                ring,
                search_ring,
                &dummy_tile,
                &mut dummy_grain,
                &current,
                grain_autocov,
                &cursor,
                &mut best_d,
                &mut best_pos,
                shape,
            )
        };
        let mut member_pos = [0_u32; 8];
        let group_word = finish_search_group::<S, C>(
            ring,
            search_ring,
            mv_field,
            confidence,
            neighbour_slots,
            &current,
            &cursor,
            push.c_min,
            grid_frames,
            width,
            height,
            motion,
            n_live,
            best_pos,
            &mut member_pos,
        );
        if live {
            let first_word = (iy * refs_x + ix) * MEMBER_WORDS;
            unroll!(M in 0..8 => {
                if sub == M { write_unchecked(members, first_word + M, member_pos[M as usize]); }
            });
            if sub == 0 {
                write_unchecked(members, first_word + MAX_K, group_word);
            }
        }
        batch += 1;
    }
}
