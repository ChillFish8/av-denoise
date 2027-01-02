use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::centre::{CENTRE_GLOBAL, SearchCursor, SearchShape, WALK_UNIFORM, centre_search, pin_self_match};
use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search, Search};
use super::grain_distance::{grain_corrected_distance, grain_share_unit, lag_zero_share};
use super::group::pack_pos_t;
use super::motion_members::MotionGrid;
use super::plane_ops::{group_base, ranks_before};
use super::search::{finish_search_group, load_reference_column};
use super::sliding_box_tiled::BOX_TILED_MAX_RADIUS;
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

/// Reference patches per 128-thread exact wide workgroup along the horizontal axis.
const BOX_EXACT_REFS_X: u32 = 7;

/// Reference patches per 128-thread exact wide workgroup along the vertical axis.
const BOX_EXACT_REFS_Y: u32 = 8;

/// Sub-blocks per 128-thread exact wide workgroup along the horizontal axis.
const BOX_EXACT_SUB_X: u32 = BOX_EXACT_REFS_X + 1;

/// Threads per 128-thread exact wide workgroup.
const BOX_EXACT_THREADS: u32 = BOX_EXACT_SUB_X * 2 * BOX_EXACT_REFS_Y;

/// Padded row stride in pixels of the 128-thread exact wide candidate tile.
const BOX_EXACT_CAND_STRIDE: u32 = 52;

/// Height in pixels of the 128-thread exact wide candidate tile at [BOX_TILED_MAX_RADIUS].
const BOX_EXACT_CAND_HEIGHT: u32 = (BOX_EXACT_REFS_Y + 1) * STEP + 2 * BOX_TILED_MAX_RADIUS;

/// Centre candidates staged before the ordinary eight-lane group finisher.
const BOX_EXACT_CENTRE_WORDS: usize = (BOX_EXACT_REFS_X * BOX_EXACT_REFS_Y * MAX_K) as usize;

/// Elements in the 128-thread exact wide candidate tile for `pixel_elems` elements per pixel.
const fn box_exact_cand_elems(pixel_elems: u32) -> usize {
    (BOX_EXACT_CAND_STRIDE * BOX_EXACT_CAND_HEIGHT * pixel_elems) as usize
}

const _: () = assert!(
    BOX_EXACT_THREADS == 128 && BOX_EXACT_CAND_HEIGHT == 54 && box_exact_cand_elems(1) == 2808,
    "128-thread exact wide search assumes 7x8 refs and a 52x54 candidate tile"
);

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

/// Exact centre search with interleaved two-column ownership.
///
/// Every thread represents two adjacent columns of an eight-row patch. The next three threads'
/// two-column totals complete the reference, retaining the baseline's ordered column accumulation
/// (including half rounding) and exact reduction tree.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, tile coordinate, frame dimension or grain parameter"
)]
fn sliding_box_exact_interior_centre<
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
    let sub_col = pair_lane * 2;
    let col0 = load_reference_column::<C>(ring, ref_x, ref_y, centre_slot, sub_col, width, height);
    let col1 = load_reference_column::<C>(ring, ref_x, ref_y, centre_slot, sub_col + 1, width, height);
    let ref_col0 = S::pack::<C>(&col0);
    let ref_col1 = S::pack::<C>(&col1);
    let mut best_d = [UNFILLED_DISTANCE; 8];
    let reach = spatial_radius as i32;
    let is_ref = (tx < REFS_X) & (pair_lane == 0);

    let mut dy_step = 0_u32;
    while dy_step < span {
        let tile_row = ty * STEP + dy_step;
        let dy = dy_step as i32 - reach;
        let mut dx_step = 0_u32;

        while dx_step < span {
            let tile_col = tx * STEP + sub_col + dx_step;
            let part0 =
                S::tile_partial::<C, CAND_ELEMS>(cand_tile, &col0, &ref_col0, tile_col, tile_row, active_w);
            let part1 = S::tile_partial::<C, CAND_ELEMS>(
                cand_tile,
                &col1,
                &ref_col1,
                tile_col + 1,
                tile_row,
                active_w,
            );
            let pair_sum = part0 + part1;
            let pair_next1 = plane_shuffle_down_f32(pair_sum, 1);
            let pair_next2 = plane_shuffle_down_f32(pair_sum, 2);
            let pair_next3 = plane_shuffle_down_f32(pair_sum, 3);

            if is_ref {
                let dx = dx_step as i32 - reach;
                let cand_x = (ref_x as i32 + dx) as u32;
                let cand_y = (ref_y as i32 + dy) as u32;
                let raw = ((pair_sum + pair_next1) + (pair_next2 + pair_next3)) * scale;
                let corrected = if grain_on {
                    grain_corrected_distance(raw, dx, dy, grain_autocov, grain_unit, grain_zero)
                } else {
                    raw
                };
                let dist = pin_self_match(corrected, true, cand_x, cand_y, ref_x, ref_y);
                let packed = pack_pos_t(cand_x, cand_y, 0);
                if ranks_before(dist, packed, best_d[7], best_pos[7]) {
                    insert_top8(&mut best_d, best_pos, dist, packed);
                }
            }

            dx_step += 1;
        }

        dy_step += 1;
    }
}

/// Shared body for exact wide `collab_search` compute entry points.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
fn collab_search_box_exact_body<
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
        sliding_box_exact_interior_centre::<C, S, REFS_X, REFS_Y, SUB_X, THREADS, CAND_STRIDE, CAND_ELEMS>(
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

    // Repartition into the ordinary eight-lane patch groups so edge workgroups and temporal
    // search reuse the exact baseline subgroup reduction.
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
                if sub == M {
                    write_unchecked(members, first_word + M, member_pos[M as usize]);
                }
            });

            if sub == 0 {
                write_unchecked(members, first_word + MAX_K, group_word);
            }
        }

        batch += 1;
    }
}

/// Emits one 128-thread f32 exact wide `collab_search` compute entry point.
macro_rules! f32_box_exact_entry {
    ($name:ident, $channels:literal, $cand_elems:expr) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(128)))]
        pub fn $name(
            #[spirv(local_invocation_id)] local_id: UVec3,
            #[spirv(workgroup_id)] group_id: UVec3,
            #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mv_field: &[i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] confidence: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] neighbour_slots: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] grain_autocov: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] members: &mut [u32],
            #[spirv(workgroup)] cand_tile: &mut [f32; $cand_elems],
            #[spirv(workgroup)] centre_members: &mut [u32; BOX_EXACT_CENTRE_WORDS],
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
            collab_search_box_exact_body::<
                $channels,
                F32Search,
                BOX_EXACT_REFS_X,
                BOX_EXACT_REFS_Y,
                BOX_EXACT_SUB_X,
                BOX_EXACT_THREADS,
                BOX_EXACT_CAND_STRIDE,
                { $cand_elems },
                BOX_EXACT_CENTRE_WORDS,
            >(
                local_id,
                group_id,
                subgroup_lane,
                ring,
                ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                cand_tile,
                centre_members,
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

/// Emits one 128-thread f16 exact wide `collab_search` compute entry point.
macro_rules! f16_box_exact_entry {
    ($name:ident, $search:ty, $elem:ty, $channels:literal, $cand_elems:expr) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(128)))]
        pub fn $name(
            #[spirv(local_invocation_id)] local_id: UVec3,
            #[spirv(workgroup_id)] group_id: UVec3,
            #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] search_ring: &[$elem],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &[i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] confidence: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] neighbour_slots: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] grain_autocov: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] members: &mut [u32],
            #[spirv(workgroup)] cand_tile: &mut [$elem; $cand_elems],
            #[spirv(workgroup)] centre_members: &mut [u32; BOX_EXACT_CENTRE_WORDS],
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
            collab_search_box_exact_body::<
                $channels,
                $search,
                BOX_EXACT_REFS_X,
                BOX_EXACT_REFS_Y,
                BOX_EXACT_SUB_X,
                BOX_EXACT_THREADS,
                BOX_EXACT_CAND_STRIDE,
                { $cand_elems },
                BOX_EXACT_CENTRE_WORDS,
            >(
                local_id,
                group_id,
                subgroup_lane,
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                cand_tile,
                centre_members,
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

f32_box_exact_entry!(collab_search_box_exact_c1_f32_r9, 1, box_exact_cand_elems(1));
f16_box_exact_entry!(
    collab_search_box_exact_c1_f16_r9,
    F16LumaSearch,
    f16,
    1,
    box_exact_cand_elems(1)
);
f16_box_exact_entry!(
    collab_search_box_exact_c2_f16_r9,
    F16ChromaSearch,
    u32,
    2,
    box_exact_cand_elems(1)
);
