use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::centre::{
    CENTRE_GLOBAL,
    SearchCursor,
    SearchShape,
    WALK_UNIFORM,
    centre_search,
    tile_height,
    tile_width,
};
use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search, Search};
use super::grain_distance::{grain_share_unit, lag_zero_share};
use super::group::clamp_top_left;
use super::motion_members::MotionGrid;
use super::plane_ops::group_base;
use super::search::{finish_search_group, load_reference_column, search_group};
use super::sliding_box::{
    BOX_REFS_SIDE,
    BOX_SUB_BUF_FLOATS,
    BoxSearch,
    box_ref_tile_elems,
    finish_sliding_box_group,
    is_interior_box,
    sliding_box_edge_centre,
    sliding_box_interior_centre,
};
use super::strip_shared::{STRIP_QUAD_BUF_FLOATS, is_interior_strip, strip_shared_centre_search};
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
    grain_rows_words,
    tile_words,
};
use crate::helpers::{sync_cube, unroll, write_unchecked};

/// Push constants for `collab_search`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SearchPush {
    /// Ring slot holding the centre frame.
    pub centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    pub c_min: f32,
}

/// Shared body for every `collab_search` entry point.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
fn collab_search_body<S: Search, const C: u32, const TILE: usize, const GRAIN: usize, const TILED: bool>(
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
    tile: &mut [S::Elem; TILE],
    grain_rows: &mut [f32; GRAIN],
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
    spatial_radius: u32,
    walk: u32,
    centre: u32,
    batched: u32,
    grain_matching: u32,
) {
    let thread_id = local_id.x;
    let group = thread_id / GROUP_LANES;
    let sub = thread_id % GROUP_LANES;
    let base = group_base(subgroup_lane);
    let lanes = BASELINE_GROUPS * GROUP_LANES;

    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let grain_on = (C == 1) & (grain_matching != 0);
    let shape = SearchShape {
        width,
        height,
        spatial_radius,
        walk,
        centre,
        batched: batched != 0,
        grain_matching: grain_on,
    };

    let ref_x_index = group_id.x * BASELINE_GROUPS + group;
    let live = ref_x_index < refs_x;
    let last_ref_x = refs_x - 1;
    let ref_x_clamped = ref_x_index.min(last_ref_x);

    let ref_x_raw = ref_x_clamped * STEP;
    let ref_y_raw = group_id.y * STEP;
    let ref_x = ref_x_raw.min(max_x);
    let ref_y = ref_y_raw.min(max_y);

    let first_ref_x_raw = group_id.x * BASELINE_GROUPS * STEP;
    let first_ref_x = first_ref_x_raw.min(max_x);
    let radius_i32 = spatial_radius as i32;
    let tile_x0 = clamp_top_left(first_ref_x as i32 - radius_i32, max_x);
    let tile_y0 = clamp_top_left(ref_y as i32 - radius_i32, max_y);

    if TILED {
        let tile_w = tile_width(BASELINE_GROUPS, spatial_radius);
        let tile_h = tile_height(spatial_radius);
        load_centre_tile::<S, C, TILE>(
            ring,
            search_ring,
            tile,
            tile_x0,
            tile_y0,
            push.centre_slot,
            tile_w,
            tile_h,
            width,
            height,
            thread_id,
            lanes,
        );
        sync_cube();
    }

    let current = load_reference_column::<C>(ring, ref_x, ref_y, push.centre_slot, sub, width, height);
    let scale = channel_scale(C);
    let grain_unit = grain_share_unit(scale);
    let grain_zero = lag_zero_share(grain_autocov, grain_unit, grain_on);

    let cursor = SearchCursor {
        rx: ref_x,
        ry: ref_y,
        tile_x0,
        tile_y0,
        centre_slot: push.centre_slot,
        sub,
        base,
        scale,
        grain_unit,
        grain_zero,
        local_id: thread_id,
    };

    let motion = MotionGrid {
        radius,
        mv_stride,
        conf_stride,
        blk_step,
        blksize,
        blocks_x,
        blocks_y,
    };

    let mut member_pos = [0_u32; 8];
    let group_word = search_group::<S, C, BASELINE_GROUPS, TILE, GRAIN, TILED>(
        ring,
        search_ring,
        tile,
        grain_rows,
        mv_field,
        confidence,
        neighbour_slots,
        &current,
        grain_autocov,
        &cursor,
        push.c_min,
        grid_frames,
        motion,
        shape,
        &mut member_pos,
    );

    let ref_idx = group_id.y * refs_x + ref_x_clamped;
    let first_word = ref_idx * MEMBER_WORDS;

    if live {
        unroll!(M in 0..8 => {
            if sub == M {
                write_unchecked(members, first_word + M, member_pos[M as usize]);
            }
        });

        if sub == 0 {
            write_unchecked(members, first_word + MAX_K, group_word);
        }
    }
}

/// Emits one 64-thread f32 `collab_search` compute entry point.
macro_rules! f32_search_entry {
    ($name:ident, $channels:literal, $tile:expr, $grain:expr, $tiled:literal) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(64)))]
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
            #[spirv(workgroup)] tile: &mut [f32; $tile],
            #[spirv(workgroup)] grain_rows: &mut [f32; $grain],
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
            #[spirv(spec_constant(id = 12, default = 0))] walk: u32,
            #[spirv(spec_constant(id = 13, default = 0))] centre: u32,
            #[spirv(spec_constant(id = 14, default = 0))] batched: u32,
            #[spirv(spec_constant(id = 15, default = 0))] grain_matching: u32,
        ) {
            collab_search_body::<F32Search, $channels, { $tile }, { $grain }, $tiled>(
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
                tile,
                grain_rows,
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
                spatial_radius,
                walk,
                centre,
                batched,
                grain_matching,
            );
        }
    };
}

/// Emits one 64-thread f16 `collab_search` compute entry point.
macro_rules! f16_search_entry {
    ($name:ident, $search:ty, $elem:ty, $channels:literal, $tile:expr, $grain:expr, $tiled:literal) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(64)))]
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
            #[spirv(workgroup)] tile: &mut [$elem; $tile],
            #[spirv(workgroup)] grain_rows: &mut [f32; $grain],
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
            #[spirv(spec_constant(id = 12, default = 0))] walk: u32,
            #[spirv(spec_constant(id = 13, default = 0))] centre: u32,
            #[spirv(spec_constant(id = 14, default = 0))] batched: u32,
            #[spirv(spec_constant(id = 15, default = 0))] grain_matching: u32,
        ) {
            collab_search_body::<$search, $channels, { $tile }, { $grain }, $tiled>(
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
                tile,
                grain_rows,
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
                spatial_radius,
                walk,
                centre,
                batched,
                grain_matching,
            );
        }
    };
}

f32_search_entry!(collab_search_c2_f32, 2, 1, 1, false);
f32_search_entry!(collab_search_c1_f32_r9, 1, 1, grain_rows_words(9) as usize, false);
f32_search_entry!(
    collab_search_c1_f32_r16,
    1,
    1,
    grain_rows_words(16) as usize,
    false
);
f32_search_entry!(
    collab_search_tiled_c1_f32_r9,
    1,
    tile_words(BASELINE_GROUPS, 9, 1) as usize,
    1,
    true
);
f32_search_entry!(
    collab_search_tiled_c1_f32_r16,
    1,
    tile_words(BASELINE_GROUPS, 16, 1) as usize,
    1,
    true
);
f32_search_entry!(
    collab_search_tiled_c2_f32_r9,
    2,
    tile_words(BASELINE_GROUPS, 9, 2) as usize,
    1,
    true
);
f32_search_entry!(
    collab_search_tiled_c2_f32_r16,
    2,
    tile_words(BASELINE_GROUPS, 16, 2) as usize,
    1,
    true
);

f16_search_entry!(collab_search_c2_f16, F16ChromaSearch, u32, 2, 1, 1, false);
f16_search_entry!(
    collab_search_c1_f16_r9,
    F16LumaSearch,
    f16,
    1,
    1,
    grain_rows_words(9) as usize,
    false
);
f16_search_entry!(
    collab_search_c1_f16_r16,
    F16LumaSearch,
    f16,
    1,
    1,
    grain_rows_words(16) as usize,
    false
);
f16_search_entry!(
    collab_search_tiled_c1_f16_r9,
    F16LumaSearch,
    f16,
    1,
    tile_words(BASELINE_GROUPS, 9, 1) as usize,
    1,
    true
);
f16_search_entry!(
    collab_search_tiled_c1_f16_r16,
    F16LumaSearch,
    f16,
    1,
    tile_words(BASELINE_GROUPS, 16, 1) as usize,
    1,
    true
);
f16_search_entry!(
    collab_search_tiled_c2_f16_r9,
    F16ChromaSearch,
    u32,
    2,
    tile_words(BASELINE_GROUPS, 9, 1) as usize,
    1,
    true
);
f16_search_entry!(
    collab_search_tiled_c2_f16_r16,
    F16ChromaSearch,
    u32,
    2,
    tile_words(BASELINE_GROUPS, 16, 1) as usize,
    1,
    true
);

/// Shared body for every 1D column-partial sharing `collab_search` entry point.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
fn collab_search_strip_body<S: Search, const C: u32>(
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
    quad_buf: &mut [f32; STRIP_QUAD_BUF_FLOATS],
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
    spatial_radius: u32,
    walk: u32,
    grain_matching: u32,
) {
    let thread_id = local_id.x;
    let group = thread_id / GROUP_LANES;
    let sub = thread_id % GROUP_LANES;
    let base = group_base(subgroup_lane);

    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let grain_on = (C == 1) & (grain_matching != 0);
    let shape = SearchShape {
        width,
        height,
        spatial_radius,
        walk,
        centre: CENTRE_GLOBAL,
        batched: false,
        grain_matching: grain_on,
    };

    let ref_x_index = group_id.x * BASELINE_GROUPS + group;
    let live = ref_x_index < refs_x;
    let last_ref_x = refs_x - 1;
    let ref_x_clamped = ref_x_index.min(last_ref_x);

    let ref_x_raw = ref_x_clamped * STEP;
    let ref_y_raw = group_id.y * STEP;
    let ref_x = ref_x_raw.min(max_x);
    let ref_y = ref_y_raw.min(max_y);

    let scale = channel_scale(C);
    let grain_unit = grain_share_unit(scale);
    let grain_zero = lag_zero_share(grain_autocov, grain_unit, grain_on);

    let cursor = SearchCursor {
        rx: ref_x,
        ry: ref_y,
        tile_x0: 0,
        tile_y0: 0,
        centre_slot: push.centre_slot,
        sub,
        base,
        scale,
        grain_unit,
        grain_zero,
        local_id: thread_id,
    };

    let motion = MotionGrid {
        radius,
        mv_stride,
        conf_stride,
        blk_step,
        blksize,
        blocks_x,
        blocks_y,
    };

    let interior = is_interior_strip(group_id.x, spatial_radius, width);
    let mut best_d = UNFILLED_DISTANCE;
    let mut best_pos = 0_u32;
    let n_live: u32;
    let current: [f32; 16];

    if interior {
        let x0 = group_id.x * BASELINE_GROUPS * STEP;
        n_live = strip_shared_centre_search::<S, C>(
            ring,
            search_ring,
            quad_buf,
            grain_autocov,
            x0,
            group,
            &cursor,
            &mut best_d,
            &mut best_pos,
            shape,
        );
        current = load_reference_column::<C>(ring, ref_x, ref_y, push.centre_slot, sub, width, height);
    } else {
        current = load_reference_column::<C>(ring, ref_x, ref_y, push.centre_slot, sub, width, height);
        let dummy_tile = [S::Elem::default(); 1];
        let mut dummy_grain = [0.0_f32; 1];
        let edge_shape = SearchShape {
            walk: WALK_UNIFORM,
            centre: CENTRE_GLOBAL,
            batched: false,
            ..shape
        };
        n_live = centre_search::<S, C, BASELINE_GROUPS, 1, 1, false>(
            ring,
            search_ring,
            &dummy_tile,
            &mut dummy_grain,
            &current,
            grain_autocov,
            &cursor,
            &mut best_d,
            &mut best_pos,
            edge_shape,
        );
    }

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

    let ref_idx = group_id.y * refs_x + ref_x_clamped;
    let first_word = ref_idx * MEMBER_WORDS;

    if live {
        unroll!(M in 0..8 => {
            if sub == M {
                write_unchecked(members, first_word + M, member_pos[M as usize]);
            }
        });

        if sub == 0 {
            write_unchecked(members, first_word + MAX_K, group_word);
        }
    }
}

/// Emits one 64-thread f32 strip-shared `collab_search` compute entry point.
macro_rules! f32_strip_search_entry {
    ($name:ident, $channels:literal) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(64)))]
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
            #[spirv(workgroup)] quad_buf: &mut [f32; STRIP_QUAD_BUF_FLOATS],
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
            #[spirv(spec_constant(id = 12, default = 0))] walk: u32,
            #[spirv(spec_constant(id = 15, default = 0))] grain_matching: u32,
        ) {
            collab_search_strip_body::<F32Search, $channels>(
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
                quad_buf,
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
                spatial_radius,
                walk,
                grain_matching,
            );
        }
    };
}

/// Emits one 64-thread f16 strip-shared `collab_search` compute entry point.
macro_rules! f16_strip_search_entry {
    ($name:ident, $search:ty, $elem:ty, $channels:literal) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads(64)))]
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
            #[spirv(workgroup)] quad_buf: &mut [f32; STRIP_QUAD_BUF_FLOATS],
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
            #[spirv(spec_constant(id = 12, default = 0))] walk: u32,
            #[spirv(spec_constant(id = 15, default = 0))] grain_matching: u32,
        ) {
            collab_search_strip_body::<$search, $channels>(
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
                quad_buf,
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
                spatial_radius,
                walk,
                grain_matching,
            );
        }
    };
}

f32_strip_search_entry!(collab_search_strip_c1_f32, 1);
f32_strip_search_entry!(collab_search_strip_c2_f32, 2);
f16_strip_search_entry!(collab_search_strip_c1_f16, F16LumaSearch, f16, 1);
f16_strip_search_entry!(collab_search_strip_c2_f16, F16ChromaSearch, u32, 2);

/// Shared body for every offset-major 7x7 sliding-box `collab_search` entry point.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
fn collab_search_box_body<S: BoxSearch, const C: u32, const REF_TILE: usize>(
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

    let k_use = if interior {
        let x0 = bx * BOX_REFS_SIDE * STEP;
        let y0 = by * BOX_REFS_SIDE * STEP;
        sliding_box_interior_centre::<S, C, REF_TILE>(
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

/// Emits one 64-thread f32 sliding-box `collab_search` compute entry point.
macro_rules! f32_box_search_entry {
    ($name:ident, $channels:literal, $ref_tile:expr) => {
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
            #[spirv(workgroup)] ref_tile: &mut [f32; $ref_tile],
            #[spirv(workgroup)] sub_buf: &mut [f32; BOX_SUB_BUF_FLOATS],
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
            collab_search_box_body::<F32Search, $channels, { $ref_tile }>(
                local_id,
                group_id,
                ring,
                ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                ref_tile,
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

/// Emits one 64-thread f16 sliding-box `collab_search` compute entry point.
macro_rules! f16_box_search_entry {
    ($name:ident, $search:ty, $elem:ty, $channels:literal, $ref_tile:expr) => {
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
            #[spirv(workgroup)] ref_tile: &mut [$elem; $ref_tile],
            #[spirv(workgroup)] sub_buf: &mut [f32; BOX_SUB_BUF_FLOATS],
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
            collab_search_box_body::<$search, $channels, { $ref_tile }>(
                local_id,
                group_id,
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                ref_tile,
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

f32_box_search_entry!(collab_search_box_c1_f32, 1, box_ref_tile_elems(1));
f32_box_search_entry!(collab_search_box_c2_f32, 2, box_ref_tile_elems(2));
f16_box_search_entry!(
    collab_search_box_c1_f16,
    F16LumaSearch,
    f16,
    1,
    box_ref_tile_elems(1)
);
f16_box_search_entry!(
    collab_search_box_c2_f16,
    F16ChromaSearch,
    u32,
    2,
    box_ref_tile_elems(1)
);
