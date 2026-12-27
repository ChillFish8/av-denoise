use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search};
use super::sliding_box_tiled::{BOX_TILED_MAX_RADIUS, collab_search_box_tiled_body};
use super::split_search::SearchPush;
use super::{MAX_K, STEP};

/// Reference patches per 128-thread workgroup along the horizontal axis.
const BOX_WIDE_REFS_X: u32 = 7;

/// Reference patches per 128-thread workgroup along the vertical axis.
const BOX_WIDE_REFS_Y: u32 = 8;

/// Sub-blocks per 128-thread workgroup along the horizontal axis.
const BOX_WIDE_SUB_X: u32 = BOX_WIDE_REFS_X + 1;

/// Threads per 128-thread wide sliding-box workgroup.
const BOX_WIDE_THREADS: u32 = BOX_WIDE_SUB_X * 2 * BOX_WIDE_REFS_Y;

/// Padded row stride in pixels of the 128-thread candidate tile.
const BOX_WIDE_CAND_STRIDE: u32 = 52;

/// Height in pixels of the 128-thread candidate tile at [BOX_TILED_MAX_RADIUS].
const BOX_WIDE_CAND_HEIGHT: u32 = (BOX_WIDE_REFS_Y + 1) * STEP + 2 * BOX_TILED_MAX_RADIUS;

/// Elements in the 128-thread candidate tile for `pixel_elems` elements per pixel.
const fn box_wide_cand_elems(pixel_elems: u32) -> usize {
    (BOX_WIDE_CAND_STRIDE * BOX_WIDE_CAND_HEIGHT * pixel_elems) as usize
}

/// Centre candidates staged before the ordinary eight-lane group finisher.
const BOX_WIDE_CENTRE_WORDS: usize = (BOX_WIDE_REFS_X * BOX_WIDE_REFS_Y * MAX_K) as usize;

const _: () = assert!(
    BOX_WIDE_THREADS == 128 && BOX_WIDE_CAND_HEIGHT == 54 && box_wide_cand_elems(1) == 2808,
    "128-thread wide search assumes 7x8 refs and a 52x54 candidate tile"
);

/// Emits one 128-thread f32 wide sliding-box `collab_search` compute entry point.
macro_rules! f32_box_wide_entry {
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
            #[spirv(workgroup)] centre_members: &mut [u32; BOX_WIDE_CENTRE_WORDS],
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
                BOX_WIDE_REFS_X,
                BOX_WIDE_REFS_Y,
                BOX_WIDE_SUB_X,
                BOX_WIDE_THREADS,
                BOX_WIDE_CAND_STRIDE,
                { $cand_elems },
                BOX_WIDE_CENTRE_WORDS,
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

/// Emits one 128-thread f16 wide sliding-box `collab_search` compute entry point.
macro_rules! f16_box_wide_entry {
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
            #[spirv(workgroup)] centre_members: &mut [u32; BOX_WIDE_CENTRE_WORDS],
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
                BOX_WIDE_REFS_X,
                BOX_WIDE_REFS_Y,
                BOX_WIDE_SUB_X,
                BOX_WIDE_THREADS,
                BOX_WIDE_CAND_STRIDE,
                { $cand_elems },
                BOX_WIDE_CENTRE_WORDS,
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

f32_box_wide_entry!(collab_search_box_wide_c1_f32_r9, 1, box_wide_cand_elems(1));
f16_box_wide_entry!(
    collab_search_box_wide_c1_f16_r9,
    F16LumaSearch,
    f16,
    1,
    box_wide_cand_elems(1)
);
f16_box_wide_entry!(
    collab_search_box_wide_c2_f16_r9,
    F16ChromaSearch,
    u32,
    2,
    box_wide_cand_elems(1)
);
