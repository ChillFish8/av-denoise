use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::distance::{F16ChromaSearch, F16LumaSearch, F32Search};
use super::sliding_box_exchange::{
    ROW_EXCHANGE_GENERIC_2ROW,
    ROW_EXCHANGE_WAVE32_2ROW,
    ROW_EXCHANGE_WAVE64_SINGLE_WAVE,
};
use super::sliding_box_tiled::{
    collab_search_box_tiled_body,
    BOX_GRAIN_TILE_WORDS,
    BOX_TILED_BATCH,
    BOX_TILED_MAX_RADIUS,
};
use super::split_search::SearchPush;
use super::STEP;

/// Reference patches per 128-thread workgroup along the horizontal axis.
const BOX_WIDE_REFS_X: u32 = 15;

/// Reference patches per 128-thread workgroup along the vertical axis.
const BOX_WIDE_REFS_Y: u32 = 7;

/// Sub-blocks per 128-thread workgroup along the horizontal axis.
const BOX_WIDE_SUB_X: u32 = BOX_WIDE_REFS_X + 1;

/// Threads per 128-thread wide sliding-box workgroup.
const BOX_WIDE_THREADS: u32 = BOX_WIDE_SUB_X * (BOX_WIDE_REFS_Y + 1);

/// Padded row stride in pixels of the 128-thread candidate tile.
const BOX_WIDE_CAND_STRIDE: u32 = 84;

/// Height in pixels of the candidate tile at [BOX_TILED_MAX_RADIUS].
const BOX_WIDE_CAND_HEIGHT: u32 = (BOX_WIDE_REFS_Y + 1) * STEP + 2 * BOX_TILED_MAX_RADIUS;

/// Elements in the 128-thread candidate tile for `pixel_elems` elements per pixel.
const fn box_wide_cand_elems(pixel_elems: u32) -> usize {
    (BOX_WIDE_CAND_STRIDE * BOX_WIDE_CAND_HEIGHT * pixel_elems) as usize
}

/// Double-buffered 2-row 4-offset horizontal-pair SSD floats for generic 7-row `sub_buf`.
const BOX_WIDE_SUB_BUF_FLOATS: usize = (2 * 2 * BOX_TILED_BATCH * BOX_WIDE_REFS_Y * BOX_WIDE_SUB_X) as usize;

/// Double-buffered 2-row 4-offset horizontal-pair SSD floats for Wave32 3-seam `sub_buf`.
const BOX_WIDE_W32_SUB_BUF_FLOATS: usize = (2 * 2 * BOX_TILED_BATCH * 3 * BOX_WIDE_SUB_X) as usize;

/// Reference patches per 64-thread Wave64 single-wave workgroup along the horizontal axis.
const BOX_W64_REFS_X: u32 = 7;

/// Sub-blocks per 64-thread Wave64 single-wave workgroup along the horizontal axis.
const BOX_W64_SUB_X: u32 = BOX_W64_REFS_X + 1;

/// Threads per 64-thread Wave64 single-wave sliding-box workgroup.
const BOX_W64_THREADS: u32 = BOX_W64_SUB_X * (BOX_WIDE_REFS_Y + 1);

/// Padded row stride in pixels of the 64-thread candidate tile (`32 + 2*9 = 50`, padded to 52).
const BOX_W64_CAND_STRIDE: u32 = 52;

/// Elements in the 64-thread candidate tile for `pixel_elems` elements per pixel.
const fn box_w64_cand_elems(pixel_elems: u32) -> usize {
    (BOX_W64_CAND_STRIDE * BOX_WIDE_CAND_HEIGHT * pixel_elems) as usize
}

/// Dummy 1-float `sub_buf` for Wave64 single-wave kernels (zero cross-subgroup LDS exchange).
const BOX_W64_SUB_BUF_FLOATS: usize = 1;

/// Packed `u32` (`f16x2`) words in the 128-thread luma candidate tile (`42 * 50 = 2,100`).
const BOX_WIDE_F16_LUMA_WORDS: usize = ((BOX_WIDE_CAND_STRIDE / 2) * BOX_WIDE_CAND_HEIGHT) as usize;

/// Packed `u32` (`f16x2`) words in the 64-thread Wave64 luma candidate tile (`26 * 50 = 1,300`).
const BOX_W64_F16_LUMA_WORDS: usize = ((BOX_W64_CAND_STRIDE / 2) * BOX_WIDE_CAND_HEIGHT) as usize;

/// Dummy 1-float `grain_tile` for chroma kernels (`grain_on` is compile-time false).
const BOX_CHROMA_GRAIN_TILE_WORDS: usize = 1;

const _: () = assert!(
    BOX_WIDE_THREADS == 128
        && BOX_WIDE_CAND_HEIGHT == 50
        && box_wide_cand_elems(1) == 4200
        && BOX_WIDE_F16_LUMA_WORDS == 2100
        && BOX_WIDE_SUB_BUF_FLOATS == 1792
        && BOX_WIDE_W32_SUB_BUF_FLOATS == 768
        && BOX_W64_THREADS == 64
        && box_w64_cand_elems(1) == 2600
        && BOX_W64_F16_LUMA_WORDS == 1300,
    "wide sliding-box constants must match workgroup geometry and 2-row sub_buf sizes"
);

/// Emits one f32 tiled sliding-box `collab_search` compute entry point.
macro_rules! f32_box_tiled_entry {
    (
        $name:ident,
        $channels:literal,
        $threads:literal,
        $refs_x:expr,
        $sub_x:expr,
        $cand_stride:expr,
        $cand_elems:expr,
        $sub_buf:expr,
        $exchange:expr
    ) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads($threads)))]
        pub fn $name(
            #[spirv(local_invocation_id)] local_id: UVec3,
            #[spirv(workgroup_id)] group_id: UVec3,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mv_field: &[i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] confidence: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] neighbour_slots: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] grain_autocov: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] members: &mut [u32],
            #[spirv(workgroup)] cand_tile: &mut [f32; $cand_elems],
            #[spirv(workgroup)] sub_buf: &mut [f32; $sub_buf],
            #[spirv(workgroup)] grain_tile: &mut [f32; BOX_GRAIN_TILE_WORDS],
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
                { $refs_x },
                BOX_WIDE_REFS_Y,
                { $sub_x },
                $threads,
                { $cand_stride },
                { $cand_elems },
                { $sub_buf },
                BOX_GRAIN_TILE_WORDS,
                { $exchange },
            >(
                local_id,
                group_id,
                ring,
                ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                cand_tile,
                sub_buf,
                grain_tile,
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

/// Emits one f16 tiled sliding-box `collab_search` compute entry point.
macro_rules! f16_box_tiled_entry {
    (
        $name:ident,
        $search:ty,
        $elem:ty,
        $tile_elem:ty,
        $channels:literal,
        $threads:literal,
        $refs_x:expr,
        $sub_x:expr,
        $cand_stride:expr,
        $cand_elems:expr,
        $sub_buf:expr,
        $grain_tile:expr,
        $exchange:expr
    ) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads($threads)))]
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
            #[spirv(workgroup)] cand_tile: &mut [$tile_elem; $cand_elems],
            #[spirv(workgroup)] sub_buf: &mut [f32; $sub_buf],
            #[spirv(workgroup)] grain_tile: &mut [f32; $grain_tile],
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
                { $refs_x },
                BOX_WIDE_REFS_Y,
                { $sub_x },
                $threads,
                { $cand_stride },
                { $cand_elems },
                { $sub_buf },
                { $grain_tile },
                { $exchange },
            >(
                local_id,
                group_id,
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                cand_tile,
                sub_buf,
                grain_tile,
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

f32_box_tiled_entry!(
    collab_search_box_wide_c1_f32_r9,
    1,
    128,
    BOX_WIDE_REFS_X,
    BOX_WIDE_SUB_X,
    BOX_WIDE_CAND_STRIDE,
    box_wide_cand_elems(1),
    BOX_WIDE_SUB_BUF_FLOATS,
    ROW_EXCHANGE_GENERIC_2ROW
);
f16_box_tiled_entry!(
    collab_search_box_wide_c1_f16_r9,
    F16LumaSearch,
    f16,
    u32,
    1,
    128,
    BOX_WIDE_REFS_X,
    BOX_WIDE_SUB_X,
    BOX_WIDE_CAND_STRIDE,
    BOX_WIDE_F16_LUMA_WORDS,
    BOX_WIDE_SUB_BUF_FLOATS,
    BOX_GRAIN_TILE_WORDS,
    ROW_EXCHANGE_GENERIC_2ROW
);
f16_box_tiled_entry!(
    collab_search_box_wide_c2_f16_r9,
    F16ChromaSearch,
    u32,
    u32,
    2,
    128,
    BOX_WIDE_REFS_X,
    BOX_WIDE_SUB_X,
    BOX_WIDE_CAND_STRIDE,
    box_wide_cand_elems(1),
    BOX_WIDE_SUB_BUF_FLOATS,
    BOX_CHROMA_GRAIN_TILE_WORDS,
    ROW_EXCHANGE_GENERIC_2ROW
);

f32_box_tiled_entry!(
    collab_search_box_wide_w32_c1_f32_r9,
    1,
    128,
    BOX_WIDE_REFS_X,
    BOX_WIDE_SUB_X,
    BOX_WIDE_CAND_STRIDE,
    box_wide_cand_elems(1),
    BOX_WIDE_W32_SUB_BUF_FLOATS,
    ROW_EXCHANGE_WAVE32_2ROW
);
f16_box_tiled_entry!(
    collab_search_box_wide_w32_c1_f16_r9,
    F16LumaSearch,
    f16,
    u32,
    1,
    128,
    BOX_WIDE_REFS_X,
    BOX_WIDE_SUB_X,
    BOX_WIDE_CAND_STRIDE,
    BOX_WIDE_F16_LUMA_WORDS,
    BOX_WIDE_W32_SUB_BUF_FLOATS,
    BOX_GRAIN_TILE_WORDS,
    ROW_EXCHANGE_WAVE32_2ROW
);
f16_box_tiled_entry!(
    collab_search_box_wide_w32_c2_f16_r9,
    F16ChromaSearch,
    u32,
    u32,
    2,
    128,
    BOX_WIDE_REFS_X,
    BOX_WIDE_SUB_X,
    BOX_WIDE_CAND_STRIDE,
    box_wide_cand_elems(1),
    BOX_WIDE_W32_SUB_BUF_FLOATS,
    BOX_CHROMA_GRAIN_TILE_WORDS,
    ROW_EXCHANGE_WAVE32_2ROW
);

f32_box_tiled_entry!(
    collab_search_box_wide_w64_c1_f32_r9,
    1,
    64,
    BOX_W64_REFS_X,
    BOX_W64_SUB_X,
    BOX_W64_CAND_STRIDE,
    box_w64_cand_elems(1),
    BOX_W64_SUB_BUF_FLOATS,
    ROW_EXCHANGE_WAVE64_SINGLE_WAVE
);
f16_box_tiled_entry!(
    collab_search_box_wide_w64_c1_f16_r9,
    F16LumaSearch,
    f16,
    u32,
    1,
    64,
    BOX_W64_REFS_X,
    BOX_W64_SUB_X,
    BOX_W64_CAND_STRIDE,
    BOX_W64_F16_LUMA_WORDS,
    BOX_W64_SUB_BUF_FLOATS,
    BOX_GRAIN_TILE_WORDS,
    ROW_EXCHANGE_WAVE64_SINGLE_WAVE
);
f16_box_tiled_entry!(
    collab_search_box_wide_w64_c2_f16_r9,
    F16ChromaSearch,
    u32,
    u32,
    2,
    64,
    BOX_W64_REFS_X,
    BOX_W64_SUB_X,
    BOX_W64_CAND_STRIDE,
    box_w64_cand_elems(1),
    BOX_W64_SUB_BUF_FLOATS,
    BOX_CHROMA_GRAIN_TILE_WORDS,
    ROW_EXCHANGE_WAVE64_SINGLE_WAVE
);
