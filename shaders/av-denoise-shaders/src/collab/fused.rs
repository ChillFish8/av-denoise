use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::centre::{SearchCursor, SearchShape, tile_height, tile_width};
use super::colour::patch_colour;
use super::distance::{F16Search, F32Search, Search};
use super::filter::{FilterBuffers, FilterConfig, FilterGroupInfo, column_sum_of, filter_group};
use super::grain_distance::{grain_share_unit, lag_zero_share};
use super::group::clamp_top_left;
use super::motion_members::MotionGrid;
use super::plane_ops::group_base;
use super::search::{load_reference_column, search_group};
use super::tile::load_centre_tile;
use super::{
    GROUP_LANES,
    GROUP_SIZE_MASK,
    GROUP_USES_GRID,
    MAX_K,
    PATCH_SIZE,
    STEP,
    TRANSPOSE_REGION_FLOATS,
    channel_scale,
    grain_rows_words,
    tile_words,
};
use crate::helpers::sync_cube;
use crate::noise::colour_fit::ColourTableDivisors;
use crate::sized::sized_entries;

/// Push constants for every `collab_fused` entry point.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FusedPush {
    /// Ring slot holding the centre frame.
    pub centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    pub c_min: f32,
    /// Hard threshold in standard deviations.
    pub lambda_ht: f32,
    /// Fixed-point scale of `accum`.
    pub accum_scale: f32,
    /// Factor from a normalised sample to the 8-bit colour table scale.
    pub colour_scale: f32,
    /// Non-zero when chroma colour gains apply.
    pub colour_on: u32,
    /// Pooled threshold scale relative to `lambda_ht`.
    pub pool_ratio: f32,
}

/// The transpose region floats for `groups` 8-lane groups.
const fn transpose_floats(groups: u32) -> usize {
    (groups * TRANSPOSE_REGION_FLOATS) as usize
}

/// Shared body for every `collab_fused` entry point.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
fn collab_fused_body<
    S: Search,
    const GROUPS: u32,
    const CHANNELS: u32,
    const TRANSPOSE: usize,
    const TILE: usize,
    const GRAIN: usize,
    const TILED: bool,
>(
    local_id: UVec3,
    workgroup_id: UVec3,
    subgroup_lane: u32,
    ring: &[f32],
    search_ring: &[S::Elem],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    noise: &[f32],
    colour_gains: &[f32],
    colour_means: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    grain_autocov: &[f32],
    accum: &mut [i32],
    wsum: &mut [i32],
    group_weight: &mut [f32],
    transpose_buf: &mut [f32; TRANSPOSE],
    tile: &mut [S::Elem; TILE],
    grain_rows: &mut [f32; GRAIN],
    push: &FusedPush,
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
    pooled: u32,
    tau_bits: u32,
    span_1_bits: u32,
    span_2_bits: u32,
    span_3_bits: u32,
    span_4_bits: u32,
    span_5_bits: u32,
) {
    let thread_id = local_id.x;
    let group = thread_id / GROUP_LANES;
    let sub = thread_id % GROUP_LANES;
    let base = group_base(subgroup_lane);
    let lanes = GROUPS * GROUP_LANES;

    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;
    let grain_on = (CHANNELS == 1) & (grain_matching != 0);
    let shape = SearchShape {
        width,
        height,
        spatial_radius,
        walk,
        centre,
        batched: batched != 0,
        grain_matching: grain_on,
    };

    let ref_x_index = workgroup_id.x * GROUPS + group;
    let live = ref_x_index < refs_x;
    let last_ref_x = refs_x - 1;
    let ref_x_clamped = ref_x_index.min(last_ref_x);

    let ref_x_raw = ref_x_clamped * STEP;
    let ref_y_raw = workgroup_id.y * STEP;
    let ref_x = ref_x_raw.min(max_x);
    let ref_y = ref_y_raw.min(max_y);

    let first_ref_x_raw = workgroup_id.x * GROUPS * STEP;
    let first_ref_x = first_ref_x_raw.min(max_x);
    let radius_i32 = spatial_radius as i32;
    let tile_x0 = clamp_top_left(first_ref_x as i32 - radius_i32, max_x);
    let tile_y0 = clamp_top_left(ref_y as i32 - radius_i32, max_y);

    if TILED {
        let tile_w = tile_width(GROUPS, spatial_radius);
        let tile_h = tile_height(spatial_radius);
        load_centre_tile::<S, CHANNELS, TILE>(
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

    let current = load_reference_column::<CHANNELS>(ring, ref_x, ref_y, push.centre_slot, sub, width, height);
    let scale = channel_scale(CHANNELS);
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
    let group_word = search_group::<S, CHANNELS, GROUPS, TILE, GRAIN, TILED>(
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

    let ref_idx = workgroup_id.y * refs_x + ref_x_clamped;
    let stored_k_use = group_word & GROUP_SIZE_MASK;
    let k_use = stored_k_use.min(MAX_K);
    let use_grid = (group_word & GROUP_USES_GRID) != 0;

    let column_first = column_sum_of::<0, CHANNELS>(&current);
    let column_second = column_sum_of::<1, CHANNELS>(&current);
    let colour = patch_colour(ref_x, ref_y, push.colour_scale, push.colour_on, width);

    let span_bits = [span_1_bits, span_2_bits, span_3_bits, span_4_bits, span_5_bits];
    let colour_divisors = ColourTableDivisors::from_bits(tau_bits, span_bits);

    let mut buffers = FilterBuffers {
        ring,
        neighbour_slots,
        noise,
        colour_gains,
        colour_means,
        noise_map,
        dct_profile,
        kaiser,
        accum,
        wsum,
        group_weight,
    };
    let info = FilterGroupInfo {
        k_use,
        use_grid,
        column_first,
        column_second,
        colour,
        ref_x,
        ref_y,
        ref_idx,
        live,
        sub,
        group,
    };
    let config = FilterConfig {
        centre_slot: push.centre_slot,
        lambda_ht: push.lambda_ht,
        accum_scale: push.accum_scale,
        pool_ratio: push.pool_ratio,
        grid_frames,
        width,
        height,
        pooled,
        colour_divisors,
    };

    filter_group::<CHANNELS, TRANSPOSE>(&mut buffers, transpose_buf, &member_pos, info, config);
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
fn collab_fused<
    const GROUPS: u32,
    const CHANNELS: u32,
    const TRANSPOSE: usize,
    const TILE: usize,
    const GRAIN: usize,
    const TILED: bool,
>(
    local_id: UVec3,
    workgroup_id: UVec3,
    subgroup_lane: u32,
    ring: &[f32],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    noise: &[f32],
    colour_gains: &[f32],
    colour_means: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    grain_autocov: &[f32],
    accum: &mut [i32],
    wsum: &mut [i32],
    group_weight: &mut [f32],
    transpose_buf: &mut [f32; TRANSPOSE],
    tile: &mut [f32; TILE],
    grain_rows: &mut [f32; GRAIN],
    push: &FusedPush,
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
    pooled: u32,
    tau_bits: u32,
    span_1_bits: u32,
    span_2_bits: u32,
    span_3_bits: u32,
    span_4_bits: u32,
    span_5_bits: u32,
) {
    collab_fused_body::<F32Search, GROUPS, CHANNELS, TRANSPOSE, TILE, GRAIN, TILED>(
        local_id,
        workgroup_id,
        subgroup_lane,
        ring,
        ring,
        mv_field,
        confidence,
        neighbour_slots,
        noise,
        colour_gains,
        colour_means,
        noise_map,
        dct_profile,
        kaiser,
        grain_autocov,
        accum,
        wsum,
        group_weight,
        transpose_buf,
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
        pooled,
        tau_bits,
        span_1_bits,
        span_2_bits,
        span_3_bits,
        span_4_bits,
        span_5_bits,
    );
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a spirv builtin, binding, spec constant or push constant"
)]
fn collab_fused_f16<
    const GROUPS: u32,
    const CHANNELS: u32,
    const TRANSPOSE: usize,
    const TILE: usize,
    const GRAIN: usize,
    const TILED: bool,
>(
    local_id: UVec3,
    workgroup_id: UVec3,
    subgroup_lane: u32,
    ring: &[f32],
    search_ring: &[f16],
    mv_field: &[i32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    noise: &[f32],
    colour_gains: &[f32],
    colour_means: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    grain_autocov: &[f32],
    accum: &mut [i32],
    wsum: &mut [i32],
    group_weight: &mut [f32],
    transpose_buf: &mut [f32; TRANSPOSE],
    tile: &mut [f16; TILE],
    grain_rows: &mut [f32; GRAIN],
    push: &FusedPush,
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
    pooled: u32,
    tau_bits: u32,
    span_1_bits: u32,
    span_2_bits: u32,
    span_3_bits: u32,
    span_4_bits: u32,
    span_5_bits: u32,
) {
    collab_fused_body::<F16Search, GROUPS, CHANNELS, TRANSPOSE, TILE, GRAIN, TILED>(
        local_id,
        workgroup_id,
        subgroup_lane,
        ring,
        search_ring,
        mv_field,
        confidence,
        neighbour_slots,
        noise,
        colour_gains,
        colour_means,
        noise_map,
        dct_profile,
        kaiser,
        grain_autocov,
        accum,
        wsum,
        group_weight,
        transpose_buf,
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
        pooled,
        tau_bits,
        span_1_bits,
        span_2_bits,
        span_3_bits,
        span_4_bits,
        span_5_bits,
    );
}

/// Emits one f32 `collab_fused` compute entry point via `sized_entries!`.
macro_rules! f32_fused_entry {
    ($suffix:ident, $threads:literal, $groups:literal, $channels:literal, $transpose:ident, $tile:ident, $grain:ident, $tiled:literal) => {
        sized_entries!(
            #[cfg(feature = "collab-fused-f32")]
            #[expect(
                clippy::too_many_arguments,
                reason = "spirv compute entry declares all bindings, builtins and spec constants"
            )]
            collab_fused(
                #[spirv(local_invocation_id)] local_id: UVec3,
                #[spirv(workgroup_id)] workgroup_id: UVec3,
                #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
                #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] mv_field: &[i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] confidence: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] neighbour_slots: &[u32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] noise: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] colour_gains: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] colour_means: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] noise_map: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] dct_profile: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] kaiser: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] grain_autocov: &[f32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] accum: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] wsum: &mut [i32],
                #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] group_weight: &mut [f32],
                #[spirv(workgroup)] transpose_buf: &mut [f32; $transpose],
                #[spirv(workgroup)] tile: &mut [f32; $tile],
                #[spirv(workgroup)] grain_rows: &mut [f32; $grain],
                #[spirv(push_constant)] push: &FusedPush,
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
                #[spirv(spec_constant(id = 16, default = 0))] pooled: u32,
                #[spirv(spec_constant(id = 17, default = 0))] tau_bits: u32,
                #[spirv(spec_constant(id = 18, default = 0))] span_1_bits: u32,
                #[spirv(spec_constant(id = 19, default = 0))] span_2_bits: u32,
                #[spirv(spec_constant(id = 20, default = 0))] span_3_bits: u32,
                #[spirv(spec_constant(id = 21, default = 0))] span_4_bits: u32,
                #[spirv(spec_constant(id = 22, default = 0))] span_5_bits: u32,
            ),
            [($suffix, $threads, $groups, $channels, $transpose, $tile, $grain, $tiled)],
        );
    };
}

/// Emits one f16 `collab_fused` compute entry point.
macro_rules! f16_fused_entry {
    ($name:ident, $threads:literal, $groups:literal, $channels:literal, $transpose:ident, $tile:ident, $grain:ident, $tiled:literal) => {
        #[cfg(feature = "collab-fused-f16")]
        #[expect(
            clippy::too_many_arguments,
            reason = "spirv compute entry declares all bindings, builtins and spec constants"
        )]
        #[spirv(compute(threads($threads)))]
        pub fn $name(
            #[spirv(local_invocation_id)] local_id: UVec3,
            #[spirv(workgroup_id)] workgroup_id: UVec3,
            #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
            #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] search_ring: &[f16],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mv_field: &[i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] confidence: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] neighbour_slots: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] noise: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] colour_gains: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] colour_means: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] noise_map: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] dct_profile: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] kaiser: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] grain_autocov: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 12)] accum: &mut [i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 13)] wsum: &mut [i32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 14)] group_weight: &mut [f32],
            #[spirv(workgroup)] transpose_buf: &mut [f32; $transpose],
            #[spirv(workgroup)] tile: &mut [f16; $tile],
            #[spirv(workgroup)] grain_rows: &mut [f32; $grain],
            #[spirv(push_constant)] push: &FusedPush,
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
            #[spirv(spec_constant(id = 16, default = 0))] pooled: u32,
            #[spirv(spec_constant(id = 17, default = 0))] tau_bits: u32,
            #[spirv(spec_constant(id = 18, default = 0))] span_1_bits: u32,
            #[spirv(spec_constant(id = 19, default = 0))] span_2_bits: u32,
            #[spirv(spec_constant(id = 20, default = 0))] span_3_bits: u32,
            #[spirv(spec_constant(id = 21, default = 0))] span_4_bits: u32,
            #[spirv(spec_constant(id = 22, default = 0))] span_5_bits: u32,
        ) {
            collab_fused_f16::<$groups, $channels, $transpose, $tile, $grain, $tiled>(
                local_id,
                workgroup_id,
                subgroup_lane,
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                noise,
                colour_gains,
                colour_means,
                noise_map,
                dct_profile,
                kaiser,
                grain_autocov,
                accum,
                wsum,
                group_weight,
                transpose_buf,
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
                pooled,
                tau_bits,
                span_1_bits,
                span_2_bits,
                span_3_bits,
                span_4_bits,
                span_5_bits,
            );
        }
    };
}

const ONE: usize = 1;
const TRANSPOSE_4: usize = transpose_floats(4);
const TRANSPOSE_8: usize = transpose_floats(8);
const TRANSPOSE_16: usize = transpose_floats(16);

const GRAIN_R9: usize = grain_rows_words(9) as usize;
const GRAIN_R16: usize = grain_rows_words(16) as usize;

const TILE_G4_C1_R9: usize = tile_words(4, 9, 1) as usize;
const TILE_G4_C1_R16: usize = tile_words(4, 16, 1) as usize;
const TILE_G4_C2_R9: usize = tile_words(4, 9, 2) as usize;
const TILE_G4_C2_R16: usize = tile_words(4, 16, 2) as usize;

const TILE_G8_C1_R9: usize = tile_words(8, 9, 1) as usize;
const TILE_G8_C1_R16: usize = tile_words(8, 16, 1) as usize;
const TILE_G8_C2_R9: usize = tile_words(8, 9, 2) as usize;
const TILE_G8_C2_R16: usize = tile_words(8, 16, 2) as usize;

const TILE_G16_C1_R9: usize = tile_words(16, 9, 1) as usize;
const TILE_G16_C1_R16: usize = tile_words(16, 16, 1) as usize;
const TILE_G16_C2_R9: usize = tile_words(16, 9, 2) as usize;
const TILE_G16_C2_R16: usize = tile_words(16, 16, 2) as usize;

// Non-tiled luma f32 (6)
f32_fused_entry!(g4_c1_f32_r9, 32, 4, 1, TRANSPOSE_4, ONE, GRAIN_R9, false);
f32_fused_entry!(g4_c1_f32_r16, 32, 4, 1, TRANSPOSE_4, ONE, GRAIN_R16, false);
f32_fused_entry!(g8_c1_f32_r9, 64, 8, 1, TRANSPOSE_8, ONE, GRAIN_R9, false);
f32_fused_entry!(g8_c1_f32_r16, 64, 8, 1, TRANSPOSE_8, ONE, GRAIN_R16, false);
f32_fused_entry!(g16_c1_f32_r9, 128, 16, 1, TRANSPOSE_16, ONE, GRAIN_R9, false);
f32_fused_entry!(g16_c1_f32_r16, 128, 16, 1, TRANSPOSE_16, ONE, GRAIN_R16, false);

// Non-tiled chroma f32 (3)
f32_fused_entry!(g4_c2_f32, 32, 4, 2, TRANSPOSE_4, ONE, ONE, false);
f32_fused_entry!(g8_c2_f32, 64, 8, 2, TRANSPOSE_8, ONE, ONE, false);
f32_fused_entry!(g16_c2_f32, 128, 16, 2, TRANSPOSE_16, ONE, ONE, false);

// Tiled f32 (11; g16_c2_f32_r16 is omitted because it exceeds 32 KB LDS)
f32_fused_entry!(
    tiled_g4_c1_f32_r9,
    32,
    4,
    1,
    TRANSPOSE_4,
    TILE_G4_C1_R9,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g4_c1_f32_r16,
    32,
    4,
    1,
    TRANSPOSE_4,
    TILE_G4_C1_R16,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g4_c2_f32_r9,
    32,
    4,
    2,
    TRANSPOSE_4,
    TILE_G4_C2_R9,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g4_c2_f32_r16,
    32,
    4,
    2,
    TRANSPOSE_4,
    TILE_G4_C2_R16,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g8_c1_f32_r9,
    64,
    8,
    1,
    TRANSPOSE_8,
    TILE_G8_C1_R9,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g8_c1_f32_r16,
    64,
    8,
    1,
    TRANSPOSE_8,
    TILE_G8_C1_R16,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g8_c2_f32_r9,
    64,
    8,
    2,
    TRANSPOSE_8,
    TILE_G8_C2_R9,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g8_c2_f32_r16,
    64,
    8,
    2,
    TRANSPOSE_8,
    TILE_G8_C2_R16,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g16_c1_f32_r9,
    128,
    16,
    1,
    TRANSPOSE_16,
    TILE_G16_C1_R9,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g16_c1_f32_r16,
    128,
    16,
    1,
    TRANSPOSE_16,
    TILE_G16_C1_R16,
    ONE,
    true
);
f32_fused_entry!(
    tiled_g16_c2_f32_r9,
    128,
    16,
    2,
    TRANSPOSE_16,
    TILE_G16_C2_R9,
    ONE,
    true
);

// Non-tiled luma f16 (6)
f16_fused_entry!(
    collab_fused_g4_c1_f16_r9,
    32,
    4,
    1,
    TRANSPOSE_4,
    ONE,
    GRAIN_R9,
    false
);
f16_fused_entry!(
    collab_fused_g4_c1_f16_r16,
    32,
    4,
    1,
    TRANSPOSE_4,
    ONE,
    GRAIN_R16,
    false
);
f16_fused_entry!(
    collab_fused_g8_c1_f16_r9,
    64,
    8,
    1,
    TRANSPOSE_8,
    ONE,
    GRAIN_R9,
    false
);
f16_fused_entry!(
    collab_fused_g8_c1_f16_r16,
    64,
    8,
    1,
    TRANSPOSE_8,
    ONE,
    GRAIN_R16,
    false
);
f16_fused_entry!(
    collab_fused_g16_c1_f16_r9,
    128,
    16,
    1,
    TRANSPOSE_16,
    ONE,
    GRAIN_R9,
    false
);
f16_fused_entry!(
    collab_fused_g16_c1_f16_r16,
    128,
    16,
    1,
    TRANSPOSE_16,
    ONE,
    GRAIN_R16,
    false
);

// Non-tiled chroma f16 (3)
f16_fused_entry!(collab_fused_g4_c2_f16, 32, 4, 2, TRANSPOSE_4, ONE, ONE, false);
f16_fused_entry!(collab_fused_g8_c2_f16, 64, 8, 2, TRANSPOSE_8, ONE, ONE, false);
f16_fused_entry!(collab_fused_g16_c2_f16, 128, 16, 2, TRANSPOSE_16, ONE, ONE, false);

// Tiled f16 (12)
f16_fused_entry!(
    collab_fused_tiled_g4_c1_f16_r9,
    32,
    4,
    1,
    TRANSPOSE_4,
    TILE_G4_C1_R9,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g4_c1_f16_r16,
    32,
    4,
    1,
    TRANSPOSE_4,
    TILE_G4_C1_R16,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g4_c2_f16_r9,
    32,
    4,
    2,
    TRANSPOSE_4,
    TILE_G4_C2_R9,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g4_c2_f16_r16,
    32,
    4,
    2,
    TRANSPOSE_4,
    TILE_G4_C2_R16,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g8_c1_f16_r9,
    64,
    8,
    1,
    TRANSPOSE_8,
    TILE_G8_C1_R9,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g8_c1_f16_r16,
    64,
    8,
    1,
    TRANSPOSE_8,
    TILE_G8_C1_R16,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g8_c2_f16_r9,
    64,
    8,
    2,
    TRANSPOSE_8,
    TILE_G8_C2_R9,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g8_c2_f16_r16,
    64,
    8,
    2,
    TRANSPOSE_8,
    TILE_G8_C2_R16,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g16_c1_f16_r9,
    128,
    16,
    1,
    TRANSPOSE_16,
    TILE_G16_C1_R9,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g16_c1_f16_r16,
    128,
    16,
    1,
    TRANSPOSE_16,
    TILE_G16_C1_R16,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g16_c2_f16_r9,
    128,
    16,
    2,
    TRANSPOSE_16,
    TILE_G16_C2_R9,
    ONE,
    true
);
f16_fused_entry!(
    collab_fused_tiled_g16_c2_f16_r16,
    128,
    16,
    2,
    TRANSPOSE_16,
    TILE_G16_C2_R16,
    ONE,
    true
);
