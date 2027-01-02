use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::filter::{
    column_sum_of,
    filter_group,
    load_reference_column,
    FilterBuffers,
    FilterConfig,
    FilterGroupInfo,
};
use super::plane_ops::group_base;
use super::{GROUP_LANES, GROUP_SIZE_MASK, GROUP_USES_GRID, MAX_K, MEMBER_WORDS, PATCH_SIZE, STEP};
use crate::helpers::{plane_shuffle_u32, read_unchecked};
use crate::shared::transpose::TRANSPOSE_STRIDE9_PINGPONG;
use crate::sized::sized_entries;

/// Push constants for the split collab filter entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FilterParams {
    /// The ring slot the pass is centred on.
    pub centre_slot: u32,
    /// The hard threshold in standard deviations.
    pub lambda_ht: f32,
    /// The fixed-point scale of `accum`.
    pub accum_scale: f32,
    /// The pooled threshold scale relative to `lambda_ht`.
    pub pool_ratio: f32,
}

/// The stride-9 ping-pong transpose floats for `groups` 8-lane groups.
const fn transpose_lds_floats(groups: u32) -> usize {
    (groups * TRANSPOSE_STRIDE9_PINGPONG) as usize
}

/// The split filter body shared by all shuffle and stride-9 LDS filter entries.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a push constant or a spec constant"
)]
fn collab_filter_body<
    const GROUPS: u32,
    const CHANNELS: u32,
    const TRANSPOSE: usize,
    const USE_LDS_TRANSPOSE: bool,
>(
    workgroup_id: UVec3,
    local_id: UVec3,
    subgroup_lane: u32,
    transpose_buf: &mut [f32; TRANSPOSE],
    params: &FilterParams,
    grid_frames: u32,
    width: u32,
    height: u32,
    refs_x: u32,
    pooled: u32,
    write_group_weight: u32,
    ring: &[f32],
    members: &[u32],
    neighbour_slots: &[u32],
    noise: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    accum: &mut [i32],
    wsum: &mut [i32],
    group_weight: &mut [f32],
) {
    let thread_id = local_id.x;
    let group = thread_id / GROUP_LANES;
    let sub = thread_id % GROUP_LANES;
    let base = group_base(subgroup_lane);

    let max_x = width - PATCH_SIZE;
    let max_y = height - PATCH_SIZE;

    let ref_x_index = workgroup_id.x * GROUPS + group;
    let live = ref_x_index < refs_x;
    let last_ref_x = refs_x - 1;
    let ref_x_clamped = ref_x_index.min(last_ref_x);

    let raw_x = ref_x_clamped * STEP;
    let raw_y = workgroup_id.y * STEP;
    let ref_x = raw_x.min(max_x);
    let ref_y = raw_y.min(max_y);
    let ref_idx = workgroup_id.y * refs_x + ref_x_clamped;
    let first_word = ref_idx * MEMBER_WORDS;

    let own_member = read_unchecked(members, first_word + sub);

    let own_group_word = if sub == 0 {
        read_unchecked(members, first_word + MAX_K)
    } else {
        0_u32
    };
    let group_word = plane_shuffle_u32(own_group_word, base);
    let stored_k_use = group_word & GROUP_SIZE_MASK;
    let k_use = if live { stored_k_use.min(MAX_K) } else { 1 };
    let use_grid = (group_word & GROUP_USES_GRID) != 0;

    let mut current = [0.0_f32; 16];
    let mut column_first = 0.0_f32;
    if CHANNELS == 1 {
        current =
            load_reference_column::<CHANNELS>(ring, ref_x, ref_y, params.centre_slot, sub, width, height);
        column_first = column_sum_of::<0, CHANNELS>(&current);
    }

    let mut buffers = FilterBuffers {
        ring,
        neighbour_slots,
        noise,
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
        ref_x,
        ref_y,
        ref_idx,
        live,
        sub,
        group,
    };
    let config = FilterConfig {
        centre_slot: params.centre_slot,
        lambda_ht: params.lambda_ht,
        accum_scale: params.accum_scale,
        pool_ratio: params.pool_ratio,
        grid_frames,
        width,
        height,
        pooled,
        write_group_weight: write_group_weight != 0,
    };

    if CHANNELS == 1 {
        filter_group::<CHANNELS, TRANSPOSE, USE_LDS_TRANSPOSE, true>(
            &mut buffers,
            transpose_buf,
            own_member,
            base,
            &current,
            info,
            config,
        );
    } else {
        filter_group::<CHANNELS, TRANSPOSE, USE_LDS_TRANSPOSE, false>(
            &mut buffers,
            transpose_buf,
            own_member,
            base,
            &current,
            info,
            config,
        );
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a push constant or a spec constant"
)]
fn collab_filter<const GROUPS: u32, const CHANNELS: u32>(
    workgroup_id: UVec3,
    local_id: UVec3,
    subgroup_lane: u32,
    params: &FilterParams,
    grid_frames: u32,
    width: u32,
    height: u32,
    refs_x: u32,
    pooled: u32,
    write_group_weight: u32,
    ring: &[f32],
    members: &[u32],
    neighbour_slots: &[u32],
    noise: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    accum: &mut [i32],
    wsum: &mut [i32],
    group_weight: &mut [f32],
) {
    let mut unused_transpose = [0.0_f32; 1];
    collab_filter_body::<GROUPS, CHANNELS, 1, false>(
        workgroup_id,
        local_id,
        subgroup_lane,
        &mut unused_transpose,
        params,
        grid_frames,
        width,
        height,
        refs_x,
        pooled,
        write_group_weight,
        ring,
        members,
        neighbour_slots,
        noise,
        noise_map,
        dct_profile,
        kaiser,
        accum,
        wsum,
        group_weight,
    );
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a push constant or a spec constant"
)]
fn collab_filter_lds<const GROUPS: u32, const CHANNELS: u32, const TRANSPOSE: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    subgroup_lane: u32,
    transpose_buf: &mut [f32; TRANSPOSE],
    params: &FilterParams,
    grid_frames: u32,
    width: u32,
    height: u32,
    refs_x: u32,
    pooled: u32,
    write_group_weight: u32,
    ring: &[f32],
    members: &[u32],
    neighbour_slots: &[u32],
    noise: &[f32],
    noise_map: &[f32],
    dct_profile: &[f32],
    kaiser: &[f32],
    accum: &mut [i32],
    wsum: &mut [i32],
    group_weight: &mut [f32],
) {
    collab_filter_body::<GROUPS, CHANNELS, TRANSPOSE, true>(
        workgroup_id,
        local_id,
        subgroup_lane,
        transpose_buf,
        params,
        grid_frames,
        width,
        height,
        refs_x,
        pooled,
        write_group_weight,
        ring,
        members,
        neighbour_slots,
        noise,
        noise_map,
        dct_profile,
        kaiser,
        accum,
        wsum,
        group_weight,
    );
}

const TRANSPOSE_LDS_4: usize = transpose_lds_floats(4);
const TRANSPOSE_LDS_8: usize = transpose_lds_floats(8);
const TRANSPOSE_LDS_16: usize = transpose_lds_floats(16);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin, a push constant or a spec constant"
    )]
    collab_filter(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
        #[spirv(push_constant)] params: &FilterParams,
        #[spirv(spec_constant(id = 0))] grid_frames: u32,
        #[spirv(spec_constant(id = 1))] width: u32,
        #[spirv(spec_constant(id = 2))] height: u32,
        #[spirv(spec_constant(id = 3))] refs_x: u32,
        #[spirv(spec_constant(id = 4))] pooled: u32,
        #[spirv(spec_constant(id = 5, default = 1))] write_group_weight: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] members: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] noise_map: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dct_profile: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] kaiser: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] accum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] wsum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] group_weight: &mut [f32],
    ),
    [
        (g4_c1, 32, 4, 1),
        (g4_c2, 32, 4, 2),
        (g8_c1, 64, 8, 1),
        (g8_c2, 64, 8, 2),
        (g16_c1, 128, 16, 1),
        (g16_c2, 128, 16, 2),
    ],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin, a push constant or a spec constant"
    )]
    collab_filter_lds(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
        #[spirv(workgroup)] transpose_buf: &mut [f32; TRANSPOSE_LDS_4],
        #[spirv(push_constant)] params: &FilterParams,
        #[spirv(spec_constant(id = 0))] grid_frames: u32,
        #[spirv(spec_constant(id = 1))] width: u32,
        #[spirv(spec_constant(id = 2))] height: u32,
        #[spirv(spec_constant(id = 3))] refs_x: u32,
        #[spirv(spec_constant(id = 4))] pooled: u32,
        #[spirv(spec_constant(id = 5, default = 1))] write_group_weight: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] members: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] noise_map: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dct_profile: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] kaiser: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] accum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] wsum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] group_weight: &mut [f32],
    ),
    [
        (g4_c1, 32, 4, 1, TRANSPOSE_LDS_4),
        (g4_c2, 32, 4, 2, TRANSPOSE_LDS_4),
    ],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin, a push constant or a spec constant"
    )]
    collab_filter_lds(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
        #[spirv(workgroup)] transpose_buf: &mut [f32; TRANSPOSE_LDS_8],
        #[spirv(push_constant)] params: &FilterParams,
        #[spirv(spec_constant(id = 0))] grid_frames: u32,
        #[spirv(spec_constant(id = 1))] width: u32,
        #[spirv(spec_constant(id = 2))] height: u32,
        #[spirv(spec_constant(id = 3))] refs_x: u32,
        #[spirv(spec_constant(id = 4))] pooled: u32,
        #[spirv(spec_constant(id = 5, default = 1))] write_group_weight: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] members: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] noise_map: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dct_profile: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] kaiser: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] accum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] wsum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] group_weight: &mut [f32],
    ),
    [
        (g8_c1, 64, 8, 1, TRANSPOSE_LDS_8),
        (g8_c2, 64, 8, 2, TRANSPOSE_LDS_8),
    ],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin, a push constant or a spec constant"
    )]
    collab_filter_lds(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(subgroup_local_invocation_id)] subgroup_lane: u32,
        #[spirv(workgroup)] transpose_buf: &mut [f32; TRANSPOSE_LDS_16],
        #[spirv(push_constant)] params: &FilterParams,
        #[spirv(spec_constant(id = 0))] grid_frames: u32,
        #[spirv(spec_constant(id = 1))] width: u32,
        #[spirv(spec_constant(id = 2))] height: u32,
        #[spirv(spec_constant(id = 3))] refs_x: u32,
        #[spirv(spec_constant(id = 4))] pooled: u32,
        #[spirv(spec_constant(id = 5, default = 1))] write_group_weight: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] members: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] noise_map: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dct_profile: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] kaiser: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] accum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] wsum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] group_weight: &mut [f32],
    ),
    [
        (g16_c1, 128, 16, 1, TRANSPOSE_LDS_16),
        (g16_c2, 128, 16, 2, TRANSPOSE_LDS_16),
    ],
);
