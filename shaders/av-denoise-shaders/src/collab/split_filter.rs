use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::colour::patch_colour;
use super::filter::{
    FilterBuffers,
    FilterConfig,
    FilterGroupInfo,
    column_sum_of,
    filter_group,
    load_reference_column,
};
use super::{
    GROUP_LANES,
    GROUP_SIZE_MASK,
    GROUP_USES_GRID,
    MAX_K,
    MEMBER_WORDS,
    PATCH_SIZE,
    STEP,
    TRANSPOSE_REGION_FLOATS,
};
use crate::helpers::{read_unchecked, unroll};
use crate::noise::colour_fit::ColourTableDivisors;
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
    /// The factor from a normalised sample to the 8-bit colour table scale.
    pub colour_scale: f32,
    /// Non-zero when chroma colour gains apply.
    pub colour_on: u32,
}

/// The transpose region floats for `GROUPS` 8-lane groups.
const fn transpose_floats(groups: u32) -> usize {
    (groups * TRANSPOSE_REGION_FLOATS) as usize
}

/// The split filter body shared by all six `collab_filter_g{4,8,16}_c{1,2}` entries.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a push constant or a spec constant"
)]
fn collab_filter<const GROUPS: u32, const CHANNELS: u32, const TRANSPOSE: usize>(
    workgroup_id: UVec3,
    local_id: UVec3,
    transpose_buf: &mut [f32; TRANSPOSE],
    params: &FilterParams,
    grid_frames: u32,
    width: u32,
    height: u32,
    refs_x: u32,
    pooled: u32,
    tau_bits: u32,
    span_1_bits: u32,
    span_2_bits: u32,
    span_3_bits: u32,
    span_4_bits: u32,
    span_5_bits: u32,
    ring: &[f32],
    members: &[u32],
    neighbour_slots: &[u32],
    noise: &[f32],
    colour_gains: &[f32],
    colour_means: &[f32],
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

    let mut member_pos = [0_u32; 8];
    unroll!(M in 0..8 => {
        member_pos[M as usize] = read_unchecked(members, first_word + M);
    });

    let group_word = read_unchecked(members, first_word + MAX_K);
    let stored_k_use = group_word & GROUP_SIZE_MASK;
    let k_use = stored_k_use.min(MAX_K);
    let use_grid = (group_word & GROUP_USES_GRID) != 0;

    let current =
        load_reference_column::<CHANNELS>(ring, ref_x, ref_y, params.centre_slot, sub, width, height);
    let column_first = column_sum_of::<0, CHANNELS>(&current);
    let column_second = column_sum_of::<1, CHANNELS>(&current);
    let colour = patch_colour(ref_x, ref_y, params.colour_scale, params.colour_on, width);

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
        centre_slot: params.centre_slot,
        lambda_ht: params.lambda_ht,
        accum_scale: params.accum_scale,
        pool_ratio: params.pool_ratio,
        grid_frames,
        width,
        height,
        pooled,
        colour_divisors,
    };

    filter_group::<CHANNELS, TRANSPOSE>(&mut buffers, transpose_buf, &member_pos, info, config);
}

const TRANSPOSE_4: usize = transpose_floats(4);
const TRANSPOSE_8: usize = transpose_floats(8);
const TRANSPOSE_16: usize = transpose_floats(16);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin, a push constant or a spec constant"
    )]
    collab_filter(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(workgroup)] transpose_buf: &mut [f32; TRANSPOSE_4],
        #[spirv(push_constant)] params: &FilterParams,
        #[spirv(spec_constant(id = 0))] grid_frames: u32,
        #[spirv(spec_constant(id = 1))] width: u32,
        #[spirv(spec_constant(id = 2))] height: u32,
        #[spirv(spec_constant(id = 3))] refs_x: u32,
        #[spirv(spec_constant(id = 4))] pooled: u32,
        #[spirv(spec_constant(id = 5))] tau_bits: u32,
        #[spirv(spec_constant(id = 6))] span_1_bits: u32,
        #[spirv(spec_constant(id = 7))] span_2_bits: u32,
        #[spirv(spec_constant(id = 8))] span_3_bits: u32,
        #[spirv(spec_constant(id = 9))] span_4_bits: u32,
        #[spirv(spec_constant(id = 10))] span_5_bits: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] members: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] colour_gains: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] colour_means: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] noise_map: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] dct_profile: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] kaiser: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] accum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] wsum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] group_weight: &mut [f32],
    ),
    [
        (g4_c1, 32, 4, 1, TRANSPOSE_4),
        (g4_c2, 32, 4, 2, TRANSPOSE_4),
    ],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin, a push constant or a spec constant"
    )]
    collab_filter(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(workgroup)] transpose_buf: &mut [f32; TRANSPOSE_8],
        #[spirv(push_constant)] params: &FilterParams,
        #[spirv(spec_constant(id = 0))] grid_frames: u32,
        #[spirv(spec_constant(id = 1))] width: u32,
        #[spirv(spec_constant(id = 2))] height: u32,
        #[spirv(spec_constant(id = 3))] refs_x: u32,
        #[spirv(spec_constant(id = 4))] pooled: u32,
        #[spirv(spec_constant(id = 5))] tau_bits: u32,
        #[spirv(spec_constant(id = 6))] span_1_bits: u32,
        #[spirv(spec_constant(id = 7))] span_2_bits: u32,
        #[spirv(spec_constant(id = 8))] span_3_bits: u32,
        #[spirv(spec_constant(id = 9))] span_4_bits: u32,
        #[spirv(spec_constant(id = 10))] span_5_bits: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] members: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] colour_gains: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] colour_means: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] noise_map: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] dct_profile: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] kaiser: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] accum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] wsum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] group_weight: &mut [f32],
    ),
    [
        (g8_c1, 64, 8, 1, TRANSPOSE_8),
        (g8_c2, 64, 8, 2, TRANSPOSE_8),
    ],
);

sized_entries!(
    #[expect(
        clippy::too_many_arguments,
        reason = "every argument is a binding, a builtin, a push constant or a spec constant"
    )]
    collab_filter(
        #[spirv(workgroup_id)] workgroup_id: UVec3,
        #[spirv(local_invocation_id)] local_id: UVec3,
        #[spirv(workgroup)] transpose_buf: &mut [f32; TRANSPOSE_16],
        #[spirv(push_constant)] params: &FilterParams,
        #[spirv(spec_constant(id = 0))] grid_frames: u32,
        #[spirv(spec_constant(id = 1))] width: u32,
        #[spirv(spec_constant(id = 2))] height: u32,
        #[spirv(spec_constant(id = 3))] refs_x: u32,
        #[spirv(spec_constant(id = 4))] pooled: u32,
        #[spirv(spec_constant(id = 5))] tau_bits: u32,
        #[spirv(spec_constant(id = 6))] span_1_bits: u32,
        #[spirv(spec_constant(id = 7))] span_2_bits: u32,
        #[spirv(spec_constant(id = 8))] span_3_bits: u32,
        #[spirv(spec_constant(id = 9))] span_4_bits: u32,
        #[spirv(spec_constant(id = 10))] span_5_bits: u32,
        #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] ring: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] members: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] neighbour_slots: &[u32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] noise: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] colour_gains: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] colour_means: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] noise_map: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] dct_profile: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] kaiser: &[f32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] accum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 10)] wsum: &mut [i32],
        #[spirv(storage_buffer, descriptor_set = 0, binding = 11)] group_weight: &mut [f32],
    ),
    [
        (g16_c1, 128, 16, 1, TRANSPOSE_16),
        (g16_c2, 128, 16, 2, TRANSPOSE_16),
    ],
);
