use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::cell_map::{cell_map_value, mapped_luma_scale};
use super::grain_distance::{grain_corrected_distance, grain_share_unit, lag_zero_share};
use super::grid::{grid_fwd, grid_inv};
use super::group::{clamp_top_left, pack_pos_t, unpack_t};
use super::plane_ops::{
    group_any,
    group_base,
    plane_ssd_reduce8,
    scatter_sums8,
    shift_insert8,
    shift_insert8_cached,
    shift_insert8_ordered,
    shift_insert8_ordered_cached,
};
use super::pooled::pooled_threshold;
use super::transforms::{haar_reg_fwd_level, haar_reg_inv_level, safe_reciprocal};
use super::{PATCH_AREA, PATCH_SIZE, TRANSPOSE_REGION_FLOATS, UNFILLED_DISTANCE};
use crate::helpers::{fma_f16, read_unchecked, unroll, write_unchecked};
use crate::shared::dct8::{dct8_reg_fwd, dct8_reg_inv};
use crate::shared::transpose::transpose8;

/// Push constants for [collab_reduce_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ReduceProbeParams {
    /// 0 for `plane_ssd_reduce8`, 1 for `scatter_sums8` alongside `plane_ssd_reduce8`.
    pub mode: u32,
    /// Active lane count.
    pub count: u32,
}

/// Probes [plane_ssd_reduce8] and [scatter_sums8] across 8 groups of 8 lanes.
#[spirv(compute(threads(64)))]
pub fn collab_reduce_probe(
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &ReduceProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inputs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output_a: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output_b: &mut [f32],
) {
    let sub = lane % 8;

    if params.mode == 0 {
        let value = read_unchecked(inputs, local_index);
        let sum = plane_ssd_reduce8(value);
        write_unchecked(output_a, local_index, sum);
    } else {
        let mut partials = [0.0_f32; 8];
        unroll!(K in 0..8 => {
            partials[K as usize] = read_unchecked(inputs, local_index * 8 + K);
        });

        let scattered = scatter_sums8(&partials, sub);
        write_unchecked(output_a, local_index, scattered);

        let mut own_total = 0.0_f32;
        unroll!(K in 0..8 => {
            let total = plane_ssd_reduce8(partials[K as usize]);
            if sub == K {
                own_total = total;
            }
        });

        write_unchecked(output_b, local_index, own_total);
    }
}

/// Push constants for [collab_insert_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct InsertProbeParams {
    /// Number of candidates to feed through the top-8 insertion.
    pub count: u32,
}

/// Probes all four `shift_insert8*` forms selected by `form`.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a builtin, spec constant, push constant or storage buffer"
)]
pub fn collab_insert_probe(
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(spec_constant(id = 0))] form: u32,
    #[spirv(push_constant)] params: &InsertProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] dists: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] posns: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_d: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_p: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_worst_d: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_worst_p: &mut [u32],
) {
    let sub = lane % 8;
    let base = group_base(lane);
    let mut best_d = UNFILLED_DISTANCE;
    let mut best_p = 0_u32;
    let mut worst_d = UNFILLED_DISTANCE;
    let mut worst_p = 0_u32;

    if params.count > 0 {
        let mut index = 0_u32;
        loop {
            let distance = read_unchecked(dists, index);
            let position = read_unchecked(posns, index);

            if form == 0 {
                shift_insert8(&mut best_d, &mut best_p, distance, position, sub);
            } else if form == 1 {
                shift_insert8_cached(
                    &mut best_d,
                    &mut best_p,
                    &mut worst_d,
                    distance,
                    position,
                    sub,
                    base,
                );
            } else if form == 2 {
                shift_insert8_ordered(&mut best_d, &mut best_p, distance, position, sub);
            } else {
                shift_insert8_ordered_cached(
                    &mut best_d,
                    &mut best_p,
                    &mut worst_d,
                    &mut worst_p,
                    distance,
                    position,
                    sub,
                    base,
                );
            }

            index += 1;
            if index >= params.count {
                break;
            }
        }
    }

    write_unchecked(out_d, local_index, best_d);
    write_unchecked(out_p, local_index, best_p);
    write_unchecked(out_worst_d, local_index, worst_d);
    write_unchecked(out_worst_p, local_index, worst_p);
}

/// Probes [transpose8] across 8 groups of 8 lanes.
#[spirv(compute(threads(64)))]
pub fn collab_transpose_probe(
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(workgroup)] shared: &mut [f32; (8 * TRANSPOSE_REGION_FLOATS) as usize],
) {
    let group = local_index / 8;
    let sub = local_index % 8;
    let mut values = [0.0_f32; 8];

    unroll!(I in 0..8 => {
        values[I as usize] = read_unchecked(input, local_index * 8 + I);
    });

    transpose8(shared, &mut values, sub, group);

    unroll!(I in 0..8 => {
        write_unchecked(output, local_index * 8 + I, values[I as usize]);
    });
}

#[inline(always)]
fn vote_probe_body(local_index: u32, flags: &[u32], output: &mut [u32]) {
    let raw = read_unchecked(flags, local_index);
    let voted = group_any(raw != 0);
    let result = u32::from(voted);
    write_unchecked(output, local_index, result);
}

/// Probes [group_any] on a 32-lane workgroup.
#[spirv(compute(threads(32)))]
pub fn collab_vote_probe_32(
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    vote_probe_body(local_index, flags, output);
}

/// Probes [group_any] on a 64-lane workgroup.
#[spirv(compute(threads(64)))]
pub fn collab_vote_probe_64(
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] flags: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [u32],
) {
    vote_probe_body(local_index, flags, output);
}

/// Probes group-scoped shuffles when each 8-lane group runs a different iteration count.
#[spirv(compute(threads(64)))]
pub fn collab_divergent_shuffle_probe(
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] inputs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outputs: &mut [f32],
) {
    let group = local_index / 8;
    let sub = lane % 8;
    let iterations = group + 1;
    let mut value = read_unchecked(inputs, local_index);
    let mut step = 0_u32;

    loop {
        let total = plane_ssd_reduce8(value);
        value = total * 0.125 + sub as f32;
        step += 1;
        if step >= iterations {
            break;
        }
    }

    write_unchecked(outputs, local_index, value);
}

/// Push constants for [collab_group_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GroupProbeParams {
    /// Number of positions to test.
    pub count: u32,
}

/// Probes [pack_pos_t], [unpack_t] and [clamp_top_left].
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a builtin, push constant or storage buffer"
)]
pub fn collab_group_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &GroupProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] xs: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] ys: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ts: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] coords: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] max_pos: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] packed_t: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] unpacked_t: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] clamped: &mut [u32],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let x = read_unchecked(xs, index);
    let y = read_unchecked(ys, index);
    let t = read_unchecked(ts, index);
    let coord = read_unchecked(coords, index);
    let limit = read_unchecked(max_pos, index);

    let packed = pack_pos_t(x, y, t);
    let unpacked = unpack_t(packed);
    let clamped_coord = clamp_top_left(coord, limit);

    write_unchecked(packed_t, index, packed);
    write_unchecked(unpacked_t, index, unpacked);
    write_unchecked(clamped, index, clamped_coord);
}

/// Push constants for [collab_transform_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct TransformProbeParams {
    /// 0 = `safe_reciprocal`, 1 = `dct8_reg_fwd`, 2 = DCT round trip, 3 = Haar round trip.
    pub mode: u32,
    /// Number of items to process.
    pub count: u32,
}

/// Probes [safe_reciprocal], [dct8_reg_fwd], [dct8_reg_inv] and stack Haar round trips.
#[spirv(compute(threads(64)))]
pub fn collab_transform_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &TransformProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input_a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input_b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let mode = params.mode;
    if mode == 0 {
        let denom = read_unchecked(input_a, index);
        let floor = read_unchecked(input_b, index);
        let result = safe_reciprocal(denom, floor);
        write_unchecked(output, index, result);
    } else if (mode == 1) | (mode == 2) {
        let start = index * PATCH_SIZE;
        let mut line = [0.0_f32; 8];
        unroll!(I in 0..8 => {
            line[I as usize] = read_unchecked(input_a, start + I);
        });

        dct8_reg_fwd(&mut line);
        if mode == 2 {
            dct8_reg_inv(&mut line);
        }

        unroll!(I in 0..8 => {
            write_unchecked(output, start + I, line[I as usize]);
        });
    } else {
        let start = index * PATCH_AREA;
        let mut stack = [0.0_f32; 64];
        unroll!(I in 0..64 => {
            stack[I as usize] = read_unchecked(input_a, start + I);
        });

        haar_reg_fwd_level::<8>(&mut stack);
        haar_reg_fwd_level::<4>(&mut stack);
        haar_reg_fwd_level::<2>(&mut stack);
        haar_reg_inv_level::<2>(&mut stack);
        haar_reg_inv_level::<4>(&mut stack);
        haar_reg_inv_level::<8>(&mut stack);

        unroll!(I in 0..64 => {
            write_unchecked(output, start + I, stack[I as usize]);
        });
    }
}

/// Push constants for [collab_grid_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GridProbeParams {
    /// Number of 64-float stacks to transform.
    pub count: u32,
}

/// Probes [grid_fwd] and [grid_inv] with `grid_frames` as a spec constant.
#[spirv(compute(threads(64)))]
pub fn collab_grid_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] grid_frames: u32,
    #[spirv(spec_constant(id = 1))] inverse: u32,
    #[spirv(push_constant)] params: &GridProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let start = index * PATCH_AREA;
    let mut stack = [0.0_f32; 64];
    unroll!(I in 0..64 => {
        stack[I as usize] = read_unchecked(input, start + I);
    });

    if grid_frames == 2 {
        if inverse != 0 {
            grid_inv::<2>(&mut stack);
        } else {
            grid_fwd::<2>(&mut stack);
        }
    } else if inverse != 0 {
        grid_inv::<4>(&mut stack);
    } else {
        grid_fwd::<4>(&mut stack);
    }

    unroll!(I in 0..64 => {
        write_unchecked(output, start + I, stack[I as usize]);
    });
}

/// Push constants for [collab_pooled_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct PooledProbeParams {
    /// Active member count.
    pub k_use: u32,
    /// Pooled AC threshold as `f32` bits.
    pub threshold_bits: u32,
    /// Spatial DC threshold as `f32` bits.
    pub dc_lambda_bits: u32,
}

/// Probes [pooled_threshold] on group 0 of a 64-lane workgroup.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a builtin, push constant or storage buffer"
)]
pub fn collab_pooled_probe(
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(subgroup_local_invocation_id)] lane: u32,
    #[spirv(push_constant)] params: &PooledProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] variances_buf: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] profile: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] bands: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] output: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] retained: &mut [f32],
) {
    let sub = lane % 8;
    let is_first_group = local_index < 8;

    let mut band = [0.0_f32; 8];
    unroll!(I in 0..8 => {
        band[I as usize] = read_unchecked(bands, sub + I);
    });

    let mut variances = [0.0_f32; 8];
    unroll!(I in 0..8 => {
        variances[I as usize] = read_unchecked(variances_buf, I);
    });

    let mut stack = [0.0_f32; 64];
    unroll!(SLOT in 0..64 => {
        stack[SLOT as usize] = read_unchecked(input, sub * PATCH_AREA + SLOT);
    });

    let prof_sub = read_unchecked(profile, sub);
    let threshold = f32::from_bits(params.threshold_bits);
    let dc_lambda = f32::from_bits(params.dc_lambda_bits);
    let kept = pooled_threshold::<true>(
        &mut stack,
        &variances,
        profile,
        &band,
        prof_sub,
        sub,
        params.k_use,
        threshold,
        dc_lambda,
    );

    if is_first_group {
        unroll!(SLOT in 0..64 => {
            write_unchecked(output, sub * PATCH_AREA + SLOT, stack[SLOT as usize]);
        });

        write_unchecked(retained, sub, kept);
    }
}

/// Push constants for [collab_cell_map_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CellMapProbeParams {
    /// Frame derived sigma as `f32` bits.
    pub derived_sigma_bits: u32,
    /// Frame sigma scale as `f32` bits.
    pub sigma_scale_bits: u32,
}

/// Probes [cell_map_value] and [mapped_luma_scale] over every pixel of a `width` by `height` frame.
#[spirv(compute(threads(64)))]
pub fn collab_cell_map_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(push_constant)] params: &CellMapProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] noise_map: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] reads: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] scales: &mut [f32],
) {
    let pixel = global_id.x;
    if pixel >= width * height {
        return;
    }

    let ref_x = pixel % width;
    let ref_y = pixel / width;
    let map_value = cell_map_value(noise_map, ref_x, ref_y, width, height);
    let derived_sigma = f32::from_bits(params.derived_sigma_bits);
    let sigma_scale = f32::from_bits(params.sigma_scale_bits);
    let scale = mapped_luma_scale(map_value, derived_sigma, sigma_scale);

    write_unchecked(reads, pixel, map_value);
    write_unchecked(scales, pixel, scale);
}

/// Push constants for [collab_grain_distance_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GrainDistanceProbeParams {
    /// Number of lag pairs to evaluate.
    pub count: u32,
    /// Raw candidate distance as `f32` bits.
    pub distance_bits: u32,
    /// Search distance scale as `f32` bits.
    pub scale_bits: u32,
}

/// Probes [grain_share_unit], [lag_zero_share] and [grain_corrected_distance].
#[spirv(compute(threads(64)))]
pub fn collab_grain_distance_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &GrainDistanceProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] lags: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] autocov: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let distance = f32::from_bits(params.distance_bits);
    let scale = f32::from_bits(params.scale_bits);
    let unit = grain_share_unit(scale);
    let zero_share = lag_zero_share(autocov, unit, true);
    let dx = read_unchecked(lags, index * 2);
    let dy = read_unchecked(lags, index * 2 + 1);
    let corrected = grain_corrected_distance(distance, dx, dy, autocov, unit, zero_share);

    write_unchecked(output, index, corrected);
}

/// Push constants for [collab_fma_f16_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FmaF16ProbeParams {
    /// Number of input triples to evaluate.
    pub count: u32,
}

/// Probes [fma_f16] over a table of `f16` triples.
#[spirv(compute(threads(64)))]
pub fn collab_fma_f16_probe(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &FmaF16ProbeParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] left: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] right: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] addend: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f16],
) {
    let index = global_id.x;
    if index >= params.count {
        return;
    }

    let a = read_unchecked(left, index);
    let b = read_unchecked(right, index);
    let c = read_unchecked(addend, index);
    let fused = fma_f16(a, b, c);

    write_unchecked(output, index, fused);
}
