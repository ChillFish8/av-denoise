use av_gpu_client::tune::{CompareResult, DeviceLimits, Fidelity, FidelityClass, diff_plane};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use bytemuck::Pod;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::AFFINE_WORDS;
use crate::motion::pass::params::PassParams;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::zero::zero_words;

/// Floor on expected grain energy so a zero noise reading never divides by zero.
const MIN_NOISE_ENERGY: f32 = 1.0e-12;

/// Minimum absolute tolerance when checking a reported block SSD against exact CPU recomputation.
const SSD_CHECK_ABS: f32 = 1.0e-4;

/// Whether the device supports 32-lane subgroups.
pub(crate) fn supports_warp32(limits: &DeviceLimits) -> bool {
    limits.plane_size_min <= 32 && limits.plane_size_max >= 32
}

/// A buffer range that is either borrowed from a caller or owned as scratch.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) enum OwnedBufferRange<'a> {
    Borrowed(BufferRange<'a>),
    Owned(GpuBuffer),
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> OwnedBufferRange<'a> {
    /// Allocates a scratch buffer of `bytes` bytes and zeroes it on the GPU.
    pub(crate) fn alloc_zeroed(client: &GpuClient, bytes: u64) -> Result<Self, GpuError> {
        let buffer = client.alloc(bytes)?;
        let whole = buffer.whole();
        zero_words(client, whole)?;

        Ok(Self::Owned(buffer))
    }

    pub(crate) fn range(&self) -> BufferRange<'_> {
        match self {
            Self::Borrowed(range) => *range,
            Self::Owned(buffer) => buffer.whole(),
        }
    }

    pub(crate) fn clear(&self, client: &GpuClient) -> Result<(), GpuError> {
        let range = self.range();
        zero_words(client, range)
    }

    pub(crate) fn read_pod<T: Pod>(&self, client: &GpuClient) -> Result<Vec<T>, GpuError> {
        let range = self.range();
        let pending = client.read_async_batch(&[range])?;
        pending.finish_with(|slices| bytemuck::pod_collect_to_vec::<u8, T>(slices[0]))
    }
}

/// Output buffers of one pyramid level search.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionSearchOutputs<'a> {
    pub(crate) vectors: OwnedBufferRange<'a>,
    pub(crate) costs: OwnedBufferRange<'a>,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> MotionSearchOutputs<'a> {
    pub(crate) fn borrowed(vectors: BufferRange<'a>, costs: BufferRange<'a>) -> Self {
        Self {
            vectors: OwnedBufferRange::Borrowed(vectors),
            costs: OwnedBufferRange::Borrowed(costs),
        }
    }

    pub(crate) fn alloc_zeroed(
        client: &GpuClient,
        vector_bytes: u64,
        cost_bytes: u64,
    ) -> Result<Self, GpuError> {
        let vectors = OwnedBufferRange::alloc_zeroed(client, vector_bytes)?;
        let costs = OwnedBufferRange::alloc_zeroed(client, cost_bytes)?;

        Ok(Self { vectors, costs })
    }

    pub(crate) fn clear(&self, client: &GpuClient) -> Result<(), GpuError> {
        self.vectors.clear(client)?;
        self.costs.clear(client)
    }

    pub(crate) fn read(&self, client: &GpuClient) -> Result<(Vec<i32>, Vec<f32>), GpuError> {
        let ranges = [self.vectors.range(), self.costs.range()];
        let pending = client.read_async_batch(&ranges)?;
        pending.finish_with(|slices| {
            let vectors = bytemuck::pod_collect_to_vec::<u8, i32>(slices[0]);
            let costs = bytemuck::pod_collect_to_vec::<u8, f32>(slices[1]);
            (vectors, costs)
        })
    }
}

/// Where a level's deviation predictor comes from on the GPU.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[expect(dead_code, reason = "used by motion tuner sites")]
pub(crate) enum PredictorSource<'a> {
    Camera {
        buffer: &'a GpuBuffer,
        camera_index: u32,
        scale: u32,
    },
    ParentMedian {
        parent: &'a GpuBuffer,
        parent_blocks_x: u32,
        parent_blocks_y: u32,
    },
}

/// GPU inputs needed to verify candidate search outputs against a baseline.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionVerifyContext<'a> {
    pub(crate) client: &'a GpuClient,
    pub(crate) centre: &'a GpuBuffer,
    pub(crate) neighbour: &'a GpuBuffer,
    pub(crate) guide_stats: BufferRange<'a>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) block: u32,
    pub(crate) step: u32,
    pub(crate) params: PassParams,
    pub(crate) predictor: PredictorSource<'a>,
    pub(crate) stats_v_index: u32,
    pub(crate) stats_area_index: u32,
}

/// Tolerances for verifying a motion search candidate against its baseline.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MotionVerifyPolicy {
    pub(crate) fidelity: Fidelity,
    pub(crate) max_mismatch_frac: f64,
    pub(crate) penalized_tie_rel: f32,
    pub(crate) penalized_tie_abs: f32,
    pub(crate) ssd_check_rel: f32,
}

/// Host-resident predictor data for CPU verification.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
enum HostPredictor<'a> {
    Camera {
        camera: &'a [f32],
        camera_index: u32,
        scale: u32,
    },
    ParentMedian {
        parent: &'a [i32],
        parent_blocks_x: u32,
        parent_blocks_y: u32,
    },
}

/// Host-resident guide planes and stats used when a candidate picks different vectors.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
struct HostVerifyData<'a> {
    centre: &'a [f32],
    neighbour: &'a [f32],
    quick_v: f32,
    quick_area: f32,
    width: u32,
    height: u32,
    block: u32,
    step: u32,
    params: PassParams,
    predictor: HostPredictor<'a>,
}

/// Verifies candidate motion-search outputs against baseline outputs on the GPU.
///
/// When all vectors match, costs are checked without reading back the guide planes. When any
/// block picks a different vector, the guide planes are read once to verify both the candidate's
/// reported SSD and its penalized objective.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn verify_motion_search_outputs(
    context: &MotionVerifyContext<'_>,
    policy: &MotionVerifyPolicy,
    baseline: &MotionSearchOutputs<'_>,
    candidate: &MotionSearchOutputs<'_>,
) -> Result<CompareResult, GpuError> {
    let (baseline_vecs, baseline_costs) = baseline.read(context.client)?;
    let (candidate_vecs, candidate_costs) = candidate.read(context.client)?;

    if let Some(early) = verify_fast_path(
        &baseline_vecs,
        &baseline_costs,
        &candidate_vecs,
        &candidate_costs,
        policy,
    ) {
        return Ok(early);
    }

    let guide_bytes = u64::from(context.width) * u64::from(context.height) * WORD_BYTES;
    let centre_range = context.centre.range(0, guide_bytes);
    let neighbour_range = context.neighbour.range(0, guide_bytes);

    let (centre, neighbour, stats, predictor_bytes) = match context.predictor {
        PredictorSource::Camera {
            buffer, camera_index, ..
        } => {
            let camera_bytes = u64::from((camera_index + 1) * AFFINE_WORDS) * WORD_BYTES;
            let camera_range = buffer.range(0, camera_bytes);
            let ranges = [centre_range, neighbour_range, context.guide_stats, camera_range];
            let pending = context.client.read_async_batch(&ranges)?;
            pending.finish_with(|slices| {
                let centre = bytemuck::pod_collect_to_vec::<u8, f32>(slices[0]);
                let neighbour = bytemuck::pod_collect_to_vec::<u8, f32>(slices[1]);
                let stats = bytemuck::pod_collect_to_vec::<u8, f32>(slices[2]);
                let predictor = slices[3].to_vec();
                (centre, neighbour, stats, predictor)
            })?
        },
        PredictorSource::ParentMedian {
            parent,
            parent_blocks_x,
            parent_blocks_y,
        } => {
            let parent_bytes = u64::from(parent_blocks_x * parent_blocks_y * 2) * WORD_BYTES;
            let parent_range = parent.range(0, parent_bytes);
            let ranges = [centre_range, neighbour_range, context.guide_stats, parent_range];
            let pending = context.client.read_async_batch(&ranges)?;
            pending.finish_with(|slices| {
                let centre = bytemuck::pod_collect_to_vec::<u8, f32>(slices[0]);
                let neighbour = bytemuck::pod_collect_to_vec::<u8, f32>(slices[1]);
                let stats = bytemuck::pod_collect_to_vec::<u8, f32>(slices[2]);
                let predictor = slices[3].to_vec();
                (centre, neighbour, stats, predictor)
            })?
        },
    };

    let v_idx = context.stats_v_index as usize;
    let area_idx = context.stats_area_index as usize;
    if v_idx >= stats.len() || area_idx >= stats.len() {
        let message = format!(
            "guide stats length {} is smaller than required indices ({v_idx}, {area_idx})",
            stats.len()
        );
        return Ok(CompareResult::Fail(message));
    }

    let quick_v = stats[v_idx];
    let quick_area = stats[area_idx];

    let verdict = match context.predictor {
        PredictorSource::Camera {
            camera_index, scale, ..
        } => {
            let camera: &[f32] = bytemuck::cast_slice(&predictor_bytes);
            let host = HostVerifyData {
                centre: &centre,
                neighbour: &neighbour,
                quick_v,
                quick_area,
                width: context.width,
                height: context.height,
                block: context.block,
                step: context.step,
                params: context.params,
                predictor: HostPredictor::Camera {
                    camera,
                    camera_index,
                    scale,
                },
            };
            verify_differing_blocks(
                &baseline_vecs,
                &baseline_costs,
                &candidate_vecs,
                &candidate_costs,
                &host,
                policy,
            )
        },
        PredictorSource::ParentMedian {
            parent_blocks_x,
            parent_blocks_y,
            ..
        } => {
            let parent: &[i32] = bytemuck::cast_slice(&predictor_bytes);
            let host = HostVerifyData {
                centre: &centre,
                neighbour: &neighbour,
                quick_v,
                quick_area,
                width: context.width,
                height: context.height,
                block: context.block,
                step: context.step,
                params: context.params,
                predictor: HostPredictor::ParentMedian {
                    parent,
                    parent_blocks_x,
                    parent_blocks_y,
                },
            };
            verify_differing_blocks(
                &baseline_vecs,
                &baseline_costs,
                &candidate_vecs,
                &candidate_costs,
                &host,
                policy,
            )
        },
    };

    Ok(verdict)
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn verify_fast_path(
    baseline_vecs: &[i32],
    baseline_costs: &[f32],
    candidate_vecs: &[i32],
    candidate_costs: &[f32],
    policy: &MotionVerifyPolicy,
) -> Option<CompareResult> {
    if baseline_vecs.len() != baseline_costs.len() * 2 {
        let message = format!(
            "baseline vector length {} does not match 2 * cost length {}",
            baseline_vecs.len(),
            baseline_costs.len()
        );
        return Some(CompareResult::Fail(message));
    }

    if candidate_vecs.len() != candidate_costs.len() * 2 {
        let message = format!(
            "candidate vector length {} does not match 2 * cost length {}",
            candidate_vecs.len(),
            candidate_costs.len()
        );
        return Some(CompareResult::Fail(message));
    }

    if baseline_costs.len() != candidate_costs.len() {
        let message = format!(
            "cost length mismatch: baseline {} vs candidate {}",
            baseline_costs.len(),
            candidate_costs.len()
        );
        return Some(CompareResult::Fail(message));
    }

    if let Some(index) = baseline_costs.iter().position(|cost| !cost.is_finite()) {
        let message = format!("baseline cost at block {index} is non-finite");
        return Some(CompareResult::Fail(message));
    }

    if let Some(index) = candidate_costs.iter().position(|cost| !cost.is_finite()) {
        let message = format!("candidate cost at block {index} is non-finite");
        return Some(CompareResult::Fail(message));
    }

    if policy.fidelity.class() == FidelityClass::Exact {
        if baseline_vecs != candidate_vecs {
            return Some(CompareResult::Fail("vectors are not bit identical".to_string()));
        }

        let costs_identical = baseline_costs
            .iter()
            .zip(candidate_costs)
            .all(|(expected, actual)| expected.to_bits() == actual.to_bits());
        if !costs_identical {
            return Some(CompareResult::Fail("costs are not bit identical".to_string()));
        }

        return Some(CompareResult::Pass);
    }

    if baseline_vecs == candidate_vecs {
        let verdict = check_normalized_costs(baseline_costs, candidate_costs, policy.fidelity);
        return Some(verdict);
    }

    None
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn verify_differing_blocks(
    baseline_vecs: &[i32],
    baseline_costs: &[f32],
    candidate_vecs: &[i32],
    candidate_costs: &[f32],
    host: &HostVerifyData<'_>,
    policy: &MotionVerifyPolicy,
) -> CompareResult {
    let blocks_x = host.width.div_ceil(host.step).max(1);
    let blocks = baseline_costs.len();
    let mut differing = Vec::new();
    let mut matching_base = Vec::new();
    let mut matching_cand = Vec::new();

    for block_index in 0..blocks {
        let vec_offset = block_index * 2;
        let same_vector = baseline_vecs[vec_offset] == candidate_vecs[vec_offset]
            && baseline_vecs[vec_offset + 1] == candidate_vecs[vec_offset + 1];
        if same_vector {
            matching_base.push(baseline_costs[block_index]);
            matching_cand.push(candidate_costs[block_index]);
        } else {
            differing.push(block_index);
        }
    }

    let mismatch_frac = differing.len() as f64 / blocks.max(1) as f64;
    if mismatch_frac > policy.max_mismatch_frac {
        let message = format!(
            "differing vector fraction {mismatch_frac:.4} ({}/{blocks}) exceeds limit {:.4}",
            differing.len(),
            policy.max_mismatch_frac
        );
        return CompareResult::Fail(message);
    }

    if !matching_base.is_empty() {
        let matching_verdict = check_normalized_costs(&matching_base, &matching_cand, policy.fidelity);
        if !matching_verdict.passed() {
            return matching_verdict;
        }
    }

    let margin = ((host.block - host.step) / 2) as i32;
    for block_index in differing {
        let block_x = block_index as u32 % blocks_x;
        let block_y = block_index as u32 / blocks_x;
        let origin_x = (block_x * host.step) as i32 - margin;
        let origin_y = (block_y * host.step) as i32 - margin;

        let vec_offset = block_index * 2;
        let base_dx = baseline_vecs[vec_offset];
        let base_dy = baseline_vecs[vec_offset + 1];
        let cand_dx = candidate_vecs[vec_offset];
        let cand_dy = candidate_vecs[vec_offset + 1];

        let base_cost = baseline_costs[block_index];
        let cand_cost = candidate_costs[block_index];
        let true_cand_ssd = block_ssd(
            host.centre,
            host.neighbour,
            host.width,
            host.height,
            host.block,
            origin_x,
            origin_y,
            cand_dx,
            cand_dy,
        );
        let ssd_tolerance = (policy.ssd_check_rel * true_cand_ssd.abs()).max(SSD_CHECK_ABS);
        let ssd_error = (cand_cost - true_cand_ssd).abs();
        if ssd_error > ssd_tolerance {
            let message = format!(
                "block {block_index} reported SSD {cand_cost} differs from true SSD {true_cand_ssd} by {ssd_error}"
            );
            return CompareResult::Fail(message);
        }

        let energy = block_energy(
            host.centre,
            host.width,
            host.height,
            host.block,
            origin_x,
            origin_y,
        );
        let weight = compute_penalty_weight(host.block, energy, host.quick_v, host.quick_area, host.params);
        let (pred_x, pred_y) = predictor_for_block(&host.predictor, block_x, block_y, host);

        let base_dev = l1_distance(base_dx, base_dy, pred_x, pred_y);
        let cand_dev = l1_distance(cand_dx, cand_dy, pred_x, pred_y);
        let base_pen = base_cost + weight * base_dev as f32;
        let cand_pen = cand_cost + weight * cand_dev as f32;
        let pen_margin = (policy.penalized_tie_rel * base_pen.abs()).max(policy.penalized_tie_abs);
        if cand_pen > base_pen + pen_margin {
            let message = format!(
                "block {block_index} penalized cost {cand_pen} exceeds baseline {base_pen} + {pen_margin}"
            );
            return CompareResult::Fail(message);
        }
    }

    CompareResult::Pass
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn check_normalized_costs(baseline: &[f32], candidate: &[f32], fidelity: Fidelity) -> CompareResult {
    let max_base = baseline.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    let scale = max_base.max(1.0);
    let inv_scale = 1.0 / scale;

    let norm_base: Vec<f32> = baseline.iter().map(|cost| cost * inv_scale).collect();
    let norm_cand: Vec<f32> = candidate.iter().map(|cost| cost * inv_scale).collect();
    let diff = diff_plane(&norm_base, &norm_cand);

    fidelity.judge(&[diff])
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn clamp_coord(value: i32, limit: u32) -> usize {
    let last = limit as i32 - 1;
    value.clamp(0, last) as usize
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes exact block SSD from guide planes, geometry, and motion vector"
)]
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn block_ssd(
    centre: &[f32],
    neighbour: &[f32],
    width: u32,
    height: u32,
    block: u32,
    origin_x: i32,
    origin_y: i32,
    dx: i32,
    dy: i32,
) -> f32 {
    let stride = width as usize;
    let mut ssd = 0.0_f64;

    for row in 0..block as i32 {
        let cy = clamp_coord(origin_y + row, height);
        let my = clamp_coord(origin_y + dy + row, height);
        let centre_row = cy * stride;
        let moved_row = my * stride;

        for col in 0..block as i32 {
            let cx = clamp_coord(origin_x + col, width);
            let mx = clamp_coord(origin_x + dx + col, width);
            let diff = f64::from(neighbour[moved_row + mx] - centre[centre_row + cx]);
            ssd += diff * diff;
        }
    }

    ssd as f32
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn block_energy(centre: &[f32], width: u32, height: u32, block: u32, origin_x: i32, origin_y: i32) -> f32 {
    let stride = width as usize;
    let pixels = f64::from(block * block);
    let mut total = 0.0_f64;

    for row in 0..block as i32 {
        let cy = clamp_coord(origin_y + row, height);
        let centre_row = cy * stride;

        for col in 0..block as i32 {
            let cx = clamp_coord(origin_x + col, width);
            total += f64::from(centre[centre_row + cx]);
        }
    }

    let mean = total / pixels;
    let mut energy = 0.0_f64;

    for row in 0..block as i32 {
        let cy = clamp_coord(origin_y + row, height);
        let centre_row = cy * stride;

        for col in 0..block as i32 {
            let cx = clamp_coord(origin_x + col, width);
            let dev = f64::from(centre[centre_row + cx]) - mean;
            energy += dev * dev;
        }
    }

    energy as f32
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn compute_penalty_weight(block: u32, energy: f32, quick_v: f32, quick_area: f32, params: PassParams) -> f32 {
    let pixels = (block * block) as f32;
    let noise_energy = (quick_v * pixels).max(MIN_NOISE_ENERGY);
    let spread = (8.0 * pixels * quick_area).sqrt();
    let damping = 1.0 + (energy / noise_energy) / params.ratio_knee;
    let lambda = (params.lambda_flat / damping).max(params.lambda_min);

    lambda * quick_v * spread
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn predictor_for_block(
    source: &HostPredictor<'_>,
    block_x: u32,
    block_y: u32,
    host: &HostVerifyData<'_>,
) -> (i32, i32) {
    match source {
        HostPredictor::Camera {
            camera,
            camera_index,
            scale,
        } => scaled_camera_vector(
            camera,
            *camera_index,
            block_x,
            block_y,
            host.step,
            *scale,
            host.width,
            host.height,
        ),
        HostPredictor::ParentMedian {
            parent,
            parent_blocks_x,
            parent_blocks_y,
        } => parent_median(
            parent,
            block_x / 2,
            block_y / 2,
            *parent_blocks_x,
            *parent_blocks_y,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the shader scaled_camera_vector signature"
)]
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn scaled_camera_vector(
    camera: &[f32],
    camera_index: u32,
    block_x: u32,
    block_y: u32,
    step: u32,
    scale: u32,
    width: u32,
    height: u32,
) -> (i32, i32) {
    let base = (camera_index * AFFINE_WORDS) as usize;
    let m00 = camera[base];
    let m01 = camera[base + 1];
    let m10 = camera[base + 2];
    let m11 = camera[base + 3];
    let tx = camera[base + 4];
    let ty = camera[base + 5];

    let half_step = step / 2;
    let mut centre_x = (block_x * step + half_step) as f32;
    let mut centre_y = (block_y * step + half_step) as f32;
    if scale > 1 {
        centre_x *= scale as f32;
        centre_y *= scale as f32;
    }

    let mapped_x = m00.mul_add(centre_x, m01 * centre_y) + tx;
    let mapped_y = m10.mul_add(centre_x, m11 * centre_y) + ty;

    let mut level_dx = mapped_x - centre_x;
    let mut level_dy = mapped_y - centre_y;
    if scale > 1 {
        let inverse_scale = 1.0 / scale as f32;
        level_dx *= inverse_scale;
        level_dy *= inverse_scale;
    }

    let limit_x = width as f32;
    let limit_y = height as f32;
    let capped_dx = level_dx.clamp(-limit_x, limit_x);
    let capped_dy = level_dy.clamp(-limit_y, limit_y);

    let rounded_dx = (capped_dx + 0.5).floor() as i32;
    let rounded_dy = (capped_dy + 0.5).floor() as i32;

    (rounded_dx, rounded_dy)
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn parent_median(
    parent: &[i32],
    parent_x: u32,
    parent_y: u32,
    parent_blocks_x: u32,
    parent_blocks_y: u32,
) -> (i32, i32) {
    let mut values_x = [0_i32; 9];
    let mut values_y = [0_i32; 9];

    for neighbour in 0..9 {
        let column = parent_x as i32 + (neighbour % 3) as i32 - 1;
        let row = parent_y as i32 + (neighbour / 3) as i32 - 1;
        let clamped_col = clamp_coord(column, parent_blocks_x);
        let clamped_row = clamp_coord(row, parent_blocks_y);
        let index = (clamped_row * parent_blocks_x as usize + clamped_col) * 2;
        values_x[neighbour] = parent[index];
        values_y[neighbour] = parent[index + 1];
    }

    values_x.sort_unstable();
    values_y.sort_unstable();

    (values_x[4], values_y[4])
}

#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by GPU motion tuner sites")
)]
fn l1_distance(dx: i32, dy: i32, pred_x: i32, pred_y: i32) -> i64 {
    (i64::from(dx) - i64::from(pred_x)).abs() + (i64::from(dy) - i64::from(pred_y)).abs()
}

#[cfg(test)]
mod tests {
    use av_gpu_client::tune::{DeviceLimits, Fidelity};

    use super::{
        HostPredictor,
        HostVerifyData,
        MotionVerifyPolicy,
        block_energy,
        block_ssd,
        compute_penalty_weight,
        supports_warp32,
        verify_differing_blocks,
        verify_fast_path,
    };
    use crate::motion::pass::params::PassParams;

    fn rounding_policy() -> MotionVerifyPolicy {
        MotionVerifyPolicy {
            fidelity: Fidelity::Rounding {
                min_psnr: 80.0,
                max_abs: 1.0e-3,
            },
            max_mismatch_frac: 0.25,
            penalized_tie_rel: 2.0e-3,
            penalized_tie_abs: 1.0e-4,
            ssd_check_rel: 1.0e-3,
        }
    }

    fn verify_host(
        baseline_vecs: &[i32],
        baseline_costs: &[f32],
        candidate_vecs: &[i32],
        candidate_costs: &[f32],
        host: &HostVerifyData<'_>,
        policy: &MotionVerifyPolicy,
    ) -> av_gpu_client::tune::CompareResult {
        if let Some(early) = verify_fast_path(
            baseline_vecs,
            baseline_costs,
            candidate_vecs,
            candidate_costs,
            policy,
        ) {
            return early;
        }

        verify_differing_blocks(
            baseline_vecs,
            baseline_costs,
            candidate_vecs,
            candidate_costs,
            host,
            policy,
        )
    }

    fn sample_planes(width: u32, height: u32) -> (Vec<f32>, Vec<f32>) {
        let len = (width * height) as usize;
        let mut centre = vec![0.0_f32; len];
        let mut neighbour = vec![0.0_f32; len];

        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                let value = ((x * 13 + y * 7) % 29) as f32 / 29.0;
                centre[idx] = value;
                neighbour[idx] = value;
            }
        }

        (centre, neighbour)
    }

    #[test]
    fn supports_warp32_checks_plane_range() {
        let limits = DeviceLimits {
            plane_size_min: 32,
            plane_size_max: 64,
            max_shared_bytes: 49_152,
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            compute_units: Some(20),
            f16_buffer: true,
            f16_arithmetic: true,
        };
        assert!(supports_warp32(&limits));

        let wave64_only = DeviceLimits {
            plane_size_min: 64,
            plane_size_max: 64,
            ..limits
        };
        assert!(!supports_warp32(&wave64_only));

        let sub16_only = DeviceLimits {
            plane_size_min: 8,
            plane_size_max: 16,
            ..limits
        };
        assert!(!supports_warp32(&sub16_only));
    }

    #[test]
    fn exact_policy_passes_identical_and_fails_different() {
        let policy = MotionVerifyPolicy {
            fidelity: Fidelity::Exact,
            ..rounding_policy()
        };
        let vecs = [1, -2, 0, 3];
        let costs = [1.5_f32, 2.25_f32];

        let pass = verify_fast_path(&vecs, &costs, &vecs, &costs, &policy);
        assert!(pass.expect("exact check returns early").passed());

        let diff_vecs = [1, -2, 1, 3];
        let fail_vecs = verify_fast_path(&vecs, &costs, &diff_vecs, &costs, &policy);
        assert!(!fail_vecs.expect("exact check returns early").passed());

        let diff_costs = [1.5_f32, 2.250001_f32];
        let fail_costs = verify_fast_path(&vecs, &costs, &vecs, &diff_costs, &policy);
        assert!(!fail_costs.expect("exact check returns early").passed());
    }

    #[test]
    fn non_finite_cost_fails() {
        let policy = rounding_policy();
        let vecs = [0, 0, 0, 0];
        let base_costs = [1.0_f32, 2.0_f32];
        let nan_costs = [1.0_f32, f32::NAN];
        let inf_costs = [f32::INFINITY, 2.0_f32];

        let nan_result = verify_fast_path(&vecs, &base_costs, &vecs, &nan_costs, &policy);
        assert!(!nan_result.expect("non-finite returns early").passed());

        let inf_result = verify_fast_path(&vecs, &base_costs, &vecs, &inf_costs, &policy);
        assert!(!inf_result.expect("non-finite returns early").passed());
    }

    #[test]
    fn matching_vectors_rounding_passes_small_drift_and_fails_large_drift() {
        let policy = rounding_policy();
        let vecs = [0, 0, 1, 1, -1, 2, 0, -1];
        let base_costs = [10.0_f32, 20.0_f32, 30.0_f32, 40.0_f32];
        let close_costs = [10.0001_f32, 20.0_f32, 29.9999_f32, 40.0002_f32];
        let drifted_costs = [10.5_f32, 20.0_f32, 30.0_f32, 40.0_f32];

        let pass = verify_fast_path(&vecs, &base_costs, &vecs, &close_costs, &policy);
        assert!(pass.expect("matching vectors return early").passed());

        let fail = verify_fast_path(&vecs, &base_costs, &vecs, &drifted_costs, &policy);
        assert!(!fail.expect("matching vectors return early").passed());
    }

    #[test]
    fn differing_vector_strictly_better_passes() {
        let width = 32;
        let height = 32;
        let block = 16;
        let step = 8;
        let (centre, neighbour) = sample_planes(width, height);
        let parent = vec![0_i32; 8];
        let host = HostVerifyData {
            centre: &centre,
            neighbour: &neighbour,
            quick_v: 1.0e-4,
            quick_area: 1.0,
            width,
            height,
            block,
            step,
            params: PassParams::default(),
            predictor: HostPredictor::ParentMedian {
                parent: &parent,
                parent_blocks_x: 2,
                parent_blocks_y: 2,
            },
        };

        let blocks = 16;
        let mut base_vecs = vec![0_i32; blocks * 2];
        let mut base_costs = vec![0.0_f32; blocks];
        let cand_vecs = vec![0_i32; blocks * 2];
        let cand_costs = vec![0.0_f32; blocks];

        // Block 0 baseline picks a worse vector (1, 0), while candidate picks exact (0, 0).
        base_vecs[0] = 1;
        base_vecs[1] = 0;
        base_costs[0] = block_ssd(&centre, &neighbour, width, height, block, -4, -4, 1, 0);

        let verdict = verify_host(
            &base_vecs,
            &base_costs,
            &cand_vecs,
            &cand_costs,
            &host,
            &rounding_policy(),
        );
        assert!(verdict.passed(), "strictly better candidate failed: {verdict:?}");
    }

    #[test]
    fn differing_vector_tied_penalized_cost_with_differing_raw_ssd_passes() {
        let width = 16;
        let height = 16;
        let block = 8;
        let step = 4;
        let params = PassParams::default();
        let quick_v = 0.01;
        let quick_area = 1.0;

        // Constant centre plane so energy == 0 and every shift has predictable SSD.
        let centre = vec![0.5_f32; (width * height) as usize];
        let mut neighbour = vec![0.5_f32; (width * height) as usize];

        let energy = block_energy(&centre, width, height, block, -2, -2);
        let weight = compute_penalty_weight(block, energy, quick_v, quick_area, params);

        // Perturb pixel (6, 5) so vector (1, 0) has raw SSD == weight while (0, 0) has raw SSD == 0.
        // With predictor (1, 0), both vectors have penalized cost == weight despite different raw SSDs.
        let delta = weight.sqrt();
        neighbour[(5 * width + 6) as usize] = 0.5 + delta;

        let camera = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let host = HostVerifyData {
            centre: &centre,
            neighbour: &neighbour,
            quick_v,
            quick_area,
            width,
            height,
            block,
            step,
            params,
            predictor: HostPredictor::Camera {
                camera: &camera,
                camera_index: 0,
                scale: 1,
            },
        };

        let blocks = 16;
        let mut base_vecs = vec![0_i32; blocks * 2];
        let mut base_costs = vec![0.0_f32; blocks];
        let mut cand_vecs = vec![0_i32; blocks * 2];
        let mut cand_costs = vec![0.0_f32; blocks];

        base_vecs[0] = 1;
        base_vecs[1] = 0;
        base_costs[0] = block_ssd(&centre, &neighbour, width, height, block, -2, -2, 1, 0);

        cand_vecs[0] = 0;
        cand_vecs[1] = 0;
        cand_costs[0] = block_ssd(&centre, &neighbour, width, height, block, -2, -2, 0, 0);
        assert!((base_costs[0] - cand_costs[0]).abs() > 0.01);

        let verdict = verify_host(
            &base_vecs,
            &base_costs,
            &cand_vecs,
            &cand_costs,
            &host,
            &rounding_policy(),
        );
        assert!(verdict.passed(), "tied penalized cost failed: {verdict:?}");
    }

    #[test]
    fn differing_vector_corrupted_ssd_fails() {
        let width = 32;
        let height = 32;
        let block = 16;
        let step = 8;
        let (centre, neighbour) = sample_planes(width, height);
        let parent = vec![0_i32; 8];
        let host = HostVerifyData {
            centre: &centre,
            neighbour: &neighbour,
            quick_v: 1.0e-4,
            quick_area: 1.0,
            width,
            height,
            block,
            step,
            params: PassParams::default(),
            predictor: HostPredictor::ParentMedian {
                parent: &parent,
                parent_blocks_x: 2,
                parent_blocks_y: 2,
            },
        };

        let blocks = 16;
        let base_vecs = vec![0_i32; blocks * 2];
        let base_costs = vec![0.0_f32; blocks];
        let mut cand_vecs = vec![0_i32; blocks * 2];
        let mut cand_costs = vec![0.0_f32; blocks];

        cand_vecs[0] = 1;
        cand_vecs[1] = 0;
        // Lie about the SSD (claim 0.0 when true SSD for shift (1, 0) is much larger).
        cand_costs[0] = 0.0;

        let verdict = verify_host(
            &base_vecs,
            &base_costs,
            &cand_vecs,
            &cand_costs,
            &host,
            &rounding_policy(),
        );
        assert!(!verdict.passed());
    }

    #[test]
    fn differing_vector_worse_penalized_cost_fails() {
        let width = 32;
        let height = 32;
        let block = 16;
        let step = 8;
        let (centre, neighbour) = sample_planes(width, height);
        let parent = vec![0_i32; 8];
        let host = HostVerifyData {
            centre: &centre,
            neighbour: &neighbour,
            quick_v: 1.0e-4,
            quick_area: 1.0,
            width,
            height,
            block,
            step,
            params: PassParams::default(),
            predictor: HostPredictor::ParentMedian {
                parent: &parent,
                parent_blocks_x: 2,
                parent_blocks_y: 2,
            },
        };

        let blocks = 16;
        let base_vecs = vec![0_i32; blocks * 2];
        let base_costs = vec![0.0_f32; blocks];
        let mut cand_vecs = vec![0_i32; blocks * 2];
        let mut cand_costs = vec![0.0_f32; blocks];

        cand_vecs[0] = 1;
        cand_vecs[1] = 0;
        cand_costs[0] = block_ssd(&centre, &neighbour, width, height, block, -4, -4, 1, 0);

        let verdict = verify_host(
            &base_vecs,
            &base_costs,
            &cand_vecs,
            &cand_costs,
            &host,
            &rounding_policy(),
        );
        assert!(!verdict.passed());
    }

    #[test]
    fn differing_vector_mismatch_fraction_exceeded_fails() {
        let width = 32;
        let height = 32;
        let block = 16;
        let step = 8;
        let (centre, neighbour) = sample_planes(width, height);
        let parent = vec![0_i32; 8];
        let host = HostVerifyData {
            centre: &centre,
            neighbour: &neighbour,
            quick_v: 1.0e-4,
            quick_area: 1.0,
            width,
            height,
            block,
            step,
            params: PassParams::default(),
            predictor: HostPredictor::ParentMedian {
                parent: &parent,
                parent_blocks_x: 2,
                parent_blocks_y: 2,
            },
        };

        let blocks = 16;
        let mut base_vecs = vec![0_i32; blocks * 2];
        let mut base_costs = vec![0.0_f32; blocks];
        let cand_vecs = vec![0_i32; blocks * 2];
        let cand_costs = vec![0.0_f32; blocks];

        // 5 out of 16 blocks differ (0.3125 > 0.25 limit).
        for block_index in 0..5 {
            base_vecs[block_index * 2] = 1;
            base_costs[block_index] = 10.0;
        }

        let verdict = verify_host(
            &base_vecs,
            &base_costs,
            &cand_vecs,
            &cand_costs,
            &host,
            &rounding_policy(),
        );
        assert!(!verdict.passed());
    }
}
