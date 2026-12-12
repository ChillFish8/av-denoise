use av_gpu_client::tune::{DeviceLimits, Fidelity};

use crate::motion::pass::params::PassParams;
use crate::tune::sites::motion_common::{
    HostPredictor,
    HostVerifyData,
    MotionVerifyPolicy,
    block_energy,
    block_ssd,
    compute_penalty_weight,
    recalc_inherited_vector,
    supports_warp32,
    verify_differing_blocks,
    verify_fast_path,
};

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
        stats_v_scale: 1.0,
        stats_area_scale: 1.0,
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
        stats_v_scale: 1.0,
        stats_area_scale: 1.0,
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
        stats_v_scale: 1.0,
        stats_area_scale: 1.0,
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
        stats_v_scale: 1.0,
        stats_area_scale: 1.0,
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
        stats_v_scale: 1.0,
        stats_area_scale: 1.0,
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

#[test]
fn recalc_inherited_vector_blends_and_rounds_half_up() {
    // 2x2 parent grid of (dx, dy) vectors:
    // (0, 0) = (0, -2), (1, 0) = (2, 0)
    // (0, 1) = (0, -2), (1, 1) = (2, 0)
    let parent = [0, -2, 2, 0, 0, -2, 2, 0];

    // Fine block (0, 0): distance = 0 + 2 - 4 = -2 -> clamped to 0.0 -> (0, -2).
    assert_eq!(recalc_inherited_vector(&parent, 0, 0, 8, 4, 2, 2), (0, -2));

    // Fine block (1, 0): distance_x = 4 + 2 - 4 = 2 -> scaled_x = 0.25 -> dx = 0.5 -> floor(0.5 + 0.5) = 1.
    // dy = -2 + 0.25 * 2 = -1.5 -> floor(-1.5 + 0.5) = -1.
    assert_eq!(recalc_inherited_vector(&parent, 1, 0, 8, 4, 2, 2), (1, -1));

    // Fine block (2, 0): distance_x = 8 + 2 - 4 = 6 -> scaled_x = 0.75 -> dx = 1.5 -> floor(1.5 + 0.5) = 2.
    // dy = -2 + 0.75 * 2 = -0.5 -> floor(-0.5 + 0.5) = 0.
    assert_eq!(recalc_inherited_vector(&parent, 2, 0, 8, 4, 2, 2), (2, 0));

    // Fine block (3, 0): distance_x = 12 + 2 - 4 = 10 -> clamped to 1.0 -> (2, 0).
    assert_eq!(recalc_inherited_vector(&parent, 3, 0, 8, 4, 2, 2), (2, 0));
}

#[test]
fn differing_vector_uses_scaled_stats_and_recalc_inherited_predictor() {
    let width = 16;
    let height = 16;
    let block = 8;
    let step = 4;
    let params = PassParams::default();
    let raw_v = 0.05;
    let raw_area = 20.0;
    let v_scale = 0.2;
    let area_scale = 0.05;

    let centre = vec![0.5_f32; (width * height) as usize];
    let mut neighbour = vec![0.5_f32; (width * height) as usize];

    let energy = block_energy(&centre, width, height, block, -2, -2);
    let scaled_weight = compute_penalty_weight(block, energy, raw_v * v_scale, raw_area * area_scale, params);

    // Perturb pixel (6, 5) so shift (1, 0) has raw SSD == scaled_weight while (0, 0) has raw SSD == 0.
    // With parent (1, 0) everywhere, RecalcInherited predicts (1, 0), so (1, 0) and (0, 0) tie
    // under the scaled stats weight.
    let delta = scaled_weight.sqrt();
    neighbour[(5 * width + 6) as usize] = 0.5 + delta;

    let parent = [1, 0, 1, 0, 1, 0, 1, 0];
    let host_scaled = HostVerifyData {
        centre: &centre,
        neighbour: &neighbour,
        quick_v: raw_v,
        quick_area: raw_area,
        stats_v_scale: v_scale,
        stats_area_scale: area_scale,
        width,
        height,
        block,
        step,
        params,
        predictor: HostPredictor::RecalcInherited {
            parent: &parent,
            parent_blocks_x: 2,
            parent_blocks_y: 2,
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

    let verdict_scaled = verify_host(
        &base_vecs,
        &base_costs,
        &cand_vecs,
        &cand_costs,
        &host_scaled,
        &rounding_policy(),
    );
    assert!(
        verdict_scaled.passed(),
        "scaled tie with RecalcInherited failed: {verdict_scaled:?}"
    );

    // Without scaling (1.0, 1.0), the penalty weight is much larger, so shifting away from (1, 0)
    // to (0, 0) has a strictly worse penalized cost and must fail.
    let host_unscaled = HostVerifyData {
        stats_v_scale: 1.0,
        stats_area_scale: 1.0,
        ..host_scaled
    };
    let verdict_unscaled = verify_host(
        &base_vecs,
        &base_costs,
        &cand_vecs,
        &cand_costs,
        &host_unscaled,
        &rounding_policy(),
    );
    assert!(
        !verdict_unscaled.passed(),
        "unscaled stats should reject larger penalty mismatch"
    );
}
