use super::reference::{
    assert_stabilise_gpu_cpu_parity,
    cpu_stabilise_blend,
    make_geom,
    run_stabilise_gpu,
    sample_catmull_rom_plane,
};
use crate::nl4d::stabilise::kernels::StabiliseGeometry;
use crate::nl4d::stabilise::{StabilizeSmoothing, StabilizeStrength};
use crate::testing::test_gpu_client;

fn analytic_texture_luma(coord_x: f32, coord_y: f32) -> f32 {
    let freq = std::f32::consts::FRAC_PI_4;
    let wave_x = 0.18 * (coord_x * freq).sin();
    let wave_y = 0.18 * (coord_y * freq).cos();
    (0.50 + wave_x + wave_y).clamp(0.05, 0.95)
}

fn analytic_texture_cr(coord_x: f32, coord_y: f32) -> f32 {
    let freq = std::f32::consts::FRAC_PI_4;
    let wave_x = 0.18 * (coord_x * freq + 0.35).cos();
    let wave_y = 0.18 * (coord_y * freq - 0.25).sin();
    (0.50 + wave_x + wave_y).clamp(0.05, 0.95)
}

fn render_shifted_plane(
    width: u32,
    height: u32,
    channels: u32,
    shift_x: f32,
    shift_y: f32,
    dc_offset: f32,
) -> Vec<f32> {
    let mut frame = vec![0.0_f32; (width * height * channels) as usize];

    for py in 0..height {
        for px in 0..width {
            let sample_x = px as f32 - shift_x;
            let sample_y = py as f32 - shift_y;
            let pixel = ((py * width + px) * channels) as usize;
            frame[pixel] = (analytic_texture_luma(sample_x, sample_y) + dc_offset).clamp(0.0, 1.0);
            if channels > 1 {
                frame[pixel + 1] = (analytic_texture_cr(sample_x, sample_y) + dc_offset).clamp(0.0, 1.0);
            }
        }
    }

    frame
}

fn build_uniform_mv(geom: &StabiliseGeometry, seed_x: f32, seed_y: f32) -> Vec<f32> {
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let mut mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];

    for nb_k in 0..geom.neighbours as usize {
        let base = nb_k * geom.mv_stride as usize;
        for block_idx in 0..blocks {
            mv[base + block_idx * 2] = seed_x;
            mv[base + block_idx * 2 + 1] = seed_y;
        }
    }

    mv
}

fn mean_squared_error(actual: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(actual.len(), reference.len(), "MSE slice length mismatch");
    let sum: f64 = actual
        .iter()
        .zip(reference.iter())
        .map(|(&act, &ref_val)| {
            let diff = f64::from(act) - f64::from(ref_val);
            diff * diff
        })
        .sum();

    (sum / actual.len() as f64) as f32
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes exact Catmull-Rom 8x8 block MSE for refinement monotonicity checks"
)]
fn block_catmull_rom_mse(
    centre: &[f32],
    neighbour: &[f32],
    width: u32,
    height: u32,
    channels: usize,
    bx: u32,
    by: u32,
    mv_x: f32,
    mv_y: f32,
) -> f32 {
    let origin_x = (bx * 4) as i32 - 2;
    let origin_y = (by * 4) as i32 - 2;
    let mut sum = [0.0_f64; 2];
    let mut valid = 0_u32;

    for local_y in 0..8_i32 {
        let py = origin_y + local_y;
        if py < 0 || py >= height as i32 {
            continue;
        }

        for local_x in 0..8_i32 {
            let px = origin_x + local_x;
            if px < 0 || px >= width as i32 {
                continue;
            }

            valid += 1;
            let pixel = (py as usize * width as usize + px as usize) * channels;
            for (lane, acc) in sum.iter_mut().enumerate().take(channels) {
                let sample = sample_catmull_rom_plane(
                    neighbour,
                    0,
                    width,
                    height,
                    channels,
                    lane,
                    px as f32 + mv_x,
                    py as f32 + mv_y,
                );
                let diff = f64::from(sample) - f64::from(centre[pixel + lane]);
                *acc += diff * diff;
            }
        }
    }

    let inv_valid = 1.0 / f64::from(valid);
    let mse0 = (sum[0] * inv_valid) as f32;
    if channels > 1 {
        let mse1 = (sum[1] * inv_valid) as f32;
        mse0.max(mse1)
    } else {
        mse0
    }
}

#[test]
fn ic_gn_recovers_subpixel_pan_on_luma_and_chroma() {
    let client = test_gpu_client();
    let width = 48_u32;
    let height = 40_u32;
    let shifts = [
        ((0.45_f32, -0.35_f32), (0.0_f32, 0.0_f32)),
        ((-1.10_f32, 0.85_f32), (-0.20_f32, 0.15_f32)),
    ];

    for channels in [1_u32, 2] {
        let geom = make_geom(width, height, channels, 1);
        let clean_centre = render_shifted_plane(width, height, channels, 0.0, 0.0, 0.0);

        for ((gt_x, gt_y), (seed_x, seed_y)) in shifts {
            let nb = render_shifted_plane(width, height, channels, gt_x, gt_y, 0.0);
            let mut ring = Vec::with_capacity(geom.ring_frames as usize * clean_centre.len());
            ring.extend_from_slice(&nb);
            ring.extend_from_slice(&clean_centre);
            ring.extend_from_slice(&nb);

            let seed_mv = build_uniform_mv(&geom, seed_x, seed_y);
            let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
            let slots = [0_u32, 2];

            assert_stabilise_gpu_cpu_parity(
                &client,
                &geom,
                StabilizeStrength::HIGH.preset(),
                StabilizeSmoothing::OFF,
                1,
                &ring,
                &seed_mv,
                &conf,
                &slots,
                1e-5,
            );

            let gpu = run_stabilise_gpu(
                &client,
                &geom,
                StabilizeStrength::HIGH.preset(),
                StabilizeSmoothing::OFF,
                1,
                &ring,
                &seed_mv,
                &conf,
                &slots,
            );

            for by in 2..(geom.blocks_y - 2) {
                for bx in 2..(geom.blocks_x - 2) {
                    let block_idx = (by * geom.blocks_x + bx) as usize;
                    for nb_k in 0..geom.neighbours as usize {
                        let mv_idx = nb_k * geom.mv_stride as usize + block_idx * 2;
                        let ref_x = gpu.refined_mv[mv_idx];
                        let ref_y = gpu.refined_mv[mv_idx + 1];

                        assert!(
                            (ref_x - gt_x).abs() < 0.05 && (ref_y - gt_y).abs() < 0.05,
                            "ch={channels} gt=({gt_x},{gt_y}) block=({bx},{by}) nb={nb_k} failed to converge: got ({ref_x},{ref_y})"
                        );

                        let mse_seed = block_catmull_rom_mse(
                            &clean_centre,
                            &nb,
                            width,
                            height,
                            channels as usize,
                            bx,
                            by,
                            seed_x,
                            seed_y,
                        );
                        let mse_ref = block_catmull_rom_mse(
                            &clean_centre,
                            &nb,
                            width,
                            height,
                            channels as usize,
                            bx,
                            by,
                            ref_x,
                            ref_y,
                        );
                        assert!(
                            mse_ref < mse_seed,
                            "ch={channels} block=({bx},{by}) refined MSE ({mse_ref}) must be strictly below seed MSE ({mse_seed})"
                        );
                    }
                }
            }

            let unrefined_out = cpu_stabilise_blend(&geom, 1, &ring, &seed_mv, &gpu.block_weights, &slots);
            let mse_refined_out = mean_squared_error(&gpu.output, &clean_centre);
            let mse_unrefined_out = mean_squared_error(&unrefined_out, &clean_centre);
            assert!(
                mse_refined_out < mse_unrefined_out,
                "ch={channels} gt=({gt_x},{gt_y}) refined blend MSE ({mse_refined_out}) must be strictly below unrefined seed blend ({mse_unrefined_out})"
            );
        }
    }
}

#[test]
fn monotonic_l2_acceptance_never_degrades_exact_or_adversarial_seeds() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 1);
    let slots = [0_u32, 2];
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];

    // Exact ground-truth seed (mse_seed == 0.0) must keep refined_mv bit-identical to seed_mv.
    let clean = render_shifted_plane(width, height, 1, 0.0, 0.0, 0.0);
    let mut exact_ring = Vec::with_capacity(geom.ring_frames as usize * clean.len());
    for _ in 0..geom.ring_frames {
        exact_ring.extend_from_slice(&clean);
    }

    let exact_seed = build_uniform_mv(&geom, 0.0, 0.0);
    let exact_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::MEDIUM.preset(),
        StabilizeSmoothing::OFF,
        1,
        &exact_ring,
        &exact_seed,
        &conf,
        &slots,
    );
    assert_eq!(
        exact_gpu.refined_mv, exact_seed,
        "exact zero-MSE seed must preserve refined_mv bit-identically"
    );

    // Adversarial conflicting-texture neighbour: every block must satisfy mse(final_mv) <= mse(seed_mv).
    let mut conflicting_nb = vec![0.0_f32; clean.len()];
    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            let checker = if ((px + py) & 1) == 0 { 0.12_f32 } else { -0.12_f32 };
            let opposite = 1.0 - analytic_texture_luma(px as f32 * 1.3 + 2.5, py as f32 * 0.7 - 1.5);
            conflicting_nb[idx] = (opposite + checker).clamp(0.05, 0.95);
        }
    }

    let mut adv_ring = Vec::with_capacity(geom.ring_frames as usize * clean.len());
    adv_ring.extend_from_slice(&conflicting_nb);
    adv_ring.extend_from_slice(&clean);
    adv_ring.extend_from_slice(&conflicting_nb);

    let adv_seed = build_uniform_mv(&geom, 0.25, -0.30);
    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &adv_ring,
        &adv_seed,
        &conf,
        &slots,
        1e-5,
    );

    let adv_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &adv_ring,
        &adv_seed,
        &conf,
        &slots,
    );

    let mut kept_seed_blocks = 0_usize;
    for by in 0..geom.blocks_y {
        for bx in 0..geom.blocks_x {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            for nb_k in 0..geom.neighbours as usize {
                let mv_idx = nb_k * geom.mv_stride as usize + block_idx * 2;
                let seed_x = adv_seed[mv_idx];
                let seed_y = adv_seed[mv_idx + 1];
                let ref_x = adv_gpu.refined_mv[mv_idx];
                let ref_y = adv_gpu.refined_mv[mv_idx + 1];

                if ref_x.to_bits() == seed_x.to_bits() && ref_y.to_bits() == seed_y.to_bits() {
                    kept_seed_blocks += 1;
                }

                let mse_seed =
                    block_catmull_rom_mse(&clean, &conflicting_nb, width, height, 1, bx, by, seed_x, seed_y);
                let mse_ref =
                    block_catmull_rom_mse(&clean, &conflicting_nb, width, height, 1, bx, by, ref_x, ref_y);
                assert!(
                    mse_ref <= mse_seed + 1e-6,
                    "adversarial block ({bx},{by}) nb={nb_k} degraded MSE: ref={mse_ref} > seed={mse_seed}"
                );
            }
        }
    }

    assert!(
        kept_seed_blocks > 0,
        "adversarial texture must trigger monotonic rejection on at least one block"
    );
}

#[test]
fn ic_gn_shift_clamps_strictly_within_one_point_five_pixels() {
    let client = test_gpu_client();
    let width = 48_u32;
    let height = 40_u32;
    let geom = make_geom(width, height, 1, 1);

    // Broad low-frequency wave shifted by (+2.5, -2.5) drives unconstrained IC-GN past +/-1.5 px
    // while strictly reducing MSE at the +/-1.5 px clamp boundary.
    let frame_elems = (width * height) as usize;
    let mut centre = vec![0.0_f32; frame_elems];
    let mut large_shift_nb = vec![0.0_f32; frame_elems];
    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            let x_f = px as f32;
            let y_f = py as f32;
            centre[idx] = (0.50 + 0.22 * (x_f * 0.30).sin() + 0.22 * (y_f * 0.30).cos()).clamp(0.05, 0.95);
            large_shift_nb[idx] =
                (0.50 + 0.22 * ((x_f - 2.5) * 0.30).sin() + 0.22 * ((y_f + 2.5) * 0.30).cos())
                    .clamp(0.05, 0.95);
        }
    }

    let mut ring = Vec::with_capacity(geom.ring_frames as usize * frame_elems);
    ring.extend_from_slice(&large_shift_nb);
    ring.extend_from_slice(&centre);
    ring.extend_from_slice(&large_shift_nb);

    let seed_mv = build_uniform_mv(&geom, 0.20, -0.35);
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 2];

    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &seed_mv,
        &conf,
        &slots,
        1e-5,
    );

    let gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &seed_mv,
        &conf,
        &slots,
    );

    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let mut max_dx = 0.0_f32;
    let mut max_dy = 0.0_f32;
    for nb_k in 0..geom.neighbours as usize {
        for block_idx in 0..blocks {
            let mv_idx = nb_k * geom.mv_stride as usize + block_idx * 2;
            let dx = (gpu.refined_mv[mv_idx] - seed_mv[mv_idx]).abs();
            let dy = (gpu.refined_mv[mv_idx + 1] - seed_mv[mv_idx + 1]).abs();
            max_dx = max_dx.max(dx);
            max_dy = max_dy.max(dy);
            assert!(
                dx <= 1.5 + 1e-6 && dy <= 1.5 + 1e-6,
                "block {block_idx} nb={nb_k} exceeded +/-1.5 px IC clamp: dx={dx}, dy={dy}"
            );
        }
    }

    assert!(
        max_dx >= 1.5 - 1e-5 && max_dy >= 1.5 - 1e-5,
        "1.5 px clamp boundary must be actively exercised: max_dx={max_dx}, max_dy={max_dy}"
    );
}

#[test]
fn flat_block_and_1d_edge_regularization_prevent_drift() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let slots = [0_u32, 2];
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];

    // Flat block with tiny noise (< IC_MIN_EIGEN_PER_CH) must keep exact seed_mv with zero drift.
    let mut flat_centre = vec![0.50_f32; frame_elems];
    let mut flat_nb = vec![0.50_f32; frame_elems];
    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            let sign = if ((px + py) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
            flat_centre[idx] = 0.50 + sign * (0.15 / 255.0);
            flat_nb[idx] = 0.50 - sign * (0.15 / 255.0);
        }
    }

    let mut flat_ring = Vec::with_capacity(geom.ring_frames as usize * frame_elems);
    flat_ring.extend_from_slice(&flat_nb);
    flat_ring.extend_from_slice(&flat_centre);
    flat_ring.extend_from_slice(&flat_nb);

    let flat_seed = build_uniform_mv(&geom, 0.35, -0.25);
    let flat_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &flat_ring,
        &flat_seed,
        &conf,
        &slots,
    );
    assert_eq!(
        flat_gpu.refined_mv, flat_seed,
        "flat block below IC_MIN_EIGEN_PER_CH must keep exact seed MV with zero drift"
    );

    // Pure vertical 1D pattern (zero y-gradient) shifted horizontally by +0.5 px must refine vx without tangent vy drift.
    let mut edge_centre = vec![0.0_f32; frame_elems];
    let mut edge_nb = vec![0.0_f32; frame_elems];
    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            edge_centre[idx] = 0.50 + 0.22 * (px as f32 * 0.78).sin();
            edge_nb[idx] = 0.50 + 0.22 * ((px as f32 - 0.5) * 0.78).sin();
        }
    }

    let mut edge_ring = Vec::with_capacity(geom.ring_frames as usize * frame_elems);
    edge_ring.extend_from_slice(&edge_nb);
    edge_ring.extend_from_slice(&edge_centre);
    edge_ring.extend_from_slice(&edge_nb);

    let seed_vy = 0.25_f32;
    let edge_seed = build_uniform_mv(&geom, 0.0, seed_vy);
    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &edge_ring,
        &edge_seed,
        &conf,
        &slots,
        1e-5,
    );

    let edge_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &edge_ring,
        &edge_seed,
        &conf,
        &slots,
    );

    let edge_bx = 4_u32;
    for by in 2..(geom.blocks_y - 2) {
        let block_idx = (by * geom.blocks_x + edge_bx) as usize;
        for nb_k in 0..geom.neighbours as usize {
            let mv_idx = nb_k * geom.mv_stride as usize + block_idx * 2;
            let ref_x = edge_gpu.refined_mv[mv_idx];
            let ref_y = edge_gpu.refined_mv[mv_idx + 1];
            assert!(
                (ref_x - 0.5).abs() < 0.05,
                "1D vertical edge block ({edge_bx},{by}) nb={nb_k} failed normal refinement: vx={ref_x}"
            );
            assert!(
                (ref_y - seed_vy).abs() < 1e-5,
                "1D vertical edge block ({edge_bx},{by}) nb={nb_k} drifted along tangent: vy={ref_y} vs seed={seed_vy}"
            );
        }
    }
}

#[test]
fn mean_removed_ic_gn_is_invariant_to_linear_brightness_offset() {
    let client = test_gpu_client();
    let width = 48_u32;
    let height = 40_u32;
    let geom = make_geom(width, height, 1, 1);
    let gt_x = 0.55_f32;
    let gt_y = -0.45_f32;
    let dc_offset = 2.0 / 255.0;

    let centre = render_shifted_plane(width, height, 1, 0.0, 0.0, 0.0);
    let shifted_bright_nb = render_shifted_plane(width, height, 1, gt_x, gt_y, dc_offset);
    let mut ring = Vec::with_capacity(geom.ring_frames as usize * centre.len());
    ring.extend_from_slice(&shifted_bright_nb);
    ring.extend_from_slice(&centre);
    ring.extend_from_slice(&shifted_bright_nb);

    let seed_mv = build_uniform_mv(&geom, 0.0, 0.0);
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 2];

    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &seed_mv,
        &conf,
        &slots,
        1e-5,
    );

    let gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &seed_mv,
        &conf,
        &slots,
    );

    for by in 2..(geom.blocks_y - 2) {
        for bx in 2..(geom.blocks_x - 2) {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            let ref_x = gpu.refined_mv[block_idx * 2];
            let ref_y = gpu.refined_mv[block_idx * 2 + 1];
            assert!(
                (ref_x - gt_x).abs() < 0.05 && (ref_y - gt_y).abs() < 0.05,
                "DC offset +2/255 biased IC-GN at block ({bx},{by}): got ({ref_x},{ref_y}) vs ({gt_x},{gt_y})"
            );
        }
    }
}

#[test]
fn chroma_two_channel_cr_only_texture_drives_joint_ic_gn() {
    let client = test_gpu_client();
    let width = 48_u32;
    let height = 40_u32;
    let geom = make_geom(width, height, 2, 1);
    let frame_elems = (width * height * 2) as usize;
    let gt_x = 0.60_f32;
    let gt_y = -0.50_f32;

    let mut centre = vec![0.50_f32; frame_elems];
    let mut nb = vec![0.50_f32; frame_elems];
    for py in 0..height {
        for px in 0..width {
            let pixel = ((py * width + px) * 2) as usize;
            centre[pixel] = 0.50;
            centre[pixel + 1] = analytic_texture_cr(px as f32, py as f32);
            nb[pixel] = 0.50;
            nb[pixel + 1] = analytic_texture_cr(px as f32 - gt_x, py as f32 - gt_y);
        }
    }

    let mut ring = Vec::with_capacity(geom.ring_frames as usize * frame_elems);
    ring.extend_from_slice(&nb);
    ring.extend_from_slice(&centre);
    ring.extend_from_slice(&nb);

    let seed_mv = build_uniform_mv(&geom, 0.0, 0.0);
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 2];

    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &seed_mv,
        &conf,
        &slots,
        1e-5,
    );

    let gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &seed_mv,
        &conf,
        &slots,
    );

    for by in 2..(geom.blocks_y - 2) {
        for bx in 2..(geom.blocks_x - 2) {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            let ref_x = gpu.refined_mv[block_idx * 2];
            let ref_y = gpu.refined_mv[block_idx * 2 + 1];
            assert!(
                (ref_x - gt_x).abs() < 0.05 && (ref_y - gt_y).abs() < 0.05,
                "Cr-only texture failed to drive 2-channel IC-GN at block ({bx},{by}): got ({ref_x},{ref_y})"
            );
        }
    }
}
