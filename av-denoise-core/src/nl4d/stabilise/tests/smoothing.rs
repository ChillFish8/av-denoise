use super::reference::{assert_stabilise_gpu_cpu_parity, make_geom, run_stabilise_gpu, synthetic_ring};
use crate::nl4d::stabilise::{StabilisePreset, StabilizeSmoothing, StabilizeStrength};
use crate::testing::test_gpu_client;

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

#[test]
fn smoothing_off_matches_preset_baseline_bit_identically_across_all_strengths() {
    let client = test_gpu_client();
    let geom = make_geom(32, 24, 2, 2);
    let ring = synthetic_ring(geom.width, geom.height, geom.channels, geom.ring_frames);
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let mut mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let mut conf = vec![0.0_f32; (geom.neighbours * geom.conf_stride) as usize];

    for nb_k in 0..geom.neighbours as usize {
        for block_idx in 0..blocks {
            let phase = (nb_k * 11 + block_idx * 7) as f32;
            mv[nb_k * geom.mv_stride as usize + block_idx * 2] = 0.45 * (phase * 0.19).sin();
            mv[nb_k * geom.mv_stride as usize + block_idx * 2 + 1] = 0.45 * (phase * 0.23).cos();
            conf[nb_k * geom.conf_stride as usize + block_idx] =
                -0.10 + 1.05 * ((nb_k + block_idx) % 5) as f32 / 4.0;
        }
    }

    let slots = [0_u32, 1, 3, 4];

    for strength in StabilizeStrength::ALL {
        let preset = strength.preset();
        let resolved = preset.resolve(StabilizeSmoothing::OFF);
        let baseline = StabilisePreset {
            th_mad: resolved.th_mad,
            max_blend: resolved.max_blend,
            conf_floor: resolved.conf_floor,
        };

        assert_stabilise_gpu_cpu_parity(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
            1e-5,
        );

        let gpu_off = run_stabilise_gpu(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
        );
        let gpu_baseline = run_stabilise_gpu(
            &client,
            &geom,
            baseline,
            StabilizeSmoothing::OFF,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
        );

        assert_eq!(
            gpu_off.refined_mv, gpu_baseline.refined_mv,
            "{strength} smoothing=OFF refined_mv must match preset baseline bit-identically"
        );
        assert_eq!(
            gpu_off.block_weights, gpu_baseline.block_weights,
            "{strength} smoothing=OFF block_weights must match preset baseline bit-identically"
        );
        assert_eq!(
            gpu_off.output, gpu_baseline.output,
            "{strength} smoothing=OFF output must match preset baseline bit-identically"
        );
    }
}

#[test]
fn smoothing_increases_temporal_blending_monotonically_on_moderate_rms_texture() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let slots = [0_u32, 1, 3, 4];
    let levels = [0_u8, 2, 5, 8, 10];

    let mut clean = vec![0.0_f32; frame_elems];
    for py in 0..height {
        for px in 0..width {
            let value = 0.50
                + 0.16 * (px as f32 * 0.31).sin() * (py as f32 * 0.27).cos()
                + 0.08 * (px as f32 * 0.19 + py as f32 * 0.23).cos();
            clean[(py * width + px) as usize] = value.clamp(0.10, 0.90);
        }
    }

    for strength in [StabilizeStrength::MEDIUM, StabilizeStrength::HIGH] {
        let preset = strength.preset();
        let delta = 0.85 * preset.th_mad;

        let mut noisy_centre = vec![0.0_f32; frame_elems];
        for (idx, &clean_val) in clean.iter().enumerate() {
            let sign = if ((idx + idx / width as usize) & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            noisy_centre[idx] = (clean_val + sign * delta).clamp(0.0, 1.0);
        }

        let mut ring = Vec::with_capacity(5 * frame_elems);
        ring.extend_from_slice(&clean);
        ring.extend_from_slice(&clean);
        ring.extend_from_slice(&noisy_centre);
        ring.extend_from_slice(&clean);
        ring.extend_from_slice(&clean);

        let mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
        let conf = vec![0.10_f32; (geom.neighbours * geom.conf_stride) as usize];

        let mut prev_mean_weight = -1.0_f32;
        let mut prev_mse = f32::INFINITY;

        for level in levels {
            let smoothing = StabilizeSmoothing::new(level).expect("valid smoothing level");
            assert_stabilise_gpu_cpu_parity(
                &client, &geom, preset, smoothing, 2, &ring, &mv, &conf, &slots, 1e-5,
            );

            let gpu = run_stabilise_gpu(&client, &geom, preset, smoothing, 2, &ring, &mv, &conf, &slots);
            let blocks = (geom.blocks_x * geom.blocks_y) as usize;
            let total_weight: f32 = (0..geom.neighbours as usize)
                .flat_map(|nb_k| {
                    let base = nb_k * geom.conf_stride as usize;
                    &gpu.block_weights[base..base + blocks]
                })
                .copied()
                .sum();
            let mean_weight = total_weight / blocks as f32;
            let mse = mean_squared_error(&gpu.output, &clean);

            assert!(
                mean_weight > prev_mean_weight,
                "{strength} smoothing={level} must strictly increase mean block weight: {mean_weight} <= {prev_mean_weight}"
            );
            assert!(
                mse < prev_mse,
                "{strength} smoothing={level} must strictly reduce output MSE vs clean signal: {mse} >= {prev_mse}"
            );

            prev_mean_weight = mean_weight;
            prev_mse = mse;
        }
    }
}

#[test]
fn max_smoothing_preserves_zero_bleed_on_cuts_nan_oob_hair_wake_and_chroma() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let max_smoothing = StabilizeSmoothing::VERY_HIGH;

    // Cuts (-1.0, -0.99), NaN confidence, and OOB MVs must all yield exact zero weight and bit-exact centre.
    let geom_r2 = make_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let mut cut_ring = vec![0.85_f32; 5 * frame_elems];
    cut_ring[2 * frame_elems..3 * frame_elems].fill(0.25);
    let centre_luma = &cut_ring[2 * frame_elems..3 * frame_elems];

    let blocks = (geom_r2.blocks_x * geom_r2.blocks_y) as usize;
    let mut mv = vec![0.0_f32; (geom_r2.neighbours * geom_r2.mv_stride) as usize];
    let mut conf = vec![1.0_f32; (geom_r2.neighbours * geom_r2.conf_stride) as usize];
    let conf_stride = geom_r2.conf_stride as usize;
    conf[0..conf_stride].fill(-1.0);
    conf[conf_stride..2 * conf_stride].fill(-0.99);
    conf[2 * conf_stride..3 * conf_stride].fill(f32::NAN);
    for block_idx in 0..blocks {
        mv[3 * geom_r2.mv_stride as usize + block_idx * 2] = 200.0;
    }

    let cut_gpu = run_stabilise_gpu(
        &client,
        &geom_r2,
        preset,
        max_smoothing,
        2,
        &cut_ring,
        &mv,
        &conf,
        &[0, 1, 3, 4],
    );
    assert!(
        cut_gpu.block_weights.iter().all(|&weight| weight == 0.0),
        "max smoothing must keep exact zero weights on cuts, NaN conf, and OOB MVs"
    );
    assert_eq!(
        cut_gpu.output, centre_luma,
        "max smoothing must passthrough centre bit-identically on cuts, NaN conf, and OOB MVs"
    );

    // 4-px 86/255 hair and 1-px +110/255 wake corner at conf=-0.60 in interior valid_count=64 blocks.
    let geom_r1 = make_geom(width, height, 1, 1);
    let zero_mv = vec![0.0_f32; (geom_r1.neighbours * geom_r1.mv_stride) as usize];
    let flat_centre = vec![0.30_f32; frame_elems];
    let probe = (13 * width + 13) as usize;

    let mut hair_nb = vec![0.30_f32; frame_elems];
    for py in 12..16_u32 {
        hair_nb[(py * width + 13) as usize] = 0.30 + 86.0 / 255.0;
    }

    let mut hair_ring = Vec::with_capacity(3 * frame_elems);
    hair_ring.extend_from_slice(&hair_nb);
    hair_ring.extend_from_slice(&flat_centre);
    hair_ring.extend_from_slice(&hair_nb);

    let hair_gpu = run_stabilise_gpu(
        &client,
        &geom_r1,
        preset,
        max_smoothing,
        1,
        &hair_ring,
        &zero_mv,
        &vec![1.0_f32; (geom_r1.neighbours * geom_r1.conf_stride) as usize],
        &[0, 2],
    );
    assert_eq!(
        hair_gpu.output[probe].to_bits(),
        flat_centre[probe].to_bits(),
        "max smoothing must preserve bit-exact 4-px moving hair"
    );

    let mut wake_nb = vec![0.30_f32; frame_elems];
    wake_nb[probe] = 0.30 + 110.0 / 255.0;
    let mut wake_ring = Vec::with_capacity(3 * frame_elems);
    wake_ring.extend_from_slice(&wake_nb);
    wake_ring.extend_from_slice(&flat_centre);
    wake_ring.extend_from_slice(&wake_nb);

    let wake_gpu = run_stabilise_gpu(
        &client,
        &geom_r1,
        preset,
        max_smoothing,
        1,
        &wake_ring,
        &zero_mv,
        &vec![-0.60_f32; (geom_r1.neighbours * geom_r1.conf_stride) as usize],
        &[0, 2],
    );
    assert_eq!(
        wake_gpu.output[probe].to_bits(),
        flat_centre[probe].to_bits(),
        "max smoothing must preserve bit-exact 1-px wake corner"
    );

    // 2-channel chroma single-lane mismatch (+25/255 on Cr, identical Cb).
    let geom_c2 = make_geom(24, 24, 2, 1);
    let chroma_elems = (24 * 24 * 2) as usize;
    let chroma_centre = vec![0.50_f32; chroma_elems];
    let mut chroma_nb = vec![0.50_f32; chroma_elems];
    for pixel in 0..(24 * 24) {
        chroma_nb[pixel * 2 + 1] = 0.50 + 25.0 / 255.0;
    }

    let mut chroma_ring = Vec::with_capacity(3 * chroma_elems);
    chroma_ring.extend_from_slice(&chroma_nb);
    chroma_ring.extend_from_slice(&chroma_centre);
    chroma_ring.extend_from_slice(&chroma_nb);

    let chroma_gpu = run_stabilise_gpu(
        &client,
        &geom_c2,
        preset,
        max_smoothing,
        1,
        &chroma_ring,
        &vec![0.0_f32; (geom_c2.neighbours * geom_c2.mv_stride) as usize],
        &vec![1.0_f32; (geom_c2.neighbours * geom_c2.conf_stride) as usize],
        &[0, 2],
    );
    assert!(
        chroma_gpu.block_weights.iter().all(|&weight| weight == 0.0),
        "max smoothing must reject single-lane chroma mismatch"
    );
    assert_eq!(
        chroma_gpu.output, chroma_centre,
        "max smoothing must keep chroma bit-exact on single-lane mismatch"
    );
}
