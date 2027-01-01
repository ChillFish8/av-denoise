use super::reference::{assert_stabilise_gpu_cpu_parity, make_geom, run_stabilise_gpu};
use crate::nl4d::stabilise::{StabilizeSmoothing, StabilizeStrength};
use crate::testing::test_gpu_client;

fn build_constant_ring(width: u32, height: u32, channels: u32, values: &[f32]) -> Vec<f32> {
    let frame_elems = (width * height * channels) as usize;
    let mut ring = Vec::with_capacity(values.len() * frame_elems);

    for &val in values {
        ring.resize(ring.len() + frame_elems, val);
    }

    ring
}

#[test]
fn hard_cut_hard_occlusion_and_nan_confidence_produce_exact_zero_weight() {
    let client = test_gpu_client();
    let width = 24_u32;
    let height = 24_u32;
    let geom = make_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let ring = build_constant_ring(width, height, 1, &[0.85, 0.85, 0.30, 0.85, 0.85]);
    let mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let slots = [0_u32, 1, 3, 4];

    for bad_conf in [-1.0_f32, -0.99_f32, f32::NAN] {
        let conf = vec![bad_conf; (geom.neighbours * geom.conf_stride) as usize];
        let gpu = run_stabilise_gpu(
            &client,
            &geom,
            StabilizeStrength::VERY_HIGH.preset(),
            StabilizeSmoothing::VERY_HIGH,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
        );

        let centre = &ring[2 * frame_elems..3 * frame_elems];
        assert!(
            gpu.block_weights.iter().all(|&weight| weight == 0.0),
            "conf={bad_conf:?} must produce exact zero block_weights"
        );
        assert_eq!(
            gpu.output, centre,
            "conf={bad_conf:?} must passthrough centre bit-identically with zero cross-cut bleed"
        );
    }

    // Mix valid and cut neighbours: only the cut slots get exact zero weight while valid slots blend.
    let mixed_ring = build_constant_ring(width, height, 1, &[0.85, 0.30 + 1.0 / 255.0, 0.30, 0.30, 0.85]);
    let mut mixed_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let conf_stride = geom.conf_stride as usize;
    mixed_conf[0..conf_stride].fill(-1.0);
    mixed_conf[3 * conf_stride..4 * conf_stride].fill(-0.99);

    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        2,
        &mixed_ring,
        &mv,
        &mixed_conf,
        &slots,
        1e-5,
    );

    let mixed_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        2,
        &mixed_ring,
        &mv,
        &mixed_conf,
        &slots,
    );
    assert!(
        mixed_gpu.block_weights[0..conf_stride]
            .iter()
            .all(|&weight| weight == 0.0),
        "cut neighbour 0 must receive exact zero weight"
    );
    assert!(
        mixed_gpu.block_weights[3 * conf_stride..4 * conf_stride]
            .iter()
            .all(|&weight| weight == 0.0),
        "hard-occluded neighbour 3 must receive exact zero weight"
    );
    assert!(
        mixed_gpu.block_weights[conf_stride..2 * conf_stride]
            .iter()
            .all(|&weight| weight > 0.0),
        "valid neighbour 1 must still receive positive weight"
    );
}

#[test]
fn valid_negative_confidence_uses_full_photometric_weight_without_damping() {
    let client = test_gpu_client();
    let geom = make_geom(24, 24, 1, 1);
    let preset = StabilizeStrength::MEDIUM.preset();
    let ring = build_constant_ring(24, 24, 1, &[0.50 + 0.5 / 255.0, 0.50, 0.50 + 0.5 / 255.0]);
    let mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let slots = [0_u32, 2];

    let conf_levels = [-0.99_f32, -0.98, -0.50, 0.0, 1.0];
    let mut weights_at = Vec::with_capacity(conf_levels.len());

    for &conf_val in &conf_levels {
        let conf = vec![conf_val; (geom.neighbours * geom.conf_stride) as usize];
        assert_stabilise_gpu_cpu_parity(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            1,
            &ring,
            &mv,
            &conf,
            &slots,
            1e-5,
        );

        let gpu = run_stabilise_gpu(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            1,
            &ring,
            &mv,
            &conf,
            &slots,
        );
        weights_at.push(gpu.block_weights[0]);
    }

    assert_eq!(weights_at[0], 0.0, "conf == -0.99 must be exact 0.0");
    assert!(
        weights_at[1] > 0.1,
        "conf = -0.98 must receive full photometric weight without w_conf damping: got {}",
        weights_at[1]
    );
    for (idx, &weight) in weights_at.iter().enumerate().skip(1) {
        assert_eq!(
            weight.to_bits(),
            weights_at[4].to_bits(),
            "conf={} must match conf=1.0 bit-identically: got {} vs {}",
            conf_levels[idx],
            weight,
            weights_at[4]
        );
    }
}

#[test]
fn oob_nan_and_infinite_seed_mvs_produce_exact_zero_weight() {
    let client = test_gpu_client();
    let width = 24_u32;
    let height = 24_u32;
    let geom = make_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let ring = build_constant_ring(width, height, 1, &[0.90, 0.10, 0.45, 0.85, 0.15]);
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 1, 3, 4];

    let bad_mvs = [
        ((width * 2) as f32, 0.0_f32),
        (f32::NAN, 0.0_f32),
        (f32::INFINITY, -0.5_f32),
        (0.0_f32, f32::NEG_INFINITY),
    ];
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let mut mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    for (nb_k, &(bad_x, bad_y)) in bad_mvs.iter().enumerate() {
        let base = nb_k * geom.mv_stride as usize;
        for block_idx in 0..blocks {
            mv[base + block_idx * 2] = bad_x;
            mv[base + block_idx * 2 + 1] = bad_y;
        }
    }

    let gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::VERY_HIGH.preset(),
        StabilizeSmoothing::VERY_HIGH,
        2,
        &ring,
        &mv,
        &conf,
        &slots,
    );

    let centre = &ring[2 * frame_elems..3 * frame_elems];
    assert!(
        gpu.block_weights.iter().all(|&weight| weight == 0.0),
        "OOB/NaN/Inf seed MVs must produce exact zero block_weights"
    );
    assert_eq!(
        gpu.output, centre,
        "OOB/NaN/Inf seed MVs must passthrough centre bit-identically"
    );
}

#[test]
fn mdegrain_quadratic_curve_and_max_blend_cap_match_exact_formula() {
    let client = test_gpu_client();
    let preset = StabilizeStrength::MEDIUM.preset();
    let th_mad = preset.th_mad;
    let th_sq = th_mad * th_mad;

    // Controlled per-neighbour L1 MAD curve across R=2 (base 0.0 avoids f32 rounding at delta == th_mad).
    let geom_r2 = make_geom(24, 24, 1, 2);
    let deltas = [0.0_f32, 0.5 * th_mad, 0.9 * th_mad, 1.0 * th_mad];
    let ring_r2 = build_constant_ring(24, 24, 1, &[deltas[0], deltas[1], 0.0, deltas[2], deltas[3]]);
    let mv_r2 = vec![0.0_f32; (geom_r2.neighbours * geom_r2.mv_stride) as usize];
    let conf_r2 = vec![1.0_f32; (geom_r2.neighbours * geom_r2.conf_stride) as usize];
    let slots_r2 = [0_u32, 1, 3, 4];

    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom_r2,
        preset,
        StabilizeSmoothing::OFF,
        2,
        &ring_r2,
        &mv_r2,
        &conf_r2,
        &slots_r2,
        1e-5,
    );

    let gpu_r2 = run_stabilise_gpu(
        &client,
        &geom_r2,
        preset,
        StabilizeSmoothing::OFF,
        2,
        &ring_r2,
        &mv_r2,
        &conf_r2,
        &slots_r2,
    );

    let raw_expected: Vec<f32> = deltas
        .iter()
        .map(|&mad| {
            let mad_sq = mad * mad;
            if mad < th_mad {
                (th_sq - mad_sq) / (th_sq + mad_sq)
            } else {
                0.0
            }
        })
        .collect();
    let total_raw: f32 = raw_expected.iter().sum();
    let cap = preset.max_blend / (1.0 - preset.max_blend);
    let scale = if total_raw > cap { cap / total_raw } else { 1.0 };
    let norm = scale / (1.0 + total_raw * scale);

    for (nb_k, &raw_w) in raw_expected.iter().enumerate() {
        let actual = gpu_r2.block_weights[nb_k * geom_r2.conf_stride as usize];
        let expected = raw_w * norm;
        assert!(
            (actual - expected).abs() < 1e-5,
            "R=2 neighbour {nb_k} weight mismatch: actual={actual} vs expected={expected}"
        );
    }

    assert_eq!(
        gpu_r2.block_weights[3 * geom_r2.conf_stride as usize],
        0.0,
        "mad == th_mad must yield exact 0.0 weight"
    );

    // Above threshold (1.2 * th_mad) must also yield exact 0.0 weight.
    let over_ring = build_constant_ring(24, 24, 1, &[0.50 + 1.2 * th_mad, 0.50, 0.50 + 1.2 * th_mad]);
    let geom_r1 = make_geom(24, 24, 1, 1);
    let over_gpu = run_stabilise_gpu(
        &client,
        &geom_r1,
        preset,
        StabilizeSmoothing::OFF,
        1,
        &over_ring,
        &vec![0.0_f32; (geom_r1.neighbours * geom_r1.mv_stride) as usize],
        &vec![1.0_f32; (geom_r1.neighbours * geom_r1.conf_stride) as usize],
        &[0, 2],
    );
    assert!(
        over_gpu.block_weights.iter().all(|&weight| weight == 0.0),
        "mad > th_mad (1.2 * th_mad) must yield exact 0.0 weight"
    );

    // Cap enforcement on both R=2 (total_n = 4.0 > cap) and R=8 (total_n = 16.0 > cap).
    for radius in [2_u32, 8] {
        let geom = make_geom(24, 24, 1, radius);
        let flat_ring = build_constant_ring(24, 24, 1, &vec![0.50_f32; geom.ring_frames as usize]);
        let mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
        let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
        let slots: Vec<u32> = (0..geom.ring_frames).filter(|&slot| slot != radius).collect();

        let gpu = run_stabilise_gpu(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            radius,
            &flat_ring,
            &mv,
            &conf,
            &slots,
        );
        let weight_sum: f32 = (0..geom.neighbours as usize)
            .map(|nb_k| gpu.block_weights[nb_k * geom.conf_stride as usize])
            .sum();
        assert!(
            (weight_sum - preset.max_blend).abs() < 1e-5,
            "R={radius} capped weight sum must equal max_blend ({}): got {weight_sum}",
            preset.max_blend
        );
    }
}

#[test]
fn partial_block_hair_rejected_at_medium_and_high_and_wake_rejected_at_max_smoothing() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let slots = [0_u32, 2];

    // 1-px moving hair (+86/255) spanning `py in 10..18` at `px = 13` covers >= 4 pixels in each
    // of the four interior 64-pixel blocks overlapping `(13, 13)`:
    // L1 MAD >= 4 * 86 / (64 * 255) = 5.375/255, exceeding MEDIUM (3.125/255) and HIGH (4.61/255).
    let centre = vec![0.30_f32; frame_elems];
    let mut hair_nb = vec![0.30_f32; frame_elems];
    for py in 10..18_u32 {
        hair_nb[(py * width + 13) as usize] = 0.30 + 86.0 / 255.0;
    }

    let mut hair_ring = Vec::with_capacity(3 * frame_elems);
    hair_ring.extend_from_slice(&hair_nb);
    hair_ring.extend_from_slice(&centre);
    hair_ring.extend_from_slice(&hair_nb);

    let hair_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let hair_probe = (13 * width + 13) as usize;

    for strength in [StabilizeStrength::MEDIUM, StabilizeStrength::HIGH] {
        let hair_gpu = run_stabilise_gpu(
            &client,
            &geom,
            strength.preset(),
            StabilizeSmoothing::OFF,
            1,
            &hair_ring,
            &mv,
            &hair_conf,
            &slots,
        );

        for &(bx, by) in &[(2_u32, 2_u32), (2, 3), (3, 2), (3, 3)] {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            for nb_k in 0..geom.neighbours as usize {
                assert_eq!(
                    hair_gpu.block_weights[nb_k * geom.conf_stride as usize + block_idx],
                    0.0,
                    "{strength:?}: 4-px hair covering block ({bx},{by}) nb={nb_k} must have exact zero weight"
                );
            }
        }

        assert_eq!(
            hair_gpu.output[hair_probe].to_bits(),
            centre[hair_probe].to_bits(),
            "{strength:?}: 4-px hair pixel must passthrough centre bit-identically"
        );
    }

    // 2-px wide +110/255 wake intrusion spanning `py in 10..18` at `conf=-0.60` covers >= 8 pixels
    // in each of the four interior 64-pixel blocks overlapping `(13, 13)`:
    // L1 MAD >= 8 * 110 / (64 * 255) = 13.75/255 > 11.8125/255 (VERY_HIGH + smoothing=10).
    let mut wake_nb = vec![0.30_f32; frame_elems];
    for py in 10..18_u32 {
        for px in 12..14_u32 {
            wake_nb[(py * width + px) as usize] = 0.30 + 110.0 / 255.0;
        }
    }

    let mut wake_ring = Vec::with_capacity(3 * frame_elems);
    wake_ring.extend_from_slice(&wake_nb);
    wake_ring.extend_from_slice(&centre);
    wake_ring.extend_from_slice(&wake_nb);

    let wake_conf = vec![-0.60_f32; (geom.neighbours * geom.conf_stride) as usize];
    let wake_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::VERY_HIGH.preset(),
        StabilizeSmoothing::VERY_HIGH,
        1,
        &wake_ring,
        &mv,
        &wake_conf,
        &slots,
    );

    for &(bx, by) in &[(2_u32, 2_u32), (2, 3), (3, 2), (3, 3)] {
        let block_idx = (by * geom.blocks_x + bx) as usize;
        for nb_k in 0..geom.neighbours as usize {
            assert_eq!(
                wake_gpu.block_weights[nb_k * geom.conf_stride as usize + block_idx],
                0.0,
                "8-px wake intrusion covering block ({bx},{by}) nb={nb_k} must have exact zero weight"
            );
        }
    }

    assert_eq!(
        wake_gpu.output[hair_probe].to_bits(),
        centre[hair_probe].to_bits(),
        "8-px wake intrusion pixel must passthrough centre bit-identically at VERY_HIGH + smoothing=10"
    );
}

#[test]
fn symmetric_linear_fade_cancels_lag_and_coarse_4x4_grain_averages_without_pinch() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 1, 3, 4];

    // Symmetric linear fade (+/-2.5/255 per frame) cancels lag while actively blending lags +/-1
    // (2.5/255 < th_mad at HIGH = 4.61/255) and rejecting lags +/-2 (5.0/255 > th_mad).
    let step = 2.5 / 255.0;
    let fade_ring = build_constant_ring(
        width,
        height,
        1,
        &[
            0.50 - 2.0 * step,
            0.50 - step,
            0.50,
            0.50 + step,
            0.50 + 2.0 * step,
        ],
    );

    let fade_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        2,
        &fade_ring,
        &mv,
        &conf,
        &slots,
    );
    let conf_stride = geom.conf_stride as usize;
    assert!(
        fade_gpu.block_weights[0..conf_stride]
            .iter()
            .all(|&weight| weight == 0.0)
            && fade_gpu.block_weights[3 * conf_stride..4 * conf_stride]
                .iter()
                .all(|&weight| weight == 0.0),
        "fade lags +/-2 (5.0/255 > th_mad) must receive exact zero weight"
    );
    assert!(
        fade_gpu.block_weights[conf_stride..2 * conf_stride]
            .iter()
            .all(|&weight| weight > 0.1)
            && fade_gpu.block_weights[2 * conf_stride..3 * conf_stride]
                .iter()
                .all(|&weight| weight > 0.1),
        "fade lags +/-1 (2.5/255 < th_mad) must receive positive weight so lag cancellation is non-trivial"
    );

    let max_fade_lag = fade_gpu
        .output
        .iter()
        .map(|&value| (value - 0.50).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_fade_lag < 1e-5,
        "symmetric linear fade must cancel lag within 1e-5: got max_fade_lag={max_fade_lag}"
    );

    // Adding symmetric zero-mean noise on top of the fade must preserve zero mean lag while reducing noise variance.
    let noise_amp = 0.8 / 255.0;
    let mut fade_noisy_ring = fade_ring;
    for slot in 0..5_usize {
        let base = slot * frame_elems;
        let polarity = if slot == 2 { 1.0_f32 } else { -1.0_f32 };
        for py in 0..height {
            for px in 0..width {
                let checker = if ((px + py) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                fade_noisy_ring[base + (py * width + px) as usize] += polarity * checker * noise_amp;
            }
        }
    }

    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        2,
        &fade_noisy_ring,
        &mv,
        &conf,
        &slots,
        1e-5,
    );

    let fade_noisy_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        2,
        &fade_noisy_ring,
        &mv,
        &conf,
        &slots,
    );
    let out_mean = fade_noisy_gpu
        .output
        .iter()
        .map(|&val| f64::from(val))
        .sum::<f64>()
        / frame_elems as f64;
    assert!(
        (out_mean - 0.50).abs() < 1e-5,
        "noisy symmetric fade must preserve zero mean lag: got mean={out_mean}"
    );

    let centre_noisy = &fade_noisy_ring[2 * frame_elems..3 * frame_elems];
    let centre_var: f64 = centre_noisy
        .iter()
        .map(|&val| {
            let diff = f64::from(val) - 0.50;
            diff * diff
        })
        .sum::<f64>()
        / frame_elems as f64;
    let out_var: f64 = fade_noisy_gpu
        .output
        .iter()
        .map(|&val| {
            let diff = f64::from(val) - 0.50;
            diff * diff
        })
        .sum::<f64>()
        / frame_elems as f64;
    assert!(
        out_var < centre_var * 0.6,
        "symmetric fade must still attenuate zero-mean noise: out_var={out_var} vs centre_var={centre_var}"
    );

    // Coarse 4x4 grain blob (+1.5/255 on centre, -1.5/255 on neighbours) averages cleanly without pinch.
    let grain = 1.5 / 255.0;
    let mut grain_ring = vec![0.50_f32; 5 * frame_elems];
    for slot in 0..5_usize {
        let offset = if slot == 2 { grain } else { -grain };
        let base = slot * frame_elems;
        for py in 12..16_u32 {
            for px in 12..16_u32 {
                grain_ring[base + (py * width + px) as usize] = 0.50 + offset;
            }
        }
    }

    assert_stabilise_gpu_cpu_parity(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        2,
        &grain_ring,
        &mv,
        &conf,
        &slots,
        1e-5,
    );

    let grain_gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        2,
        &grain_ring,
        &mv,
        &conf,
        &slots,
    );

    let probe = (13 * width + 13) as usize;
    let centre_val = 0.50 + grain;
    let five_frame_mean = 0.50 - 0.6 * grain;
    assert!(
        grain_gpu.output[probe] < 0.50 && (grain_gpu.output[probe] - five_frame_mean).abs() < 0.5 * grain,
        "coarse 4x4 grain blob must average toward 5-frame mean ({five_frame_mean}) without pinch: got {} (centre={centre_val})",
        grain_gpu.output[probe]
    );
}

#[test]
fn chroma_two_channel_couples_mad_across_cb_and_cr() {
    let client = test_gpu_client();
    let width = 24_u32;
    let height = 24_u32;
    let geom = make_geom(width, height, 2, 1);
    let frame_elems = (width * height * 2) as usize;
    let mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 2];

    for mismatch_lane in [1_usize, 0] {
        let centre = vec![0.50_f32; frame_elems];
        let mut nb = vec![0.50_f32; frame_elems];
        for pixel in 0..(width * height) as usize {
            nb[pixel * 2 + mismatch_lane] = 0.50 + 25.0 / 255.0;
        }

        let mut ring = Vec::with_capacity(3 * frame_elems);
        ring.extend_from_slice(&nb);
        ring.extend_from_slice(&centre);
        ring.extend_from_slice(&nb);

        assert_stabilise_gpu_cpu_parity(
            &client,
            &geom,
            StabilizeStrength::VERY_HIGH.preset(),
            StabilizeSmoothing::VERY_HIGH,
            1,
            &ring,
            &mv,
            &conf,
            &slots,
            1e-5,
        );

        let gpu = run_stabilise_gpu(
            &client,
            &geom,
            StabilizeStrength::VERY_HIGH.preset(),
            StabilizeSmoothing::VERY_HIGH,
            1,
            &ring,
            &mv,
            &conf,
            &slots,
        );

        assert!(
            gpu.block_weights.iter().all(|&weight| weight == 0.0),
            "single-lane chroma mismatch on lane {mismatch_lane} must reject via fmax(mad_cb, mad_cr)"
        );
        assert_eq!(
            gpu.output, centre,
            "single-lane chroma mismatch on lane {mismatch_lane} must keep both lanes bit-exact to centre"
        );
    }
}
