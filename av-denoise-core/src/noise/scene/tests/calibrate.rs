use crate::noise::scene::calibrate::{
    CALM_CLAMP_RATIO,
    CalibrationSnapshot,
    GAMMA_TOL,
    SceneCalmTracker,
    SpatialCalibrator,
    cold_start_alpha,
    frame_calm_weight,
    softmin_log,
    spatial_dof,
};
use crate::noise::scene::fit::{CellSample, fit_scene_calibrated};
use crate::noise::scene::tests::samples::{LIMITS, Noise, plain_sample};

fn chi2_sample(noise: &mut Noise, dof: f64) -> f64 {
    let z = noise.gaussian();
    let term = 2.0 / (9.0 * dof);
    (1.0 - term + z * term.sqrt()).max(0.1).powi(3)
}

#[test]
fn softmin_is_exact_temporal_on_calm_agreement_and_guards_spikes() {
    let exact_same = softmin_log(4.0, GAMMA_TOL * 4.0);
    assert_eq!(exact_same.to_bits(), 4.0_f64.to_bits());

    // Within +/-8% bin sampling jitter, GAMMA_TOL * 3.70 = 4.255 >= 4.0 * exp(0.05) = 4.205.
    let calm_jitter = softmin_log(4.0, GAMMA_TOL * 3.70);
    assert_eq!(calm_jitter.to_bits(), 4.0_f64.to_bits());

    // Temporal spike to 20.0 is capped at GAMMA_TOL * 4.0 = 4.60.
    let guarded = softmin_log(20.0, GAMMA_TOL * 4.0);
    assert!(
        (guarded - GAMMA_TOL * 4.0).abs() < 1.0e-12,
        "expected {}, got {guarded}",
        GAMMA_TOL * 4.0
    );
}

#[test]
fn foliage_with_good_motion_picks_temporal() {
    let mut noise = Noise::new(501);
    let true_sigma = 3.0_f64;
    let samples: Vec<CellSample> = (0..12_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let temporal_var = true_sigma * true_sigma * chi2_sample(&mut noise, 142.0);
            let mut sample = plain_sample(temporal_var, luma);
            // Dense spatial foliage texture: spatial sigma = 10.0 >> temporal 3.0.
            sample.spatial_mid = (100.0 * chi2_sample(&mut noise, 58.0)) as f32;
            sample.spatial_fine = (100.0 * chi2_sample(&mut noise, 58.0)) as f32;
            sample
        })
        .collect();

    let cal = CalibrationSnapshot {
        alpha_spatial: 1.0,
        scene_calm_sigma: None,
    };
    let calm = frame_calm_weight(&samples, LIMITS);
    let fit = fit_scene_calibrated(&samples, LIMITS, cal, calm);
    let predicted = f64::from(fit.predict_sigma(128.0, 0.0, 0.0, 0.0));
    assert!(
        (predicted - true_sigma).abs() / true_sigma < 0.05,
        "foliage predicted {predicted:.3}, expected {true_sigma:.3}"
    );
}

#[test]
fn motion_breakdown_and_static_in_motion_picks_calibrated_spatial() {
    let mut noise = Noise::new(502);
    let true_sigma = 4.0_f64;
    let r_coarse = 4.0_f64;
    let sp_dof = spatial_dof(r_coarse);
    let t_dof = crate::noise::scene::fit_math::effective_temporal_dof(5.0, r_coarse);
    // Coarse grain: mid = 4 * fine, with raw spatial sigma = true_sigma / 1.12.
    let raw_sp_var = (true_sigma / 1.12).powi(2);
    let fine_var = raw_sp_var * 58.0 / (18.0 * r_coarse + 40.0);
    let mid_var = r_coarse * fine_var;

    let mut calibrator = SpatialCalibrator::new();
    for frame in 0..4_u64 {
        let calm_samples: Vec<CellSample> = (0..8_000)
            .map(|_| {
                let luma = noise.uniform(22.0, 228.0);
                let mut sample = plain_sample(true_sigma * true_sigma * chi2_sample(&mut noise, t_dof), luma);
                let sp_wobble = chi2_sample(&mut noise, sp_dof);
                sample.spatial_mid = (mid_var * sp_wobble) as f32;
                sample.spatial_fine = (fine_var * sp_wobble) as f32;
                sample.conf_mean = 0.95;
                sample
            })
            .collect();
        calibrator.observe_frame(frame, &calm_samples, LIMITS, false);
    }

    let alpha = calibrator.alpha_spatial_at(3, r_coarse);
    assert!(
        (alpha - 1.12).abs() < 0.15,
        "calibrated alpha {alpha:.3} should be near 1.12"
    );

    // Motion breakdown frame: temporal spikes 4x to 16.0 while spatial stays at true grain.
    let spike_samples: Vec<CellSample> = (0..8_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(256.0 * chi2_sample(&mut noise, 142.0), luma);
            let sp_wobble = chi2_sample(&mut noise, sp_dof);
            sample.spatial_mid = (mid_var * sp_wobble) as f32;
            sample.spatial_fine = (fine_var * sp_wobble) as f32;
            sample.motion = 10.0;
            sample
        })
        .collect();

    let cal = CalibrationSnapshot {
        alpha_spatial: alpha,
        scene_calm_sigma: None,
    };
    let calm = frame_calm_weight(&spike_samples, LIMITS);
    let fit = fit_scene_calibrated(&spike_samples, LIMITS, cal, calm);
    let predicted = f64::from(fit.predict_sigma(128.0, 0.0, 0.0, 0.0));
    assert!(
        (predicted - true_sigma).abs() / true_sigma < 0.18,
        "motion breakdown predicted {predicted:.3}, expected near {true_sigma:.3}"
    );
}

#[test]
fn held_animation_and_cut_frame_falls_back_to_calibrated_spatial_never_zero() {
    let mut noise = Noise::new(503);
    let raw_sp_sigma = 3.5_f64;
    let alpha = 1.15_f64;
    let samples: Vec<CellSample> = (0..8_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(f64::NAN, luma);
            sample.looks = 1.0;
            let sp_wobble = chi2_sample(&mut noise, 58.0);
            sample.spatial_mid = (raw_sp_sigma * raw_sp_sigma * sp_wobble) as f32;
            sample.spatial_fine = (raw_sp_sigma * raw_sp_sigma * sp_wobble) as f32;
            sample
        })
        .collect();

    let cal = CalibrationSnapshot {
        alpha_spatial: alpha,
        scene_calm_sigma: None,
    };
    let fit = fit_scene_calibrated(&samples, LIMITS, cal, 0.0);
    let predicted = f64::from(fit.predict_sigma(128.0, 0.0, 0.0, 0.0));
    let expected = alpha * raw_sp_sigma;
    assert!(
        (predicted - expected).abs() / expected < 0.10,
        "held frame predicted {predicted:.3}, expected {expected:.3}"
    );
}

#[test]
fn stock_change_across_cut_resets_alpha_spatial() {
    let mut noise = Noise::new(504);
    let mut calibrator = SpatialCalibrator::new();

    // Calibrate on fine grain (r_coarse = 1.0) with temporal/spatial ratio = 1.40.
    let fine_samples: Vec<CellSample> = (0..8_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(1.96 * 16.0 * chi2_sample(&mut noise, 142.0), luma);
            let sp_wobble = chi2_sample(&mut noise, 58.0);
            sample.spatial_mid = (16.0 * sp_wobble) as f32;
            sample.spatial_fine = (16.0 * sp_wobble) as f32;
            sample.conf_mean = 0.95;
            sample
        })
        .collect();
    calibrator.observe_frame(0, &fine_samples, LIMITS, false);
    assert!(calibrator.alpha_spatial_at(0, 1.0) > 1.25);

    // Cut to coarse archival stock (r_coarse = 5.0 > 1.8 * 1.0) on a degraded frame (doesn't push new entry).
    let coarse_cut: Vec<CellSample> = (0..8_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(f64::NAN, luma);
            sample.looks = 1.0;
            sample.spatial_mid = 50.0;
            sample.spatial_fine = 10.0;
            sample
        })
        .collect();
    calibrator.observe_frame(1, &coarse_cut, LIMITS, true);

    let after_cut = calibrator.alpha_spatial_at(1, 5.0);
    let expected_cold = cold_start_alpha(5.0);
    assert!(
        (after_cut - expected_cold).abs() < 1.0e-12,
        "stock change should reset to cold_start_alpha(5.0)={expected_cold:.4}, got {after_cut:.4}"
    );
}

#[test]
fn intra_scene_calm_baseline_clamps_joint_motion_and_texture_failure() {
    let mut noise = Noise::new(505);
    let mut tracker = SceneCalmTracker::new();
    for _ in 0..5 {
        tracker.observe_fit(3.0, 0.90, false);
    }
    let baseline = tracker.baseline_sigma().expect("calm baseline recorded");
    assert!((baseline - 3.0).abs() < 1.0e-12);

    // Joint motion + dense texture failure: both temporal and spatial read 12.0, calm_weight = 0.10.
    let degraded_samples: Vec<CellSample> = (0..8_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(144.0 * chi2_sample(&mut noise, 142.0), luma);
            sample.spatial_mid = 144.0;
            sample.spatial_fine = 144.0;
            sample
        })
        .collect();

    let cal = CalibrationSnapshot {
        alpha_spatial: 1.0,
        scene_calm_sigma: Some(baseline),
    };
    let fit = fit_scene_calibrated(&degraded_samples, LIMITS, cal, 0.0);
    let predicted = f64::from(fit.predict_sigma(128.0, 0.0, 0.0, 0.0));
    let limit = CALM_CLAMP_RATIO * baseline * 1.05;
    assert!(
        predicted <= limit,
        "joint failure predicted {predicted:.3}, expected <= {limit:.3}"
    );

    // PAIR_CUT resets baseline cleanly.
    tracker.observe_fit(12.0, 0.10, true);
    assert!(tracker.baseline_sigma().is_none());
}

#[test]
fn all_zero_cg_frame_does_not_poison_calibrator() {
    let mut noise = Noise::new(506);
    let mut calibrator = SpatialCalibrator::new();
    let calm_samples: Vec<CellSample> = (0..4_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(16.0 * chi2_sample(&mut noise, 142.0), luma);
            sample.spatial_mid = (16.0 * chi2_sample(&mut noise, 58.0)) as f32;
            sample.spatial_fine = (16.0 * chi2_sample(&mut noise, 58.0)) as f32;
            sample.conf_mean = 0.95;
            sample
        })
        .collect();
    calibrator.observe_frame(0, &calm_samples, LIMITS, false);
    let before = calibrator.alpha_spatial_at(0, 1.0);

    let zero_samples: Vec<CellSample> = (0..4_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            plain_sample(0.0, luma)
        })
        .collect();
    calibrator.observe_frame(1, &zero_samples, LIMITS, false);
    let after = calibrator.alpha_spatial_at(1, 1.0);

    assert!(after.is_finite());
    assert_eq!(before.to_bits(), after.to_bits());
}

#[test]
fn calibrator_alpha_spatial_at_ignores_frames_after_last() {
    let mut noise = Noise::new(507);
    let mut calibrator = SpatialCalibrator::new();
    for frame in 0..=5_u64 {
        let samples: Vec<CellSample> = (0..4_000)
            .map(|_| {
                let luma = noise.uniform(22.0, 228.0);
                let mut sample = plain_sample(16.0 * chi2_sample(&mut noise, 142.0), luma);
                sample.spatial_mid = 16.0;
                sample.spatial_fine = 16.0;
                sample.conf_mean = 0.95;
                sample
            })
            .collect();
        calibrator.observe_frame(frame, &samples, LIMITS, false);
    }
    let at_5_before = calibrator.alpha_spatial_at(5, 1.0);

    // Observe frame 6 with a wildly different alpha = 2.0.
    let frame6: Vec<CellSample> = (0..4_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(64.0 * chi2_sample(&mut noise, 142.0), luma);
            sample.spatial_mid = 16.0;
            sample.spatial_fine = 16.0;
            sample.conf_mean = 0.95;
            sample
        })
        .collect();
    calibrator.observe_frame(6, &frame6, LIMITS, false);
    let at_5_after = calibrator.alpha_spatial_at(5, 1.0);

    assert_eq!(at_5_before.to_bits(), at_5_after.to_bits());
}

#[test]
fn lookahead_stock_change_cut_preserves_pre_cut_alpha_spatial() {
    let mut noise = Noise::new(508);
    let mut calibrator = SpatialCalibrator::new();

    for frame in 0..=19_u64 {
        let fine_samples: Vec<CellSample> = (0..4_000)
            .map(|_| {
                let luma = noise.uniform(22.0, 228.0);
                let mut sample = plain_sample(1.96 * 16.0 * chi2_sample(&mut noise, 142.0), luma);
                let sp_wobble = chi2_sample(&mut noise, 58.0);
                sample.spatial_mid = (16.0 * sp_wobble) as f32;
                sample.spatial_fine = (16.0 * sp_wobble) as f32;
                sample.conf_mean = 0.95;
                sample
            })
            .collect();
        calibrator.observe_frame(frame, &fine_samples, LIMITS, false);
    }

    let pre_cut_before = calibrator.alpha_spatial_at(19, 1.0);
    assert!(pre_cut_before > 1.25);

    // Lookahead frame 20 arrives with a stock-change cut (r_coarse = 5.0 > 1.8 * 1.0).
    let coarse_cut: Vec<CellSample> = (0..4_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            let mut sample = plain_sample(f64::NAN, luma);
            sample.looks = 1.0;
            sample.spatial_mid = 50.0;
            sample.spatial_fine = 10.0;
            sample
        })
        .collect();
    calibrator.observe_frame(20, &coarse_cut, LIMITS, true);

    let pre_cut_after = calibrator.alpha_spatial_at(19, 1.0);
    assert_eq!(
        pre_cut_before.to_bits(),
        pre_cut_after.to_bits(),
        "lookahead stock-change cut at frame 20 must not alter pre-cut alpha_spatial_at(19)"
    );

    let post_cut = calibrator.alpha_spatial_at(20, 5.0);
    let expected_cold = cold_start_alpha(5.0);
    assert!(
        (post_cut - expected_cold).abs() < 1.0e-12,
        "post-cut alpha_spatial_at(20) should reset to {expected_cold:.4}, got {post_cut:.4}"
    );
}

#[test]
fn coloured_motion_breakdown_and_calm_clamped_frames_cannot_bypass_guards() {
    let mut noise = Noise::new(509);

    // Part A: coloured motion breakdown (temporal spikes 4x, spatial stays at true grain 4.0/6.0).
    let mut spike_samples = Vec::with_capacity(12_000);
    for index in 0..12_000 {
        let luma = noise.uniform(22.0, 228.0);
        let saturated = index % 10 >= 3;
        let true_sp = if saturated { 6.0_f64 } else { 4.0_f64 };
        let spiked_t = if saturated { 24.0_f64 } else { 16.0_f64 };
        let mut sample = plain_sample(spiked_t * spiked_t * chi2_sample(&mut noise, 142.0), luma);
        let sp_wobble = chi2_sample(&mut noise, 58.0);
        sample.spatial_mid = (true_sp * true_sp * sp_wobble) as f32;
        sample.spatial_fine = (true_sp * true_sp * sp_wobble) as f32;
        if saturated {
            let hue = noise.uniform(0.0, std::f64::consts::TAU);
            let cb = (128.0 + 92.0 * hue.cos()) as f32;
            let cr = (128.0 + 92.0 * hue.sin()) as f32;
            sample.set_chroma(cb, cr);
        }
        spike_samples.push(sample);
    }

    let cal_spike = CalibrationSnapshot {
        alpha_spatial: 1.0,
        scene_calm_sigma: None,
    };
    let fit_spike = fit_scene_calibrated(&spike_samples, LIMITS, cal_spike, 0.0);
    let neutral_spike = f64::from(fit_spike.predict_sigma(128.0, 0.0, 0.0, 0.0));
    let sat_spike = f64::from(fit_spike.predict_sigma(128.0, 0.82, 0.82, 0.0));
    assert!(
        neutral_spike <= GAMMA_TOL * 4.0 * 1.15,
        "coloured breakdown neutral sigma {neutral_spike:.3} bypassed softmin guard"
    );
    assert!(
        sat_spike <= GAMMA_TOL * 6.0 * 1.15,
        "coloured breakdown saturated sigma {sat_spike:.3} bypassed softmin guard"
    );

    // Part B: calm-clamped coloured frame (baseline 3.0, both temporal and spatial read 12.0/16.0).
    let mut degraded_samples = Vec::with_capacity(12_000);
    for index in 0..12_000 {
        let luma = noise.uniform(22.0, 228.0);
        let saturated = index % 10 >= 3;
        let sigma = if saturated { 16.0_f64 } else { 12.0_f64 };
        let mut sample = plain_sample(sigma * sigma * chi2_sample(&mut noise, 142.0), luma);
        let sp_wobble = chi2_sample(&mut noise, 58.0);
        sample.spatial_mid = (sigma * sigma * sp_wobble) as f32;
        sample.spatial_fine = (sigma * sigma * sp_wobble) as f32;
        if saturated {
            let hue = noise.uniform(0.0, std::f64::consts::TAU);
            let cb = (128.0 + 92.0 * hue.cos()) as f32;
            let cr = (128.0 + 92.0 * hue.sin()) as f32;
            sample.set_chroma(cb, cr);
        }
        degraded_samples.push(sample);
    }

    let cal_clamped = CalibrationSnapshot {
        alpha_spatial: 1.0,
        scene_calm_sigma: Some(3.0),
    };
    let fit_clamped = fit_scene_calibrated(&degraded_samples, LIMITS, cal_clamped, 0.0);
    let clamped_neutral = f64::from(fit_clamped.predict_sigma(128.0, 0.0, 0.0, 0.0));
    let clamped_sat = f64::from(fit_clamped.predict_sigma(128.0, 0.82, 0.82, 0.0));
    let clamp_ceiling = CALM_CLAMP_RATIO * 3.0;
    assert!(
        clamped_neutral <= clamp_ceiling * 1.10,
        "clamped neutral sigma {clamped_neutral:.3} bypassed calm baseline clamp ({clamp_ceiling:.3})"
    );
    assert!(
        clamped_sat <= clamp_ceiling * 1.45,
        "clamped saturated sigma {clamped_sat:.3} bypassed calm baseline clamp"
    );
}
