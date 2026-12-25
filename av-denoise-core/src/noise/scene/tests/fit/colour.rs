use super::{
    CELLS,
    FALLBACK_TOLERANCE,
    FLAT_LEVEL,
    KNOTS,
    LOG_NOISE,
    LOW_SATURATION,
    LUMA_RANGE,
    SUPPORTED_TOLERANCE,
    assert_near,
    calm_sample,
    chi2_ratio,
    chroma_sample,
    coloured_sample,
    curve_log_level,
};
use crate::noise::scene::fit::{CellSample, ColourGroups, fit_scene};
use crate::noise::scene::fit_math::sat_hat_pair;
use crate::noise::scene::tests::samples::{LIMITS, Noise, plain_sample};

#[test]
fn an_unsupported_saturation_takes_the_level_of_its_luma() {
    let mut noise = Noise::new(23);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
            let saturation = noise.uniform(0.0, LOW_SATURATION);
            let hue = noise.uniform(0.0, std::f64::consts::FRAC_PI_2);
            let level = FLAT_LEVEL * (2.0 * saturation).exp();
            chroma_sample(&mut noise, level, luma, saturation, hue)
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.groups.saturation, "groups {:?}", fit.groups);

    let supported = fit.predict(128.0, 0.2, 0.2, 0.0);
    let expected = FLAT_LEVEL * 0.4f64.exp();
    assert_near(supported, expected, SUPPORTED_TOLERANCE, "saturation 0.2");

    let grey = fit.predict(128.0, 0.0, 0.0, 0.0);
    let grey_level = f64::from(grey);
    let hues = [(1.0f32, 0.0f32), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
    for (hue_cos, hue_sin) in hues {
        let saturated = fit.predict(128.0, 1.0, hue_cos, hue_sin);
        let context = format!("full saturation at hue ({hue_cos}, {hue_sin}), fit {fit:?}");
        assert_near(saturated, grey_level, FALLBACK_TOLERANCE, &context);
    }
}

#[test]
fn a_colour_with_majority_leaky_cells_predicts_the_flat_level() {
    let mut noise = Noise::new(19);
    let mut samples: Vec<CellSample> = (0..CELLS / 2)
        .map(|_| calm_sample(&mut noise, FLAT_LEVEL, 22.0, 228.0))
        .collect();

    for _ in 0..CELLS {
        let mut leaky = calm_sample(&mut noise, 1000.0 * FLAT_LEVEL, 22.0, 228.0);
        leaky.motion = noise.uniform(8.0, 16.0) as f32;
        samples.push(leaky);
    }

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_near(predicted, FLAT_LEVEL, FALLBACK_TOLERANCE, "luma 128");
}

#[test]
fn a_colour_without_cells_predicts_bounded_extrapolation_and_neutral_saturation_fallback() {
    let mut noise = Noise::new(20);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(22.0, 100.0);
            let saturation = noise.uniform(0.0, LOW_SATURATION);
            let hue = noise.uniform(0.0, std::f64::consts::TAU);
            let luma_part = 0.5 * (luma - 22.0) / 78.0;
            let level = FLAT_LEVEL * (luma_part + saturation).exp();
            chroma_sample(&mut noise, level, luma, saturation, hue)
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.groups.saturation, "groups {:?}", fit.groups);

    let bright = fit.predict(200.0, 0.0, 0.0, 0.0);
    assert!(bright.is_finite() && bright > 0.0, "bright prediction {bright}");

    let neutral_60 = f64::from(fit.predict(60.0, 0.0, 0.0, 0.0));
    let saturated = fit.predict(60.0, 1.0, 1.0, 0.0);
    assert_near(saturated, neutral_60, FALLBACK_TOLERANCE, "full saturation");
}

#[test]
fn a_supported_colour_dependence_is_kept() {
    let mut noise = Noise::new(21);
    let mut samples: Vec<CellSample> = (0..CELLS / 2)
        .map(|_| calm_sample(&mut noise, FLAT_LEVEL, 37.0, 43.0))
        .collect();
    for _ in 0..CELLS / 2 {
        let bright = calm_sample(&mut noise, 4.0 * FLAT_LEVEL, 157.0, 163.0);
        samples.push(bright);
    }

    let fit = fit_scene(&samples, LIMITS);

    for (luma, expected) in [(40.0f32, FLAT_LEVEL), (160.0, 4.0 * FLAT_LEVEL)] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        let context = format!("luma {luma}");
        assert_near(predicted, expected, SUPPORTED_TOLERANCE, &context);
    }
}

#[test]
fn a_scene_moving_as_a_whole_keeps_its_colour_dependence() {
    let mut noise = Noise::new(22);
    let mut samples: Vec<CellSample> = (0..CELLS / 2)
        .map(|_| calm_sample(&mut noise, FLAT_LEVEL, 37.0, 43.0))
        .collect();
    for _ in 0..CELLS / 2 {
        let bright = calm_sample(&mut noise, 4.0 * FLAT_LEVEL, 157.0, 163.0);
        samples.push(bright);
    }

    for sample in &mut samples {
        sample.motion = noise.uniform(8.0, 12.0) as f32;
    }

    let fit = fit_scene(&samples, LIMITS);

    for (luma, expected) in [(40.0f32, FLAT_LEVEL), (160.0, 4.0 * FLAT_LEVEL)] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        let context = format!("luma {luma}");
        assert_near(predicted, expected, SUPPORTED_TOLERANCE, &context);
    }
}

#[test]
fn tv_range_shadow_cells_do_not_lever_k64_upward() {
    let tv_limits = (17.0_f32, 234.0_f32);
    let mut noise = Noise::new(101);
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let (luma, sigma) = if index % 50 == 0 {
            // 2% shadow cells near TV black (no support at k0 = 0), true sigma = 1.0.
            (noise.uniform(28.0, 44.0), 1.00_f64)
        } else if index % 50 <= 5 {
            // 10% dark-mid cells near k1 = 64, true sigma = 1.0.
            (noise.uniform(52.0, 76.0), 1.00_f64)
        } else {
            // 88% midtone cells at sigma = 0.45, anchoring flat_eta far below shadow grain.
            (noise.uniform(112.0, 210.0), 0.45_f64)
        };

        let mut sample = plain_sample(1.0, luma);
        sample.luma_min = (luma - 0.5) as f32;
        sample.luma_max = (luma + 0.5) as f32;
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        sample.level = (sigma * sigma * wobble) as f32;
        sample.spatial_mid = sample.level;
        sample.spatial_fine = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, tv_limits);
    let k0_sigma = fit.predict(0.0, 0.0, 0.0, 0.0).sqrt();
    let k64_sigma = fit.predict(64.0, 0.0, 0.0, 0.0).sqrt();
    assert!(
        (0.75..=1.12).contains(&k64_sigma),
        "k64 sigma should not lever upward above 1.00, got {k64_sigma:.4} (k0={k0_sigma:.4})"
    );
    assert!(
        k0_sigma >= 0.85,
        "k0 sigma should extrapolate smoothly without collapsing to midtone level, got {k0_sigma:.4} (k64={k64_sigma:.4})"
    );
}

#[test]
fn luma_curve_sigmas_decouples_from_neutral_slice_when_saturation_is_selected() {
    let mut noise = Noise::new(104);
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let mut sample = plain_sample(1.0, luma);
        let (cb, cr, true_sigma) = if index % 10 < 3 {
            // 30% neutral cells at sigma = 1.0 (level = 1.0).
            (128.0_f32, 128.0_f32, 1.0_f64)
        } else {
            // 70% saturated cells spread across all hues at sigma = 2.0 (level = 4.0).
            let hue = noise.uniform(0.0, std::f64::consts::TAU);
            let cb = (128.0 + 92.0 * hue.cos()) as f32;
            let cr = (128.0 + 92.0 * hue.sin()) as f32;
            (cb, cr, 2.0_f64)
        };
        sample.set_chroma(cb, cr);
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        sample.level = (true_sigma * true_sigma * wobble) as f32;
        sample.spatial_mid = sample.level;
        sample.spatial_fine = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    assert!(
        fit.groups.saturation,
        "expected saturation term to be selected, got {:?}",
        fit.groups
    );

    let neutral_sigma = fit.predict(128.0, 0.0, 0.0, 0.0).sqrt();
    assert!(
        (f64::from(neutral_sigma) - 1.0).abs() / 1.0 < 0.10,
        "denoiser neutral-grey prediction must remain near 1.0, got {neutral_sigma:.4}"
    );

    let marginal_sigmas = fit.luma_curve_sigmas().map(|sigma| f64::from(sigma) * 255.0);
    for (knot, sigma) in marginal_sigmas.iter().enumerate() {
        assert!(
            *sigma > 1.35 && *sigma <= 2.20,
            "knot {knot} marginalized luma sigma must reflect population average (~1.6-2.0), not neutral slice 1.0; got {sigma:.4} (full={marginal_sigmas:?})"
        );
    }
}

#[test]
fn luma_curve_sigmas_matches_predict_bit_for_bit_without_chroma_terms() {
    // Luma-only curve fit (luma = true, saturation = false, hue = false).
    let mut noise = Noise::new(11);
    let luma_samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut noise, |luma, _| curve_log_level(luma).exp()))
        .collect();
    let luma_fit = fit_scene(&luma_samples, LIMITS);
    assert_eq!(
        luma_fit.groups,
        ColourGroups {
            luma: true,
            saturation: false,
            hue: false,
        }
    );
    let expected_luma =
        KNOTS.map(|luma| luma_fit.predict(luma as f32, 0.0, 0.0, 0.0).max(0.0).sqrt() / 255.0);
    assert_eq!(
        luma_fit.luma_curve_sigmas(),
        expected_luma,
        "luma-only fit must match predict(luma, 0, 0, 0) bit-for-bit"
    );

    // Flat fit (luma = false, saturation = false, hue = false).
    let mut flat_noise = Noise::new(105);
    let flat_samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut flat_noise, |_, _| FLAT_LEVEL))
        .collect();
    let flat_fit = fit_scene(&flat_samples, LIMITS);
    assert_eq!(flat_fit.groups, ColourGroups::default());
    let expected_flat =
        KNOTS.map(|luma| flat_fit.predict(luma as f32, 0.0, 0.0, 0.0).max(0.0).sqrt() / 255.0);
    assert_eq!(
        flat_fit.luma_curve_sigmas(),
        expected_flat,
        "flat fit must match predict(luma, 0, 0, 0) bit-for-bit"
    );
}

fn push_chroma_bin_cells(
    samples: &mut Vec<CellSample>,
    noise: &mut Noise,
    count: usize,
    sigma: f64,
    sat: f64,
    hue: f64,
) {
    let variance = sigma * sigma;
    let distance = 112.0 * sat;
    let cb = (128.0 + distance * hue.cos()) as f32;
    let cr = (128.0 + distance * hue.sin()) as f32;
    for _ in 0..count {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let mut sample = plain_sample(variance * chi2_ratio(noise, 142.0), luma);
        sample.spatial_mid = (variance * chi2_ratio(noise, 18.0)) as f32;
        sample.spatial_fine = (variance * chi2_ratio(noise, 40.0)) as f32;
        sample.set_chroma(cb, cr);
        samples.push(sample);
    }
}

#[test]
fn clean_high_sat_overlay_bins_do_not_drive_saturation_weights_negative_or_collapse_sky() {
    let mut noise = Noise::new(701);
    let neutral_sigma = 1.5_f64;
    let sky_sigma = 8.0_f64;
    let sat_slope = (sky_sigma / neutral_sigma).ln() / 0.80;
    let sat_sigma = |sat: f64| neutral_sigma * (sat_slope * sat).exp();

    let mut clean_samples = Vec::new();
    push_chroma_bin_cells(&mut clean_samples, &mut noise, 250, neutral_sigma, 0.0, 0.0);

    let quad_hues = [
        std::f64::consts::FRAC_PI_4,
        3.0 * std::f64::consts::FRAC_PI_4,
        5.0 * std::f64::consts::FRAC_PI_4,
        7.0 * std::f64::consts::FRAC_PI_4,
    ];
    for &sat in &[0.35_f64, 0.58_f64] {
        for &hue in &quad_hues {
            push_chroma_bin_cells(&mut clean_samples, &mut noise, 250, sat_sigma(sat), sat, hue);
        }
    }
    push_chroma_bin_cells(&mut clean_samples, &mut noise, 250, sky_sigma, 0.80, quad_hues[2]);
    push_chroma_bin_cells(&mut clean_samples, &mut noise, 250, sky_sigma, 0.80, quad_hues[3]);

    let clean_fit = fit_scene(&clean_samples, LIMITS);
    let clean_marginal_mid = f64::from(clean_fit.luma_curve_sigmas()[2]) * 255.0;

    let cases: [(&str, f64); 3] = [
        ("lossless_pole", 0.001),
        ("h264_dither", neutral_sigma * (-2.0_f64).exp()),
        ("mild_negative", neutral_sigma * (-0.8_f64).exp()),
    ];

    for (label, overlay_sigma) in cases {
        let mut contaminated = clean_samples.clone();
        push_chroma_bin_cells(
            &mut contaminated,
            &mut noise,
            100,
            overlay_sigma,
            0.85,
            quad_hues[0],
        );
        push_chroma_bin_cells(
            &mut contaminated,
            &mut noise,
            100,
            overlay_sigma,
            0.85,
            quad_hues[1],
        );

        let fit = fit_scene(&contaminated, LIMITS);
        assert!(
            fit.groups.saturation && !fit.groups.hue,
            "{label}: expected (sat=true, hue=false), got {:?}",
            fit.groups
        );

        let high_idx = if fit.groups.luma { 4 } else { 2 };
        assert!(
            fit.beta[high_idx] > 0.5,
            "{label}: high_hat weight {} collapsed",
            fit.beta[high_idx]
        );

        for (quad_name, hue_cos, hue_sin) in [("Q3", 0.57_f32, -0.57_f32), ("Q2", -0.57_f32, -0.57_f32)] {
            let pred = f64::from(fit.predict_sigma(128.0, 0.80, hue_cos, hue_sin));
            let rel = (pred - sky_sigma).abs() / sky_sigma;
            assert!(
                rel <= 0.15,
                "{label} {quad_name} sky: predicted {pred:.3}, expected {sky_sigma:.3} (rel {rel:.3})"
            );
        }

        let marginal_mid = f64::from(fit.luma_curve_sigmas()[2]) * 255.0;
        let marginal_rel = (marginal_mid - clean_marginal_mid).abs() / clean_marginal_mid;
        assert!(
            marginal_rel <= 0.10,
            "{label}: marginal_mid {marginal_mid:.3} drifted from clean {clean_marginal_mid:.3} (rel {marginal_rel:.3})"
        );
    }
}

#[test]
fn only_clean_overlay_high_sat_bins_disable_chroma_fit() {
    let mut noise = Noise::new(702);
    let mut samples = Vec::new();
    push_chroma_bin_cells(&mut samples, &mut noise, 2_000, 4.0, 0.0, 0.0);
    push_chroma_bin_cells(
        &mut samples,
        &mut noise,
        100,
        0.01,
        0.85,
        std::f64::consts::FRAC_PI_4,
    );
    push_chroma_bin_cells(
        &mut samples,
        &mut noise,
        100,
        0.01,
        0.85,
        3.0 * std::f64::consts::FRAC_PI_4,
    );

    let fit = fit_scene(&samples, LIMITS);
    assert!(
        !fit.groups.saturation && !fit.groups.hue,
        "only clean overlay high-sat bins should disable chroma fit, got {:?}",
        fit.groups
    );
    for (sat, hc, hs) in [(0.0_f32, 0.0_f32, 0.0_f32), (0.85, 0.6, 0.6)] {
        let pred = f64::from(fit.predict_sigma(128.0, sat, hc, hs));
        let rel = (pred - 4.0).abs() / 4.0;
        assert!(
            rel <= 0.08,
            "sat={sat}: predicted {pred:.3}, expected 4.0 (+/-8%)"
        );
    }
}

#[test]
fn isolated_upward_chroma_spike_bin_does_not_trigger_hue_explosion() {
    let quad_hues = [
        std::f64::consts::FRAC_PI_4,
        3.0 * std::f64::consts::FRAC_PI_4,
        5.0 * std::f64::consts::FRAC_PI_4,
        7.0 * std::f64::consts::FRAC_PI_4,
    ];

    for (case_idx, &spike_eta) in [2.0_f64, 2.5_f64].iter().enumerate() {
        let mut noise = Noise::new(703 + case_idx as u64);
        let mut samples = Vec::new();
        push_chroma_bin_cells(&mut samples, &mut noise, 250, 3.0, 0.0, 0.0);
        for &hue in &quad_hues {
            push_chroma_bin_cells(&mut samples, &mut noise, 200, 3.0, 0.35, hue);
        }
        push_chroma_bin_cells(&mut samples, &mut noise, 200, 3.0, 0.80, quad_hues[1]);
        push_chroma_bin_cells(
            &mut samples,
            &mut noise,
            200,
            3.0 * spike_eta.exp(),
            0.80,
            quad_hues[0],
        );

        let fit = fit_scene(&samples, LIMITS);
        assert!(
            !fit.groups.saturation && !fit.groups.hue,
            "spike +{spike_eta} should not activate chroma terms, got {:?}",
            fit.groups
        );
    }
}

#[test]
fn warm_tukey_only_recovers_genuine_joint_saturation_and_hue_variation() {
    let mut noise = Noise::new(705);
    let mut samples = Vec::new();
    let true_sigma = |sat: f64, hue: f64| -> f64 {
        let (mid, high) = sat_hat_pair(sat);
        let hue_cos = sat * hue.cos();
        let hue_sin = sat * hue.sin();
        2.0 * (0.6 * mid + 1.0 * high + 0.5 * hue_cos - 0.4 * hue_sin).exp()
    };

    push_chroma_bin_cells(&mut samples, &mut noise, 250, 2.0, 0.0, 0.0);
    let quad_hues = [
        std::f64::consts::FRAC_PI_4,
        3.0 * std::f64::consts::FRAC_PI_4,
        5.0 * std::f64::consts::FRAC_PI_4,
        7.0 * std::f64::consts::FRAC_PI_4,
    ];
    for &sat in &[0.45_f64, 0.80_f64] {
        for &hue in &quad_hues {
            push_chroma_bin_cells(&mut samples, &mut noise, 250, true_sigma(sat, hue), sat, hue);
        }
    }

    let fit = fit_scene(&samples, LIMITS);
    assert!(
        fit.groups.saturation && fit.groups.hue,
        "joint sat+hue scene must enable both groups, got {:?}",
        fit.groups
    );

    let neutral_pred = f64::from(fit.predict_sigma(128.0, 0.0, 0.0, 0.0));
    assert!(
        (neutral_pred - 2.0).abs() / 2.0 <= 0.12,
        "neutral predicted {neutral_pred:.3}, expected 2.0"
    );
    for &hue in &quad_hues {
        let sat = 0.80_f64;
        let expected = true_sigma(sat, hue);
        let pred = f64::from(fit.predict_sigma(
            128.0,
            sat as f32,
            (sat * hue.cos()) as f32,
            (sat * hue.sin()) as f32,
        ));
        let rel = (pred - expected).abs() / expected;
        assert!(
            rel <= 0.12,
            "hue {hue:.2}: predicted {pred:.3}, expected {expected:.3} (rel {rel:.3})"
        );
    }
}
