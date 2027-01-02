use super::{
    CELLS,
    EDGE_TOLERANCE,
    FALLBACK_TOLERANCE,
    FLAT_LEVEL,
    LOG_NOISE,
    LUMA_RANGE,
    SATURATION_EDGE_TOLERANCE,
    SATURATION_TOLERANCE,
    TOLERANCE,
    assert_near,
    chi2_ratio,
    coloured_sample,
    curve_log_level,
};
use crate::noise::scene::calibrate::{CalibrationSnapshot, spatial_grain_sigma_hint};
use crate::noise::scene::fit::{
    CellSample,
    ColourGroups,
    MIN_BIN_CELLS,
    SceneFitScratch,
    fit_scene,
    fit_scene_calibrated,
    fit_scene_with_hint,
};
use crate::noise::scene::tests::samples::{LIMITS, Noise, plain_sample};

#[test]
fn recovers_a_luma_curve() {
    let mut noise = Noise::new(11);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut noise, |luma, _| curve_log_level(luma).exp()))
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.groups.luma, "groups {:?}", fit.groups);
    assert!(!fit.groups.saturation, "groups {:?}", fit.groups);

    for luma in [64.0, 96.0, 128.0, 160.0, 192.0] {
        let predicted = fit.predict(luma as f32, 0.0, 0.0, 0.0);
        let expected = curve_log_level(luma).exp();
        let context = format!("luma {luma}");
        assert_near(predicted, expected, EDGE_TOLERANCE, &context);
    }

    for luma in [32.0, 224.0] {
        let predicted = fit.predict(luma as f32, 0.0, 0.0, 0.0);
        let expected = curve_log_level(luma).exp();
        let context = format!("edge luma {luma}");
        assert_near(predicted, expected, EDGE_TOLERANCE, &context);
    }
}

#[test]
fn recovers_a_saturation_curve() {
    let mut noise = Noise::new(12);
    let level = |_: f64, sample: &CellSample| 10.0 * f64::from(sample.saturation).exp();
    let samples: Vec<CellSample> = (0..CELLS).map(|_| coloured_sample(&mut noise, level)).collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.groups.saturation, "groups {:?}", fit.groups);

    for saturation in [0.0f32, 0.2, 0.4] {
        let predicted = fit.predict(128.0, saturation, saturation, 0.0);
        let expected = 10.0 * f64::from(saturation).exp();
        let context = format!("saturation {saturation}");
        assert_near(predicted, expected, SATURATION_TOLERANCE, &context);
    }

    let predicted = fit.predict(128.0, 0.6, 0.6, 0.0);
    let expected = 10.0 * 0.6f64.exp();
    assert_near(predicted, expected, SATURATION_EDGE_TOLERANCE, "saturation 0.6");
}

#[test]
fn the_same_window_fits_the_same() {
    let mut noise = Noise::new(17);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut noise, |luma, _| curve_log_level(luma).exp()))
        .collect();

    let first = fit_scene(&samples, LIMITS);
    let second = fit_scene(&samples, LIMITS);
    assert_eq!(first, second);
}

#[test]
fn infinite_levels_are_dropped() {
    let mut noise = Noise::new(18);
    let mut samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut noise, |_, _| FLAT_LEVEL))
        .collect();
    samples[0].level = f32::INFINITY;

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_near(predicted, FLAT_LEVEL, TOLERANCE, "infinite level");
}

#[test]
fn no_colour_dependence_gives_a_flat_model() {
    let mut noise = Noise::new(14);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut noise, |_, _| FLAT_LEVEL))
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert_eq!(fit.groups, ColourGroups::default());
    assert_eq!(fit.flat_sigma, None);

    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_near(predicted, FLAT_LEVEL, TOLERANCE, "flat");
}

#[test]
fn clipped_cells_do_not_shape_the_curve() {
    let mut noise = Noise::new(15);
    let mut samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut noise, |_, _| FLAT_LEVEL))
        .collect();
    for _ in 0..CELLS / 4 {
        let mut clipped = plain_sample(64.0, 20.0);
        clipped.luma_min = LIMITS.0;
        samples.push(clipped);
    }

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(20.0, 0.0, 0.0, 0.0);
    assert_near(predicted, FLAT_LEVEL, TOLERANCE, "clipped luma");
}

#[test]
fn few_cells_fall_back_to_flat() {
    let levels = [4.0, 9.0, 16.0];
    let mut samples: Vec<CellSample> = (0..MIN_BIN_CELLS - 1)
        .map(|index| plain_sample(levels[index % 3], 128.0))
        .collect();
    samples.push(plain_sample(f64::NAN, 128.0));

    let fit = fit_scene(&samples, LIMITS);
    assert_eq!(fit.flat_sigma, Some(3.0));

    let predicted = fit.predict(30.0, 0.5, 0.5, 0.0);
    assert_eq!(predicted, 9.0);
}

#[test]
fn fully_clipped_window_is_flat_at_its_median_level() {
    let samples: Vec<CellSample> = (0..MIN_BIN_CELLS * 2).map(|_| plain_sample(0.5, 16.0)).collect();

    let fit = fit_scene(&samples, LIMITS);
    assert_eq!(fit.flat_sigma, Some(0.5_f32.sqrt()));
}

#[test]
fn empty_window_reads_zero() {
    let fit = fit_scene(&[], LIMITS);
    assert_eq!(fit.flat_sigma, Some(0.0));

    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_eq!(predicted, 0.0);

    let unread = [plain_sample(f64::NAN, 128.0)];
    let fit = fit_scene(&unread, LIMITS);
    assert_eq!(fit.flat_sigma, Some(0.0));
}

#[test]
fn full_range_boundary_slope_is_preserved() {
    let full_limits = (1.16_f32, 253.84_f32);
    let mut noise = Noise::new(102);
    let smooth_level = |luma: f64| -> f64 {
        let y = luma / 255.0;
        let sigma = (0.9 + 0.35 * y + 1.1 * y * (1.0 - y)).exp();
        sigma * sigma
    };
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(4.0, 251.0);
            let mut sample = plain_sample(1.0, luma);
            sample.luma_min = (luma - 1.5) as f32;
            sample.luma_max = (luma + 1.5) as f32;
            let wobble = (LOG_NOISE * noise.gaussian()).exp();
            sample.level = (smooth_level(luma) * wobble) as f32;
            sample.spatial_mid = sample.level;
            sample.spatial_fine = sample.level;
            sample
        })
        .collect();

    let fit = fit_scene(&samples, full_limits);
    for luma in [16.0, 64.0, 128.0, 192.0, 240.0] {
        let predicted = fit.predict(luma as f32, 0.0, 0.0, 0.0);
        let expected = smooth_level(luma);
        let context = format!("full-range luma {luma}");
        assert_near(predicted, expected, 0.06, &context);
    }
}

#[test]
fn all_dark_window_smoothly_pulls_unsupported_bright_knots_to_flat() {
    let mut noise = Noise::new(103);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(22.0, 96.0);
            let mut sample = plain_sample(1.0, luma);
            let wobble = (LOG_NOISE * noise.gaussian()).exp();
            sample.level = (FLAT_LEVEL * wobble) as f32;
            sample.spatial_mid = sample.level;
            sample.spatial_fine = sample.level;
            sample
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    for luma in [192.0_f32, 255.0_f32] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        assert!(predicted.is_finite(), "luma {luma} prediction must be finite");
        assert_near(
            predicted,
            FLAT_LEVEL,
            FALLBACK_TOLERANCE,
            "unsupported bright knot",
        );
    }
}

#[test]
fn chi2_quantile_factor_matches_known_values() {
    use crate::noise::scene::fit_math::chi2_quantile_factor;

    let f_142 = chi2_quantile_factor(142.0, 0.15);
    assert!(
        (f_142 - 0.8777).abs() < 1.0e-3,
        "chi2_quantile_factor(142, 0.15) = {f_142}, expected ~0.8777"
    );

    let f_58 = chi2_quantile_factor(58.0, 0.15);
    assert!(
        (f_58 - 0.8096).abs() < 1.0e-3,
        "chi2_quantile_factor(58, 0.15) = {f_58}, expected ~0.8096"
    );
}

#[test]
fn lower_envelope_ignores_75_percent_leaked_textured_cells() {
    let mut noise = Noise::new(201);
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(20.0, 230.0);
        let y = luma / 255.0;
        let true_sigma = (1.1 + 0.4 * y + 0.6 * y * (1.0 - y)).exp();
        let true_var = true_sigma * true_sigma;

        // Approximate chi2_142 / 142 via Wilson-Hilferty transform of a standard normal.
        let z = noise.gaussian();
        let term: f64 = 2.0 / (9.0 * 142.0);
        let chi2_factor = (1.0 - term + z * term.sqrt()).max(0.1).powi(3);
        let clean_level = true_var * chi2_factor;

        // 75% of cells carry massive positive texture/motion leak.
        let level = if index % 4 == 0 {
            clean_level
        } else {
            clean_level + 10.0 * true_var * (0.5 + noise.uniform(0.0, 1.5))
        };

        let mut sample = plain_sample(level, luma);
        sample.looks = 5.0;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    for luma in [32.0, 64.0, 128.0, 192.0, 224.0] {
        let y: f64 = luma / 255.0;
        let expected_sigma = (1.1 + 0.4 * y + 0.6 * y * (1.0 - y)).exp();
        let predicted_sigma = f64::from(fit.predict_sigma(luma as f32, 0.0, 0.0, 0.0));
        let rel = (predicted_sigma - expected_sigma).abs() / expected_sigma;
        assert!(
            rel < 0.12,
            "luma {luma}: predicted sigma {predicted_sigma:.3}, expected {expected_sigma:.3} (rel {rel:.3})"
        );
    }
}

#[test]
fn three_param_curve_recovers_flat_shot_shadow_and_midtone_peaked() {
    let cases: [(&str, f64, f64, f64); 4] = [
        ("flat", 4.0_f64.ln(), 0.0, 0.0),
        ("shot", 1.0, 0.7, 0.0),
        ("shadow", 1.8, -0.7, 0.0),
        ("midtone_peaked", 1.0, 0.1, 1.4),
    ];

    for (case_idx, (label, c0, c1, c2)) in cases.into_iter().enumerate() {
        let mut noise = Noise::new(300 + case_idx as u64);
        let samples: Vec<CellSample> = (0..CELLS)
            .map(|_| {
                let luma = noise.uniform(22.0, 228.0);
                let y = luma / 255.0;
                let true_sigma = (c0 + c1 * y + c2 * y * (1.0 - y)).exp();
                let z = noise.gaussian();
                let term: f64 = 2.0 / (9.0 * 142.0);
                let chi2_factor = (1.0 - term + z * term.sqrt()).max(0.1).powi(3);
                let mut sample = plain_sample(true_sigma * true_sigma * chi2_factor, luma);
                sample.looks = 5.0;
                sample
            })
            .collect();

        let fit = fit_scene(&samples, LIMITS);
        for luma in [32.0, 64.0, 128.0, 192.0, 224.0] {
            let y = luma / 255.0;
            let expected_sigma = (c0 + c1 * y + c2 * y * (1.0 - y)).exp();
            let predicted_sigma = f64::from(fit.predict_sigma(luma as f32, 0.0, 0.0, 0.0));
            let rel = (predicted_sigma - expected_sigma).abs() / expected_sigma;
            assert!(
                rel < 0.05,
                "{label} luma {luma}: predicted sigma {predicted_sigma:.3}, expected {expected_sigma:.3}"
            );
        }
    }
}

#[test]
fn narrow_dark_luma_range_falls_back_without_extrapolation_explosion() {
    let mut noise = Noise::new(401);
    let samples: Vec<CellSample> = (0..4_000)
        .map(|_| {
            let luma = noise.uniform(18.0, 34.0);
            let z = noise.gaussian();
            let term: f64 = 2.0 / (9.0 * 142.0);
            let chi2_factor = (1.0 - term + z * term.sqrt()).max(0.1).powi(3);
            let mut sample = plain_sample(9.0 * chi2_factor, luma);
            sample.luma_min = (luma - 0.5) as f32;
            sample.luma_max = (luma + 0.5) as f32;
            sample.looks = 5.0;
            sample
        })
        .collect();

    let fit = fit_scene(&samples, (16.0, 235.0));
    let knots = fit.luma_curve_sigmas();
    let expected = 3.0 / 255.0;
    for (knot, &sigma) in knots.iter().enumerate() {
        assert!(sigma.is_finite(), "knot {knot} must be finite");
        let rel = (sigma - expected).abs() / expected;
        assert!(
            rel < 0.20,
            "knot {knot}: sigma {sigma:.5} too far from {expected:.5} (rel {rel:.3})"
        );
    }
}

#[test]
fn all_zero_clean_cg_frame_returns_finite_zero_fit() {
    let mut noise = Noise::new(402);
    let samples: Vec<CellSample> = (0..4_000)
        .map(|_| {
            let luma = noise.uniform(22.0, 228.0);
            plain_sample(0.0, luma)
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert_eq!(fit, crate::noise::scene::fit::SceneFit::flat(0.0));
    for luma in [0.0_f32, 64.0, 128.0, 192.0, 255.0] {
        assert_eq!(fit.predict(luma, 0.0, 0.0, 0.0), 0.0);
        assert_eq!(fit.predict_sigma(luma, 0.0, 0.0, 0.0), 0.0);
    }
}

#[test]
fn constant_graphic_blocks_with_dct_roundoff_below_floor_do_not_collapse_spatial_quantile() {
    let mut noise = Noise::new(403);
    let samples: Vec<CellSample> = (0..8_000)
        .map(|index| {
            let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
            let mut sample = plain_sample(f64::NAN, luma);
            sample.looks = 1.0;
            if index % 5 == 0 {
                sample.spatial_mid = 1.0e-11;
                sample.spatial_fine = 1.0e-11;
            } else {
                sample.spatial_mid = (16.0 * chi2_ratio(&mut noise, 18.0)) as f32;
                sample.spatial_fine = (16.0 * chi2_ratio(&mut noise, 40.0)) as f32;
            }

            sample
        })
        .collect();

    let cal = CalibrationSnapshot {
        alpha_spatial: 1.0,
        scene_calm_sigma: Some(4.0),
    };
    let fit = fit_scene_calibrated(&samples, LIMITS, cal, 0.0);
    let predicted = f64::from(fit.predict_sigma(128.0, 0.0, 0.0, 0.0));
    let rel = (predicted - 4.0).abs() / 4.0;
    assert!(
        rel <= 0.08,
        "spatial quantile collapsed under DCT round-off: predicted {predicted:.4}, expected 4.0 (+/-8%)"
    );
}

#[test]
fn clean_overlay_log_poles_in_three_luma_bins_do_not_collapse_flat_or_luma_curve() {
    let mut noise = Noise::new(404);
    let bin_lumas: Vec<f64> = (2..22).map(|bin| (bin as f64 + 0.5) * (255.0 / 24.0)).collect();
    let true_sigma_fn = |luma: f64| -> f64 {
        let luma_norm = luma / 255.0;
        (0.75 + 0.10 * luma_norm + 3.20 * luma_norm * (1.0 - luma_norm)).exp()
    };

    let mut clean_samples = Vec::with_capacity(bin_lumas.len() * 250);
    for &luma in &bin_lumas {
        let sigma = true_sigma_fn(luma);
        let variance = sigma * sigma;
        for _ in 0..250 {
            let mut sample = plain_sample(variance * chi2_ratio(&mut noise, 142.0), luma);
            sample.spatial_mid = (variance * chi2_ratio(&mut noise, 18.0)) as f32;
            sample.spatial_fine = (variance * chi2_ratio(&mut noise, 40.0)) as f32;
            clean_samples.push(sample);
        }
    }

    let baseline = fit_scene(&clean_samples, LIMITS);
    assert!(baseline.groups.luma, "baseline must select luma curve");
    let baseline_max_sigma = baseline.max_sigma.expect("baseline has max_sigma");
    let baseline_knots = baseline.luma_curve_sigmas();

    let target_lumas = [154.0_f64, 175.0_f64, 218.0_f64];
    for (label, overlay_var) in [("lossless_pole", 1.0e-6_f32), ("h264_dither", 0.0196_f32)] {
        let mut contaminated = clean_samples.clone();
        for &target_luma in &target_lumas {
            let mut replaced = 0usize;
            for sample in &mut contaminated {
                if (f64::from(sample.luma) - target_luma).abs() < 6.0 && replaced < 50 {
                    sample.level = overlay_var;
                    sample.spatial_mid = overlay_var;
                    sample.spatial_fine = overlay_var;
                    replaced += 1;
                }
            }
            assert_eq!(
                replaced, 50,
                "{label}: expected 50 overlay cells near Y={target_luma}"
            );
        }

        let fit = fit_scene(&contaminated, LIMITS);
        assert!(fit.groups.luma, "{label}: luma_on must stay true");
        let max_sigma = fit.max_sigma.expect("contaminated fit has max_sigma");
        assert!(
            max_sigma >= 0.85 * baseline_max_sigma,
            "{label}: max_sigma {max_sigma:.3} collapsed below 85% of baseline {baseline_max_sigma:.3}"
        );

        let knots = fit.luma_curve_sigmas();
        for (knot_idx, (&got, &expected)) in knots.iter().zip(baseline_knots.iter()).enumerate() {
            let rel = (got - expected).abs() / expected;
            assert!(
                rel <= 0.08,
                "{label} knot {knot_idx}: got {got:.5} vs baseline {expected:.5} (rel {rel:.3})"
            );
        }
    }
}

#[test]
fn single_clean_cloud_bin_at_bright_edge_does_not_force_wild_arch() {
    let mut noise = Noise::new(405);
    let mut samples = Vec::with_capacity(20 * 200);
    for bin in 2..22 {
        let luma = (bin as f64 + 0.5) * (255.0 / 24.0);
        for index in 0..200 {
            let mut sample = plain_sample(9.0 * chi2_ratio(&mut noise, 142.0), luma);
            sample.spatial_mid = (9.0 * chi2_ratio(&mut noise, 18.0)) as f32;
            sample.spatial_fine = (9.0 * chi2_ratio(&mut noise, 40.0)) as f32;
            if bin == 21 && index < 50 {
                sample.level = 1.0e-6;
                sample.spatial_mid = 1.0e-6;
                sample.spatial_fine = 1.0e-6;
            }
            samples.push(sample);
        }
    }

    let fit = fit_scene(&samples, LIMITS);
    let expected = 3.0_f32 / 255.0;
    for (knot_idx, &sigma) in fit.luma_curve_sigmas().iter().enumerate() {
        let rel = (sigma - expected).abs() / expected;
        assert!(
            rel <= 0.15,
            "cloud edge knot {knot_idx}: sigma {sigma:.5} too far from {expected:.5} (rel {rel:.3})"
        );
    }
}

#[test]
fn three_luma_bins_with_one_clean_pole_falls_back_to_uncontaminated_flat() {
    let mut noise = Noise::new(406);
    let mut samples = Vec::with_capacity(600);
    for &(luma, sigma) in &[(40.0_f64, 4.0_f64), (128.0, 4.0), (210.0, 0.01)] {
        let variance = sigma * sigma;
        for _ in 0..200 {
            let mut sample = plain_sample(variance * chi2_ratio(&mut noise, 142.0), luma);
            sample.spatial_mid = (variance * chi2_ratio(&mut noise, 18.0)) as f32;
            sample.spatial_fine = (variance * chi2_ratio(&mut noise, 40.0)) as f32;
            samples.push(sample);
        }
    }

    let fit = fit_scene(&samples, LIMITS);
    assert!(!fit.groups.luma, "post-screen < 3 bins must fall back to flat");
    let predicted = f64::from(fit.predict_sigma(128.0, 0.0, 0.0, 0.0));
    let rel = (predicted - 4.0).abs() / 4.0;
    assert!(
        rel <= 0.08,
        "flat fallback predicted {predicted:.4}, expected 4.0 (+/-8%)"
    );
}

#[test]
fn post_screen_narrow_luma_span_falls_back_to_flat() {
    let mut noise = Noise::new(407);
    let mut samples = Vec::with_capacity(800);
    for &(luma, sigma) in &[(96.0_f64, 4.0_f64), (108.0, 4.0), (118.0, 4.0), (218.0, 0.01)] {
        let variance = sigma * sigma;
        for _ in 0..200 {
            let mut sample = plain_sample(variance * chi2_ratio(&mut noise, 142.0), luma);
            sample.spatial_mid = (variance * chi2_ratio(&mut noise, 18.0)) as f32;
            sample.spatial_fine = (variance * chi2_ratio(&mut noise, 40.0)) as f32;
            samples.push(sample);
        }
    }

    let fit = fit_scene(&samples, LIMITS);
    assert!(
        !fit.groups.luma,
        "post-screen luma span < MIN_LUMA_SPAN must fall back to flat"
    );
    for probe in [20.0_f32, 240.0_f32] {
        let predicted = f64::from(fit.predict_sigma(probe, 0.0, 0.0, 0.0));
        let rel = (predicted - 4.0).abs() / 4.0;
        assert!(
            rel <= 0.08,
            "narrow-span fallback at luma {probe} predicted {predicted:.4}, expected 4.0 (+/-8%)"
        );
    }
}

#[test]
fn midtone_peaked_curve_with_unpopulated_highlights_does_not_collapse_endpoints() {
    let mut noise = Noise::new(408);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(30.0, 180.0);
            let y = luma / 255.0;
            let true_sigma = (0.2 + 7.5 * y * (1.0 - y)).exp();
            let variance = true_sigma * true_sigma;
            let mut sample = plain_sample(variance * chi2_ratio(&mut noise, 142.0), luma);
            sample.spatial_mid = (variance * chi2_ratio(&mut noise, 18.0)) as f32;
            sample.spatial_fine = (variance * chi2_ratio(&mut noise, 40.0)) as f32;
            sample.looks = 5.0;
            sample
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.groups.luma, "steep midtone arch must enable luma curve");

    let knots = fit.luma_curve_sigmas().map(|value| f64::from(value) * 255.0);
    let sigma_at_max_y = f64::from(fit.predict_sigma(180.0, 0.0, 0.0, 0.0));
    let raw_k4 = f64::from(fit.predict_sigma(255.0, 0.0, 0.0, 0.0));
    let floor_k4 = (-0.80_f64).exp() * sigma_at_max_y * 0.95;

    assert!(
        knots[4] > raw_k4 * 1.5,
        "unpopulated highlight k4 ({:.3}) must exceed raw quadratic plunge ({:.3}) by >1.5x",
        knots[4],
        raw_k4
    );
    assert!(
        knots[4] >= floor_k4,
        "unpopulated highlight k4 ({:.3}) must stay above drop floor ({:.3})",
        knots[4],
        floor_k4
    );
}

#[test]
fn midtone_peaked_curve_with_unpopulated_shadows_bounds_k0_and_preserves_well_supported_parity() {
    // Part A: unpopulated shadows (Y in 95..=225, min_y ~ 0.37 > 0.125).
    let mut noise = Noise::new(409);
    let shadow_gap_samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(95.0, 225.0);
            let y = luma / 255.0;
            let true_sigma = (0.2 + 7.5 * y * (1.0 - y)).exp();
            let variance = true_sigma * true_sigma;
            let mut sample = plain_sample(variance * chi2_ratio(&mut noise, 142.0), luma);
            sample.spatial_mid = (variance * chi2_ratio(&mut noise, 18.0)) as f32;
            sample.spatial_fine = (variance * chi2_ratio(&mut noise, 40.0)) as f32;
            sample.looks = 5.0;
            sample
        })
        .collect();

    let shadow_fit = fit_scene(&shadow_gap_samples, LIMITS);
    assert!(shadow_fit.groups.luma, "shadow-gap arch must enable luma curve");
    let knots = shadow_fit
        .luma_curve_sigmas()
        .map(|value| f64::from(value) * 255.0);
    let sigma_at_min_y = f64::from(shadow_fit.predict_sigma(95.0, 0.0, 0.0, 0.0));
    let raw_k0 = f64::from(shadow_fit.predict_sigma(0.0, 0.0, 0.0, 0.0));
    let floor_k0 = (-0.80_f64).exp() * sigma_at_min_y * 0.95;

    assert!(
        knots[0] > raw_k0 * 1.5,
        "unpopulated shadow k0 ({:.3}) must exceed raw quadratic plunge ({:.3}) by >1.5x",
        knots[0],
        raw_k0
    );
    assert!(
        knots[0] >= floor_k0,
        "unpopulated shadow k0 ({:.3}) must stay above drop floor ({:.3})",
        knots[0],
        floor_k0
    );

    // Part B: well-supported gentle arch (Y in 22..=230, c2 = 1.4) keeps luma_curve_sigmas_codes = None.
    let mut noise_b = Noise::new(410);
    let full_samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise_b.uniform(22.0, 230.0);
            let y = luma / 255.0;
            let true_sigma = (1.0 + 0.1 * y + 1.4 * y * (1.0 - y)).exp();
            let variance = true_sigma * true_sigma;
            let mut sample = plain_sample(variance * chi2_ratio(&mut noise_b, 142.0), luma);
            sample.spatial_mid = (variance * chi2_ratio(&mut noise_b, 18.0)) as f32;
            sample.spatial_fine = (variance * chi2_ratio(&mut noise_b, 40.0)) as f32;
            sample.looks = 5.0;
            sample
        })
        .collect();

    let full_fit = fit_scene(&full_samples, LIMITS);
    assert!(full_fit.groups.luma, "well-supported arch must enable luma curve");
    assert!(
        full_fit.luma_curve_sigmas_codes.is_none(),
        "well-supported curve without chroma terms must preserve luma_curve_sigmas_codes = None"
    );
    let expected_knots =
        [0.0_f32, 64.0, 128.0, 192.0, 255.0].map(|luma| full_fit.predict_sigma(luma, 0.0, 0.0, 0.0) / 255.0);
    assert_eq!(
        full_fit.luma_curve_sigmas(),
        expected_knots,
        "well-supported curve must match predict_sigma bit-for-bit"
    );
}

#[test]
fn fit_scene_with_hint_matches_calibrated_and_spatial_hint_bit_for_bit() {
    let mut noise = Noise::new(713);

    // Calibrated grain across multiple luma bins (normal temporal + spatial).
    let calibrated_samples: Vec<CellSample> = (0..CELLS)
        .map(|_| coloured_sample(&mut noise, |luma, _| curve_log_level(luma).exp()))
        .collect();

    // Spatial-only plausible grain (level = NaN, positive spatial_mid/spatial_fine) with a few
    // zero-energy flat blocks mixed in to exercise distinct plausible vs coarse key filters.
    let spatial_only_samples: Vec<CellSample> = (0..2_000)
        .map(|index| {
            let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
            let mut sample = plain_sample(16.0, luma);
            sample.level = f32::NAN;
            if index % 20 == 0 {
                sample.spatial_mid = 0.0;
                sample.spatial_fine = 0.0;
            } else {
                sample.spatial_mid = (18.0 * chi2_ratio(&mut noise, 18.0)) as f32;
                sample.spatial_fine = (12.0 * chi2_ratio(&mut noise, 40.0)) as f32;
            }
            sample
        })
        .collect();

    // Clean textured / non-plausible spatial (high mid, near-zero fine).
    let clean_textured: Vec<CellSample> = (0..500)
        .map(|_| {
            let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
            let mut sample = plain_sample(0.0, luma);
            sample.level = f32::NAN;
            sample.spatial_mid = 40.0;
            sample.spatial_fine = 0.01;
            sample
        })
        .collect();

    // Sub-threshold (< MIN_BIN_CELLS) spatial-only plausible samples.
    let sub_threshold_spatial: Vec<CellSample> = (0..(MIN_BIN_CELLS / 2))
        .map(|_| {
            let mut sample = plain_sample(16.0, 120.0);
            sample.level = f32::NAN;
            sample.spatial_mid = 16.0;
            sample.spatial_fine = 12.0;
            sample
        })
        .collect();

    // All-clipped samples.
    let all_clipped: Vec<CellSample> = (0..200)
        .map(|_| {
            let mut sample = plain_sample(9.0, 12.0);
            sample.luma_min = 4.0;
            sample.luma_max = 12.0;
            sample
        })
        .collect();

    // Empty slice.
    let empty: Vec<CellSample> = Vec::new();

    let cal_cold = CalibrationSnapshot {
        alpha_spatial: 1.05,
        scene_calm_sigma: None,
    };
    let cal_warm = CalibrationSnapshot {
        alpha_spatial: 1.18,
        scene_calm_sigma: Some(3.2),
    };

    let cases: [(&str, &[CellSample], CalibrationSnapshot, f32); 7] = [
        ("calibrated_curve", &calibrated_samples, cal_warm, 0.85),
        ("spatial_only_plausible", &spatial_only_samples, cal_cold, 0.0),
        ("clean_textured", &clean_textured, cal_cold, 0.0),
        ("sub_threshold_spatial", &sub_threshold_spatial, cal_cold, 0.0),
        ("all_clipped", &all_clipped, cal_cold, 0.0),
        ("empty", &empty, cal_cold, 0.0),
        // Re-run a smaller case after the large calibrated_curve and empty cases to ensure
        // SceneFitScratch::clear leaves zero stale entries.
        ("spatial_only_reused", &spatial_only_samples[..400], cal_warm, 0.2),
    ];

    let mut scratch = SceneFitScratch::new();
    for (name, samples, cal, calm_weight) in cases {
        let (fit_fused, hint_fused) = fit_scene_with_hint(samples, LIMITS, cal, calm_weight, &mut scratch);
        let fit_ref = fit_scene_calibrated(samples, LIMITS, cal, calm_weight);
        let hint_ref = spatial_grain_sigma_hint(samples, LIMITS);

        assert_eq!(fit_fused, fit_ref, "{name}: SceneFit mismatch");
        assert_eq!(
            hint_fused.to_bits(),
            hint_ref.to_bits(),
            "{name}: spatial hint mismatch ({hint_fused} vs {hint_ref})"
        );
    }
}
