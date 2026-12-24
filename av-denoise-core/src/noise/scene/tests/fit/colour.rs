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
    chroma_sample,
    coloured_sample,
    curve_log_level,
};
use crate::noise::scene::fit::{CellSample, ColourGroups, fit_scene};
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
fn a_colour_with_only_leaky_cells_predicts_the_flat_level() {
    let mut noise = Noise::new(19);
    let mut samples: Vec<CellSample> = (0..CELLS)
        .map(|_| calm_sample(&mut noise, FLAT_LEVEL, 22.0, 50.0))
        .collect();

    for _ in 0..CELLS / 2 {
        let mut leaky = calm_sample(&mut noise, 1000.0 * FLAT_LEVEL, 100.0, 156.0);
        leaky.motion = noise.uniform(8.0, 16.0) as f32;
        samples.push(leaky);
    }

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_near(predicted, FLAT_LEVEL, FALLBACK_TOLERANCE, "luma 128");
}

#[test]
fn a_colour_without_cells_predicts_the_flat_level() {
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

    let mut levels: Vec<f32> = samples.iter().map(|sample| sample.level).collect();
    levels.sort_unstable_by(f32::total_cmp);
    let flat_level = f64::from(levels[levels.len() / 2]);

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.groups.saturation, "groups {:?}", fit.groups);

    let bright = fit.predict(200.0, 0.0, 0.0, 0.0);
    assert_near(bright, flat_level, FALLBACK_TOLERANCE, "luma 200");

    let saturated = fit.predict(60.0, 1.0, 1.0, 0.0);
    assert_near(saturated, flat_level, FALLBACK_TOLERANCE, "full saturation");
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
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, tv_limits);
    let k0_sigma = fit.predict(0.0, 0.0, 0.0, 0.0).sqrt();
    let k64_sigma = fit.predict(64.0, 0.0, 0.0, 0.0).sqrt();
    assert!(
        (f64::from(k64_sigma) - 1.00).abs() / 1.00 < 0.12,
        "k64 sigma should stay within 12% of 1.00, got {k64_sigma:.4} (k0={k0_sigma:.4})"
    );
    assert!(
        k0_sigma >= 0.85,
        "k0 sigma should extrapolate smoothly near 1.00 instead of collapsing to flat_eta, got {k0_sigma:.4} (k64={k64_sigma:.4})"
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
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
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
