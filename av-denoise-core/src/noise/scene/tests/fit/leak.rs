use super::{
    CELLS,
    FLAT_LEVEL,
    LUMA_RANGE,
    TOLERANCE,
    assert_near,
    chroma_sample,
    coloured_sample,
    curve_log_level,
};
use crate::noise::scene::fit::{CellSample, MAX_LEVEL, MAX_SIGMA_CODES, SCENE_MIN_CELLS, fit_scene};
use crate::noise::scene::tests::samples::{LIMITS, Noise, plain_sample};

#[test]
fn texture_leak_is_absorbed_not_predicted() {
    let mut noise = Noise::new(13);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|index| {
            let mut sample = coloured_sample(&mut noise, |_, _| FLAT_LEVEL);
            if index % 2 == 0 {
                let gradient = noise.uniform(0.0, 64.0);
                let leaked = f64::from(sample.level) + 0.5 * gradient;
                sample.gradient = gradient as f32;
                sample.level = leaked as f32;
            }

            sample
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.gamma[0] > 0.0, "gamma {:?}", fit.gamma);

    for luma in [32.0f32, 64.0, 128.0, 192.0, 224.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        let context = format!("luma {luma}");
        assert_near(predicted, FLAT_LEVEL, TOLERANCE, &context);
    }
}

#[test]
fn lag_growth_is_absorbed_not_predicted() {
    let mut noise = Noise::new(16);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|index| {
            let mut sample = coloured_sample(&mut noise, |_, _| FLAT_LEVEL);
            if index % 2 == 0 {
                let growth = noise.uniform(0.0, 32.0);
                let leaked = f64::from(sample.level) + 0.5 * growth;
                let lag2 = f64::from(sample.lag1) + growth;
                sample.level = leaked as f32;
                sample.lag2 = lag2 as f32;
            }

            if index % 200 == 1 {
                sample.lag2 = f32::NAN;
            }

            sample
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.gamma[3] > 0.0, "gamma {:?}", fit.gamma);

    for luma in [32.0f32, 128.0, 224.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        let context = format!("luma {luma}");
        assert_near(predicted, FLAT_LEVEL, TOLERANCE, &context);
    }
}

#[test]
fn sparse_outlier_pocket_is_capped_by_flat_sigma_ratio_and_ceiling() {
    let mut noise = Noise::new(31);
    let base_level = 4.0_f64;
    let mut samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(30.0, 140.0);
            let saturation = noise.uniform(0.0, 0.25);
            let hue = noise.uniform(0.0, std::f64::consts::TAU);
            chroma_sample(&mut noise, base_level, luma, saturation, hue)
        })
        .collect();

    // Sparse bright, saturated outlier pocket that would otherwise drive exp(eta) sky-high.
    for _ in 0..400 {
        let luma = noise.uniform(210.0, 232.0);
        let saturation = noise.uniform(0.65, 0.95);
        let hue = noise.uniform(-0.2, 0.2);
        let outlier = chroma_sample(&mut noise, 5_000.0, luma, saturation, hue);
        samples.push(outlier);
    }

    let fit = fit_scene(&samples, LIMITS);
    let max_level = fit.max_level.expect("colour curve fit sets max_level");
    assert!(
        max_level <= MAX_LEVEL,
        "max_level {max_level} exceeds {MAX_LEVEL}"
    );

    let max_sigma = max_level.sqrt();
    let base_sigma = base_level.sqrt() as f32;
    assert!(
        max_sigma <= 3.3 * base_sigma && max_sigma <= MAX_SIGMA_CODES,
        "max_sigma {max_sigma} not bounded near 3.0x base_sigma {base_sigma}"
    );

    let hues = [(1.0f32, 0.0f32), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
    for luma in [0.0f32, 64.0, 128.0, 192.0, 255.0] {
        for (hue_cos, hue_sin) in hues {
            let predicted = fit.predict(luma, 1.0, hue_cos, hue_sin);
            assert!(
                predicted.is_finite() && predicted <= max_level,
                "luma {luma} hue ({hue_cos}, {hue_sin}): predicted {predicted} exceeds {max_level}"
            );
            assert!(
                predicted.sqrt() <= MAX_SIGMA_CODES,
                "luma {luma}: sigma {} exceeds {MAX_SIGMA_CODES}",
                predicted.sqrt()
            );
        }
    }

    // Flat fallback windows are also capped at MAX_LEVEL.
    let extreme_flat: Vec<CellSample> = (0..SCENE_MIN_CELLS / 2)
        .map(|_| plain_sample(10_000.0, 128.0))
        .collect();
    let flat_fit = fit_scene(&extreme_flat, LIMITS);
    assert_eq!(flat_fit.flat_level, Some(MAX_LEVEL));
}

#[test]
fn curve_cap_anchors_to_leak_corrected_calm_median() {
    let mut noise = Noise::new(37);
    let base_level = 4.0_f64;
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|index| {
            let mut sample = coloured_sample(&mut noise, |_, _| base_level);
            if index % 20 >= 9 {
                let gradient = noise.uniform(20.0, 200.0);
                let leaked = f64::from(sample.level) + 0.5 * gradient;
                sample.gradient = gradient as f32;
                sample.level = leaked as f32;
            }

            sample
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    let max_level = fit.max_level.expect("colour curve fit sets max_level");
    let max_sigma = max_level.sqrt();
    let base_sigma = base_level.sqrt() as f32;
    assert!(
        max_sigma <= 3.5 * base_sigma,
        "max_sigma {max_sigma} was inflated by raw texture leak instead of 3.0x base_sigma {base_sigma}"
    );
}

#[test]
fn textured_coloured_region_does_not_inflate_colour_curve() {
    let mut noise = Noise::new(41);
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let neutral_count = (CELLS * 3) / 4;
    for index in 0..neutral_count {
        let luma = noise.uniform(40.0, 200.0);
        let saturation = noise.uniform(0.0, 0.1);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, FLAT_LEVEL, luma, saturation, hue);
        if index % 3 == 0 {
            let gradient = noise.uniform(20.0, 120.0);
            let detail = noise.uniform(5.0, 30.0);
            let leaked = f64::from(sample.level) + 0.05 * gradient + 0.05 * detail;
            sample.gradient = gradient as f32;
            sample.detail = detail as f32;
            sample.level = leaked as f32;
            sample.lag1 = sample.level;
            sample.lag2 = sample.level;
        }
        samples.push(sample);
    }

    let red_count = CELLS - neutral_count;
    for _ in 0..red_count {
        let luma = noise.uniform(50.0, 120.0);
        let saturation = noise.uniform(0.3, 0.6);
        let hue = noise.uniform(1.3, 1.8);
        let mut sample = chroma_sample(&mut noise, FLAT_LEVEL, luma, saturation, hue);
        let gradient = noise.uniform(20.0, 120.0);
        let detail = noise.uniform(5.0, 30.0);
        let motion = noise.uniform(0.2, 0.8);
        let leaked = f64::from(sample.level) + 0.45 * gradient + 0.35 * detail;
        sample.gradient = gradient as f32;
        sample.detail = detail as f32;
        sample.motion = motion as f32;
        sample.level = leaked as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(80.0, 0.45, 0.0, 0.45);
    assert_near(predicted, FLAT_LEVEL, 0.15, "textured red region");

    let max_level = fit.max_level.expect("colour curve fit sets max_level");
    assert!(
        predicted < max_level,
        "red prediction {predicted} slammed into max_level {max_level}"
    );
}

#[test]
fn extreme_leak_outliers_do_not_corrupt_gamma_or_curve() {
    let mut noise = Noise::new(43);
    let mut samples: Vec<CellSample> = (0..CELLS)
        .map(|index| {
            let mut sample = coloured_sample(&mut noise, |_, _| FLAT_LEVEL);
            if index % 2 == 0 {
                let gradient = noise.uniform(0.0, 64.0);
                let leaked = f64::from(sample.level) + 0.5 * gradient;
                sample.gradient = gradient as f32;
                sample.level = leaked as f32;
                sample.lag1 = sample.level;
                sample.lag2 = sample.level;
            }

            sample
        })
        .collect();

    for _ in 0..400 {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let mut outlier = plain_sample(5_000.0, luma);
        outlier.gradient = 50.0;
        samples.push(outlier);
    }

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_near(predicted, FLAT_LEVEL, 0.10, "extreme leak outliers");
}

#[test]
fn all_textured_scene_remains_finite_and_positive() {
    let mut noise = Noise::new(47);
    let samples: Vec<CellSample> = (0..8_000)
        .map(|_| {
            let mut sample = coloured_sample(&mut noise, |_, _| FLAT_LEVEL);
            let gradient = noise.uniform(10.0, 40.0);
            let detail = noise.uniform(5.0, 20.0);
            let leaked = f64::from(sample.level) + 0.25 * gradient + 0.15 * detail;
            sample.gradient = gradient as f32;
            sample.detail = detail as f32;
            sample.level = leaked as f32;
            sample.lag1 = sample.level;
            sample.lag2 = sample.level;
            sample
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert!(
        predicted.is_finite() && predicted > 0.0,
        "all-textured scene predicted {predicted}"
    );
}

#[test]
fn leaking_textured_colour_cannot_cancel_its_own_gradient_feature() {
    let mut noise = Noise::new(53);
    let base_level = 0.5_f64;
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let neutral_count = (CELLS * 3) / 4;
    for _ in 0..neutral_count {
        let luma = noise.uniform(40.0, 200.0);
        let saturation = noise.uniform(0.0, 0.1);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let grain_in_mean = f64::from(sample.level) / 5.0;
        sample.gradient = (grain_in_mean * 2.0) as f32;
        sample.detail = (grain_in_mean * 0.8) as f32;
        samples.push(sample);
    }

    let red_count = CELLS - neutral_count;
    for _ in 0..red_count {
        let luma = noise.uniform(50.0, 120.0);
        let saturation = noise.uniform(0.3, 0.6);
        let hue = noise.uniform(1.3, 1.8);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let gradient = noise.uniform(1.5, 6.0);
        let detail = noise.uniform(0.5, 2.0);
        let motion = noise.uniform(1.0, 3.0);
        let leaked = f64::from(sample.level) + 2.5 * gradient;
        sample.gradient = gradient as f32;
        sample.detail = detail as f32;
        sample.motion = motion as f32;
        sample.level = leaked as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.gamma[0] > 0.0, "gamma {:?}", fit.gamma);

    let predicted = fit.predict(80.0, 0.45, 0.0, 0.45);
    assert_near(predicted, base_level, 0.2, "leaking textured red region");
}

#[test]
fn temporally_correlated_grain_is_not_subtracted_by_lag_growth() {
    let mut noise = Noise::new(59);
    let base_level = 4.0_f64;
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let calm_count = (CELLS * 8) / 10;
    for _ in 0..calm_count {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let saturation = noise.uniform(0.0, 0.25);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let level = f64::from(sample.level);
        sample.lag1 = (0.55 * level) as f32;
        sample.lag2 = level as f32;
        samples.push(sample);
    }

    for _ in calm_count..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let saturation = noise.uniform(0.0, 0.25);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let grain = f64::from(sample.level);
        let drift = noise.uniform(2.0, 12.0);
        sample.level = (grain + 1.4 * drift) as f32;
        sample.lag1 = (0.55 * grain + 0.25 * drift) as f32;
        sample.lag2 = (grain + 1.25 * drift) as f32;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_near(predicted, base_level, 0.15, "temporally correlated grain");
}

#[test]
fn heavily_textured_scene_shrinks_unsupported_chroma_to_luma_curve() {
    let mut noise = Noise::new(61);
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let flat_neutral_count = (CELLS * 15) / 100;
    for _ in 0..flat_neutral_count {
        let luma = noise.uniform(40.0, 200.0);
        let saturation = noise.uniform(0.0, 0.1);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let sample = chroma_sample(&mut noise, FLAT_LEVEL, luma, saturation, hue);
        samples.push(sample);
    }

    let textured_neutral_count = (CELLS * 65) / 100;
    for _ in 0..textured_neutral_count {
        let luma = noise.uniform(40.0, 200.0);
        let saturation = noise.uniform(0.0, 0.1);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, FLAT_LEVEL, luma, saturation, hue);
        let gradient = noise.uniform(10.0, 80.0);
        let detail = noise.uniform(40.0, 120.0);
        sample.gradient = gradient as f32;
        sample.detail = detail as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let textured_red_count = CELLS - flat_neutral_count - textured_neutral_count;
    for _ in 0..textured_red_count {
        let luma = noise.uniform(50.0, 120.0);
        let saturation = noise.uniform(0.35, 0.65);
        let hue = noise.uniform(1.3, 1.8);
        let mut sample = chroma_sample(&mut noise, FLAT_LEVEL, luma, saturation, hue);
        let gradient = noise.uniform(10.0, 80.0);
        let detail = noise.uniform(40.0, 120.0);
        let motion = noise.uniform(1.5, 3.5);
        let leaked = f64::from(sample.level) + 0.45 * gradient + 0.35 * detail;
        sample.gradient = gradient as f32;
        sample.detail = detail as f32;
        sample.motion = motion as f32;
        sample.level = leaked as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    let predicted = fit.predict(80.0, 0.5, 0.0, 0.5);
    assert_near(predicted, FLAT_LEVEL, 0.15, "heavily textured red region");
}

#[test]
fn confounded_saturated_region_disables_chroma_terms() {
    let mut noise = Noise::new(67);
    let base_level = 4.0_f64;
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let neutral_count = (CELLS * 3) / 4;
    for _ in 0..neutral_count {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let saturation = noise.uniform(0.0, 0.1);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        samples.push(sample);
    }

    let red_count = CELLS - neutral_count;
    for _ in 0..red_count {
        let luma = noise.uniform(40.0, 120.0);
        let saturation = noise.uniform(0.25, 0.55);
        let hue = noise.uniform(1.3, 1.8);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let gradient = noise.uniform(1.0, 4.0);
        let motion = noise.uniform(1.5, 2.5);
        let leaked = f64::from(sample.level) + 0.4 * gradient + 4.0;
        sample.gradient = gradient as f32;
        sample.motion = motion as f32;
        sample.level = leaked as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    assert!(
        !fit.groups.saturation && !fit.groups.hue,
        "expected chroma terms disabled, got {:?}",
        fit.groups
    );

    let predicted = fit.predict(64.0, 0.4, 0.0, 0.4);
    assert_near(predicted, base_level, 0.10, "confounded saturated region");
}

#[test]
fn inflated_raw_level_does_not_spike_textured_luma_knot() {
    let mut noise = Noise::new(71);
    let base_level = 0.1_f64;
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let flat_dark_count = (CELLS * 40) / 100;
    for _ in 0..flat_dark_count {
        let luma = noise.uniform(18.0, 32.0);
        let saturation = noise.uniform(0.0, 0.08);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        samples.push(sample);
    }

    let drifting_dark_count = (CELLS * 45) / 100;
    for _ in 0..drifting_dark_count {
        let luma = noise.uniform(18.0, 36.0);
        let saturation = noise.uniform(0.0, 0.08);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let grain = f64::from(sample.level);
        let growth = noise.uniform(1.0, 3.0);
        let lag1 = grain + 0.25 * growth;
        sample.level = (grain + 1.4 * growth) as f32;
        sample.lag1 = lag1 as f32;
        sample.lag2 = (lag1 + growth) as f32;
        samples.push(sample);
    }

    let textured_mid_count = CELLS - flat_dark_count - drifting_dark_count;
    for _ in 0..textured_mid_count {
        let luma = noise.uniform(42.0, 80.0);
        let saturation = noise.uniform(0.25, 0.55);
        let hue = noise.uniform(1.3, 1.8);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let gradient = noise.uniform(2.0, 12.0);
        let detail = noise.uniform(1.0, 6.0);
        let leaked = f64::from(sample.level) + 0.6 * gradient + 0.4 * detail + 1.5;
        sample.gradient = gradient as f32;
        sample.detail = detail as f32;
        sample.level = leaked as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    let dark = fit.predict(24.0, 0.0, 0.0, 0.0);
    let mid_red = fit.predict(64.0, 0.4, 0.0, 0.4);
    assert_near(dark, base_level, 0.25, "dark flat neutral region");
    assert!(
        f64::from(mid_red) < base_level * 2.5,
        "luma knot 64 spiked to {mid_red} (base {base_level}), fit {fit:?}"
    );
}

#[test]
fn dark_shadow_scene_keeps_mild_shading_weight_while_suppressing_edges() {
    let mut noise = Noise::new(73);
    let shadow_level = 0.0625_f64;
    let wall_level = 0.25_f64;
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let shadow_count = (CELLS * 55) / 100;
    for index in 0..shadow_count {
        let luma = noise.uniform(20.0, 36.0);
        let saturation = noise.uniform(0.0, 0.08);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, shadow_level, luma, saturation, hue);
        if index % 4 == 0 {
            sample.gradient = 2.0;
        }
        samples.push(sample);
    }

    let wall_count = (CELLS * 30) / 100;
    for _ in 0..wall_count {
        let luma = noise.uniform(112.0, 144.0);
        let saturation = noise.uniform(0.0, 0.08);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, wall_level, luma, saturation, hue);
        sample.gradient = 1.0;
        samples.push(sample);
    }

    let edge_count = CELLS - shadow_count - wall_count;
    for _ in 0..edge_count {
        let luma = noise.uniform(176.0, 208.0);
        let saturation = noise.uniform(0.0, 0.08);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, wall_level, luma, saturation, hue);
        let gradient = 20.0_f64;
        let detail = 20.0_f64;
        let leaked = f64::from(sample.level) + 0.01 * gradient + 0.2 * detail + 3.0;
        sample.gradient = gradient as f32;
        sample.detail = detail as f32;
        sample.level = leaked as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    let shadow = fit.predict(28.0, 0.0, 0.0, 0.0);
    let wall = fit.predict(128.0, 0.0, 0.0, 0.0);
    let edge = fit.predict(192.0, 0.0, 0.0, 0.0);

    assert_near(shadow, shadow_level, 0.25, "dark shadow region");
    assert_near(wall, wall_level, 0.25, "smooth wall with mild shading");
    assert!(
        f64::from(edge) < wall_level * 2.5,
        "textured edge region spiked luma knot 192 to {edge} (wall {wall_level}), fit {fit:?}"
    );
}

#[test]
fn static_textured_midtones_with_clean_highlights_preserve_grain() {
    let mut noise = Noise::new(79);
    let highlight_level = 1.0_f64;
    let midtone_level = 12.0_f64;
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let highlight_count = (CELLS * 30) / 100;
    for _ in 0..highlight_count {
        let luma = noise.uniform(192.0, 232.0);
        let saturation = noise.uniform(0.0, 0.08);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let sample = chroma_sample(&mut noise, highlight_level, luma, saturation, hue);
        samples.push(sample);
    }

    let midtone_count = CELLS - highlight_count;
    for _ in 0..midtone_count {
        let luma = noise.uniform(112.0, 144.0);
        let saturation = noise.uniform(0.0, 0.25);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let mut sample = chroma_sample(&mut noise, midtone_level, luma, saturation, hue);
        sample.gradient = noise.uniform(40.0, 200.0) as f32;
        sample.detail = noise.uniform(40.0, 200.0) as f32;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    let midtone = fit.predict(128.0, 0.0, 0.0, 0.0);
    let highlight = fit.predict(212.0, 0.0, 0.0, 0.0);

    assert_near(midtone, midtone_level, 0.15, "static textured midtones");
    assert_near(highlight, highlight_level, 0.15, "clean flat highlights");
}

#[test]
fn spatially_varying_temporally_correlated_grain_is_not_subtracted() {
    let mut noise = Noise::new(83);
    let rho = 0.45_f64;
    let lag1_scale = 1.0 - rho;
    let lag2_scale = 1.0 - rho * rho;
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let mut sample = coloured_sample(&mut noise, |luma, _| curve_log_level(luma).exp());
            let level = f64::from(sample.level);
            let ratio_wobble = noise.uniform(0.92, 1.08);
            sample.lag1 = (lag1_scale * level) as f32;
            sample.lag2 = (lag2_scale * level * ratio_wobble) as f32;
            sample
        })
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.gamma[3] < 0.05, "gamma {:?}", fit.gamma);

    for luma in [64.0, 128.0, 192.0] {
        let predicted = fit.predict(luma as f32, 0.0, 0.0, 0.0);
        let expected = curve_log_level(luma).exp();
        let context = format!("correlated luma {luma}");
        assert_near(predicted, expected, 0.10, &context);
    }
}

#[test]
fn leaking_textured_region_suppresses_luma_and_chroma_overshoot() {
    let mut noise = Noise::new(89);
    let base_level = 0.25_f64;
    let mut samples: Vec<CellSample> = Vec::with_capacity(CELLS);

    let neutral_count = (CELLS * 75) / 100;
    for index in 0..neutral_count {
        let luma = if index % 2 == 0 {
            noise.uniform(22.0, 40.0)
        } else {
            noise.uniform(112.0, 212.0)
        };
        let saturation = noise.uniform(0.0, 0.08);
        let hue = noise.uniform(0.0, std::f64::consts::TAU);
        let sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        samples.push(sample);
    }

    let textured_count = CELLS - neutral_count;
    for _ in 0..textured_count {
        let luma = noise.uniform(48.0, 80.0);
        let saturation = noise.uniform(0.30, 0.60);
        let hue = noise.uniform(1.3, 1.8);
        let mut sample = chroma_sample(&mut noise, base_level, luma, saturation, hue);
        let gradient = noise.uniform(8.0, 32.0);
        let detail = noise.uniform(8.0, 32.0);
        let leaked = f64::from(sample.level) + 0.45 * gradient + 0.55 * detail + 2.0;
        sample.gradient = gradient as f32;
        sample.detail = detail as f32;
        sample.level = leaked as f32;
        sample.lag1 = sample.level;
        sample.lag2 = sample.level;
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    assert!(
        fit.gamma[0] > 0.3 && fit.gamma[1] > 0.3,
        "expected strong spatial leak gamma, got {:?}",
        fit.gamma
    );
    assert!(
        !fit.groups.saturation && !fit.groups.hue,
        "expected chroma terms disabled, got {:?}",
        fit.groups
    );

    let luma_mid = fit.predict(64.0, 0.0, 0.0, 0.0);
    let chroma_mid = fit.predict(64.0, 0.5, 0.0, 0.5);
    assert_near(luma_mid, base_level, 0.20, "leaking textured luma knot");
    assert_near(chroma_mid, base_level, 0.20, "leaking textured saturated chroma");
}
