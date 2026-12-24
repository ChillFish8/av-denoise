use super::{
    CELLS,
    EDGE_TOLERANCE,
    FALLBACK_TOLERANCE,
    FLAT_LEVEL,
    LOG_NOISE,
    SATURATION_EDGE_TOLERANCE,
    SATURATION_TOLERANCE,
    TOLERANCE,
    assert_near,
    coloured_sample,
    curve_log_level,
};
use crate::noise::scene::fit::{CellSample, ColourGroups, SCENE_MIN_CELLS, fit_scene};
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
        assert_near(predicted, expected, TOLERANCE, &context);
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
    assert_eq!(fit.flat_level, None);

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
    let mut samples: Vec<CellSample> = (0..SCENE_MIN_CELLS - 1)
        .map(|index| plain_sample(levels[index % 3], 128.0))
        .collect();
    samples.push(plain_sample(f64::NAN, 128.0));

    let fit = fit_scene(&samples, LIMITS);
    assert_eq!(fit.flat_level, Some(9.0));

    let predicted = fit.predict(30.0, 0.5, 0.5, 0.0);
    assert_eq!(predicted, 9.0);
}

#[test]
fn fully_clipped_window_is_flat_at_its_median_level() {
    let samples: Vec<CellSample> = (0..SCENE_MIN_CELLS * 2)
        .map(|_| plain_sample(0.5, 16.0))
        .collect();

    let fit = fit_scene(&samples, LIMITS);
    assert_eq!(fit.flat_level, Some(0.5));
}

#[test]
fn empty_window_reads_zero() {
    let fit = fit_scene(&[], LIMITS);
    assert_eq!(fit.flat_level, Some(0.0));

    let predicted = fit.predict(128.0, 0.0, 0.0, 0.0);
    assert_eq!(predicted, 0.0);

    let unread = [plain_sample(f64::NAN, 128.0)];
    let fit = fit_scene(&unread, LIMITS);
    assert_eq!(fit.flat_level, Some(0.0));
}

#[test]
fn full_range_boundary_slope_is_preserved() {
    let full_limits = (1.16_f32, 253.84_f32);
    let mut noise = Noise::new(102);
    let samples: Vec<CellSample> = (0..CELLS)
        .map(|_| {
            let luma = noise.uniform(4.0, 251.0);
            let mut sample = plain_sample(1.0, luma);
            sample.luma_min = (luma - 1.5) as f32;
            sample.luma_max = (luma + 1.5) as f32;
            let wobble = (LOG_NOISE * noise.gaussian()).exp();
            sample.level = (curve_log_level(luma).exp() * wobble) as f32;
            sample.lag1 = sample.level;
            sample.lag2 = sample.level;
            sample
        })
        .collect();

    let fit = fit_scene(&samples, full_limits);
    for luma in [16.0, 64.0, 128.0, 192.0, 240.0] {
        let predicted = fit.predict(luma as f32, 0.0, 0.0, 0.0);
        let expected = curve_log_level(luma).exp();
        let context = format!("full-range luma {luma}");
        assert_near(predicted, expected, 0.05, &context);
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
            sample.lag1 = sample.level;
            sample.lag2 = sample.level;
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
