use super::samples::{LIMITS, Noise, plain_sample};
use crate::noise::scene::fit::{CellSample, ColourGroups, SCENE_MIN_CELLS, fit_scene};

/// The cells of a well-filled synthetic window.
const CELLS: usize = 20_000;

/// The spread of the log level noise.
const LOG_NOISE: f64 = 0.1;

/// How far a prediction may sit from the true level, relative to it.
const TOLERANCE: f64 = 0.03;

/// How far a prediction near the edge of the cells' luma range may sit from the true level, relative to it.
const EDGE_TOLERANCE: f64 = 0.1;

/// How far a saturation curve prediction may sit from the true level, relative to it.
///
/// The prior's saturated pseudo-cells bend the curve a little inside the cells' saturations.
const SATURATION_TOLERANCE: f64 = 0.06;

/// How far a saturation curve prediction at the cells' highest saturation may sit from the true level.
///
/// Few cells reach it, so the saturated pseudo-cells pull it further.
const SATURATION_EDGE_TOLERANCE: f64 = 0.15;

/// How far a colour without calm support may sit from the level it falls back to, relative to it.
const FALLBACK_TOLERANCE: f64 = 0.25;

/// How far a colour with plenty of calm cells may sit from their level, relative to it.
const SUPPORTED_TOLERANCE: f64 = 0.1;

/// The luma range of synthetic cells, inside [LIMITS] with room for their spread.
const LUMA_RANGE: (f64, f64) = (22.0, 228.0);

/// The grain level of the flat synthetic scenes, in 8-bit codes squared.
const FLAT_LEVEL: f64 = 16.0;

const KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

fn assert_near(predicted: f32, expected: f64, tolerance: f64, context: &str) {
    let relative = (f64::from(predicted) - expected).abs() / expected;
    assert!(
        relative < tolerance,
        "{context}: predicted {predicted}, expected {expected}"
    );
}

/// The log level of the known luma curve, linear between its knots.
fn curve_log_level(luma: f64) -> f64 {
    let levels = [6.0f64, 10.0, 16.0, 12.0, 8.0];
    let segment = ((luma / 64.0).floor() as usize).min(3);
    let left = KNOTS[segment];
    let right = KNOTS[segment + 1];
    let blend = (luma - left) / (right - left);
    let left_log = levels[segment].ln();
    let right_log = levels[segment + 1].ln();

    left_log + (right_log - left_log) * blend
}

/// A cell of random luma and chroma reading `level` times log noise.
fn coloured_sample(noise: &mut Noise, level: impl Fn(f64, &CellSample) -> f64) -> CellSample {
    let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
    let cb = noise.uniform(80.0, 176.0) as f32;
    let cr = noise.uniform(80.0, 176.0) as f32;

    let mut sample = plain_sample(1.0, luma);
    sample.set_chroma(cb, cr);

    let wobble = (LOG_NOISE * noise.gaussian()).exp();
    let true_level = level(luma, &sample);
    sample.level = (true_level * wobble) as f32;
    sample.lag1 = sample.level;
    sample.lag2 = sample.level;

    sample
}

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

/// The highest saturation of the low-saturation synthetic scenes.
const LOW_SATURATION: f64 = 0.3;

/// A cell at `luma` with `saturation` at `hue`, reading `level` times log noise, with no leak.
fn chroma_sample(noise: &mut Noise, level: f64, luma: f64, saturation: f64, hue: f64) -> CellSample {
    let distance = 112.0 * saturation;
    let cb = 128.0 + distance * hue.cos();
    let cr = 128.0 + distance * hue.sin();
    let wobble = (LOG_NOISE * noise.gaussian()).exp();

    let mut sample = plain_sample(level * wobble, luma);
    sample.set_chroma(cb as f32, cr as f32);

    sample
}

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

/// A grey cell at a luma between `low` and `high` reading `level` times log noise, with no leak.
fn calm_sample(noise: &mut Noise, level: f64, low: f64, high: f64) -> CellSample {
    let luma = noise.uniform(low, high);
    let wobble = (LOG_NOISE * noise.gaussian()).exp();

    plain_sample(level * wobble, luma)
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
fn set_chroma_matches_trig_reference() {
    let mut neutral = plain_sample(1.0, 128.0);
    neutral.set_chroma(128.0, 128.0);
    assert_eq!(neutral.saturation, 0.0);
    assert_eq!(neutral.hue_cos, 0.0);
    assert_eq!(neutral.hue_sin, 0.0);

    for cb_step in 0..=32 {
        for cr_step in 0..=32 {
            let cb = (cb_step as f32) * (255.0 / 32.0);
            let cr = (cr_step as f32) * (255.0 / 32.0);
            let blue = cb - 128.0;
            let red = cr - 128.0;
            let distance = blue.hypot(red);
            let expected_sat = (distance / 112.0).clamp(0.0, 1.0);
            let hue = red.atan2(blue);
            let expected_cos = expected_sat * hue.cos();
            let expected_sin = expected_sat * hue.sin();

            let mut sample = plain_sample(1.0, 128.0);
            sample.set_chroma(cb, cr);

            assert!(
                (sample.saturation - expected_sat).abs() <= 1.0e-6,
                "cb={cb} cr={cr}: sat {} vs {expected_sat}",
                sample.saturation
            );
            assert!(
                (sample.hue_cos - expected_cos).abs() <= 1.0e-6,
                "cb={cb} cr={cr}: cos {} vs {expected_cos}",
                sample.hue_cos
            );
            assert!(
                (sample.hue_sin - expected_sin).abs() <= 1.0e-6,
                "cb={cb} cr={cr}: sin {} vs {expected_sin}",
                sample.hue_sin
            );
        }
    }
}
