use super::samples::{LIMITS, Noise, plain_sample};
use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LEVEL, LUMA, LUMA_MAX, LUMA_MIN};
use crate::noise::scene::fit::{
    CellSample,
    ColourGroups,
    MAX_LEVEL,
    MAX_SIGMA_CODES,
    SCENE_MIN_CELLS,
    fit_scene,
};
use crate::noise::scene::fit_math::{
    f32_from_total_key,
    f32_total_key,
    f64_from_total_key,
    f64_total_key,
    fast_exp_f32,
    fast_ln_f32,
    quantile_in_place,
    quantile_u64_in_place,
};
use crate::noise::scene::map::{frame_sigma, predicted_deviation};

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
const SATURATION_EDGE_TOLERANCE: f64 = 0.18;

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

fn hashed_unit(index: u64, stream: u64) -> f64 {
    let mut mixed = index
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(stream.wrapping_mul(0xD1B5_4A32_D192_ED03));
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^= mixed >> 31;

    let bits = mixed >> 11;
    (bits as f64 + 0.5) / (1u64 << 53) as f64
}

fn bench_synthetic_sample(index: u64) -> CellSample {
    let luma = 22.0 + 206.0 * hashed_unit(index, 0);
    let blue = 96.0 * hashed_unit(index, 1) - 48.0;
    let red = 96.0 * hashed_unit(index, 2) - 48.0;
    let saturation = (blue.hypot(red) / 112.0).min(1.0);
    let hue = red.atan2(blue);

    let radius_unit = hashed_unit(index, 3);
    let angle_unit = hashed_unit(index, 4);
    let radius = (-2.0 * radius_unit.ln()).sqrt();
    let angle = std::f64::consts::TAU * angle_unit;
    let wobble = 0.1 * radius * angle.cos();

    let luma_curve = 0.4 * (std::f64::consts::PI * luma / 255.0).sin();
    let grain = (2.3 + luma_curve + 0.8 * saturation + wobble).exp();

    let leaks = index.is_multiple_of(3);
    let gradient = if leaks { 64.0 * hashed_unit(index, 5) } else { 0.0 };
    let level = grain + 0.5 * gradient;
    let speed = hashed_unit(index, 6);
    let motion = if leaks { 4.0 + 8.0 * speed } else { 2.0 * speed };

    CellSample {
        level: level as f32,
        gradient: gradient as f32,
        detail: 0.0,
        motion: motion as f32,
        lag1: level as f32,
        lag2: level as f32,
        luma: luma as f32,
        luma_min: (luma - 2.0) as f32,
        luma_max: (luma + 2.0) as f32,
        saturation: saturation as f32,
        hue_cos: (saturation * hue.cos()) as f32,
        hue_sin: (saturation * hue.sin()) as f32,
    }
}

#[test]
fn benchmark_window_parity_and_determinism() {
    let samples: Vec<CellSample> = (0..69_632u64).map(bench_synthetic_sample).collect();
    let first = fit_scene(&samples, LIMITS);
    let second = fit_scene(&samples, LIMITS);
    assert_eq!(first, second);

    assert_eq!(
        first.groups,
        ColourGroups {
            luma: true,
            saturation: true,
            hue: false,
        }
    );

    let probes: [(f32, f32, f32, f32, f64); 8] = [
        (32.0, 0.0, 0.0, 0.0, 12.373_705_86),
        (64.0, 0.25, 0.25, 0.0, 16.434_495_93),
        (128.0, 0.0, 0.0, 0.0, 16.062_223_43),
        (128.0, 0.5, 0.3, 0.4, 22.423_788_07),
        (192.0, 0.4, -0.4, 0.0, 18.073_513_03),
        (224.0, 0.1, 0.0, -0.1, 13.258_546_83),
        (0.0, 0.0, 0.0, 0.0, 11.007_656_10),
        (255.0, 1.0, 0.0, 1.0, 11.614_002_23),
    ];

    for (luma, sat, hc, hs, expected) in probes {
        let predicted = first.predict(luma, sat, hc, hs);
        let relative = (f64::from(predicted) - expected).abs() / expected;
        assert!(
            relative <= 1.0e-4,
            "probe ({luma}, {sat}, {hc}, {hs}): predicted {predicted}, expected {expected}, rel {relative}"
        );
    }

    let fields = FIELDS as usize;
    let mut readings = vec![0.0f32; 2048 * fields];
    for (idx, chunk) in readings.chunks_exact_mut(fields).enumerate() {
        let sample = &samples[idx];
        chunk[LEVEL as usize] = sample.level;
        chunk[LUMA as usize] = sample.luma;
        chunk[LUMA_MIN as usize] = sample.luma_min;
        chunk[LUMA_MAX as usize] = sample.luma_max;
        chunk[CB as usize] = 128.0 + 112.0 * sample.hue_cos;
        chunk[CR as usize] = 128.0 + 112.0 * sample.hue_sin;
    }

    let got_sigma = frame_sigma(&first, &readings, LIMITS);
    let mut expected_devs: Vec<f32> = readings
        .chunks_exact(fields)
        .filter(|reading| {
            let level = reading[LEVEL as usize];
            let inside = reading[LUMA_MIN as usize] > LIMITS.0 && reading[LUMA_MAX as usize] < LIMITS.1;
            level.is_finite() && level > 0.0 && inside
        })
        .map(|reading| predicted_deviation(&first, reading))
        .collect();
    expected_devs.sort_unstable_by(f32::total_cmp);
    let mid = expected_devs.len() / 2;
    let expected_median = if expected_devs.len() % 2 == 1 {
        expected_devs[mid]
    } else {
        (expected_devs[mid - 1] + expected_devs[mid]) * 0.5
    };
    let expected_sigma = expected_median / 255.0;
    assert!(
        (got_sigma - expected_sigma).abs() <= 1.0e-6,
        "frame_sigma {got_sigma} vs expected {expected_sigma}"
    );
}

#[test]
fn total_order_key_matches_total_cmp_for_all_edge_cases() {
    let values_f64 = [
        -f64::NAN,
        f64::NEG_INFINITY,
        -1.0e30,
        -12.5,
        -1.0e-30,
        -0.0,
        0.0,
        1.0e-30,
        12.5,
        1.0e30,
        f64::INFINITY,
        f64::NAN,
    ];

    for &left in &values_f64 {
        let roundtrip = f64_from_total_key(f64_total_key(left));
        assert_eq!(roundtrip.to_bits(), left.to_bits());

        for &right in &values_f64 {
            let key_order = f64_total_key(left).cmp(&f64_total_key(right));
            assert_eq!(key_order, left.total_cmp(&right), "f64 {left} vs {right}");
        }
    }

    let values_f32 = [
        -f32::NAN,
        f32::NEG_INFINITY,
        -1.0e20,
        -4.25,
        -1.0e-20,
        -0.0,
        0.0,
        1.0e-20,
        4.25,
        1.0e20,
        f32::INFINITY,
        f32::NAN,
    ];

    for &left in &values_f32 {
        let roundtrip = f32_from_total_key(f32_total_key(left));
        assert_eq!(roundtrip.to_bits(), left.to_bits());

        for &right in &values_f32 {
            let key_order = f32_total_key(left).cmp(&f32_total_key(right));
            assert_eq!(key_order, left.total_cmp(&right), "f32 {left} vs {right}");
        }
    }

    let signed_growth = [-25.0, -4.5, -0.5, -0.0, 0.0, 1.25, 9.0, 18.0];
    let mut keys: Vec<u64> = signed_growth.iter().copied().map(f64_total_key).collect();
    let mut floats = signed_growth.to_vec();
    let got_key = quantile_u64_in_place(&mut keys, 0.5);
    let got_ref = quantile_in_place(&mut floats, 0.5);
    assert_eq!(got_key.to_bits(), got_ref.to_bits());
}

#[test]
fn fast_f32_ln_and_exp_match_std() {
    for step in -200..=200 {
        let exponent = step as f32 * 0.07;
        let value = exponent.exp();
        let approx_ln = fast_ln_f32(value);
        let exact_ln = value.ln();
        let ln_err = (approx_ln - exact_ln).abs();
        let ln_tol = 1.0e-6 * exact_ln.abs().max(1.0);
        assert!(
            ln_err <= ln_tol,
            "fast_ln_f32({value}): got {approx_ln}, exact {exact_ln}, err {ln_err}"
        );

        let approx_exp = fast_exp_f32(exponent);
        let exact_exp = exponent.exp();
        let exp_rel = (approx_exp - exact_exp).abs() / exact_exp;
        assert!(
            exp_rel <= 1.0e-6,
            "fast_exp_f32({exponent}): got {approx_exp}, exact {exact_exp}, rel {exp_rel}"
        );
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

    let marginal_sigmas = fit.luma_curve_sigmas().map(|s| f64::from(s) * 255.0);
    for (knot, sigma) in marginal_sigmas.iter().enumerate() {
        assert!(
            *sigma > 1.35 && *sigma <= 2.20,
            "knot {knot} marginalized luma sigma must reflect population average (~1.6-2.0), not neutral slice 1.0; got {sigma:.4} (full={marginal_sigmas:?})"
        );
    }
}

#[test]
fn luma_curve_sigmas_matches_predict_bit_for_bit_without_chroma_terms() {
    // 1. Luma-only curve fit (luma = true, saturation = false, hue = false).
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

    // 2. Flat fit (luma = false, saturation = false, hue = false).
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

#[test]
fn stage1_over_subtraction_does_not_explode_corrected_level_from_zero_leak_jump_cells() {
    let mut noise = Noise::new(106);
    let base_level = 0.5_f64;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        let mut sample = plain_sample(base_level * wobble, luma);

        if index % 100 < 60 {
            // 60% calm cells with true level ~ 0.5 and mild excess lag2 so Stage 1 gamma[3] ~ 2.5
            // over-subtracts leak >= value on >50% of calm cells, collapsing unfloored stage1_flat.
            sample.lag1 = 0.4;
            sample.lag2 = 1.35;
        } else if index % 100 < 99 {
            // 39% drifting cells that drive Stage 1 gamma[3] ~ 2.5.
            let growth = noise.uniform(1.0, 6.0);
            sample.lag1 = 0.4;
            sample.lag2 = (0.96 + growth) as f32;
            sample.level = (base_level * wobble + 2.5 * growth) as f32;
        } else {
            // 1% uncompensated 2s animation jump cells with leak == 0.0 exactly.
            let jump = noise.uniform(30.0, 50.0);
            sample.level = jump as f32;
            sample.lag1 = jump as f32;
            sample.lag2 = jump as f32;
        }
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    for luma in [64.0_f32, 128.0, 192.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        assert!(
            predicted.is_finite()
                && f64::from(predicted) > 0.05 * base_level
                && f64::from(predicted) < 3.0 * base_level,
            "luma {luma}: Stage 1 over-subtraction must keep prediction near base_level \
             (predicted={predicted:.6}, base_level={base_level}, gamma={:?})",
            fit.gamma
        );
    }
}

#[test]
fn high_grain_stage1_over_subtraction_does_not_explode_from_zero_leak_jump_cells() {
    let mut noise = Noise::new(107);
    let scale = FLAT_LEVEL / 0.5;
    let base_level = FLAT_LEVEL;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        let mut sample = plain_sample(base_level * wobble, luma);

        if index % 100 < 60 {
            sample.lag1 = (0.4 * scale) as f32;
            sample.lag2 = (1.35 * scale) as f32;
        } else if index % 100 < 99 {
            let growth = noise.uniform(1.0, 6.0) * scale;
            sample.lag1 = (0.4 * scale) as f32;
            sample.lag2 = (0.96 * scale + growth) as f32;
            sample.level = (base_level * wobble + 2.5 * growth) as f32;
        } else {
            let jump = noise.uniform(30.0, 50.0) * scale;
            sample.level = jump as f32;
            sample.lag1 = jump as f32;
            sample.lag2 = jump as f32;
        }
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    for luma in [64.0_f32, 128.0, 192.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        assert!(
            predicted.is_finite()
                && f64::from(predicted) > 0.05 * base_level
                && f64::from(predicted) < 3.0 * base_level,
            "luma {luma}: high-grain Stage 1 over-subtraction must stay near base_level \
             (predicted={predicted:.4}, base_level={base_level}, gamma={:?})",
            fit.gamma
        );
    }
}

#[test]
fn luma_varying_scene_with_textured_highlight_leak_preserves_low_grain_highlight() {
    let mut noise = Noise::new(108);
    let midtone_level = 12.0_f64;
    let highlight_level = 1.0_f64;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        if index % 10 < 7 {
            // 70% dark-to-midtone cells anchoring stage1_flat ~ 12.0 across k64..k128; 2/7 have
            // linear gradient leak so gamma[0] ~ 0.5 while the calm median stays cleanly at 12.0.
            let luma = noise.uniform(48.0, 128.0);
            let wobble = (LOG_NOISE * noise.gaussian()).exp();
            let mut sample = plain_sample(midtone_level * wobble, luma);
            if index % 10 < 2 {
                let gradient = noise.uniform(20.0, 60.0);
                sample.gradient = gradient as f32;
                sample.level = (midtone_level * wobble + 0.5 * gradient) as f32;
                sample.lag1 = sample.level;
                sample.lag2 = sample.level;
            }
            samples.push(sample);
        } else {
            // 30% low-grain highlight cells near k192 (true level = 1.0); 1/3 carry textured
            // highlight leak with residual bias so down-weighting by local grain (1.0) rather
            // than scene median (12.0) keeps k192 near 1.0.
            let luma = noise.uniform(192.0, 224.0);
            let wobble = (LOG_NOISE * noise.gaussian()).exp();
            let mut sample = plain_sample(highlight_level * wobble, luma);
            if index % 10 == 9 {
                let gradient = noise.uniform(10.0, 14.0);
                sample.gradient = gradient as f32;
                sample.level = (highlight_level * wobble + 0.5 * gradient + 3.0) as f32;
                sample.lag1 = sample.level;
                sample.lag2 = sample.level;
            }
            samples.push(sample);
        }
    }

    let fit = fit_scene(&samples, LIMITS);
    let midtone = fit.predict(128.0, 0.0, 0.0, 0.0);
    let highlight = fit.predict(192.0, 0.0, 0.0, 0.0);
    assert_near(
        midtone,
        midtone_level,
        0.10,
        &format!("midtone 128 (gamma={:?})", fit.gamma),
    );
    assert_near(
        highlight,
        highlight_level,
        0.20,
        &format!("low-grain highlight 192 (gamma={:?})", fit.gamma),
    );
}

#[test]
fn near_collapse_stage1_over_subtraction_does_not_explode_from_zero_leak_jump_cells() {
    let mut noise = Noise::new(109);
    let base_level = 0.5_f64;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        let mut sample = plain_sample(base_level * wobble, luma);

        if index % 100 < 60 {
            // 60% calm cells tuned so ~45-49% over-subtract while raw_stage1_flat lands near
            // ~0.005 (above 10 * LEVEL_FLOOR, yet tiny enough for 1% zero-leak jump cells to
            // hijack the median without the over-subtracted weight check).
            sample.lag1 = 0.4;
            sample.lag2 = 1.158;
        } else if index % 100 < 99 {
            let growth = noise.uniform(1.0, 6.0);
            sample.lag1 = 0.4;
            sample.lag2 = (0.96 + growth) as f32;
            sample.level = (base_level * wobble + 2.5 * growth) as f32;
        } else {
            let jump = noise.uniform(30.0, 50.0);
            sample.level = jump as f32;
            sample.lag1 = jump as f32;
            sample.lag2 = jump as f32;
        }
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    for luma in [64.0_f32, 128.0, 192.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        assert!(
            predicted.is_finite()
                && f64::from(predicted) > 0.05 * base_level
                && f64::from(predicted) < 3.0 * base_level,
            "luma {luma}: near-collapse Stage 1 over-subtraction must stay near base_level \
             (predicted={predicted:.6}, base_level={base_level}, gamma={:?})",
            fit.gamma
        );
    }
}
