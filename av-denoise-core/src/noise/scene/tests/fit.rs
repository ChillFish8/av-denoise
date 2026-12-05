use super::samples::{LIMITS, Noise, plain_sample};
use crate::noise::scene::fit::{CellSample, ColourGroups, SCENE_MIN_CELLS, fit_scene};

/// The cells of a well-filled synthetic window.
const CELLS: usize = 20_000;

/// The spread of the log level noise.
const LOG_NOISE: f64 = 0.1;

/// How far a prediction may sit from the true level, relative to it.
const TOLERANCE: f64 = 0.03;

/// The luma range of synthetic cells, inside [LIMITS] with room for their spread.
const LUMA_RANGE: (f64, f64) = (22.0, 228.0);

/// The grain level of the flat synthetic scenes, in 8-bit codes squared.
const FLAT_LEVEL: f64 = 16.0;

const KNOTS: [f64; 5] = [0.0, 64.0, 128.0, 192.0, 255.0];

fn assert_near(predicted: f32, expected: f64, context: &str) {
    let relative = (f64::from(predicted) - expected).abs() / expected;
    assert!(
        relative < TOLERANCE,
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

    for knot in KNOTS {
        let predicted = fit.predict(knot as f32, 0.0, 0.0, 0.0);
        let expected = curve_log_level(knot).exp();
        let context = format!("knot {knot}");
        assert_near(predicted, expected, &context);
    }
}

#[test]
fn recovers_a_saturation_curve() {
    let mut noise = Noise::new(12);
    let level = |_: f64, sample: &CellSample| 10.0 * f64::from(sample.saturation).exp();
    let samples: Vec<CellSample> = (0..CELLS).map(|_| coloured_sample(&mut noise, level)).collect();

    let fit = fit_scene(&samples, LIMITS);
    assert!(fit.groups.saturation, "groups {:?}", fit.groups);

    for saturation in [0.0f32, 0.3, 0.6] {
        let predicted = fit.predict(128.0, saturation, saturation, 0.0);
        let expected = 10.0 * f64::from(saturation).exp();
        let context = format!("saturation {saturation}");
        assert_near(predicted, expected, &context);
    }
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
        assert_near(predicted, FLAT_LEVEL, &context);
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
        assert_near(predicted, FLAT_LEVEL, &context);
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
    assert_near(predicted, FLAT_LEVEL, "infinite level");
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
    assert_near(predicted, FLAT_LEVEL, "flat");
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
    assert_near(predicted, FLAT_LEVEL, "clipped luma");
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
