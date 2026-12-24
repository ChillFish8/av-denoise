use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LEVEL, LUMA, LUMA_MAX, LUMA_MIN};
use crate::noise::scene::fit::{CellSample, ColourGroups, fit_scene};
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
use crate::noise::scene::tests::samples::{LIMITS, plain_sample};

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
