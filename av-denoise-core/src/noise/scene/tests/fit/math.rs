use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LEVEL, LUMA, LUMA_MAX, LUMA_MIN};
use crate::noise::scene::fit::{CellSample, ColourGroups, fit_scene};
use crate::noise::scene::fit_math::{
    BIC_TUKEY_CUTOFF,
    IrlsMode,
    f32_from_total_key,
    f32_total_key,
    f64_from_total_key,
    f64_total_key,
    quantile_in_place,
    quantile_u64_in_place,
    robust_rss,
    solve_dense_ridge,
    solve_irls_ridge,
    tukey_biweight_rho,
    weighted_median,
};
use crate::noise::scene::map::{fitted_cell, frame_sigma, frame_sigma_from_triplets, predicted_deviation};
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
        spatial_mid: level as f32,
        spatial_fine: level as f32,
        motion: motion as f32,
        conf_mean: 1.0,
        luma: luma as f32,
        luma_min: (luma - 2.0) as f32,
        luma_max: (luma + 2.0) as f32,
        looks: 5.0,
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

    let probes: [(f32, f32, f32, f32); 6] = [
        (32.0, 0.0, 0.0, 0.0),
        (64.0, 0.25, 0.25, 0.0),
        (128.0, 0.0, 0.0, 0.0),
        (128.0, 0.5, 0.3, 0.4),
        (192.0, 0.4, -0.4, 0.0),
        (224.0, 0.1, 0.0, -0.1),
    ];

    for (luma, sat, hc, hs) in probes {
        let luma_curve = 0.4 * (std::f64::consts::PI * f64::from(luma) / 255.0).sin();
        let expected = (2.3 + luma_curve + 0.8 * f64::from(sat)).exp();
        let predicted = first.predict(luma, sat, hc, hs);
        let relative = (f64::from(predicted) - expected).abs() / expected;
        assert!(
            relative <= 0.15,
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
fn weighted_median_handles_odd_even_ties_and_skewed_weights() {
    assert_eq!(weighted_median(&mut []), 0.0);

    let mut single = [(3.5, 2.0)];
    assert_eq!(weighted_median(&mut single), 3.5);

    let mut odd = [(10.0, 1.0), (2.0, 1.0), (6.0, 1.0)];
    assert_eq!(weighted_median(&mut odd), 6.0);

    let mut even = [(8.0, 1.0), (2.0, 1.0), (6.0, 1.0), (4.0, 1.0)];
    assert_eq!(weighted_median(&mut even), 5.0);

    let mut ties = [(5.0, 1.0), (5.0, 1.0), (5.0, 1.0), (1.0, 1.0)];
    assert_eq!(weighted_median(&mut ties), 5.0);

    let mut skewed = [(1.0, 1.0), (2.0, 1.0), (100.0, 10.0)];
    assert_eq!(weighted_median(&mut skewed), 100.0);
}

#[test]
fn tukey_biweight_rho_matches_quadratic_near_zero_and_saturates() {
    let cutoff = BIC_TUKEY_CUTOFF;
    assert_eq!(tukey_biweight_rho(0.0, cutoff), 0.0);

    let small = tukey_biweight_rho(0.01, cutoff);
    assert!(
        (small - 1.0e-4).abs() < 1.0e-6,
        "rho(0.01) = {small} should match 1e-4 near zero"
    );

    let pos = tukey_biweight_rho(0.35, cutoff);
    let neg = tukey_biweight_rho(-0.35, cutoff);
    assert_eq!(pos.to_bits(), neg.to_bits());

    let sat_limit = (cutoff * cutoff) / 3.0;
    assert_eq!(tukey_biweight_rho(cutoff, cutoff), sat_limit);
    assert_eq!(tukey_biweight_rho(-cutoff, cutoff), sat_limit);
    assert_eq!(tukey_biweight_rho(5.0, cutoff), sat_limit);
    assert_eq!(tukey_biweight_rho(-6.91, cutoff), sat_limit);
}

#[test]
fn solve_irls_ridge_rejects_gross_outliers_while_matching_wls_on_inliers() {
    let true_beta = [0.7, 0.5, 1.2];
    let ridge = [0.0, 0.002, 0.002];
    let mut basis = [[0.0_f64; 3]; 10];
    let mut targets = [0.0_f64; 10];
    let weights = [10.0_f64; 10];

    for i in 0..10 {
        let luma_norm = 0.08 + 0.09 * i as f64;
        basis[i] = [1.0, luma_norm, luma_norm * (1.0 - luma_norm)];
        targets[i] = true_beta[0] * basis[i][0] + true_beta[1] * basis[i][1] + true_beta[2] * basis[i][2];
    }

    let mut gram = [[0.0_f64; 3]; 3];
    let mut rhs = [0.0_f64; 3];
    for i in 0..10 {
        for row in 0..3 {
            rhs[row] += weights[i] * basis[i][row] * targets[i];
            for col in 0..3 {
                gram[row][col] += weights[i] * basis[i][row] * basis[i][col];
            }
        }
    }
    let wls_clean = solve_dense_ridge(gram, rhs, ridge).expect("clean WLS solves");
    let irls_clean = solve_irls_ridge(
        &basis,
        &targets,
        &weights,
        ridge,
        [1.0, 0.0, 0.0],
        IrlsMode::DownwardProtected,
    )
    .expect("clean IRLS solves");
    for col in 0..3 {
        assert!(
            (irls_clean[col] - wls_clean[col]).abs() < 1.0e-3,
            "clean IRLS[{col}] = {} vs WLS = {}",
            irls_clean[col],
            wls_clean[col]
        );
    }

    // Inject 2 gross downward poles and 1 upward spike.
    let mut contaminated = targets;
    contaminated[2] = -6.91;
    contaminated[7] = -6.91;
    contaminated[4] = 4.0;
    let irls_robust = solve_irls_ridge(
        &basis,
        &contaminated,
        &weights,
        ridge,
        [1.0, 0.0, 0.0],
        IrlsMode::DownwardProtected,
    )
    .expect("contaminated IRLS solves");
    for col in 0..3 {
        assert!(
            (irls_robust[col] - true_beta[col]).abs() < 5.0e-2,
            "contaminated IRLS[{col}] = {} vs truth {}",
            irls_robust[col],
            true_beta[col]
        );
    }

    let weight_sum: f64 = weights.iter().sum();
    let basis_flat = [[1.0_f64]; 10];
    let rss_curve = robust_rss(
        &basis,
        &contaminated,
        &weights,
        weight_sum,
        irls_robust,
        BIC_TUKEY_CUTOFF,
    );
    let rss_flat = robust_rss(
        &basis_flat,
        &contaminated,
        &weights,
        weight_sum,
        [1.0],
        BIC_TUKEY_CUTOFF,
    );
    assert!(
        rss_curve < rss_flat * 0.85,
        "robust_rss curve {rss_curve:.4} should be well below flat {rss_flat:.4}"
    );

    // Zero-MAD stability and far-away init stability.
    let constant_targets = [2.0_f64; 10];
    let zero_mad = solve_irls_ridge(
        &basis_flat,
        &constant_targets,
        &weights,
        [0.0],
        [2.0],
        IrlsMode::Symmetric,
    )
    .expect("zero-MAD IRLS returns finite solution");
    assert!(
        zero_mad[0].is_finite() && (zero_mad[0] - 2.0).abs() < 1.0e-9,
        "zero-MAD expected 2.0, got {}",
        zero_mad[0]
    );

    let far_init = solve_irls_ridge(
        &basis_flat,
        &constant_targets,
        &weights,
        [0.0],
        [102.0],
        IrlsMode::Symmetric,
    )
    .expect("far-init IRLS returns finite solution");
    assert!(
        far_init[0].is_finite(),
        "far-init IRLS returned non-finite {}",
        far_init[0]
    );
}

#[test]
fn warm_tukey_only_immediately_zeroes_outliers_below_init() {
    use crate::noise::scene::fit_math::sat_hat_pair;

    let coords: [(f64, f64, f64, f64); 7] = [
        (0.0, 0.0, 0.0, 0.0),
        (0.45, 0.45, 0.0, 0.0),
        (0.45, 0.0, 0.45, 0.0),
        (0.45, -0.45, 0.0, 0.0),
        (0.85, -0.60, -0.60, 0.0),
        (0.85, 0.60, -0.60, 0.0),
        (0.85, 0.60, 0.60, -2.4),
    ];

    let mut basis = [[0.0_f64; 5]; 7];
    let mut targets = [0.0_f64; 7];
    let weights = [16.0_f64; 7];
    for (i, &(sat, hue_cos, hue_sin, outlier_shift)) in coords.iter().enumerate() {
        let (mid, high) = sat_hat_pair(sat);
        basis[i] = [1.0, mid, high, hue_cos, hue_sin];
        targets[i] = 1.0 * mid + 2.0 * high + outlier_shift;
    }

    let ridge = [0.0, 0.02, 0.02, 0.02, 0.02];
    let init = [0.0, 1.0, 2.0, 0.0, 0.0];
    let sol = solve_irls_ridge(&basis, &targets, &weights, ridge, init, IrlsMode::WarmTukeyOnly)
        .expect("WarmTukeyOnly IRLS solves");

    assert!(
        (sol[1] - 1.0).abs() < 0.05 && (sol[2] - 2.0).abs() < 0.05,
        "WarmTukeyOnly distorted saturation weights: {sol:?}"
    );
    assert!(
        sol[3].abs() < 0.05 && sol[4].abs() < 0.05,
        "WarmTukeyOnly let -2.4 outlier pull hue weights: {sol:?}"
    );
}

#[test]
fn frame_sigma_from_triplets_matches_full_readings_bit_identically() {
    let samples: Vec<CellSample> = (0..512_u64).map(bench_synthetic_sample).collect();
    let fit = fit_scene(&samples, LIMITS);
    let fields = FIELDS as usize;

    let mut mixed_readings = vec![0.0_f32; 64 * fields];
    for (idx, cell) in mixed_readings.chunks_exact_mut(fields).enumerate() {
        let luma = 20.0 + (idx as f32) * 3.0;
        let is_unfitted = idx.is_multiple_of(5);
        cell[LEVEL as usize] = if is_unfitted {
            f32::NAN
        } else {
            4.5 + (idx % 7) as f32
        };
        cell[LUMA as usize] = luma;
        cell[LUMA_MIN as usize] = luma - 1.0;
        cell[LUMA_MAX as usize] = luma + 1.0;
        cell[CB as usize] = 96.0 + (idx % 64) as f32;
        cell[CR as usize] = 160.0 - (idx % 64) as f32;
    }

    let mixed_triplets: Vec<[f32; 3]> = mixed_readings
        .chunks_exact(fields)
        .filter(|reading| fitted_cell(reading, LIMITS))
        .map(|reading| [reading[LUMA as usize], reading[CB as usize], reading[CR as usize]])
        .collect();
    assert!(!mixed_triplets.is_empty());

    let expected_mixed = frame_sigma(&fit, &mixed_readings, LIMITS);
    let actual_mixed = frame_sigma_from_triplets(&fit, &mixed_triplets);
    assert_eq!(
        actual_mixed.to_bits(),
        expected_mixed.to_bits(),
        "mixed fitted/unfitted readings must match frame_sigma bit-identically"
    );

    let mut all_unfitted_readings = mixed_readings.clone();
    for cell in all_unfitted_readings.chunks_exact_mut(fields) {
        cell[LEVEL as usize] = f32::NAN;
    }

    let fallback_triplets: Vec<[f32; 3]> = all_unfitted_readings
        .chunks_exact(fields)
        .map(|reading| [reading[LUMA as usize], reading[CB as usize], reading[CR as usize]])
        .collect();

    let expected_fallback = frame_sigma(&fit, &all_unfitted_readings, LIMITS);
    let actual_fallback = frame_sigma_from_triplets(&fit, &fallback_triplets);
    assert_eq!(
        actual_fallback.to_bits(),
        expected_fallback.to_bits(),
        "all-unfitted fallback readings must match frame_sigma bit-identically"
    );
}
