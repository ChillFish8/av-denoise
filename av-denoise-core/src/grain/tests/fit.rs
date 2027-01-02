use super::synthetic::{ar_field, autocov_of, cell_mean_removed_record, gaussian_field};
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{
    AR_COEFFS,
    AR_OFFSETS,
    AUTOCOV_LEN,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LAGS,
    STD_BUCKETS,
    STD_MAX,
    STD_MIN,
    STRENGTH_GROUPS,
};
use crate::grain::fit::{
    bucket_edges,
    bucket_of,
    finest_ar_shift,
    finest_scaling_shift,
    measured_lane,
    quantise_ar,
    quantise_at,
    scaling_peak,
    scaling_points,
    scaling_points_at,
    unbiased_autocov,
    undo_mean_removal,
    yule_walker,
};

fn set_weight(weights: &mut [f64; AR_COEFFS], offset: (i32, i32), value: f64) {
    let index = AR_OFFSETS
        .iter()
        .position(|&candidate| candidate == offset)
        .expect("offset exists");
    weights[index] = value;
}

fn scene_eight_weights() -> [f64; AR_COEFFS] {
    let mut weights = [0.0f64; AR_COEFFS];
    set_weight(&mut weights, (0, -1), 0.555);
    set_weight(&mut weights, (-1, 0), 0.477);
    set_weight(&mut weights, (0, -2), -0.172);
    set_weight(&mut weights, (-2, 0), -0.148);
    set_weight(&mut weights, (-1, -1), -0.164);
    set_weight(&mut weights, (-1, 1), 0.117);

    weights
}

#[test]
fn bucket_edges_are_log_spaced_between_the_limits() {
    let edges = bucket_edges();
    let first_ratio = edges[1] / edges[0];
    let last_ratio = edges[STD_BUCKETS] / edges[STD_BUCKETS - 1];

    assert_eq!(edges.len(), STD_BUCKETS + 1);
    assert!((edges[0] - STD_MIN).abs() < 1e-9);
    assert!((edges[STD_BUCKETS] - STD_MAX).abs() < 1e-7);
    assert!((first_ratio - last_ratio).abs() < 1e-4);
}

#[test]
fn bucket_of_clamps_to_the_last_bucket() {
    let edges = bucket_edges();
    let lowest = bucket_of(STD_MIN, &edges);
    let far_above = bucket_of(STD_MAX * 4.0, &edges);
    let just_past_edge = bucket_of(edges[10] * 1.0001, &edges);

    assert_eq!(lowest, 0);
    assert_eq!(far_above, STD_BUCKETS - 1);
    assert_eq!(just_past_edge, 10);
}

#[test]
fn yule_walker_recovers_known_weights() {
    let weights = scene_eight_weights();
    let field = ar_field(&weights, 400, 400, 11);
    let autocov = autocov_of(&field, 400, 400);
    let solved = yule_walker(&autocov).expect("a well-conditioned system");

    for (index, (&got, &want)) in solved.iter().zip(weights.iter()).enumerate() {
        assert!((got - want).abs() < 0.01, "weight {index}: {got} vs {want}");
    }
}

#[test]
fn yule_walker_rejects_an_empty_record() {
    let autocov = vec![0.0f64; LAG_COUNT + 1];
    let solved = yule_walker(&autocov);

    assert!(solved.is_none());
}

#[test]
fn quantise_picks_the_finest_shift_that_fits() {
    let mut weights = [0.0f64; AR_COEFFS];
    weights[23] = 0.555;
    let (coeffs, shift) = quantise_ar(&weights);

    assert_eq!(shift, 7);
    assert_eq!(coeffs[23], 71);

    weights[23] = 0.2;
    let (fine, fine_shift) = quantise_ar(&weights);

    assert_eq!(fine_shift, 9);
    assert_eq!(fine[23], 102);
}

#[test]
fn quantise_ar_matches_its_parts() {
    let expected_shifts = [(0.2, 9), (0.4, 8), (0.7, 7), (1.5, 6), (3.0, 6)];
    for (value, expected_shift) in expected_shifts {
        let mut weights = [0.0f64; AR_COEFFS];
        weights[0] = -0.1;
        weights[23] = value;

        let shift = finest_ar_shift(&weights);
        let coeffs = quantise_at(&weights, shift);
        let whole = quantise_ar(&weights);

        assert_eq!(shift, expected_shift, "weight {value}");
        assert_eq!(whole, (coeffs, shift), "weight {value}");
    }

    let mut overflowing = [0.0f64; AR_COEFFS];
    overflowing[0] = 3.0;
    overflowing[1] = -3.0;
    let (coeffs, _) = quantise_ar(&overflowing);

    assert_eq!(coeffs[0], 127);
    assert_eq!(coeffs[1], -128);
}

#[test]
fn scaling_points_match_their_parts() {
    let point_sets = [
        vec![(24u8, 1.0f64 / 255.0), (120u8, 2.0f64 / 255.0)],
        vec![(40u8, 6.0f64 / 255.0), (200u8, 9.0f64 / 255.0)],
        vec![
            (16u8, 20.0f64 / 255.0),
            (80u8, 30.0f64 / 255.0),
            (240u8, 3.0f64 / 255.0),
        ],
        vec![(128u8, 90.0f64 / 255.0)],
    ];
    for points in point_sets {
        let peak = scaling_peak(&points, 40.0);
        let shift = finest_scaling_shift(peak);
        let parts = scaling_points_at(&points, 40.0, shift);
        let whole = scaling_points(&points, 40.0);

        assert_eq!(whole, (parts, shift), "points {points:?}");
    }
}

#[test]
fn the_finest_scaling_shift_fits_the_peak() {
    assert_eq!(finest_scaling_shift(0.1), 11);
    assert_eq!(finest_scaling_shift(0.4), 9);
    assert_eq!(finest_scaling_shift(0.9), 8);
    assert_eq!(finest_scaling_shift(2.0), 8);
}

#[test]
fn scaling_points_use_the_finest_shift_under_255() {
    let points = [(24u8, 1.0f64 / 255.0), (120u8, 2.0f64 / 255.0)];
    let (scaled, shift) = scaling_points(&points, 40.0);

    assert_eq!(shift, 11);
    assert_eq!(scaled[0], (24, 51));
    assert_eq!(scaled[1], (120, 102));
}

#[test]
fn a_chunk_sums_its_frames() {
    let group_one_zero_lag = AUTOCOV_LEN;
    let group_one_pixels = group_one_zero_lag + LAG_COUNT;
    let second_frame = FRAME_TABLE_LEN;
    let third_frame = 2 * FRAME_TABLE_LEN;

    let mut chunk = GrainChunk::empty();
    chunk.frames = 3;
    chunk.frame_tables = vec![0.0; 3 * FRAME_TABLE_LEN];
    chunk.frame_tables[group_one_zero_lag] = 1.5;
    chunk.frame_tables[group_one_pixels] = 10.0;
    chunk.frame_tables[second_frame + group_one_pixels] = 6.0;
    chunk.frame_tables[third_frame + group_one_zero_lag] = 0.5;

    let summed = chunk.summed_table();

    assert_eq!(summed.group_autocov(1)[0], 2.0);
    assert_eq!(summed.pixels[1], 16.0);
    assert_eq!(summed.pixels.len(), STRENGTH_GROUPS);
}

#[test]
fn a_chunk_without_tables_sums_to_zero() {
    let mut chunk = GrainChunk::empty();
    chunk.frames = 5;

    let summed = chunk.summed_table();

    assert_eq!(summed.autocov, vec![0.0; STRENGTH_GROUPS * LAG_COUNT]);
    assert_eq!(summed.pixels, vec![0.0; STRENGTH_GROUPS]);
}

/// The record's lag sums divided by its zero lag.
fn correlation_of(record: &[f64]) -> Vec<f64> {
    record[..LAG_COUNT].iter().map(|&sum| sum / record[0]).collect()
}

#[test]
fn measured_lanes_follow_the_lag_order() {
    for (lane, &(dy, dx)) in LAGS.iter().enumerate() {
        let forward = measured_lane(dy, dx);
        let mirrored = measured_lane(-dy, -dx);

        assert_eq!(forward, Some(lane));
        assert_eq!(mirrored, Some(lane));
    }

    let too_far_down = measured_lane(4, 0);
    let too_far_right = measured_lane(0, 7);

    assert_eq!(too_far_down, None);
    assert_eq!(too_far_right, None);
}

#[test]
fn mean_correction_gives_white_grain_zero_weights() {
    let field = gaussian_field(600, 600, 21);
    let record = cell_mean_removed_record(&field, 600, 600);
    let corrected = undo_mean_removal(&record);

    let raw_weights = yule_walker(&record).expect("a well-conditioned system");
    let corrected_weights = yule_walker(&corrected).expect("a well-conditioned system");
    let raw_sum: f64 = raw_weights.iter().sum();
    let corrected_sum: f64 = corrected_weights.iter().sum();

    assert!(raw_sum < -0.15, "raw sum {raw_sum}");
    assert!(corrected_sum.abs() < 0.03, "corrected sum {corrected_sum}");
}

#[test]
fn mean_correction_recovers_an_ar_fields_correlation() {
    let size = 1016;
    let mut weights = [0.0f64; AR_COEFFS];
    set_weight(&mut weights, (0, -1), 0.3);
    set_weight(&mut weights, (-1, 0), 0.3);
    let field = ar_field(&weights, size, size, 3);
    let full = autocov_of(&field, size, size);
    let record = cell_mean_removed_record(&field, size, size);
    let corrected = undo_mean_removal(&record);

    let truth = correlation_of(&full);
    let measured = correlation_of(&record);
    let recovered = correlation_of(&corrected);
    for lane in 0..LAG_COUNT {
        let error = (recovered[lane] - truth[lane]).abs();
        assert!(
            error < 0.02,
            "lane {lane}: {} vs {}",
            recovered[lane],
            truth[lane]
        );
    }

    let full_weights = yule_walker(&full).expect("a well-conditioned system");
    let corrected_weights = yule_walker(&corrected).expect("a well-conditioned system");
    for (index, (&got, &want)) in corrected_weights.iter().zip(&full_weights).enumerate() {
        assert!((got - want).abs() < 0.02, "weight {index}: {got} vs {want}");
    }

    assert!(truth[1] - measured[1] > 0.03, "{} vs {}", measured[1], truth[1]);
}

#[test]
fn unbiased_autocov_reverses_white_noise_bessel_bias() {
    let field = gaussian_field(600, 600, 21);
    let record = cell_mean_removed_record(&field, 600, 600);
    let raw_var = record[0] / record[LAG_COUNT];
    assert!(raw_var < 0.992, "expected ~63/64 cell-mean bias, got {raw_var}");

    let cov = unbiased_autocov(&record).expect("white record solves");
    assert!((cov[0] - 1.0).abs() < 0.02, "unbiased lag-0 variance: {}", cov[0]);
    for (lane, &value) in cov.iter().enumerate().skip(1) {
        assert!(value.abs() < 0.02, "unbiased lag {lane}: {value}");
    }
}

#[test]
fn unbiased_autocov_recovers_ar_variance_and_lags_without_re_undo() {
    let size = 1016;
    let mut weights = [0.0f64; AR_COEFFS];
    set_weight(&mut weights, (0, -1), 0.3);
    set_weight(&mut weights, (-1, 0), 0.3);
    let field = ar_field(&weights, size, size, 3);
    let full = autocov_of(&field, size, size);
    let record = cell_mean_removed_record(&field, size, size);

    let cov = unbiased_autocov(&record).expect("ar record solves");
    let true_var = full[0] / full[LAG_COUNT];
    let rel_var_err = (cov[0] - true_var).abs() / true_var;
    assert!(
        rel_var_err < 0.02,
        "lag-0 variance {} vs {} (rel err {rel_var_err})",
        cov[0],
        true_var
    );

    for lane in 0..LAG_COUNT {
        let got_rho = cov[lane] / cov[0];
        let want_rho = full[lane] / full[0];
        assert!(
            (got_rho - want_rho).abs() < 0.02,
            "lane {lane}: {got_rho} vs {want_rho}"
        );
    }

    let mut packed = [0.0f64; LAG_COUNT + 1];
    packed[..LAG_COUNT].copy_from_slice(&cov);
    packed[LAG_COUNT] = 1.0;
    let solved = yule_walker(&packed).expect("unbiased autocov solves directly");
    let full_weights = yule_walker(&full).expect("full autocov solves");
    for (index, (&got, &want)) in solved.iter().zip(&full_weights).enumerate() {
        assert!((got - want).abs() < 0.02, "weight {index}: {got} vs {want}");
    }
}

#[test]
fn unbiased_autocov_rejects_empty_zero_or_non_finite_records() {
    assert!(unbiased_autocov(&[]).is_none());

    let mut zero_pixels = vec![0.0f64; LAG_COUNT + 1];
    zero_pixels[0] = 10.0;
    assert!(unbiased_autocov(&zero_pixels).is_none());

    let mut zero_lag = vec![0.0f64; LAG_COUNT + 1];
    zero_lag[LAG_COUNT] = 100.0;
    assert!(unbiased_autocov(&zero_lag).is_none());

    let mut neg_lag = vec![0.0f64; LAG_COUNT + 1];
    neg_lag[0] = -1.0;
    neg_lag[LAG_COUNT] = 100.0;
    assert!(unbiased_autocov(&neg_lag).is_none());

    let mut nan_lag = vec![0.0f64; LAG_COUNT + 1];
    nan_lag[0] = f64::NAN;
    nan_lag[LAG_COUNT] = 100.0;
    assert!(unbiased_autocov(&nan_lag).is_none());
}

#[test]
fn ar_denominators_lut_matches_reference_sin_cos_within_1e13() {
    use crate::grain::consts::AR_OFFSETS;
    use crate::grain::fit::{SPECTRUM_STEPS, ar_denominators};

    let cases: [[f64; AR_COEFFS]; 5] = [
        [0.0; AR_COEFFS],
        {
            let mut w = [0.0; AR_COEFFS];
            w[23] = 0.45;
            w[20] = 0.35;
            w
        },
        {
            let mut w = [0.0; AR_COEFFS];
            w[23] = 0.59;
            w[20] = 0.59;
            w[19] = -0.35;
            w
        },
        {
            let mut w = [0.0; AR_COEFFS];
            w[23] = -0.40;
            w[22] = 0.20;
            w[20] = -0.30;
            w[15] = 0.15;
            w
        },
        std::array::from_fn(|idx| ((idx as f64 - 11.5) * 0.035).sin() * 0.18),
    ];

    let step = std::f64::consts::TAU / SPECTRUM_STEPS as f64;
    for (case_idx, coeffs) in cases.iter().enumerate() {
        let got = ar_denominators(coeffs);
        assert_eq!(got.len(), SPECTRUM_STEPS * SPECTRUM_STEPS);
        let mut max_diff = 0.0f64;
        for row in 0..SPECTRUM_STEPS {
            let fy = row as f64 * step;
            for col in 0..SPECTRUM_STEPS {
                let fx = col as f64 * step;
                let mut real = 1.0;
                let mut imag = 0.0;
                for (&(dy, dx), &coeff) in AR_OFFSETS.iter().zip(coeffs) {
                    let phase = fy * dy as f64 + fx * dx as f64;
                    real -= coeff * phase.cos();
                    imag -= coeff * phase.sin();
                }
                let expected = real * real + imag * imag;
                let diff = (got[row * SPECTRUM_STEPS + col] - expected).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        assert!(
            max_diff <= 1e-13,
            "case {case_idx}: LUT ar_denominators drifted by {max_diff:e} (> 1e-13)"
        );
    }
}
