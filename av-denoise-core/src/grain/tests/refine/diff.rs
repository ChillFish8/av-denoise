use super::super::super::chunk::GrainChunk;
use super::super::super::consts::{
    AR_COEFFS,
    AUTOCOV_LEN,
    BUCKETS_PER_GROUP,
    CURVE_KNOTS,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LUMA_SIGMA_LEN,
};
use super::super::super::diff_measure::{DiffPlaneMeasurement, DiffUnitMeasurement};
use super::super::super::fit::{ar_spectrum, bucket_edges, bucket_of};
use super::super::super::modes::StaticGrain;
use super::super::super::refine::{ClosedLoopFitter, RefineOptions, UnitMeasurement};
use super::super::super::seeds::SeedSigmas;
use super::super::super::segment::SceneGrain;
use super::super::super::table::FitOptions;
use super::super::synthetic::{ar_field, cell_mean_removed_record};
use super::{
    FastMockScorer,
    entry_eff_luma,
    lags_from_spectrum,
    lowpass_3x3_filter,
    mock_diff_measure_unit,
    synthetic_chroma_chunk,
    synthetic_luma_chunk,
    uniform_histogram,
    white_lags,
};

#[test]
fn pass0_base_subtraction_and_direct_diff_converges_within_two_passes() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.03,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let base_curve = [0.7 * target[0]; CURVE_KNOTS];
    let base_m = UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![synthetic_luma_chunk(
            24,
            base_curve,
            &[5_000.0; 24],
            &white_lags(),
        )],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    };

    let base_summary = fitter.apply_base_measurements(&[base_m]);
    assert_eq!(base_summary.pass, 0);
    assert_eq!(base_summary.converged_units, 0);

    let expected_deficit = (target[2].powi(2) - base_curve[2].powi(2)).sqrt();
    let pass0_eff = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
    assert!(
        (pass0_eff[2] - expected_deficit).abs() / expected_deficit < 0.05,
        "Pass 0 should initialize cmd from variance deficit: got {} vs {expected_deficit}",
        pass0_eff[2]
    );

    let gain = 0.85;
    for pass in 1..=2 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_diff_measure_unit(w.unit_id, w.window_first, &entries, gain, None, 1.0, &mut sigmas)
            })
            .collect();
        fitter
            .apply_diff_pass_measurements(pass, &meas, &mut scorer)
            .expect("diff pass succeeds");
    }

    assert!(
        fitter.active_windows().is_empty(),
        "direct-diff with Pass 0 base should converge within <= 2 passes"
    );
    let (final_entries, _) = fitter.finalize();
    let final_eff = entry_eff_luma(&final_entries[0], &mut sigmas);
    let total = (base_curve[2].powi(2) + (gain * final_eff[2]).powi(2)).sqrt();
    let rel_err = (total - target[2]).abs() / target[2];
    assert!(
        rel_err < 0.03,
        "expected total sigma within 3% of target, got rel_err={rel_err:.4}"
    );
}

#[test]
fn pass0_heavy_base_grain_converges_immediately_at_zero_fgs_with_true_overshoot_error() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let heavy_base = [1.2 * target[0]; CURVE_KNOTS];
    let base_m = UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![synthetic_luma_chunk(
            24,
            heavy_base,
            &[5_000.0; 24],
            &white_lags(),
        )],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    };
    let summary = fitter.apply_base_measurements(&[base_m]);
    assert_eq!(summary.pass, 0);
    assert_eq!(summary.converged_units, 1);
    assert!(fitter.active_windows().is_empty());
    assert!(
        summary.max_error > 0.15,
        "expected true overshoot error > 0.15, got {}",
        summary.max_error
    );

    let (final_entries, _) = fitter.finalize();
    assert!(
        final_entries[0].points.iter().all(|&(_, s)| s == 0),
        "floor-saturated unit must output all-zero scaling points"
    );
}

#[test]
fn direct_diff_autocov_additivity_compensates_lowpass_base_without_double_undo() {
    let mut target_ar = [0.0f64; AR_COEFFS];
    target_ar[23] = 0.20;
    target_ar[20] = 0.15;
    let target_lags = lags_from_spectrum(&ar_spectrum(&target_ar));
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &target_lags)],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    // Pass 0 base measurement with correlated low-pass cell-mean-removed record (`sigma_base = 0.5 * target`).
    let mut base_ar = [0.0f64; AR_COEFFS];
    base_ar[23] = 0.45;
    base_ar[20] = 0.40;
    let base_field = ar_field(&base_ar, 320, 320, 17);
    let base_rec = cell_mean_removed_record(&base_field, 320, 320);
    let base_sigma = 0.5 * target[2];
    let base_scale = (base_sigma * base_sigma) / (base_rec[0] / base_rec[LAG_COUNT]);

    let edges = bucket_edges();
    let group = bucket_of(base_sigma as f32, &edges) / BUCKETS_PER_GROUP;
    let mut frame_table = vec![0.0f32; FRAME_TABLE_LEN];
    let start = group * AUTOCOV_LEN;
    for l in 0..LAG_COUNT {
        frame_table[start + l] = (base_rec[l] * base_scale) as f32;
    }
    frame_table[start + LAG_COUNT] = base_rec[LAG_COUNT] as f32;

    let mut frame_sigma = Vec::with_capacity(LUMA_SIGMA_LEN);
    frame_sigma.push(base_sigma as f32);
    frame_sigma.extend([base_sigma as f32; CURVE_KNOTS]);

    let base_chunk = GrainChunk {
        frames: 1,
        frame_tables: frame_table,
        frame_records: Vec::new(),
        frame_sigma,
    };
    fitter.apply_base_measurements(&[UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![base_chunk],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    }]);

    let mut last_summary = None;
    for pass in 1..=4 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| mock_diff_measure_unit(w.unit_id, w.window_first, &entries, 1.0, None, 1.0, &mut sigmas))
            .collect();
        last_summary = Some(
            fitter
                .apply_diff_pass_measurements(pass, &meas, &mut scorer)
                .expect("diff pass succeeds"),
        );
    }

    let summary = last_summary.expect("at least one diff pass ran");
    assert!(
        summary.max_error < 0.25,
        "expected C_total = C_base + C_fgs pre-emphasis to yield max_error < 0.25, got {}",
        summary.max_error
    );
}

#[test]
fn direct_diff_indefinite_autocov_uses_ridge_fallback_without_nan() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    // Indefinite autocovariance: lag (0, 1) = 0.95 * C[0] with all higher lags 0.
    let mut bad_cov = [0.0f64; LAG_COUNT];
    let var = target[2] * target[2];
    bad_cov[0] = var;
    bad_cov[1] = 0.95 * var;

    let meas = DiffUnitMeasurement {
        unit_id: 0,
        luma: DiffPlaneMeasurement {
            frame_sigma: target[2],
            sigma_curve: target,
            populated: [true; CURVE_KNOTS],
            autocov: bad_cov,
            autocov_pixels: 100_000.0,
        },
        chroma: None,
        luma_histogram: uniform_histogram(),
    };

    let summary = fitter
        .apply_diff_pass_measurements(1, &[meas], &mut scorer)
        .expect("indefinite autocov must not fail");
    assert!(summary.max_error.is_finite());
    assert!(summary.median_error.is_finite());
    let (final_entries, _) = fitter.finalize();
    assert!(!final_entries.is_empty());
}

#[test]
fn skip_base_scan_direct_diff_converges_attenuation_and_spectral_tilt() {
    let mut base_ar = [0.0f64; AR_COEFFS];
    base_ar[23] = 0.35;
    base_ar[20] = 0.25;
    let src_lags = lags_from_spectrum(&ar_spectrum(&base_ar));

    let target_y = [6.0 / 255.0; CURVE_KNOTS];
    let target_c = [4.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &src_lags)],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24, target_c, target_c, 5_000.0, &src_lags, &src_lags,
        )],
    };
    let options = FitOptions::with_fine_noise(0.5)
        .with_chroma(true)
        .with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let lowpass = lowpass_3x3_filter();
    let mut last_summary = None;
    for pass in 1..=3 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_diff_measure_unit(
                    w.unit_id,
                    w.window_first,
                    &entries,
                    0.85,
                    Some(&lowpass),
                    1.0,
                    &mut sigmas,
                )
            })
            .collect();
        last_summary = Some(
            fitter
                .apply_diff_pass_measurements(pass, &meas, &mut scorer)
                .expect("diff pass succeeds"),
        );
    }

    let summary = last_summary.expect("at least one pass ran");
    assert!(
        summary.max_error < 0.20,
        "skip-base-scan direct-diff should converge attenuation + tilt to < 0.20, got {}",
        summary.max_error
    );
}

#[test]
fn direct_diff_frozen_run_pooling_reopening_and_zero_fgs_non_reopening() {
    let seg0_target = [3.0 / 255.0; CURVE_KNOTS];
    let seg1_target = [6.0 / 255.0; CURVE_KNOTS];
    let seg2_target = [10.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, seg0_target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, seg1_target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, seg2_target, &[5_000.0; 24], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let initial_seed = fitter.current_entries()[0].seed;

    // Pass 0: seg 0 has 1.3 * target base grain -> zero FGS convergence; seg 1 & 2 have zero base.
    let base_meas = vec![
        UnitMeasurement {
            unit_id: 0,
            luma_chunks: vec![synthetic_luma_chunk(
                24,
                [1.3 * seg0_target[0]; CURVE_KNOTS],
                &[5_000.0; 24],
                &white_lags(),
            )],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        },
        UnitMeasurement {
            unit_id: 1,
            luma_chunks: vec![GrainChunk::empty()],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        },
        UnitMeasurement {
            unit_id: 2,
            luma_chunks: vec![GrainChunk::empty()],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        },
    ];
    let p0 = fitter.apply_base_measurements(&base_meas);
    assert_eq!(p0.converged_units, 1);

    // Pass 1: seg 1 matches cleanly (gain 1.0), seg 2 has attenuation (gain 0.7).
    let active1 = fitter.active_windows();
    assert_eq!(active1.len(), 2);
    let entries1 = fitter.current_entries();
    let meas1 = vec![
        mock_diff_measure_unit(
            active1[0].unit_id,
            active1[0].window_first,
            &entries1,
            1.0,
            None,
            1.0,
            &mut sigmas,
        ),
        mock_diff_measure_unit(
            active1[1].unit_id,
            active1[1].window_first,
            &entries1,
            0.7,
            None,
            1.0,
            &mut sigmas,
        ),
    ];
    fitter
        .apply_diff_pass_measurements(1, &meas1, &mut scorer)
        .expect("pass 1 succeeds");
    let active2 = fitter.active_windows();
    assert_eq!(active2.len(), 1);
    assert_eq!(active2[0].unit_id, 2);

    // Pass 2: seg 2 triggers H/V anomaly -> seed blacklisted -> seg 1 reopens, seg 0 (zero FGS) stays converged!
    let entries2 = fitter.current_entries();
    let meas2 = vec![mock_diff_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        &entries2,
        1.0,
        None,
        4.0,
        &mut sigmas,
    )];
    fitter
        .apply_diff_pass_measurements(2, &meas2, &mut scorer)
        .expect("pass 2 succeeds");

    let active3 = fitter.active_windows();
    let active_ids: Vec<usize> = active3.iter().map(|w| w.unit_id).collect();
    assert_eq!(
        active_ids,
        vec![1, 2],
        "seg 1 must reopen while zero-FGS seg 0 stays converged"
    );
    let entries3 = fitter.current_entries();
    assert_ne!(
        entries3[1].seed, initial_seed,
        "blacklisted seed must be replaced"
    );
    assert_eq!(entries3[1].seed, entries3[2].seed);
}

#[test]
fn direct_diff_unmeasurable_pass1_and_regression_rollback() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene0 = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let scene1 = SceneGrain {
        first_frame: 24,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter =
        ClosedLoopFitter::new(&[scene0, scene1], &options, &refine, &mut scorer).expect("fitter builds");

    let entries1 = fitter.current_entries();
    let active1 = fitter.active_windows();
    assert_eq!(active1.len(), 2);

    // Unit 0: mild error (gain 0.90) -> sets best_state = P^(0).
    // Unit 1: all-black (0 populated knots) -> marks converged on Pass 1.
    let m0 = mock_diff_measure_unit(
        active1[0].unit_id,
        active1[0].window_first,
        &entries1,
        0.90,
        None,
        1.0,
        &mut sigmas,
    );
    let m1 = DiffUnitMeasurement {
        unit_id: active1[1].unit_id,
        luma: DiffPlaneMeasurement {
            frame_sigma: 0.0,
            sigma_curve: [0.0; CURVE_KNOTS],
            populated: [false; CURVE_KNOTS],
            autocov: [0.0; LAG_COUNT],
            autocov_pixels: 0.0,
        },
        chroma: None,
        luma_histogram: [0u64; 256],
    };
    fitter
        .apply_diff_pass_measurements(1, &[m0, m1], &mut scorer)
        .expect("pass 1 succeeds");
    let active2 = fitter.active_windows();
    assert_eq!(active2.len(), 1);
    assert_eq!(active2[0].unit_id, 0);

    // Pass 2: noisy spike (gain 2.2) -> triggers rollback restoring best_state (P^(0)).
    let entries2 = fitter.current_entries();
    let m0_spike = mock_diff_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        &entries2,
        2.2,
        None,
        1.0,
        &mut sigmas,
    );
    fitter
        .apply_diff_pass_measurements(2, &[m0_spike], &mut scorer)
        .expect("pass 2 succeeds");

    let (final_entries, _) = fitter.finalize();
    assert_eq!(
        final_entries[0].points, entries1[0].points,
        "finalize must restore best_state after regression rollback"
    );
}
