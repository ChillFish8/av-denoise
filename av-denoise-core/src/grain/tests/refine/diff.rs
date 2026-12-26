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
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{
    AR_COEFFS,
    AR_OFFSETS,
    AUTOCOV_LEN,
    BUCKETS_PER_GROUP,
    CHROMA_PLANES,
    CHROMA_SIGMA_LEN,
    CURVE_KNOTS,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LAGS,
    LUMA_SIGMA_LEN,
};
use crate::grain::diff_measure::{DiffPlaneMeasurement, DiffUnitMeasurement};
use crate::grain::fit::{ar_spectrum, bucket_edges, bucket_of};
use crate::grain::modes::StaticGrain;
use crate::grain::refine::{ClosedLoopFitter, RefineOptions, UnitMeasurement};
use crate::grain::seeds::SeedSigmas;
use crate::grain::segment::SceneGrain;
use crate::grain::table::FitOptions;
use crate::grain::tests::synthetic::{ar_field, cell_mean_removed_record};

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
        ..GrainChunk::empty()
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

fn offset_lane(dy: i32, dx: i32) -> usize {
    AR_OFFSETS
        .iter()
        .position(|&offset| offset == (dy, dx))
        .expect("a valid lag-3 AR offset")
}

pub(super) fn ar1_weights(rho: f64) -> [f64; AR_COEFFS] {
    let mut weights = [0.0_f64; AR_COEFFS];
    weights[offset_lane(0, -1)] = rho;
    weights[offset_lane(-1, 0)] = rho;
    weights[offset_lane(-1, -1)] = -(rho * rho);
    weights
}

pub(super) fn pack_single_frame_table(sigma: f64, rec: &[f64], edges: &[f32]) -> Vec<f32> {
    let group = bucket_of(sigma as f32, edges) / BUCKETS_PER_GROUP;
    let mut frame_table = vec![0.0_f32; FRAME_TABLE_LEN];
    let scale = (sigma * sigma) / (rec[0] / rec[LAG_COUNT]);
    let start = group * AUTOCOV_LEN;
    for lag in 0..LAG_COUNT {
        frame_table[start + lag] = (rec[lag] * scale) as f32;
    }
    frame_table[start + LAG_COUNT] = rec[LAG_COUNT] as f32;
    frame_table
}

pub(super) fn synthetic_spat16_record_with_rho(rho: f64, sigma: f64, pixels: f64) -> Vec<f64> {
    let mut rec = vec![0.0_f64; LAG_COUNT + 1];
    let var = sigma * sigma;
    for (lag_idx, &(dy, dx)) in LAGS.iter().enumerate() {
        let corr = rho.powi(dy.abs() + dx.abs());
        rec[lag_idx] = var * corr * pixels;
    }
    rec[LAG_COUNT] = pixels;
    rec
}

#[test]
fn pass0_smooth_gradient_base_residual_does_not_zero_knots_or_block_lsd_convergence() {
    let edges = bucket_edges();
    let target = [
        0.45 / 255.0,
        1.40 / 255.0,
        1.80 / 255.0,
        1.20 / 255.0,
        0.45 / 255.0,
    ];
    let base_sigma = 0.50 / 255.0;
    let base_curve = [base_sigma; CURVE_KNOTS];

    // Histogram populated only in Y = 32..=192 so knot 4 (Y=255) is unpopulated.
    let mut mid_hist = [0_u64; 256];
    for slot in &mut mid_hist[32..=192] {
        *slot = 1_000;
    }

    let smooth_field = ar_field(&ar1_weights(0.917), 320, 320, 901);
    let temp_smooth_rec = cell_mean_removed_record(&smooth_field, 320, 320);
    let spat_smooth_rec = synthetic_spat16_record_with_rho(0.915, base_sigma, 100_000.0);

    for use_spat_fallback in [false, true] {
        let scene = SceneGrain {
            first_frame: 0,
            chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        };
        let options = FitOptions::default().with_static_grain(StaticGrain::Off);
        let refine = RefineOptions {
            max_passes: 3,
            window_frames: 24,
            tolerance: 0.05,
        };
        let mut scorer = FastMockScorer;
        let mut sigmas = SeedSigmas::new();
        let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter");

        let mut frame_sigma = Vec::with_capacity(LUMA_SIGMA_LEN);
        frame_sigma.push(base_sigma as f32);
        frame_sigma.extend(base_curve.map(|value| value as f32));

        let base_chunk = if use_spat_fallback {
            GrainChunk {
                frames: 1,
                frame_tables: Vec::new(),
                frame_spatial_tables: pack_single_frame_table(base_sigma, &spat_smooth_rec, &edges),
                frame_sigma,
                ..GrainChunk::empty()
            }
        } else {
            GrainChunk {
                frames: 1,
                frame_tables: pack_single_frame_table(base_sigma, &temp_smooth_rec, &edges),
                frame_sigma,
                ..GrainChunk::empty()
            }
        };

        let summary0 = fitter.apply_base_measurements(&[UnitMeasurement {
            unit_id: 0,
            luma_chunks: vec![base_chunk],
            chroma_chunks: Vec::new(),
            luma_histogram: mid_hist,
        }]);
        assert_eq!(summary0.converged_units, 0);

        let pass0_eff = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert!(
            pass0_eff[0] > 0.35 / 255.0 && pass0_eff[4] > 0.35 / 255.0,
            "use_spat_fallback={use_spat_fallback}: smooth-gradient base must not zero k0/k4, got k0={:.4}c k4={:.4}c",
            pass0_eff[0] * 255.0,
            pass0_eff[4] * 255.0
        );
        assert!(
            pass0_eff[1] > 1.25 / 255.0,
            "use_spat_fallback={use_spat_fallback}: smooth-gradient base must preserve k1, got {:.4}c",
            pass0_eff[1] * 255.0
        );

        let entries = fitter.current_entries();
        let active = fitter.active_windows();
        let meas = mock_diff_measure_unit(
            active[0].unit_id,
            active[0].window_first,
            &entries,
            1.0,
            None,
            1.0,
            &mut sigmas,
        );
        let summary1 = fitter
            .apply_diff_pass_measurements(1, &[meas], &mut scorer)
            .expect("pass 1 succeeds");
        assert!(
            summary1.converged_units == 1 && summary1.max_error < 0.10,
            "use_spat_fallback={use_spat_fallback}: Pass 1 must converge cleanly (converged={}, max_error={:.4})",
            summary1.converged_units,
            summary1.max_error
        );
    }
}

#[test]
fn pass0_sanitization_handles_starved_subfloor_tables_and_all_zero_histogram() {
    let edges = bucket_edges();
    let coarse_lags = lags_from_spectrum(&ar_spectrum(&ar1_weights(0.55)));
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.05,
    };

    // Subcase (a): starved TEMP+SPAT tables, base = 0.42c (in [0.35c, 0.50c)), all-zero histogram.
    {
        let target = [1.0 / 255.0; CURVE_KNOTS];
        let scene = SceneGrain {
            first_frame: 0,
            chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &coarse_lags)],
            chroma_chunks: Vec::new(),
        };
        let mut scorer = FastMockScorer;
        let mut sigmas = SeedSigmas::new();
        let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter");

        let base_sigma = 0.42_f64 / 255.0;
        let mut frame_sigma = Vec::with_capacity(LUMA_SIGMA_LEN);
        frame_sigma.push(base_sigma as f32);
        frame_sigma.extend([base_sigma as f32; CURVE_KNOTS]);
        let base_chunk = GrainChunk {
            frames: 1,
            frame_sigma,
            ..GrainChunk::empty()
        };

        fitter.apply_base_measurements(&[UnitMeasurement {
            unit_id: 0,
            luma_chunks: vec![base_chunk],
            chroma_chunks: Vec::new(),
            luma_histogram: [0_u64; 256],
        }]);

        let expected_deficit = (target[2].powi(2) - base_sigma.powi(2)).sqrt();
        let pass0_eff = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert!(
            (pass0_eff[2] - expected_deficit).abs() / expected_deficit < 0.08,
            "all-zero histogram must not skip real 0.42c base subtraction: got {:.4}c vs {:.4}c",
            pass0_eff[2] * 255.0,
            expected_deficit * 255.0
        );

        let entries = fitter.current_entries();
        let active = fitter.active_windows();
        let meas = mock_diff_measure_unit(
            active[0].unit_id,
            active[0].window_first,
            &entries,
            1.0,
            None,
            1.0,
            &mut sigmas,
        );
        let summary1 = fitter
            .apply_diff_pass_measurements(1, &[meas], &mut scorer)
            .expect("pass 1 succeeds");
        assert!(
            summary1.converged_units == 1 && summary1.max_error < 0.05,
            "starved sub-0.50c base must not fabricate white C_base: converged={}, max_error={:.4}",
            summary1.converged_units,
            summary1.max_error
        );
    }

    // Subcase (b): sub-floor base (0.30c < 0.35c) with white TEMP must be ignored.
    {
        let target = [2.0 / 255.0; CURVE_KNOTS];
        let scene = SceneGrain {
            first_frame: 0,
            chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        };
        let mut scorer = FastMockScorer;
        let mut sigmas = SeedSigmas::new();
        let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter");
        let before = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);

        let sub_floor = [0.30 / 255.0; CURVE_KNOTS];
        fitter.apply_base_measurements(&[UnitMeasurement {
            unit_id: 0,
            luma_chunks: vec![synthetic_luma_chunk(24, sub_floor, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        }]);
        let after = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert_eq!(
            after, before,
            "sub-floor 0.30c base must leave cmd_luma untouched"
        );
    }

    // Subcase (c): active chroma with smooth-gradient TEMP (rho_1 >= 0.80) and 0.50c base.
    {
        let target_y = [2.0 / 255.0; CURVE_KNOTS];
        let target_c = [1.5 / 255.0; CURVE_KNOTS];
        let scene = SceneGrain {
            first_frame: 0,
            chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &white_lags())],
            chroma_chunks: vec![synthetic_chroma_chunk(
                24,
                target_c,
                target_c,
                5_000.0,
                &white_lags(),
                &white_lags(),
            )],
        };
        let chroma_opts = FitOptions::default()
            .with_chroma(true)
            .with_static_grain(StaticGrain::Off);
        let mut scorer = FastMockScorer;
        let mut sigmas = SeedSigmas::new();
        let mut fitter =
            ClosedLoopFitter::new(&[scene], &chroma_opts, &refine, &mut scorer).expect("chroma fitter");
        let before_cb = fitter.current_entries()[0].chroma.as_ref().expect("cb").clone();

        let smooth_field = ar_field(&ar1_weights(0.917), 320, 320, 902);
        let smooth_rec = cell_mean_removed_record(&smooth_field, 320, 320);
        let base_c = 0.50 / 255.0;
        let plane_table = pack_single_frame_table(base_c, &smooth_rec, &edges);
        let mut chroma_table = Vec::with_capacity(CHROMA_PLANES * FRAME_TABLE_LEN);
        chroma_table.extend_from_slice(&plane_table);
        chroma_table.extend_from_slice(&plane_table);

        let chroma_base_chunk = GrainChunk {
            frames: 1,
            frame_tables: chroma_table,
            frame_sigma: vec![base_c as f32; CHROMA_SIGMA_LEN],
            ..GrainChunk::empty()
        };

        fitter.apply_base_measurements(&[UnitMeasurement {
            unit_id: 0,
            luma_chunks: vec![GrainChunk::empty()],
            chroma_chunks: vec![chroma_base_chunk],
            luma_histogram: uniform_histogram(),
        }]);
        let entries_after = fitter.current_entries();
        let after_cb = entries_after[0].chroma.as_ref().expect("cb");
        assert_eq!(
            after_cb[0].points, before_cb[0].points,
            "smooth-gradient chroma base must not subtract from chroma cmd"
        );

        let entries = fitter.current_entries();
        let active = fitter.active_windows();
        let meas = mock_diff_measure_unit(
            active[0].unit_id,
            active[0].window_first,
            &entries,
            1.0,
            None,
            1.0,
            &mut sigmas,
        );
        let summary1 = fitter
            .apply_diff_pass_measurements(1, &[meas], &mut scorer)
            .expect("chroma pass 1");
        assert!(
            summary1.converged_units == 1 && summary1.max_error < 0.05,
            "chroma Pass 1 must converge cleanly: converged={}, max_error={:.4}",
            summary1.converged_units,
            summary1.max_error
        );
    }
}
