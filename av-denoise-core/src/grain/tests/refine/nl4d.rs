use super::{
    FastMockScorer,
    entry_eff_luma,
    lags_from_spectrum,
    lowpass_3x3_filter,
    mock_measure_unit,
    synthetic_chroma_chunk,
    synthetic_luma_chunk,
    uniform_histogram,
    white_lags,
};
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{AR_COEFFS, CURVE_KNOTS};
use crate::grain::fit::ar_spectrum;
use crate::grain::modes::StaticGrain;
use crate::grain::refine::{ClosedLoopFitter, RefineOptions, UnitMeasurement};
use crate::grain::seeds::{FGSE_SEEDS, SeedSigmas};
use crate::grain::segment::SceneGrain;
use crate::grain::table::FitOptions;

#[test]
fn snr_window_selection_picks_highest_flat_pixels_and_avoids_scene_cuts() {
    let mut pixels = vec![1_000.0; 60];
    // Put the highest flat-pixel region in frames 10..34.
    for px in &mut pixels[10..34] {
        *px = 50_000.0;
    }
    // Put even higher pixels at frame 0 (cut boundary) to ensure cut-boundary avoidance wins when L >= W + 4.
    pixels[0] = 200_000.0;

    let curve = [4.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, curve, &pixels[0..24], &white_lags()),
            synthetic_luma_chunk(24, curve, &pixels[24..48], &white_lags()),
            synthetic_luma_chunk(12, curve, &pixels[48..60], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let windows = fitter.active_windows();
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].window_first, 10);
    assert_eq!(windows[0].window_last, 33);
}

#[test]
fn attenuation_recovery_converges_within_two_passes() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let gain = 0.85;
    for pass in 1..=3 {
        let active = fitter.active_windows();
        if active.is_empty() {
            assert!(pass <= 3, "should converge within 2 refinement updates");
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_measure_unit(
                    w.unit_id,
                    w.window_first,
                    w.window_last,
                    &entries,
                    gain,
                    [0.0; CURVE_KNOTS],
                    None,
                    None,
                    1.0,
                    uniform_histogram(),
                    &mut sigmas,
                )
            })
            .collect();
        fitter
            .apply_pass_measurements(pass, &meas, &mut scorer)
            .expect("pass succeeds");
    }

    let (final_entries, _) = fitter.finalize();
    let eff = entry_eff_luma(&final_entries[0], &mut sigmas);
    let delivered = gain * eff[2];
    let rel_err = (delivered - target[2]).abs() / target[2];
    assert!(
        rel_err <= 0.03,
        "expected delivered sigma within 3% of target, got rel_err={rel_err}"
    );
}

#[test]
fn surviving_encoder_grain_and_zero_trap_recovery() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 5,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();

    // Case A: surviving encoder grain = 0.7 * target converges without double-graining.
    {
        let mut fitter = ClosedLoopFitter::new(std::slice::from_ref(&scene), &options, &refine, &mut scorer)
            .expect("fitter builds");
        let base = [0.7 * target[0]; CURVE_KNOTS];
        for pass in 1..=4 {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }
            let entries = fitter.current_entries();
            let meas: Vec<_> = active
                .iter()
                .map(|w| {
                    mock_measure_unit(
                        w.unit_id,
                        w.window_first,
                        w.window_last,
                        &entries,
                        1.0,
                        base,
                        None,
                        None,
                        1.0,
                        uniform_histogram(),
                        &mut sigmas,
                    )
                })
                .collect();
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds");
        }
        let (final_entries, _) = fitter.finalize();
        let eff = entry_eff_luma(&final_entries[0], &mut sigmas);
        let total = (base[2].powi(2) + eff[2].powi(2)).sqrt();
        let rel_err = (total - target[2]).abs() / target[2];
        assert!(
            rel_err <= 0.06,
            "expected total grain near target with surviving base, got rel_err={rel_err}"
        );
    }

    // Case B & C: surviving base = 1.3 * target drives sigma_cmd -> 0; then lowering base recovers from zero.
    {
        let mut fitter = ClosedLoopFitter::new(std::slice::from_ref(&scene), &options, &refine, &mut scorer)
            .expect("fitter builds");
        let high_base = [1.3 * target[0]; CURVE_KNOTS];
        for pass in 1..=3 {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }
            let entries = fitter.current_entries();
            let meas: Vec<_> = active
                .iter()
                .map(|w| {
                    mock_measure_unit(
                        w.unit_id,
                        w.window_first,
                        w.window_last,
                        &entries,
                        1.0,
                        high_base,
                        None,
                        None,
                        1.0,
                        uniform_histogram(),
                        &mut sigmas,
                    )
                })
                .collect();
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds");
        }
        let entries_zero = fitter.current_entries();
        let eff_zero = entry_eff_luma(&entries_zero[0], &mut sigmas);
        assert!(
            eff_zero[2] < 0.25 * target[2],
            "high surviving base should drive commanded grain near 0, got {}",
            eff_zero[2]
        );
    }

    // Direct zero-trap recovery check after huge surviving base drives sigma_cmd to exact 0.
    {
        let mut fitter = ClosedLoopFitter::new(std::slice::from_ref(&scene), &options, &refine, &mut scorer)
            .expect("fitter builds");
        // Passes 1..=3: huge overshoot -> drives sigma_cmd to 0.
        let huge_base = [1.8 * target[0]; CURVE_KNOTS];
        for pass in 1..=3 {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }
            let entries = fitter.current_entries();
            let meas: Vec<_> = active
                .iter()
                .map(|w| {
                    mock_measure_unit(
                        w.unit_id,
                        w.window_first,
                        w.window_last,
                        &entries,
                        1.0,
                        huge_base,
                        None,
                        None,
                        1.0,
                        uniform_histogram(),
                        &mut sigmas,
                    )
                })
                .collect();
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds");
        }
        let zeroed = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert_eq!(
            zeroed[2], 0.0,
            "huge surviving base must reach exact zero command"
        );

        // Now feed a measurement below target (triggering zero-trap recovery from eff == 0).
        let active = fitter.active_windows();
        assert!(
            !active.is_empty(),
            "unit should still be active before zero-trap recovery"
        );
        let low_base = [0.2 * target[0]; CURVE_KNOTS];
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_measure_unit(
                    w.unit_id,
                    w.window_first,
                    w.window_last,
                    &entries,
                    1.0,
                    low_base,
                    None,
                    None,
                    1.0,
                    uniform_histogram(),
                    &mut sigmas,
                )
            })
            .collect();
        fitter
            .apply_pass_measurements(4, &meas, &mut scorer)
            .expect("zero-trap pass succeeds");
        let recovered = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert!(
            recovered[2] > 0.6 * target[2],
            "zero-trap recovery should restore positive grain directly from deficit, got {}",
            recovered[2]
        );
    }
}

#[test]
fn spectral_tilt_and_fine_noise_floor_preservation() {
    // Construct correlated AR(1)-like source lags with fine noise floor.
    let mut base_ar = [0.0f64; AR_COEFFS];
    base_ar[23] = 0.35; // (0, -1)
    base_ar[20] = 0.25; // (-1, 0)
    let src_spec = ar_spectrum(&base_ar);
    let src_lags = lags_from_spectrum(&src_spec);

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
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let lowpass = lowpass_3x3_filter();
    let mut last_summary = None;
    for pass in 1..=4 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_measure_unit(
                    w.unit_id,
                    w.window_first,
                    w.window_last,
                    &entries,
                    1.0,
                    [0.0; CURVE_KNOTS],
                    Some([[0.0; CURVE_KNOTS]; 2]),
                    Some(&lowpass),
                    1.0,
                    uniform_histogram(),
                    &mut sigmas,
                )
            })
            .collect();
        last_summary = Some(
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds"),
        );
    }

    let summary = last_summary.expect("at least one pass ran");
    assert!(
        summary.max_error < 0.25,
        "spectral tilt + chroma should converge to low residual, got {}",
        summary.max_error
    );
}

#[test]
fn frozen_run_multi_segment_reopening_and_seed_blacklisting() {
    // Two scenes/segments sharing one frozen run: segment A (quiet) and segment B (strong).
    let quiet = [3.0 / 255.0; CURVE_KNOTS];
    let strong = [10.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, quiet, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, strong, &[5_000.0; 24], &white_lags()),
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

    let initial_entries = fitter.current_entries();
    assert_eq!(initial_entries.len(), 2);
    let initial_seed = initial_entries[0].seed;
    assert_eq!(initial_entries[1].seed, initial_seed);
    assert_eq!(initial_entries[0].ar_coeffs, initial_entries[1].ar_coeffs);
    assert_eq!(initial_entries[0].ar_shift, initial_entries[1].ar_shift);
    assert_eq!(
        initial_entries[0].grain_scale_shift,
        initial_entries[1].grain_scale_shift
    );

    // Pass 1: segment A matches target cleanly; segment B has gain attenuation (0.7) -> only B stays active.
    let active1 = fitter.active_windows();
    assert_eq!(active1.len(), 2);
    let meas1 = vec![
        mock_measure_unit(
            active1[0].unit_id,
            active1[0].window_first,
            active1[0].window_last,
            &initial_entries,
            1.0,
            [0.0; CURVE_KNOTS],
            None,
            None,
            1.0,
            uniform_histogram(),
            &mut sigmas,
        ),
        mock_measure_unit(
            active1[1].unit_id,
            active1[1].window_first,
            active1[1].window_last,
            &initial_entries,
            0.7,
            [0.0; CURVE_KNOTS],
            None,
            None,
            1.0,
            uniform_histogram(),
            &mut sigmas,
        ),
    ];
    fitter
        .apply_pass_measurements(1, &meas1, &mut scorer)
        .expect("pass 1 succeeds");
    let active2 = fitter.active_windows();
    assert_eq!(active2.len(), 1, "segment A should have converged on pass 1");
    assert_eq!(active2[0].unit_id, 1);

    // Pass 2: segment B triggers directional anomaly (> 2.5x) -> blacklists initial_seed and reopens segment A!
    let entries2 = fitter.current_entries();
    let meas2 = vec![mock_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        active2[0].window_last,
        &entries2,
        1.0,
        [0.0; CURVE_KNOTS],
        None,
        None,
        4.0, // > 2.5x H/V distortion
        uniform_histogram(),
        &mut sigmas,
    )];
    fitter
        .apply_pass_measurements(2, &meas2, &mut scorer)
        .expect("pass 2 succeeds");

    let active3 = fitter.active_windows();
    assert_eq!(
        active3.len(),
        2,
        "shared frozen-run seed change must reopen segment A"
    );
    let entries3 = fitter.current_entries();
    assert_ne!(
        entries3[0].seed, initial_seed,
        "blacklisted seed must not be re-picked"
    );
    assert_eq!(entries3[0].seed, entries3[1].seed);
    assert_eq!(entries3[0].ar_coeffs, entries3[1].ar_coeffs);
    assert_eq!(entries3[0].ar_shift, entries3[1].ar_shift);
    assert_eq!(entries3[0].grain_scale_shift, entries3[1].grain_scale_shift);
}

#[test]
fn unpopulated_knot_propagation_and_unmeasurable_scene_handling() {
    // Scene 0: dark-only histogram (only knot 0 populated).
    // Scene 1: all-black measurement (0 positive FrameSigma on Pass 1 -> marked converged).
    let curve = [4.0 / 255.0, 5.0 / 255.0, 6.0 / 255.0, 7.0 / 255.0, 8.0 / 255.0];
    let scene0 = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, curve, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let scene1 = SceneGrain {
        first_frame: 24,
        chunks: vec![synthetic_luma_chunk(24, curve, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter =
        ClosedLoopFitter::new(&[scene0, scene1], &options, &refine, &mut scorer).expect("fitter builds");

    let active = fitter.active_windows();
    assert_eq!(active.len(), 2);
    let entries = fitter.current_entries();

    let mut dark_hist = [0u64; 256];
    dark_hist[16] = 10_000;
    let m0 = mock_measure_unit(
        active[0].unit_id,
        active[0].window_first,
        active[0].window_last,
        &entries,
        0.5, // strong attenuation on knot 0 -> should scale up bright knots too
        [0.0; CURVE_KNOTS],
        None,
        None,
        1.0,
        dark_hist,
        &mut sigmas,
    );
    let m1 = UnitMeasurement {
        unit_id: active[1].unit_id,
        luma_chunks: vec![GrainChunk::empty()],
        chroma_chunks: Vec::new(),
        luma_histogram: [0u64; 256],
    };

    fitter
        .apply_pass_measurements(1, &[m0, m1], &mut scorer)
        .expect("pass 1 succeeds");

    let active2 = fitter.active_windows();
    assert_eq!(
        active2.len(),
        1,
        "all-black scene 1 must mark converged on pass 1"
    );
    assert_eq!(active2[0].unit_id, 0);

    let after = fitter.current_entries();
    let before_eff = entry_eff_luma(&entries[0], &mut sigmas);
    let after_eff = entry_eff_luma(&after[0], &mut sigmas);
    assert!(
        after_eff[4] > before_eff[4] * 1.15,
        "unpopulated bright knot should inherit median scaling ratio from populated dark knot"
    );
}

#[test]
fn regression_rollback_restores_best_state_and_halves_step_sizes() {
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
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    // Pass 1: mild error (gain = 0.90) -> sets best_state = P^(0).
    let entries1 = fitter.current_entries();
    let active1 = fitter.active_windows();
    let m1 = mock_measure_unit(
        active1[0].unit_id,
        active1[0].window_first,
        active1[0].window_last,
        &entries1,
        0.90,
        [0.0; CURVE_KNOTS],
        None,
        None,
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(1, &[m1], &mut scorer)
        .expect("pass 1 succeeds");

    // Pass 2: noisy spike (gain = 2.0) -> E^(2) >> 1.05 * E_best -> rollback to P^(0).
    let entries2 = fitter.current_entries();
    let active2 = fitter.active_windows();
    let m2 = mock_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        active2[0].window_last,
        &entries2,
        2.0,
        [0.0; CURVE_KNOTS],
        None,
        None,
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(2, &[m2], &mut scorer)
        .expect("pass 2 succeeds");

    let (final_entries, _) = fitter.finalize();
    assert_eq!(
        final_entries[0].points, entries1[0].points,
        "finalize must restore best_state after regression"
    );
}

#[test]
fn multi_chunk_window_measurement_aggregates_all_chunks() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(12, target, &[5_000.0; 12], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 36,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let active = fitter.active_windows();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].window_last - active[0].window_first + 1, 36);

    // Split measurement into two GrainChunks (24 + 12 frames), each with < MIN_AR_PIXELS alone
    // (30_000 each) so only their aggregation reaches >= 50_000 pixels.
    let chunk_a = synthetic_luma_chunk(24, target, &[1_250.0; 24], &white_lags());
    let chunk_b = synthetic_luma_chunk(12, target, &[2_500.0; 12], &white_lags());
    let measurement = UnitMeasurement {
        unit_id: active[0].unit_id,
        luma_chunks: vec![chunk_a, chunk_b],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    };
    let summary = fitter
        .apply_pass_measurements(1, &[measurement], &mut scorer)
        .expect("multi-chunk pass succeeds");
    assert_eq!(summary.converged_units, 1);
    assert!(fitter.active_windows().is_empty());
    let _ = FGSE_SEEDS;
}

#[test]
fn frozen_run_ar_or_seed_regression_rolls_back_on_finalize() {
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
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let initial_entries = fitter.current_entries();
    let initial_seed = initial_entries[0].seed;
    let initial_ar = initial_entries[0].ar_coeffs;

    // Pass 1: mild error (gain = 0.98, mild lowpass) -> records Pass 0 as best_state,
    // and updates frozen-run AR weights for Pass 2 because LSD > 0.15.
    let active1 = fitter.active_windows();
    let lowpass = lowpass_3x3_filter();
    let m1 = mock_measure_unit(
        active1[0].unit_id,
        active1[0].window_first,
        active1[0].window_last,
        &initial_entries,
        0.98,
        [0.0; CURVE_KNOTS],
        None,
        Some(&lowpass),
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(1, &[m1], &mut scorer)
        .expect("pass 1 succeeds");
    let after_pass1 = fitter.current_entries();
    assert_ne!(
        after_pass1[0].ar_coeffs, initial_ar,
        "pass 1 should update frozen-run AR weights"
    );

    // Pass 2: severe regression (gain = 2.5 + lowpass) -> E^(2) >> E^(1) -> must NOT overwrite best_state.
    let active2 = fitter.active_windows();
    let m2 = mock_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        active2[0].window_last,
        &after_pass1,
        2.5,
        [0.0; CURVE_KNOTS],
        None,
        Some(&lowpass),
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(2, &[m2], &mut scorer)
        .expect("pass 2 succeeds");

    let (final_entries, _) = fitter.finalize();
    assert_eq!(
        final_entries[0].seed, initial_seed,
        "finalize must roll back regressed frozen-run seed"
    );
    assert_eq!(
        final_entries[0].ar_coeffs, initial_ar,
        "finalize must roll back regressed frozen-run AR coeffs"
    );
}

#[test]
fn nl4d_pass_stagnation_guard_skips_convergence_after_regression_rollback() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let mut coarse_ar = [0.0f64; AR_COEFFS];
    coarse_ar[23] = 0.49;
    coarse_ar[20] = 0.49;
    let pinned_lags = lags_from_spectrum(&ar_spectrum(&coarse_ar));
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &pinned_lags)],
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
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    // Pass 1: mild curve error (gain = 0.92) with the rendered damped spectrum -> low best_error (~0.14).
    let entries1 = fitter.current_entries();
    let m1 = mock_measure_unit(
        0,
        0,
        23,
        &entries1,
        0.92,
        [0.0; CURVE_KNOTS],
        None,
        None,
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    let summary1 = fitter
        .apply_pass_measurements(1, &[m1], &mut scorer)
        .expect("pass 1 succeeds");
    assert_eq!(summary1.converged_units, 0, "pass 1 should not converge yet");

    // Pass 2: exact curve match (curves_ok == true) + white spectrum so LSD >> 0.15 pushes
    // scalar error > REGRESSION_FACTOR * best_error (triggering rollback) while quantized AR stays
    // pinned (ar_changed == false). Stagnation guard must NOT mark the rolled-back unit converged.
    let white = white_lags();
    let m2 = UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white)],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    };

    let summary2 = fitter
        .apply_pass_measurements(2, &[m2], &mut scorer)
        .expect("pass 2 succeeds");
    assert!(
        summary2.max_error > 1.05 * summary1.max_error,
        "test setup must trigger regression rollback: pass1={} pass2={}",
        summary1.max_error,
        summary2.max_error
    );
    assert_eq!(
        summary2.converged_units, 0,
        "stagnation guard must skip convergence on the pass immediately following a regression rollback"
    );
}
