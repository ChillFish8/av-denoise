use super::super::super::consts::{AR_COEFFS, CURVE_KNOTS};
use super::super::super::fit::ar_spectrum;
use super::super::super::modes::StaticGrain;
use super::super::super::refine::{ClosedLoopFitter, RefineOptions, UnitMeasurement};
use super::super::super::seeds::SeedSigmas;
use super::super::super::segment::SceneGrain;
use super::super::super::table::{FitOptions, build_table_with_scorer, format_table};
use super::{
    FastMockScorer,
    entry_eff_chroma,
    entry_eff_luma,
    lags_from_spectrum,
    synthetic_chroma_chunk_with_sigma,
    synthetic_luma_chunk,
    synthetic_luma_chunk_with_sigma,
    uniform_histogram,
    white_lags,
};

#[test]
fn new_with_progress_reports_monotonic_bounded_updates() {
    let curve_a = [4.0 / 255.0; CURVE_KNOTS];
    let curve_b = [6.0 / 255.0; CURVE_KNOTS];
    let curve_c = [8.0 / 255.0; CURVE_KNOTS];
    let scenes = vec![
        SceneGrain {
            first_frame: 0,
            chunks: vec![synthetic_luma_chunk(24, curve_a, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        },
        SceneGrain {
            first_frame: 24,
            chunks: vec![synthetic_luma_chunk(24, curve_b, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        },
        SceneGrain {
            first_frame: 48,
            chunks: vec![synthetic_luma_chunk(24, curve_c, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        },
    ];
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;

    // Fresh mode: each scene's fresh part advances progress from (0, total) to (total, total).
    let fresh_opts = FitOptions::default().with_static_grain(StaticGrain::Off);
    let mut fresh_events = Vec::new();
    let _fitter = ClosedLoopFitter::new_with_progress(
        &scenes,
        &fresh_opts,
        &refine,
        &mut scorer,
        &mut |done, total| fresh_events.push((done, total)),
    )
    .expect("fresh fitter builds");
    assert!(
        !fresh_events.is_empty(),
        "progress callback must be invoked at least once"
    );
    let fresh_total = fresh_events[0].1;
    assert!(
        fresh_total >= 3,
        "expected total >= 3 for 3 fresh scenes, got {fresh_total}"
    );
    let expected_fresh: Vec<(usize, usize)> = (0..=fresh_total).map(|done| (done, fresh_total)).collect();
    assert_eq!(fresh_events, expected_fresh);

    // Frozen mode: frozen runs advance progress from (0, total) to (total, total).
    let frozen_opts = FitOptions::default().with_static_grain(StaticGrain::All);
    let mut frozen_events = Vec::new();
    let _fitter = ClosedLoopFitter::new_with_progress(
        &scenes,
        &frozen_opts,
        &refine,
        &mut scorer,
        &mut |done, total| frozen_events.push((done, total)),
    )
    .expect("frozen fitter builds");
    let frozen_total = frozen_events[0].1;
    assert!(
        frozen_total > 0,
        "expected total > 0 for frozen scenes, got {frozen_total}"
    );
    let expected_frozen: Vec<(usize, usize)> = (0..=frozen_total).map(|done| (done, frozen_total)).collect();
    assert_eq!(frozen_events, expected_frozen);

    // Empty input: reports (0, 0).
    let mut empty_events = Vec::new();
    let _fitter =
        ClosedLoopFitter::new_with_progress(&[], &fresh_opts, &refine, &mut scorer, &mut |done, total| {
            empty_events.push((done, total))
        })
        .expect("empty fitter builds");
    assert_eq!(empty_events, vec![(0, 0)]);
}

#[test]
fn open_loop_and_closed_loop_apply_identical_lever_arm_guard_to_luma_and_chroma() {
    let luma_curve = [0.42, 1.58, 0.77, 0.86, 0.74].map(|v| v / 255.0);
    let chroma_curve = [0.40, 1.60, 0.80, 0.80, 0.75].map(|v| v / 255.0);
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk_with_sigma(
            24,
            0.81 / 255.0,
            luma_curve,
            10_000.0,
            &white_lags(),
        )],
        chroma_chunks: vec![synthetic_chroma_chunk_with_sigma(
            24,
            [0.80 / 255.0; 2],
            [chroma_curve; 2],
            10_000.0,
            &white_lags(),
        )],
    };

    let options = FitOptions::default()
        .with_chroma(true)
        .with_static_grain(StaticGrain::All);
    let mut open_scorer = FastMockScorer;
    let open_loop =
        build_table_with_scorer(std::slice::from_ref(&scene), (24, 1), &options, &mut open_scorer)
            .expect("open-loop table builds");

    let mut closed_scorer = FastMockScorer;
    let fitter = ClosedLoopFitter::new(&[scene], &options, &RefineOptions::default(), &mut closed_scorer)
        .expect("closed-loop fitter builds");
    let closed_entries = fitter.current_entries();
    let closed_text = format_table(&closed_entries, (24, 1));

    assert_eq!(
        closed_text, open_loop.text,
        "open-loop and Pass-0 closed-loop tables must match identically"
    );

    let mut sigmas = SeedSigmas::new();
    let eff_luma = entry_eff_luma(&closed_entries[0], &mut sigmas);
    let k64_8bit = eff_luma[1] * 255.0;
    assert!(
        (k64_8bit - 0.81).abs() < 0.15,
        "luma k64 must reflect guarded ~0.81 level, not unguarded 1.58 spike (got {k64_8bit:.3})"
    );

    for plane in 0..2 {
        let eff_chroma = entry_eff_chroma(&closed_entries[0], plane, &mut sigmas);
        let ck64_8bit = eff_chroma[1] * 255.0;
        assert!(
            (ck64_8bit - 0.80).abs() < 0.15,
            "chroma plane {plane} k64 must reflect guarded ~0.80 level, not 1.60 spike (got {ck64_8bit:.3})"
        );
    }
}

#[test]
fn pass0_base_measurement_guards_leveraged_shadow_spike() {
    let target = [1.2 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk_with_sigma(
            24,
            1.2 / 255.0,
            target,
            10_000.0,
            &white_lags(),
        )],
        chroma_chunks: vec![synthetic_chroma_chunk_with_sigma(
            24,
            [1.2 / 255.0; 2],
            [target; 2],
            10_000.0,
            &white_lags(),
        )],
    };

    let options = FitOptions::default()
        .with_chroma(true)
        .with_static_grain(StaticGrain::All);
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &RefineOptions::default(), &mut scorer)
        .expect("fitter builds");

    let spiked_base = [0.42, 1.58, 0.77, 0.86, 0.74].map(|v| v / 255.0);
    let base_meas = UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![synthetic_luma_chunk_with_sigma(
            24,
            0.81 / 255.0,
            spiked_base,
            10_000.0,
            &white_lags(),
        )],
        chroma_chunks: vec![synthetic_chroma_chunk_with_sigma(
            24,
            [0.81 / 255.0; 2],
            [spiked_base; 2],
            10_000.0,
            &white_lags(),
        )],
        luma_histogram: uniform_histogram(),
    };

    let summary = fitter.apply_base_measurements(&[base_meas]);
    assert_eq!(
        summary.converged_units, 0,
        "leveraged base spike must not prematurely floor-saturate the unit"
    );

    let entries = fitter.current_entries();
    let mut sigmas = SeedSigmas::new();
    let expected_k64 = (1.2_f64.powi(2) - 0.81_f64.powi(2)).sqrt(); // ≈ 0.885
    let luma_k64 = entry_eff_luma(&entries[0], &mut sigmas)[1] * 255.0;
    assert!(
        (luma_k64 - expected_k64).abs() < 0.15,
        "luma k64 after Pass-0 base subtraction should be ~{expected_k64:.3}, not 0.0 (got {luma_k64:.3})"
    );
    for plane in 0..2 {
        let chroma_k64 = entry_eff_chroma(&entries[0], plane, &mut sigmas)[1] * 255.0;
        assert!(
            (chroma_k64 - expected_k64).abs() < 0.15,
            "chroma plane {plane} k64 should be ~{expected_k64:.3}, not 0.0 (got {chroma_k64:.3})"
        );
    }
}

#[test]
fn closed_loop_multi_scene_frozen_run_fits_distinct_per_scene_ar_and_seed() {
    let target = [4.0 / 255.0; CURVE_KNOTS];
    let fine_scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let mut coarse_w = [0.0f64; AR_COEFFS];
    coarse_w[AR_COEFFS - 1] = 0.35;
    coarse_w[AR_COEFFS - 7] = 0.35;
    let coarse_lags = lags_from_spectrum(&ar_spectrum(&coarse_w));
    let coarse_scene = SceneGrain {
        first_frame: 48,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &coarse_lags)],
        chroma_chunks: Vec::new(),
    };

    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let mut scorer = FastMockScorer;
    let fitter = ClosedLoopFitter::new(
        &[fine_scene, coarse_scene],
        &options,
        &RefineOptions::default(),
        &mut scorer,
    )
    .expect("fitter builds");

    let entries = fitter.current_entries();
    assert_eq!(entries.len(), 2);
    assert_ne!(
        entries[0].ar_coeffs, entries[1].ar_coeffs,
        "closed-loop frozen run must fit distinct AR filters per scene"
    );
    assert_ne!(
        entries[0].seed, entries[1].seed,
        "closed-loop frozen run must avoid immediate seed repeat across scenes"
    );
}
