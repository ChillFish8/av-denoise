use super::{
    FastMockScorer,
    entry_eff_chroma,
    entry_eff_luma,
    lags_from_spectrum,
    synthetic_chroma_chunk,
    synthetic_luma_chunk,
    uniform_histogram,
    white_lags,
};
use crate::grain::consts::{AR_COEFFS, CURVE_KNOTS, LAG_COUNT};
use crate::grain::diff_measure::{DiffPlaneMeasurement, DiffUnitMeasurement};
use crate::grain::fit::{SPECTRUM_STEPS, ar_spectrum};
use crate::grain::modes::StaticGrain;
use crate::grain::refine::{ClosedLoopFitter, RefineOptions};
use crate::grain::seeds::SeedSigmas;
use crate::grain::segment::{FittedEntry, SceneGrain};
use crate::grain::table::FitOptions;

/// Builds a 64x64 spectrum `exp(amp * cos(wx))` whose RMS log-spectral distance vs white is
/// `amp / sqrt(2)`.
fn cosine_log_spectrum(amp: f64) -> Vec<f64> {
    let step = std::f64::consts::TAU / SPECTRUM_STEPS as f64;
    let mut spec = Vec::with_capacity(SPECTRUM_STEPS * SPECTRUM_STEPS);
    for _row in 0..SPECTRUM_STEPS {
        for col in 0..SPECTRUM_STEPS {
            let wx = col as f64 * step;
            spec.push((amp * wx.cos()).exp());
        }
    }

    spec
}

/// Builds a 1D AR(2) lag vector (`ar_shift = 6`, step `1/64`) whose quantized AR is sensitive
/// in LSD to sub-quantization weight shifts.
fn ar2_lags(w1: f64, w2: f64) -> [f64; LAG_COUNT] {
    let mut ar = [0.0f64; AR_COEFFS];
    ar[23] = w1;
    ar[22] = w2;
    lags_from_spectrum(&ar_spectrum(&ar))
}

fn scaled_lags(lags: &[f64; LAG_COUNT], sigma: f64) -> [f64; LAG_COUNT] {
    let lag0 = lags[0].max(1e-12);
    let var = sigma * sigma;
    lags.map(|val| (val / lag0) * var)
}

fn build_diff_measurement(
    unit_id: usize,
    entry: &FittedEntry,
    luma_gain: f64,
    luma_lags: &[f64; LAG_COUNT],
    chroma_lags: Option<[&[f64; LAG_COUNT]; 2]>,
    sigmas: &mut SeedSigmas,
) -> DiffUnitMeasurement {
    let eff_luma = entry_eff_luma(entry, sigmas);
    let sigma_y = eff_luma.map(|val| val * luma_gain);
    let luma = DiffPlaneMeasurement {
        frame_sigma: sigma_y[2],
        sigma_curve: sigma_y,
        populated: [true; CURVE_KNOTS],
        autocov: scaled_lags(luma_lags, sigma_y[2]),
        autocov_pixels: 120_000.0,
    };

    let chroma = chroma_lags.map(|c_lags| {
        let mut planes = Vec::with_capacity(2);
        for (plane, lags) in c_lags.into_iter().enumerate() {
            let eff_c = entry_eff_chroma(entry, plane, sigmas);
            planes.push(DiffPlaneMeasurement {
                frame_sigma: eff_c[2],
                sigma_curve: eff_c,
                populated: [true; CURVE_KNOTS],
                autocov: scaled_lags(lags, eff_c[2]),
                autocov_pixels: 80_000.0,
            });
        }

        [planes.remove(0), planes.remove(0)]
    });

    DiffUnitMeasurement {
        unit_id,
        luma,
        chroma,
        luma_histogram: uniform_histogram(),
    }
}

#[test]
fn chroma_lsd_between_luma_and_chroma_tol_converges_on_pass1() {
    let target_y = [6.0 / 255.0; CURVE_KNOTS];
    let target_c = [4.0 / 255.0; CURVE_KNOTS];
    let white = white_lags();
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &white)],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24, target_c, target_c, 5_000.0, &white, &white,
        )],
    };
    let options = FitOptions::default()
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

    // RMS(ln S) = 0.34 / sqrt(2) ~= 0.240, strictly between AR_LSD_TOL (0.15) and CHROMA_AR_LSD_TOL (0.32).
    let mild_chroma_spec = cosine_log_spectrum(0.34);
    let mild_chroma_lags = lags_from_spectrum(&mild_chroma_spec);
    let entries = fitter.current_entries();
    let meas = build_diff_measurement(
        0,
        &entries[0],
        1.0,
        &white,
        Some([&mild_chroma_lags, &mild_chroma_lags]),
        &mut sigmas,
    );

    let summary = fitter
        .apply_diff_pass_measurements(1, &[meas], &mut scorer)
        .expect("diff pass 1 succeeds");
    assert_eq!(
        summary.converged_units, 1,
        "chroma LSD ~= 0.24 (<= 0.32) should converge on Pass 1"
    );
    assert!(
        fitter.active_windows().is_empty(),
        "no active windows should remain after Pass 1 convergence"
    );
}

#[test]
fn chroma_lsd_above_chroma_tol_refines_chroma_ar() {
    let target_y = [6.0 / 255.0; CURVE_KNOTS];
    let target_c = [4.0 / 255.0; CURVE_KNOTS];
    let white = white_lags();
    let mut coarse_ar = [0.0f64; AR_COEFFS];
    coarse_ar[23] = 0.35;
    coarse_ar[20] = 0.35;
    let coarse_lags = lags_from_spectrum(&ar_spectrum(&coarse_ar));

    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &white)],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24,
            target_c,
            target_c,
            5_000.0,
            &coarse_lags,
            &coarse_lags,
        )],
    };
    let options = FitOptions::default()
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

    let initial_entries = fitter.current_entries();
    let initial_chroma_ar: Vec<_> = initial_entries[0]
        .chroma
        .as_ref()
        .expect("chroma present")
        .iter()
        .map(|plane| plane.ar_coeffs)
        .collect();

    // Measure white chroma against coarse target chroma -> severe LSD > 0.50.
    let meas = build_diff_measurement(
        0,
        &initial_entries[0],
        1.0,
        &white,
        Some([&white, &white]),
        &mut sigmas,
    );

    let summary = fitter
        .apply_diff_pass_measurements(1, &[meas], &mut scorer)
        .expect("diff pass 1 succeeds");
    assert_eq!(
        summary.converged_units, 0,
        "severe chroma LSD (> 0.32) with non-stagnant AR must not converge on Pass 1"
    );

    let updated_entries = fitter.current_entries();
    let updated_chroma_ar: Vec<_> = updated_entries[0]
        .chroma
        .as_ref()
        .expect("chroma present")
        .iter()
        .map(|plane| plane.ar_coeffs)
        .collect();
    assert_ne!(
        updated_chroma_ar, initial_chroma_ar,
        "chroma AR coefficients must be updated when chroma LSD exceeds CHROMA_AR_LSD_TOL"
    );
}

#[test]
fn stagnant_quantized_ar_with_converged_curves_converges_immediately() {
    // Fresh unit (`StaticGrain::Off`) with white luma target and coarse chroma AR forcing
    // `ar_shift = 6` (step `1/64`). Measuring a narrow-peak resonant 2D luma spectrum gives
    // `lsd_y > AR_LSD_TOL (0.15)` while `.clamp(0.5, 2.0)` in `spectral_ratio_ar_update` keeps
    // every luma weight delta below half a quantization step (`< 1/128`), so quantized
    // `(ar_coeffs, ar_shift, grain_scale_shift, chroma_coeffs)` stays identical (`ar_changed == false`).
    let target_y = [6.0 / 255.0; CURVE_KNOTS];
    let target_c = [4.0 / 255.0; CURVE_KNOTS];
    let white = white_lags();
    let coarse_chroma_lags = ar2_lags(1.20, -0.35);
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &white)],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24,
            target_c,
            target_c,
            5_000.0,
            &coarse_chroma_lags,
            &coarse_chroma_lags,
        )],
    };
    let options = FitOptions::default()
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

    let initial_entries = fitter.current_entries();
    assert_eq!(
        initial_entries[0].ar_shift, 6,
        "chroma AR should force ar_shift = 6"
    );
    let chroma_entries = initial_entries[0].chroma.as_ref().expect("chroma present");
    let cb_ar = chroma_entries[0]
        .ar_coeffs
        .map(|coeff| coeff as f64 / (1u32 << initial_entries[0].ar_shift) as f64);
    let cr_ar = chroma_entries[1]
        .ar_coeffs
        .map(|coeff| coeff as f64 / (1u32 << initial_entries[0].ar_shift) as f64);
    let cb_lags = lags_from_spectrum(&ar_spectrum(&cb_ar));
    let cr_lags = lags_from_spectrum(&ar_spectrum(&cr_ar));

    let mut narrow_peak_ar = [0.0f64; AR_COEFFS];
    narrow_peak_ar[23] = 0.4998;
    narrow_peak_ar[20] = 0.4998;
    let narrow_peak_lags = lags_from_spectrum(&ar_spectrum(&narrow_peak_ar));

    let meas = build_diff_measurement(
        0,
        &initial_entries[0],
        1.0,
        &narrow_peak_lags,
        Some([&cb_lags, &cr_lags]),
        &mut sigmas,
    );

    let summary = fitter
        .apply_diff_pass_measurements(1, &[meas], &mut scorer)
        .expect("diff pass 1 succeeds");
    assert!(
        summary.max_error > 0.35 * 0.15,
        "test setup must have lsd_y > AR_LSD_TOL (0.15) so convergence requires stagnation guard; max_error={}",
        summary.max_error
    );
    let updated_entries = fitter.current_entries();
    assert_eq!(
        updated_entries[0].ar_coeffs, initial_entries[0].ar_coeffs,
        "fresh-unit luma quantized AR must remain unchanged"
    );
    assert_eq!(
        updated_entries[0].ar_shift, initial_entries[0].ar_shift,
        "fresh-unit ar_shift must remain unchanged"
    );
    assert_eq!(
        updated_entries[0].grain_scale_shift, initial_entries[0].grain_scale_shift,
        "fresh-unit grain_scale_shift must remain unchanged"
    );
    assert_eq!(
        summary.converged_units, 1,
        "fresh unit with stagnant quantized AR and converged curves must converge on Pass 1"
    );
    assert!(
        fitter.active_windows().is_empty(),
        "stagnant fresh unit should not spin Passes 2..=3"
    );
}

#[test]
fn stagnant_frozen_run_ar_with_converged_curves_converges_immediately() {
    // Two segments in one frozen run with opposite spectral tilts (positive vs negative cosine
    // log-spectrum). Each segment has lsd_y > AR_LSD_TOL (0.15) with converged sigma curves,
    // while their pooled autocovariance cancels to white so quantized AR stays unchanged
    // (`run_changed == false`), triggering the stagnation guard on Pass 1.
    let quiet_y = [3.0 / 255.0; CURVE_KNOTS];
    let strong_y = [10.0 / 255.0; CURVE_KNOTS];
    let white = white_lags();
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, quiet_y, &[5_000.0; 24], &white),
            synthetic_luma_chunk(24, strong_y, &[5_000.0; 24], &white),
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
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let entries = fitter.current_entries();
    assert_eq!(entries.len(), 2, "expected two segments in frozen run");
    // Construct opposite lag-(0, 1) perturbations around the initial AR autocovariance so each
    // segment has lsd_y > AR_LSD_TOL (0.15), while the variance-weighted pooled autocovariance
    // cancels the perturbation identically (3^2 * 100_000 == 10^2 * 9_000 -> run_changed == false).
    let init_ar_f64 = entries[0]
        .ar_coeffs
        .map(|coeff| coeff as f64 / (1u32 << entries[0].ar_shift) as f64);
    let base_lags = lags_from_spectrum(&ar_spectrum(&init_ar_f64));
    let lag01_idx = crate::grain::consts::LAGS
        .iter()
        .position(|&(dy, dx)| dy == 0 && dx == 1)
        .expect("LAGS contains (0, 1)");
    let mut pos_lags = base_lags;
    let mut neg_lags = base_lags;
    pos_lags[lag01_idx] += 0.25 * base_lags[0];
    neg_lags[lag01_idx] -= 0.25 * base_lags[0];
    let mut m0 = build_diff_measurement(0, &entries[0], 1.0, &pos_lags, None, &mut sigmas);
    let mut m1 = build_diff_measurement(1, &entries[1], 1.0, &neg_lags, None, &mut sigmas);
    m0.luma.autocov_pixels = 1_000_000.0;
    m1.luma.autocov_pixels = 1_000_000.0 * (m0.luma.autocov[0] / m1.luma.autocov[0]);
    let meas = vec![m0, m1];

    let summary = fitter
        .apply_diff_pass_measurements(1, &meas, &mut scorer)
        .expect("diff pass 1 succeeds");
    assert!(
        summary.max_error > 0.35 * 0.15,
        "test setup must have lsd_y > AR_LSD_TOL (0.15) so convergence requires stagnation guard; max_error={}",
        summary.max_error
    );
    assert_eq!(
        fitter.current_entries()[0].ar_coeffs,
        entries[0].ar_coeffs,
        "pooled frozen-run quantized AR coefficients must remain unchanged"
    );
    assert_eq!(
        summary.converged_units, 2,
        "stagnant quantized AR with converged sigma curves must converge via stagnation guard on Pass 1"
    );
    assert!(
        fitter.active_windows().is_empty(),
        "stagnant units should not spin Passes 2..=3"
    );
}

#[test]
fn stagnant_quantized_ar_with_unconverged_curves_does_not_converge() {
    let target_y = [6.0 / 255.0; CURVE_KNOTS];
    let target_c = [4.0 / 255.0; CURVE_KNOTS];
    let white = white_lags();
    let coarse_chroma_lags = ar2_lags(1.20, -0.35);
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &white)],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24,
            target_c,
            target_c,
            5_000.0,
            &coarse_chroma_lags,
            &coarse_chroma_lags,
        )],
    };
    let options = FitOptions::default()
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

    let initial_entries = fitter.current_entries();
    let initial_eff = entry_eff_luma(&initial_entries[0], &mut sigmas);
    let chroma_entries = initial_entries[0].chroma.as_ref().expect("chroma present");
    let cb_ar = chroma_entries[0]
        .ar_coeffs
        .map(|coeff| coeff as f64 / (1u32 << initial_entries[0].ar_shift) as f64);
    let cr_ar = chroma_entries[1]
        .ar_coeffs
        .map(|coeff| coeff as f64 / (1u32 << initial_entries[0].ar_shift) as f64);
    let cb_lags = lags_from_spectrum(&ar_spectrum(&cb_ar));
    let cr_lags = lags_from_spectrum(&ar_spectrum(&cr_ar));

    let mut narrow_peak_ar = [0.0f64; AR_COEFFS];
    narrow_peak_ar[23] = 0.4998;
    narrow_peak_ar[20] = 0.4998;
    let narrow_peak_lags = lags_from_spectrum(&ar_spectrum(&narrow_peak_ar));

    // Same pinned AR perturbation, but measured sigma curve is 25% below target (curves_ok == false).
    let meas = build_diff_measurement(
        0,
        &initial_entries[0],
        0.75,
        &narrow_peak_lags,
        Some([&cb_lags, &cr_lags]),
        &mut sigmas,
    );

    let summary = fitter
        .apply_diff_pass_measurements(1, &[meas], &mut scorer)
        .expect("diff pass 1 succeeds");
    let updated_entries = fitter.current_entries();
    assert_eq!(
        updated_entries[0].ar_coeffs, initial_entries[0].ar_coeffs,
        "test setup must keep quantized AR unchanged to exercise stagnation guard"
    );
    assert_eq!(
        summary.converged_units, 0,
        "stagnant AR must NOT converge when sigma curves are still unconverged"
    );

    let updated_eff = entry_eff_luma(&updated_entries[0], &mut sigmas);
    assert!(
        updated_eff[2] > initial_eff[2],
        "cmd_luma must be updated upward for Pass 2: before={} after={}",
        initial_eff[2],
        updated_eff[2]
    );
}
