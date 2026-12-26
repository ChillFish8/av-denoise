use super::synthetic::{FROZEN_GRAIN, ar_field, autocov_of, chunk_at, chunk_with_record, record};
use crate::grain::consts::{AR_COEFFS, AR_OFFSETS, CURVE_LUMA_KNOTS};
use crate::grain::fit::{ar_spectrum, quantise_at};
use crate::grain::guard::{
    MAX_ANISOTROPY_RATIO,
    MAX_AR_L1,
    MAX_SPECTRUM_PEAK_RATIO,
    MAX_TEMPLATE_CLIP_FRAC,
    MIN_AR_DENOM,
    check_ar_spectrum,
    check_template_guard,
    reconcile_ar_and_shift,
    solve_safe_luma_ar,
};
use crate::grain::modes::grain_runs;
use crate::grain::segment::{SceneGrain, fit_scenes};
use crate::grain::table::FitOptions;
use crate::grain::template::{TemplatePlane, luma_template};

fn offset_lane(dy: i32, dx: i32) -> usize {
    AR_OFFSETS
        .iter()
        .position(|&offset| offset == (dy, dx))
        .expect("a valid lag-3 AR offset")
}

fn targets_at(sigma_codes: f64) -> Vec<(u8, f64)> {
    let sigma = sigma_codes / 255.0;
    CURVE_LUMA_KNOTS.iter().map(|&luma| (luma, sigma)).collect()
}

fn quantized_f64(coeffs: &[i32; AR_COEFFS], ar_shift: u32) -> [f64; AR_COEFFS] {
    let scale = (1u32 << ar_shift) as f64;
    coeffs.map(|c| c as f64 / scale)
}

#[test]
fn unstable_pole_ar_fails_spectral_guard_and_radially_damps_to_safe() {
    let mut weights = [0.0f64; AR_COEFFS];
    weights[offset_lane(0, -1)] = 0.99;

    let report = check_ar_spectrum(&weights);
    assert!(!report.passed, "expected unstable pole to fail: {report:?}");
    assert!(
        report.min_denom < MIN_AR_DENOM,
        "expected min_denom < {MIN_AR_DENOM}, got {}",
        report.min_denom
    );

    let reconciled = reconcile_ar_and_shift(&weights, &targets_at(2.0), [None, None]);
    let q_f64 = quantized_f64(&reconciled.luma_coeffs, reconciled.ar_shift);
    let post = check_ar_spectrum(&q_f64);
    assert!(post.passed, "reconciled quantized weights must pass: {post:?}");
    assert!(
        reconciled.luma_weights[offset_lane(0, -1)] < 0.99,
        "expected radial damping to reduce unstable weight"
    );
}

#[test]
fn narrowband_resonant_and_1d_streaky_weights_fail_peak_and_anisotropy_guards() {
    // Narrowband 2D pole: separable strong low-pass (0.75, 0.75, -0.5625) has min_denom = (1-0.75)^4 = 0.0039
    // Construct one with min_denom >= 0.04 but high peak_ratio > 12:
    // Separable with rho = 0.65: min_denom = (1-0.65)^4 = 0.015 (fails min_denom too).
    // 2nd-order resonant pair on one axis: a1 = 1.1, a2 = -0.5 -> |1 - 1.1 e^-iw + 0.5 e^-i2w|^2
    // Wait: let's test a 2D separable low-pass rho = 0.58: min_denom = 0.42^4 = 0.031 -> peak/mean > 12.
    let mut resonant = [0.0f64; AR_COEFFS];
    resonant[offset_lane(0, -1)] = 0.72;
    resonant[offset_lane(-1, 0)] = 0.72;
    resonant[offset_lane(-1, -1)] = -0.52;
    let res_report = check_ar_spectrum(&resonant);
    assert!(!res_report.passed, "resonant weights must fail: {res_report:?}");
    assert!(
        res_report.peak_ratio > MAX_SPECTRUM_PEAK_RATIO,
        "expected peak_ratio > {MAX_SPECTRUM_PEAK_RATIO}, got {}",
        res_report.peak_ratio
    );

    // Pure 1D horizontal streak: strong horizontal correlation, zero vertical correlation.
    let mut streaky = [0.0f64; AR_COEFFS];
    streaky[offset_lane(0, -1)] = 0.78;
    let streak_report = check_ar_spectrum(&streaky);
    assert!(
        !streak_report.passed,
        "1D streaky weights must fail: {streak_report:?}"
    );
    assert!(
        streak_report.anisotropy > MAX_ANISOTROPY_RATIO,
        "expected anisotropy > {MAX_ANISOTROPY_RATIO}, got {}",
        streak_report.anisotropy
    );

    // Excessive L1 norm
    let mut high_l1 = [0.0f64; AR_COEFFS];
    for (i, w) in high_l1.iter_mut().enumerate() {
        *w = if i % 2 == 0 { 0.12 } else { -0.12 };
    }
    let l1_report = check_ar_spectrum(&high_l1);
    assert!(!l1_report.passed, "high L1 weights must fail: {l1_report:?}");
    assert!(
        l1_report.l1_norm > MAX_AR_L1,
        "expected l1_norm > {MAX_AR_L1}, got {}",
        l1_report.l1_norm
    );
}

#[test]
fn healthy_coarse_35mm_ar_passes_spectral_and_ar_normalized_clump_guard() {
    // Realistic coarse 35mm grain: moderate 2D correlation.
    let mut coarse = [0.0f64; AR_COEFFS];
    coarse[offset_lane(0, -1)] = 0.45;
    coarse[offset_lane(-1, 0)] = 0.45;
    coarse[offset_lane(-1, -1)] = -0.20;

    let report = check_ar_spectrum(&coarse);
    assert!(report.passed, "healthy coarse 35mm AR must pass: {report:?}");

    let reconciled = reconcile_ar_and_shift(&coarse, &targets_at(2.5), [None, None]);
    let expected_shift = crate::grain::fit::finest_ar_shift(&coarse);
    let expected_coeffs = quantise_at(&coarse, expected_shift);
    assert_eq!(
        reconciled.luma_coeffs, expected_coeffs,
        "healthy coarse 35mm AR should not be damped"
    );
}

#[test]
fn high_gain_coarse_ar_prefers_grain_scale_shift_over_damping() {
    // Valid coarse AR filter whose s=0 templates clip > 1%, while s=1 stays unclipped
    // and retains AV1 scaling headroom at moderate target sigma (2.0 codes).
    let mut coarse = [0.0f64; AR_COEFFS];
    coarse[offset_lane(0, -1)] = 0.60;
    coarse[offset_lane(-1, 0)] = 0.60;
    coarse[offset_lane(-1, -1)] = -0.65;

    let report = check_ar_spectrum(&coarse);
    assert!(
        report.passed,
        "coarse filter must pass spectral guard: {report:?}"
    );

    let shift = crate::grain::fit::finest_ar_shift(&coarse);
    let q = quantise_at(&coarse, shift);
    let q_f64 = quantized_f64(&q, shift);
    let s0_clip_avg: f64 = crate::grain::seeds::FGSE_SEEDS[..8]
        .iter()
        .map(|&seed| {
            let t = luma_template(&q, shift, 0, seed);
            check_template_guard(&t, TemplatePlane::Luma, &q_f64, 0).clip_frac
        })
        .sum::<f64>()
        / 8.0;
    assert!(
        s0_clip_avg > MAX_TEMPLATE_CLIP_FRAC,
        "test fixture should clip > 1% at shift 0, got {s0_clip_avg}"
    );

    let reconciled = reconcile_ar_and_shift(&coarse, &targets_at(2.0), [None, None]);
    assert!(
        reconciled.grain_scale_shift >= 1,
        "expected grain_scale_shift >= 1, got {}",
        reconciled.grain_scale_shift
    );
    assert_eq!(
        reconciled.luma_coeffs, q,
        "expected zero AR damping when grain_scale_shift resolves clipping"
    );
}

#[test]
fn synthetic_clump_and_clipped_templates_are_rejected_by_template_guard() {
    let zero_i32 = [0i32; AR_COEFFS];
    let zero_f64 = [0.0f64; AR_COEFFS];

    // Inject a localized 8x8 DC blob (+80) into an otherwise white-noise template.
    let mut clumped = luma_template(&zero_i32, 6, 0, 1000);
    for y in 25..33 {
        for x in 25..33 {
            clumped[y * 82 + x] = (clumped[y * 82 + x] + 80).clamp(-128, 127);
        }
    }
    let clump_report = check_template_guard(&clumped, TemplatePlane::Luma, &zero_f64, 0);
    assert!(
        !clump_report.passed,
        "clumped template must fail: {clump_report:?}"
    );
    assert!(
        clump_report.clump_excess > 0.0,
        "expected positive clump_excess, got {}",
        clump_report.clump_excess
    );

    // Inject 5% saturated samples at 127.
    let mut clipped = luma_template(&zero_i32, 6, 0, 1000);
    for i in 0..250 {
        let y = 9 + (i / 64);
        let x = 9 + (i % 64);
        clipped[y * 82 + x] = 127;
    }
    let clip_report = check_template_guard(&clipped, TemplatePlane::Luma, &zero_f64, 0);
    assert!(!clip_report.passed, "clipped template must fail: {clip_report:?}");
    assert!(
        clip_report.clip_frac > MAX_TEMPLATE_CLIP_FRAC,
        "expected clip_frac > {MAX_TEMPLATE_CLIP_FRAC}, got {}",
        clip_report.clip_frac
    );
}

#[test]
fn fine_noise_backoff_recovers_before_damping() {
    // Build a textured field + white noise where removing 95% of the white floor pushes
    // the reduced AR spectrum over the stability edge, while backing off recovers a stable
    // non-zero model.
    let mut base = [0.0f64; AR_COEFFS];
    base[offset_lane(0, -1)] = 0.72;
    base[offset_lane(-1, 0)] = 0.72;
    base[offset_lane(-1, -1)] = -0.52;
    let textured = ar_field(&base, 256, 256, 7);
    let white = super::synthetic::gaussian_field(256, 256, 8);
    let mixed: Vec<f64> = textured
        .iter()
        .zip(&white)
        .map(|(&t, &w)| t * 0.4 + w * 1.2)
        .collect();
    let rec = autocov_of(&mixed, 256, 256);

    let solved = solve_safe_luma_ar(&rec, 0.95).expect("must recover a safe AR model");
    let report = check_ar_spectrum(&solved);
    assert!(
        report.passed,
        "recovered AR model must pass spectral guard: {report:?}"
    );
    let l1: f64 = solved.iter().map(|c| c.abs()).sum();
    assert!(l1 > 0.1, "expected non-trivial recovered weights, got l1={l1}");
    let spec = ar_spectrum(&solved);
    assert!(spec.iter().all(|v| v.is_finite() && *v > 0.0));
}

#[test]
fn reconcile_ar_and_shift_rechecks_post_quantization_across_luma_and_chroma() {
    let mut luma = [0.0f64; AR_COEFFS];
    luma[offset_lane(0, -1)] = 0.2;
    luma[offset_lane(-1, 0)] = 0.2;

    let mut cb = [0.0f64; AR_COEFFS];
    cb[offset_lane(0, -1)] = 0.55;
    cb[offset_lane(-1, 0)] = 0.55;
    cb[offset_lane(-1, -1)] = -0.30;

    let mut cr = [0.0f64; AR_COEFFS];
    cr[offset_lane(0, -1)] = 0.40;
    cr[offset_lane(-1, 0)] = 0.40;

    let luma_t = targets_at(2.0);
    let cb_t = targets_at(1.5);
    let cr_t = targets_at(1.5);

    let reconciled = reconcile_ar_and_shift(&luma, &luma_t, [Some((&cb, &cb_t)), Some((&cr, &cr_t))]);
    let luma_q = quantized_f64(&reconciled.luma_coeffs, reconciled.ar_shift);
    assert!(check_ar_spectrum(&luma_q).passed, "luma post-quant must pass");

    let [Some(cb_rec), Some(cr_rec)] = reconciled.chroma else {
        panic!("chroma reconciled");
    };
    let cb_q = quantized_f64(&cb_rec.0, reconciled.ar_shift);
    let cr_q = quantized_f64(&cr_rec.0, reconciled.ar_shift);
    assert!(check_ar_spectrum(&cb_q).passed, "cb post-quant must pass");
    assert!(check_ar_spectrum(&cr_q).passed, "cr post-quant must pass");
}

#[test]
fn reconcile_ar_and_shift_handles_single_active_chroma_plane() {
    let mut luma = [0.0f64; AR_COEFFS];
    luma[offset_lane(0, -1)] = 0.2;
    luma[offset_lane(-1, 0)] = 0.2;

    let mut cb = [0.0f64; AR_COEFFS];
    cb[offset_lane(0, -1)] = 0.55;
    cb[offset_lane(-1, 0)] = 0.55;
    cb[offset_lane(-1, -1)] = -0.30;

    let luma_t = targets_at(2.0);
    let cb_t = targets_at(1.5);

    let reconciled = reconcile_ar_and_shift(&luma, &luma_t, [Some((&cb, &cb_t)), None]);
    let cb_rec = reconciled.chroma[0].expect("cb must be reconciled");
    assert!(reconciled.chroma[1].is_none(), "cr must remain None");

    let luma_q = quantized_f64(&reconciled.luma_coeffs, reconciled.ar_shift);
    let cb_q = quantized_f64(&cb_rec.0, reconciled.ar_shift);
    assert!(check_ar_spectrum(&luma_q).passed, "luma post-quant must pass");
    assert!(check_ar_spectrum(&cb_q).passed, "cb post-quant must pass");
}

#[test]
fn frozen_run_segments_share_identical_reconciled_ar_and_grain_scale_shift() {
    // Two segments in one frozen run: a quiet segment (1.0 code) and a strong segment (8.0 codes),
    // with a high-gain coarse AR texture that prefers grain_scale_shift >= 1 at quiet strength
    // but must retain AV1 scaling headroom for the strong segment too.
    let mut coarse = [0.0f64; AR_COEFFS];
    coarse[offset_lane(0, -1)] = 0.55;
    coarse[offset_lane(-1, 0)] = 0.55;
    coarse[offset_lane(-1, -1)] = -0.30;
    let field = ar_field(&coarse, 300, 300, 17);
    let rec = autocov_of(&field, 300, 300);

    let persist = record(FROZEN_GRAIN.0, FROZEN_GRAIN.1);
    let make_chunk = |codes: f32| {
        let mut c = chunk_with_record(codes, 300, None, &rec);
        c.frame_records = persist.repeat(c.frames as usize);
        c
    };

    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![make_chunk(1.0), make_chunk(8.0)],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default();
    let runs = grain_runs(std::slice::from_ref(&scene), &options).expect("valid runs");
    let entries = fit_scenes(&[&scene], &options, &runs);

    assert_eq!(entries.len(), 2, "expected 2 segments in one frozen run");
    assert_eq!(entries[0].ar_coeffs, entries[1].ar_coeffs);
    assert_eq!(entries[0].ar_shift, entries[1].ar_shift);
    assert_eq!(entries[0].grain_scale_shift, entries[1].grain_scale_shift);
    assert_eq!(entries[0].seed, entries[1].seed);

    // Also verify a plain steady frozen run stays consistent.
    let mut quiet = chunk_at(1.0, 300, None);
    quiet.frame_records = persist.repeat(quiet.frames as usize);
    let mut loud = chunk_at(4.0, 300, None);
    loud.frame_records = persist.repeat(loud.frames as usize);
    let scene2 = SceneGrain {
        first_frame: 0,
        chunks: vec![quiet, loud],
        chroma_chunks: Vec::new(),
    };
    let runs2 = grain_runs(std::slice::from_ref(&scene2), &options).expect("valid runs");
    let entries2 = fit_scenes(&[&scene2], &options, &runs2);
    assert_eq!(entries2.len(), 2);
    assert_eq!(entries2[0].grain_scale_shift, entries2[1].grain_scale_shift);
}

#[test]
fn coarse_spat_ar_with_peak_ratio_15_passes_without_damping() {
    let mut coarse_58 = [0.0f64; AR_COEFFS];
    coarse_58[offset_lane(0, -1)] = 0.58;
    coarse_58[offset_lane(-1, 0)] = 0.58;
    coarse_58[offset_lane(-1, -1)] = -0.3364;

    let report_58 = check_ar_spectrum(&coarse_58);
    assert!(
        report_58.passed,
        "separable ar1(0.58) coarse grain must pass spectral guard: {report_58:?}"
    );
    let reconciled_58 = reconcile_ar_and_shift(&coarse_58, &targets_at(2.5), [None, None]);
    let shift_58 = crate::grain::fit::finest_ar_shift(&coarse_58);
    assert_eq!(
        reconciled_58.luma_coeffs,
        quantise_at(&coarse_58, shift_58),
        "coarse ar1(0.58) should not be radially damped"
    );

    let mut coarse_59 = [0.0f64; AR_COEFFS];
    coarse_59[offset_lane(0, -1)] = 0.59;
    coarse_59[offset_lane(-1, 0)] = 0.59;
    coarse_59[offset_lane(-1, -1)] = -0.3481;

    let report_59 = check_ar_spectrum(&coarse_59);
    assert!(
        report_59.passed,
        "separable ar1(0.59) coarse grain must pass spectral guard: {report_59:?}"
    );
    let reconciled_59 = reconcile_ar_and_shift(&coarse_59, &targets_at(2.5), [None, None]);
    let post_59 = check_ar_spectrum(&quantized_f64(&reconciled_59.luma_coeffs, reconciled_59.ar_shift));
    assert!(
        post_59.passed,
        "reconciled ar1(0.59) must pass post-quantization spectral guard: {post_59:?}"
    );
    assert!(
        reconciled_59.luma_coeffs[offset_lane(0, -1)] >= 75,
        "reconciled ar1(0.59) must stay at or above 75/128 (0.586), got {:?}",
        reconciled_59.luma_coeffs
    );

    let mut coarse_60 = [0.0f64; AR_COEFFS];
    coarse_60[offset_lane(0, -1)] = 0.60;
    coarse_60[offset_lane(-1, 0)] = 0.60;
    coarse_60[offset_lane(-1, -1)] = -0.36;

    let report_60 = check_ar_spectrum(&coarse_60);
    assert!(
        !report_60.passed
            && report_60.min_denom >= MIN_AR_DENOM
            && report_60.peak_ratio > MAX_SPECTRUM_PEAK_RATIO,
        "separable ar1(0.60) must fail on peak_ratio > {MAX_SPECTRUM_PEAK_RATIO}: {report_60:?}"
    );
    let reconciled_60 = reconcile_ar_and_shift(&coarse_60, &targets_at(2.5), [None, None]);
    let post_60 = check_ar_spectrum(&quantized_f64(&reconciled_60.luma_coeffs, reconciled_60.ar_shift));
    assert!(
        post_60.passed,
        "damped ar1(0.60) must pass spectral guard: {post_60:?}"
    );

    let mut multi_lag_dc = [0.0f64; AR_COEFFS];
    multi_lag_dc[offset_lane(0, -1)] = 0.18;
    multi_lag_dc[offset_lane(-1, 0)] = 0.18;
    multi_lag_dc[offset_lane(0, -2)] = 0.14;
    multi_lag_dc[offset_lane(-2, 0)] = 0.14;
    multi_lag_dc[offset_lane(0, -3)] = 0.08;
    multi_lag_dc[offset_lane(-3, 0)] = 0.08;

    let report_dc = check_ar_spectrum(&multi_lag_dc);
    assert!(
        !report_dc.passed
            && report_dc.min_denom >= MIN_AR_DENOM
            && report_dc.peak_ratio > MAX_SPECTRUM_PEAK_RATIO,
        "multi-lag DC-pole filter must fail on peak_ratio > {MAX_SPECTRUM_PEAK_RATIO}: {report_dc:?}"
    );
    let reconciled_dc = reconcile_ar_and_shift(&multi_lag_dc, &targets_at(2.0), [None, None]);
    let post_dc = check_ar_spectrum(&quantized_f64(&reconciled_dc.luma_coeffs, reconciled_dc.ar_shift));
    assert!(
        post_dc.passed,
        "damped multi-lag DC-pole filter must pass spectral guard: {post_dc:?}"
    );

    let mut resonant = [0.0f64; AR_COEFFS];
    resonant[offset_lane(0, -1)] = 0.72;
    resonant[offset_lane(-1, 0)] = 0.72;
    resonant[offset_lane(-1, -1)] = -0.52;
    let res_report = check_ar_spectrum(&resonant);
    assert!(
        !res_report.passed,
        "resonant (0.72, 0.72, -0.52) must still fail spectral guard: {res_report:?}"
    );
    assert!(
        res_report.min_denom < MIN_AR_DENOM && res_report.peak_ratio > MAX_SPECTRUM_PEAK_RATIO,
        "resonant model must violate both min_denom and peak_ratio: {res_report:?}"
    );
}

#[test]
fn reconcile_ar_and_shift_skips_zero_strength_chroma_planes() {
    let mut mild_luma = [0.0f64; AR_COEFFS];
    mild_luma[offset_lane(0, -1)] = 0.10;
    mild_luma[offset_lane(-1, 0)] = 0.10;

    let mut aggressive_chroma = [0.0f64; AR_COEFFS];
    aggressive_chroma[offset_lane(0, -1)] = 0.65;
    aggressive_chroma[offset_lane(-1, 0)] = 0.65;
    aggressive_chroma[offset_lane(-1, -1)] = -0.50;

    let luma_targets = targets_at(1.0);
    let zero_targets = targets_at(0.0);
    let subfloor_targets = targets_at(0.005);

    let reconciled_mild = reconcile_ar_and_shift(
        &mild_luma,
        &luma_targets,
        [
            Some((&aggressive_chroma, &zero_targets)),
            Some((&aggressive_chroma, &subfloor_targets)),
        ],
    );
    assert_eq!(
        reconciled_mild.ar_shift, 9,
        "inactive chroma must not degrade luma ar_shift"
    );
    assert_eq!(
        reconciled_mild.grain_scale_shift, 0,
        "inactive chroma must not force grain_scale_shift > 0"
    );
    assert_eq!(
        reconciled_mild.luma_coeffs,
        quantise_at(&mild_luma, 9),
        "mild luma must stay undamped at ar_shift 9"
    );
    assert_eq!(
        reconciled_mild.chroma[0],
        Some(([0; AR_COEFFS], [0.0; AR_COEFFS])),
        "zero-strength Cb must emit zeroed AR weights"
    );
    assert_eq!(
        reconciled_mild.chroma[1],
        Some(([0; AR_COEFFS], [0.0; AR_COEFFS])),
        "sub-floor Cr must emit zeroed AR weights"
    );

    let mut high_gain_luma = [0.0f64; AR_COEFFS];
    high_gain_luma[offset_lane(0, -1)] = 0.60;
    high_gain_luma[offset_lane(-1, 0)] = 0.60;
    high_gain_luma[offset_lane(-1, -1)] = -0.65;

    let high_gain_targets = targets_at(2.0);
    let reconciled_high = reconcile_ar_and_shift(
        &high_gain_luma,
        &high_gain_targets,
        [Some((&aggressive_chroma, &zero_targets)), None],
    );
    let expected_shift = crate::grain::fit::finest_ar_shift(&high_gain_luma);
    assert!(
        reconciled_high.grain_scale_shift >= 1,
        "high-gain luma must still select grain_scale_shift >= 1 with inactive Cb, got {}",
        reconciled_high.grain_scale_shift
    );
    assert_eq!(
        reconciled_high.luma_coeffs,
        quantise_at(&high_gain_luma, expected_shift),
        "inactive Cb must not force damping on high-gain luma"
    );
    assert_eq!(
        reconciled_high.chroma[0],
        Some(([0; AR_COEFFS], [0.0; AR_COEFFS])),
        "zero-strength Cb must emit zeroed AR weights when grain_scale_shift >= 1"
    );
    assert!(reconciled_high.chroma[1].is_none(), "absent Cr must remain None");
}
