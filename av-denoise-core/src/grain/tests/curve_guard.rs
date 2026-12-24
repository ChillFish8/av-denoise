use crate::grain::consts::CURVE_KNOTS;
use crate::grain::curve_guard::{guard_leveraged_curve, guarded_curve_median};

fn assert_curve_close(actual: [f64; CURVE_KNOTS], expected: [f64; CURVE_KNOTS], tol: f64, label: &str) {
    for (knot, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() <= tol,
            "{label}: knot {knot} expected {want:.4} ± {tol}, got {got:.4} (full={actual:?})"
        );
    }
}

#[test]
fn cyberpunk_scene_fixtures_reanchor_leveraged_boundaries() {
    // Sc 0: severe dark lever-arm spike k64 = 1.58 vs frame_sigma = 0.81.
    assert_curve_close(
        guard_leveraged_curve([0.42, 1.58, 0.77, 0.86, 0.74], Some(0.81)),
        [0.81, 0.81, 0.77, 0.86, 0.74],
        0.01,
        "Sc 0",
    );

    // Sc 1: dark lever-arm spike k64 = 1.02 vs frame_sigma = 0.72.
    assert_curve_close(
        guard_leveraged_curve([0.43, 1.02, 0.88, 0.86, 0.72], Some(0.72)),
        [0.72, 0.72, 0.88, 0.86, 0.72],
        0.01,
        "Sc 1",
    );

    // Sc 2: mild bright protrusion (alpha ≈ 0.027) produces smooth C1 adjustment.
    assert_curve_close(
        guard_leveraged_curve([0.58, 0.68, 0.71, 0.72, 0.37], Some(0.68)),
        [0.58, 0.68, 0.71, 0.72, 0.38],
        0.015,
        "Sc 2",
    );

    // Sc 3: mild dark protrusion (alpha ≈ 0.038) produces smooth C1 adjustment.
    assert_curve_close(
        guard_leveraged_curve([0.62, 1.18, 1.16, 0.82, 0.66], Some(1.04)),
        [0.63, 1.17, 1.16, 0.82, 0.66],
        0.015,
        "Sc 3",
    );

    // Sc 5: severe dark lever-arm spike k64 = 1.68 -> clamped fulcrum 0.961.
    assert_curve_close(
        guard_leveraged_curve([0.55, 1.68, 1.35, 0.94, 0.83], Some(0.93)),
        [0.96, 0.96, 1.35, 0.94, 0.83],
        0.01,
        "Sc 5",
    );

    // Sc 6: monotonic on both sides -> exact bit-identical no-op.
    let sc6 = [0.80, 0.96, 1.00, 0.92, 0.65];
    assert_eq!(
        guard_leveraged_curve(sc6, Some(0.96)),
        sc6,
        "Sc 6 monotonic curve must be bit-identical"
    );

    // Sc 13: dark lever-arm spike k64 = 0.90 vs frame_sigma = 0.63.
    assert_curve_close(
        guard_leveraged_curve([0.43, 0.90, 0.74, 0.63, 0.68], Some(0.63)),
        [0.63, 0.63, 0.74, 0.63, 0.68],
        0.01,
        "Sc 13",
    );
}

#[test]
fn c1_continuity_around_k_adj_equal_k_mid() {
    let eps = 1e-6;

    // Perturb k2 around [0.37, 0.72, 0.72, 0.70, 0.60] (frame_sigma = 0.68).
    let minus = guard_leveraged_curve([0.37, 0.72, 0.72 - eps, 0.70, 0.60], Some(0.68));
    let plus = guard_leveraged_curve([0.37, 0.72, 0.72 + eps, 0.70, 0.60], Some(0.68));
    for (knot, (&a, &b)) in minus.iter().zip(&plus).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "discontinuity at knot {knot}: minus={a}, plus={b}"
        );
    }

    // Flat-midtone shadow roll-off with tiny protrusion (k1 = 0.801 vs k2 = 0.800).
    let rolloff = [0.35, 0.801, 0.800, 0.80, 0.75];
    let guarded = guard_leveraged_curve(rolloff, Some(0.75));
    for (knot, (&orig, &out)) in rolloff.iter().zip(&guarded).enumerate() {
        assert!(
            (orig - out).abs() < 1e-3,
            "flat-midtone roll-off knot {knot} jumped: orig={orig}, out={out}"
        );
    }
}

#[test]
fn genuine_monotonic_midtone_and_gentle_curves_are_bit_identical() {
    let cases: &[([f64; CURVE_KNOTS], Option<f64>, &str)] = &[
        ([2.0; 5], Some(1.0), "flat with lower frame_sigma"),
        ([2.0; 5], Some(1.5), "flat with mismatched frame_sigma"),
        (
            [3.60, 2.80, 2.00, 1.40, 1.00],
            Some(2.00),
            "monotonic shadow-heavy",
        ),
        (
            [1.00, 1.40, 2.00, 2.80, 3.60],
            Some(2.00),
            "monotonic highlight-heavy",
        ),
        ([2.45, 3.16, 4.00, 3.46, 2.83], Some(3.50), "midtone-peaked film"),
        (
            [1.60, 2.30, 2.10, 1.80, 1.40],
            Some(2.00),
            "gentle off-center peak",
        ),
    ];

    for &(curve, frame_sigma, label) in cases {
        assert_eq!(
            guard_leveraged_curve(curve, frame_sigma),
            curve,
            "{label} must be bit-identical"
        );
    }
}

#[test]
fn inverted_and_two_sided_and_bright_dominant_dipoles_reanchor_symmetrically() {
    // Inverted dark dipole (k0 >> k1).
    assert_curve_close(
        guard_leveraged_curve([2.20, 0.50, 1.00, 1.00, 1.00], Some(1.00)),
        [1.00, 1.00, 1.00, 1.00, 1.00],
        0.01,
        "inverted dark dipole",
    );

    // 90%-bright scene with dark lever: clamped fulcrum preserves true dark ~2.0 level.
    assert_curve_close(
        guard_leveraged_curve([1.20, 3.20, 2.00, 1.00, 1.00], Some(1.00)),
        [1.96, 1.96, 2.00, 1.00, 1.00],
        0.01,
        "90%-bright scene with dark lever",
    );

    // Simultaneous two-sided dipole: strictly palindrome-symmetric and k2 untouched.
    let two_sided = guard_leveraged_curve([0.42, 1.58, 0.77, 1.58, 0.42], Some(0.81));
    assert_eq!(two_sided[0], two_sided[4], "outer knots must be symmetric");
    assert_eq!(two_sided[1], two_sided[3], "adjacent knots must be symmetric");
    assert_eq!(two_sided[2], 0.77, "midtone knot k2 must never be mutated");
}

#[test]
fn degenerate_inputs_and_missing_frame_sigma_stay_safe() {
    // Zero, negative, NaN, and Inf on dark boundary leave dark boundary untouched without NaN/Inf.
    let zero_k0 = [0.0, 1.5, 0.8, 0.8, 0.8];
    assert_eq!(guard_leveraged_curve(zero_k0, Some(0.8)), zero_k0);

    let neg_k0 = [-0.5, 1.5, 0.8, 0.8, 0.8];
    assert_eq!(guard_leveraged_curve(neg_k0, Some(0.8)), neg_k0);

    let inf_k0 = [f64::INFINITY, 1.5, 0.8, 0.8, 0.8];
    let inf_out = guard_leveraged_curve(inf_k0, Some(0.8));
    assert!(inf_out[0].is_infinite() && inf_out[0].is_sign_positive());
    assert_eq!(inf_out[1..], [1.5, 0.8, 0.8, 0.8]);

    let nan_k0 = [f64::NAN, 1.5, 0.8, 0.8, 0.8];
    let nan_out = guard_leveraged_curve(nan_k0, Some(0.8));
    assert!(nan_out[0].is_nan());
    assert_eq!(nan_out[1..], [1.5, 0.8, 0.8, 0.8]);

    // Missing or invalid frame_sigma falls back cleanly to k2.
    let sc0 = [0.42, 1.58, 0.77, 0.86, 0.74];
    for frame_sigma in [None, Some(0.0), Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
        assert_curve_close(
            guard_leveraged_curve(sc0, frame_sigma),
            [0.77, 0.77, 0.77, 0.86, 0.74],
            1e-9,
            "missing/invalid frame_sigma fallback",
        );
    }

    // Empty curves -> None; non-empty curves -> median then guard.
    assert_eq!(guarded_curve_median(&[], &[0.81]), None);
    let med = guarded_curve_median(&[sc0, sc0], &[0.81, 0.81]).expect("non-empty curves");
    assert_curve_close(med, [0.81, 0.81, 0.77, 0.86, 0.74], 0.01, "guarded_curve_median");
}
