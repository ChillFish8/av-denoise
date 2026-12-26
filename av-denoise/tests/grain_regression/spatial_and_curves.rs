use av_denoise::GrainMode;

use super::harness::{
    CH,
    CW,
    HEIGHT,
    Rng,
    WIDTH,
    ar_rho_lag1,
    ar1_2d_field,
    flat_plate,
    quantize_planes,
    rel_err,
    run_scene,
    wide_ramp_plate,
};

fn build_flat_ar1_clip(frames: usize, sigma: f64, rho: f64, seed: u64) -> Vec<av_denoise::Planes> {
    let mut rng = Rng::new(seed);
    let base_y = flat_plate(WIDTH, HEIGHT, 128.0);
    let base_c = flat_plate(CW, CH, 128.0);
    (0..frames)
        .map(|_| {
            let g = ar1_2d_field(WIDTH, HEIGHT, rho, &mut rng);
            let y: Vec<f64> = base_y.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
            quantize_planes(&y, &base_c, &base_c, false)
        })
        .collect()
}

#[test]
fn white_gaussian_strengths_are_unbiased_and_produce_tables() {
    for (idx, &sigma) in [4.0, 10.0, 20.0, 35.0].iter().enumerate() {
        let clip = build_flat_ar1_clip(28, sigma, 0.0, 100 + idx as u64);
        let res = run_scene(&clip, false);
        let est = res.settled_luma_sigma(6);
        let err = rel_err(est, sigma).abs();
        assert!(
            err <= 0.03,
            "white sigma={sigma}: est={est:.3} err={:.2}% > 3%",
            err * 100.0
        );
        assert_eq!(res.dominant_mode(), GrainMode::Fresh, "white sigma={sigma}");
        assert!(!res.entries.is_empty(), "white sigma={sigma} must emit table");
        assert!(res.entries[0].sy_active, "white sigma={sigma} sY must be active");
        let rho_ar = ar_rho_lag1(&res.entries[0].cy, res.entries[0].ar_shift);
        assert!(
            rho_ar.abs() <= 0.08,
            "white sigma={sigma}: rho_ar={rho_ar:.3} exceeds 0.08"
        );
    }
}

#[test]
fn ar1_medium_coarse_grain_recovers_sigma_calm_and_ar() {
    for (idx, &sigma) in [6.0, 12.0, 24.0].iter().enumerate() {
        let clip = build_flat_ar1_clip(28, sigma, 0.45, 200 + idx as u64);
        let res = run_scene(&clip, false);
        let est = res.settled_luma_sigma(6);
        let err = rel_err(est, sigma).abs();
        let calm = res.settled_calm(6);
        assert!(
            err <= 0.08,
            "ar1(0.45) sigma={sigma}: est={est:.3} err={:.2}% > 8%",
            err * 100.0
        );
        assert!(calm >= 0.50, "ar1(0.45) sigma={sigma}: calm={calm:.3} < 0.50");
        assert!(!res.entries.is_empty(), "ar1(0.45) sigma={sigma} must emit table");
        let rho_ar = ar_rho_lag1(&res.entries[0].cy, res.entries[0].ar_shift);
        assert!(
            (0.32..=0.52).contains(&rho_ar),
            "ar1(0.45) sigma={sigma}: rho_ar={rho_ar:.3} outside 0.32..=0.52"
        );
    }
}

#[test]
fn ar1_coarse_grain_recovers_sigma_calm_and_ar() {
    for (idx, &sigma) in [10.0, 20.0, 32.0].iter().enumerate() {
        let clip = build_flat_ar1_clip(28, sigma, 0.75, 300 + idx as u64);
        let res = run_scene(&clip, false);
        let est = res.settled_luma_sigma(6);
        let err = rel_err(est, sigma).abs();
        let calm = res.settled_calm(6);
        assert!(
            err <= 0.10,
            "ar1(0.75) sigma={sigma}: est={est:.3} err={:.2}% > 10%",
            err * 100.0
        );
        assert!(
            calm >= 0.50,
            "ar1(0.75) sigma={sigma}: calm={calm:.3} < 0.50, calm_weights={:?}",
            &res.calm_weights[6..14]
        );
        assert!(!res.entries.is_empty(), "ar1(0.75) sigma={sigma} must emit table");
        let rho_ar = ar_rho_lag1(&res.entries[0].cy, res.entries[0].ar_shift);
        assert!(
            rho_ar >= 0.55,
            "ar1(0.75) sigma={sigma}: rho_ar={rho_ar:.3} < 0.55"
        );
    }
}

fn eval_piecewise_sigma(y_code: f64, anchors: [(f64, f64); 3]) -> f64 {
    if y_code <= anchors[0].0 {
        anchors[0].1
    } else if y_code <= anchors[1].0 {
        let t = (y_code - anchors[0].0) / (anchors[1].0 - anchors[0].0);
        anchors[0].1 + t * (anchors[1].1 - anchors[0].1)
    } else if y_code <= anchors[2].0 {
        let t = (y_code - anchors[1].0) / (anchors[2].0 - anchors[1].0);
        anchors[1].1 + t * (anchors[2].1 - anchors[1].1)
    } else {
        anchors[2].1
    }
}

fn build_wide_ramp_curve_clip(
    frames: usize,
    rho: f64,
    anchors: [(f64, f64); 3],
    seed: u64,
) -> Vec<av_denoise::Planes> {
    let mut rng = Rng::new(seed);
    let base_y = wide_ramp_plate();
    let base_c = flat_plate(CW, CH, 128.0);
    (0..frames)
        .map(|_| {
            let g = ar1_2d_field(WIDTH, HEIGHT, rho, &mut rng);
            let y: Vec<f64> = base_y
                .iter()
                .zip(&g)
                .map(|(&b, &n)| b + eval_piecewise_sigma(b, anchors) * n)
                .collect();
            quantize_planes(&y, &base_c, &base_c, false)
        })
        .collect()
}

fn interp_curve_at(knots: [f64; 5], y_code: f64) -> f64 {
    let xs = [0.0, 64.0, 128.0, 192.0, 255.0];
    for idx in 0..4 {
        if y_code <= xs[idx + 1] {
            let t = (y_code - xs[idx]) / (xs[idx + 1] - xs[idx]);
            return knots[idx] + t * (knots[idx + 1] - knots[idx]);
        }
    }

    knots[4]
}

#[test]
fn wide_ramp_curves_recover_dark_heavy_and_mid_peak_shapes() {
    let dark_heavy = [(32.0, 16.0), (128.0, 8.0), (220.0, 3.0)];
    let mid_peak = [(32.0, 4.0), (128.0, 16.0), (220.0, 4.0)];
    let cases = [
        ("dark_heavy_white", 0.0, dark_heavy, 401_u64),
        ("dark_heavy_ar045", 0.45, dark_heavy, 402_u64),
        ("mid_peak_white", 0.0, mid_peak, 403_u64),
    ];

    for (name, rho, anchors, seed) in cases {
        let clip = build_wide_ramp_curve_clip(28, rho, anchors, seed);
        let res = run_scene(&clip, false);
        let calm = res.settled_calm(6);
        assert!(
            calm >= 0.50,
            "{name}: calm={calm:.3} < 0.50, calm_weights={:?}",
            &res.calm_weights[6..14]
        );
        assert!(!res.entries.is_empty(), "{name}: must emit table");
        assert!(res.entries[0].sy_active, "{name}: sY must be active");

        let knots = [
            res.settled_knot(6, 0),
            res.settled_knot(6, 1),
            res.settled_knot(6, 2),
            res.settled_knot(6, 3),
            res.settled_knot(6, 4),
        ];
        let est_32 = interp_curve_at(knots, 32.0);
        let est_128 = interp_curve_at(knots, 128.0);
        let est_220 = interp_curve_at(knots, 220.0);

        assert!(
            rel_err(est_32, anchors[0].1).abs() <= 0.18 || (est_32 - anchors[0].1).abs() <= 1.25,
            "{name} Y=32: est={est_32:.2} truth={}",
            anchors[0].1
        );
        assert!(
            rel_err(est_128, anchors[1].1).abs() <= 0.18,
            "{name} Y=128: est={est_128:.2} truth={}",
            anchors[1].1
        );
        assert!(
            rel_err(est_220, anchors[2].1).abs() <= 0.18 || (est_220 - anchors[2].1).abs() <= 1.25,
            "{name} Y=220: est={est_220:.2} truth={}",
            anchors[2].1
        );
    }
}
