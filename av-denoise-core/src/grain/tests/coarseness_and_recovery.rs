use super::synthetic::ar_field;
use crate::grain::chunk::{RemovedSums, TableSums};
use crate::grain::consts::{
    AR_COEFFS,
    AR_OFFSETS,
    BUCKETS_PER_GROUP,
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
    LAG_COUNT,
    LAGS,
    REMOVED_CEILING_KAPPA,
};
use crate::grain::fit::{bucket_edges, bucket_of, unbiased_spatial_autocov_16, unbiased_spatial_variance_16};
use crate::grain::segment::{
    Segment,
    apply_persistence_recovery,
    apply_removed_ceiling_luma,
    segment_luma_strength_with_p1,
};

fn offset_lane(dy: i32, dx: i32) -> usize {
    AR_OFFSETS
        .iter()
        .position(|&offset| offset == (dy, dx))
        .expect("a valid lag-3 AR offset")
}

/// Computes a `16x16` linear-plane-detrended 46-lag autocovariance record `[lag_0..lag_45, pixels]`
/// matching the `grain_spatial_measure` GPU shader.
fn plane_detrended_record_16(field: &[f64], width: usize, height: usize) -> Vec<f64> {
    const SIDE: usize = 16;
    const AREA: f64 = 256.0;
    const COORD_SS: f64 = 5440.0;

    let mut record = vec![0.0_f64; LAG_COUNT + 1];
    let cells_x = width / SIDE;
    let cells_y = height / SIDE;

    for cell_y in 0..cells_y.saturating_sub(1) {
        for cell_x in 1..cells_x.saturating_sub(1) {
            let base_x = cell_x * SIDE;
            let base_y = cell_y * SIDE;

            let mut sum = 0.0;
            let mut sum_u = 0.0;
            let mut sum_v = 0.0;
            for local_y in 0..SIDE {
                let coord_v = local_y as f64 - 7.5;
                for local_x in 0..SIDE {
                    let coord_u = local_x as f64 - 7.5;
                    let value = field[(base_y + local_y) * width + (base_x + local_x)];
                    sum += value;
                    sum_u += coord_u * value;
                    sum_v += coord_v * value;
                }
            }

            let plane_a = sum / AREA;
            let plane_b = sum_u / COORD_SS;
            let plane_c = sum_v / COORD_SS;

            for (lag_idx, &(dy, dx)) in LAGS.iter().enumerate() {
                let mut lag_sum = 0.0;
                for local_y in 0..SIDE {
                    let coord_v = local_y as f64 - 7.5;
                    let py = base_y + local_y;
                    let qy = (py as isize + dy as isize) as usize;
                    for local_x in 0..SIDE {
                        let coord_u = local_x as f64 - 7.5;
                        let px = base_x + local_x;
                        let qx = (px as isize + dx as isize) as usize;

                        let r0 = field[py * width + px] - (plane_a + plane_b * coord_u + plane_c * coord_v);
                        let r1 = field[qy * width + qx]
                            - (plane_a
                                + plane_b * (coord_u + f64::from(dx))
                                + plane_c * (coord_v + f64::from(dy)));
                        lag_sum += r0 * r1;
                    }
                }
                record[lag_idx] += lag_sum;
            }
            record[LAG_COUNT] += AREA;
        }
    }

    record
}

/// Places a white-noise `16x16` spatial record with unbiased std `sigma` into the group matching
/// `sigma`.
fn white_spatial_table(sigma: f64, pixels: f64, edges: &[f32]) -> TableSums {
    let mut table = TableSums::zeroed();
    let group = bucket_of(sigma as f32, edges) / BUCKETS_PER_GROUP;
    // White noise loses 3/256 of its variance to 16x16 plane detrending.
    let biased_var = sigma * sigma * (253.0 / 256.0);
    table.autocov[group * LAG_COUNT] = biased_var * pixels;
    table.pixels[group] = pixels;
    table
}

fn eval_piecewise_luma(curve: &[f64; CURVE_KNOTS], luma_code: f64) -> f64 {
    for idx in 0..(CURVE_KNOTS - 1) {
        let x0 = f64::from(CURVE_LUMA_KNOTS[idx]);
        let x1 = f64::from(CURVE_LUMA_KNOTS[idx + 1]);
        if luma_code <= x1 {
            let frac = ((luma_code - x0) / (x1 - x0)).clamp(0.0, 1.0);
            return curve[idx] + frac * (curve[idx + 1] - curve[idx]);
        }
    }
    curve[CURVE_KNOTS - 1]
}

#[test]
fn unbiased_spatial_variance_16_recovers_true_variance_on_white_and_correlated_fields() {
    let width = 512;
    let height = 512;
    let target_sigma = 4.0 / 255.0;

    // White Gaussian field.
    let white: Vec<f64> = ar_field(&[0.0; AR_COEFFS], width, height, 801)
        .into_iter()
        .map(|sample| sample * target_sigma)
        .collect();
    let white_mean = white.iter().sum::<f64>() / white.len() as f64;
    let white_true_var = white
        .iter()
        .map(|&sample| (sample - white_mean).powi(2))
        .sum::<f64>()
        / white.len() as f64;

    let white_rec = plane_detrended_record_16(&white, width, height);
    let white_var = unbiased_spatial_variance_16(&white_rec).expect("white variance");
    let white_cov = unbiased_spatial_autocov_16(&white_rec).expect("white autocov");
    let white_rel_err = (white_var - white_true_var).abs() / white_true_var;
    assert!(
        white_rel_err < 0.03,
        "white var {white_var:.8} vs true {white_true_var:.8} (rel_err={white_rel_err:.4})"
    );
    assert!(
        (white_cov[1] / white_cov[0]).abs() < 0.03,
        "white lag-1 corr should be near 0, got {}",
        white_cov[1] / white_cov[0]
    );

    // Separable 2D AR(1) rho = 0.50 field.
    let mut ar1 = [0.0_f64; AR_COEFFS];
    ar1[offset_lane(0, -1)] = 0.50;
    ar1[offset_lane(-1, 0)] = 0.50;
    ar1[offset_lane(-1, -1)] = -0.25;
    let correlated: Vec<f64> = ar_field(&ar1, width, height, 802)
        .into_iter()
        .map(|sample| sample * target_sigma)
        .collect();
    let corr_mean = correlated.iter().sum::<f64>() / correlated.len() as f64;
    let corr_true_var = correlated
        .iter()
        .map(|&sample| (sample - corr_mean).powi(2))
        .sum::<f64>()
        / correlated.len() as f64;

    let corr_rec = plane_detrended_record_16(&correlated, width, height);
    let corr_var = unbiased_spatial_variance_16(&corr_rec).expect("ar1 variance");
    let corr_cov = unbiased_spatial_autocov_16(&corr_rec).expect("ar1 autocov");
    let corr_rel_err = (corr_var - corr_true_var).abs() / corr_true_var;
    assert!(
        corr_rel_err < 0.03,
        "ar1 var {corr_var:.8} vs true {corr_true_var:.8} (rel_err={corr_rel_err:.4})"
    );
    let rho1 = corr_cov[1] / corr_cov[0];
    assert!(
        (rho1 - 0.50).abs() < 0.03,
        "ar1 lag-1 corr should be near 0.50, got {rho1:.4}"
    );
}

#[test]
fn unbiased_spatial_autocov_16_rejects_degenerate_and_non_finite_records() {
    assert!(unbiased_spatial_autocov_16(&[]).is_none());
    assert!(unbiased_spatial_variance_16(&[]).is_none());

    // Missing pixel count lane (length == LAG_COUNT instead of LAG_COUNT + 1).
    let short = vec![1.0; LAG_COUNT];
    assert!(unbiased_spatial_autocov_16(&short).is_none());
    assert!(unbiased_spatial_variance_16(&short).is_none());

    // Zero pixels.
    let mut zero_px = vec![0.0; LAG_COUNT + 1];
    zero_px[0] = 10.0;
    assert!(unbiased_spatial_autocov_16(&zero_px).is_none());

    // Zero or negative lag-0.
    let mut neg_lag0 = vec![0.0; LAG_COUNT + 1];
    neg_lag0[0] = -1.0;
    neg_lag0[LAG_COUNT] = 10_000.0;
    assert!(unbiased_spatial_autocov_16(&neg_lag0).is_none());

    // NaN and Inf lanes.
    let mut nan_rec = vec![0.0; LAG_COUNT + 1];
    nan_rec[0] = 10.0;
    nan_rec[1] = f64::NAN;
    nan_rec[LAG_COUNT] = 10_000.0;
    assert!(unbiased_spatial_autocov_16(&nan_rec).is_none());

    let mut inf_rec = vec![0.0; LAG_COUNT + 1];
    inf_rec[0] = 10.0;
    inf_rec[2] = f64::INFINITY;
    inf_rec[LAG_COUNT] = 10_000.0;
    assert!(unbiased_spatial_autocov_16(&inf_rec).is_none());
}

#[test]
fn removed_ceiling_luma_uses_narrow_knot_weight_squared_ignoring_pixel_skew() {
    let mut removed = RemovedSums::zeroed();
    let set_bin = |sums: &mut RemovedSums, bin: usize, count: f64, sigma_codes: f64| {
        let sigma = sigma_codes / 255.0;
        sums.count[bin] = count;
        sums.sum[bin] = 0.0;
        sums.sum_sq[bin] = (count - 1.0) * sigma * sigma;
    };

    // b01 (center 23.9) has huge pixel count and tiny sigma; b02 (39.8) has 20x more pixels than
    // b03 (55.8) and b04 (71.7).
    set_bin(&mut removed, 1, 1_000_000.0, 0.2);
    set_bin(&mut removed, 2, 200_000.0, 1.0);
    set_bin(&mut removed, 3, 10_000.0, 2.0);
    set_bin(&mut removed, 4, 10_000.0, 2.0);

    let inflated = [8.0 / 255.0; CURVE_KNOTS];
    let capped = apply_removed_ceiling_luma(inflated, &removed);

    let expected_k0 = REMOVED_CEILING_KAPPA * (0.2 / 255.0);
    assert!(
        (capped[0] - expected_k0).abs() < 1.0e-6,
        "knot 0 should cap to {expected_k0:.6}, got {:.6}",
        capped[0]
    );

    // Exact w^2-weighted RMS over b02, b03, b04 at knot 1 (Y = 64).
    let knot1_bins: [(usize, f64); 3] = [(2, 1.0 / 255.0), (3, 2.0 / 255.0), (4, 2.0 / 255.0)];
    let mut w_sum = 0.0;
    let mut w_var = 0.0;
    for (bin, sigma) in knot1_bins {
        let center = (bin as f64 + 0.5) * 255.0 / 16.0;
        let weight = if center <= 64.0 {
            center / 64.0
        } else {
            (128.0 - center) / 64.0
        };
        let w2 = weight * weight;
        w_sum += w2;
        w_var += w2 * sigma * sigma;
    }
    let expected_k1 = REMOVED_CEILING_KAPPA * (w_var / w_sum).sqrt();
    assert!(
        (capped[1] - expected_k1).abs() < 1.0e-6,
        "knot 1 should match w^2-weighted ceiling {expected_k1:.6}, got {:.6}",
        capped[1]
    );
    assert!(
        capped[1] > 2.3 / 255.0,
        "knot 1 must not be crushed by b01 or b02 pixel skew, got {:.4}c",
        capped[1] * 255.0
    );
}

#[test]
fn persistence_recovery_restores_cancelled_strength_without_overboosting_frozen_or_fresh() {
    let edges = bucket_edges();

    // Case A: dual-layer persistent grain (p1 = 0.70, temporal = 0.70c, spatial = 1.30c).
    let base_a = 0.70 / 255.0;
    let spatial_a = white_spatial_table(1.30 / 255.0, 100_000.0, &edges);
    let boosted_a = apply_persistence_recovery([base_a; CURVE_KNOTS], base_a, &spatial_a, Some(0.70), &edges);
    let expected_a = (1.30_f64 / 0.70).min(1.0 / (1.0 - 0.70_f64).sqrt()) * base_a;
    assert!(
        (boosted_a[2] - expected_a).abs() / expected_a < 0.02,
        "Case A: got {:.6} vs expected {:.6}",
        boosted_a[2],
        expected_a
    );

    // Case B: flat StaticFrozen already at full 12c.
    let base_b = 12.0 / 255.0;
    let spatial_b = white_spatial_table(12.0 / 255.0, 100_000.0, &edges);
    let boosted_b = apply_persistence_recovery([base_b; CURVE_KNOTS], base_b, &spatial_b, Some(0.95), &edges);
    assert!(
        boosted_b[2] / base_b <= 1.01,
        "flat StaticFrozen must not boost, ratio={:.4}",
        boosted_b[2] / base_b
    );

    // Case C: non-flat WideRamp StaticFrozen [4, 10, 16, 10, 4] concentrated around midtones.
    let wide_curve = [4.0 / 255.0, 10.0 / 255.0, 16.0 / 255.0, 10.0 / 255.0, 4.0 / 255.0];
    let mut removed_c = RemovedSums::zeroed();
    let mut total_px = 0.0;
    let mut weighted_sq = 0.0;
    for bin in 6..=9 {
        let count = 25_000.0;
        let center = (bin as f64 + 0.5) * 255.0 / 16.0;
        let sigma = eval_piecewise_luma(&wide_curve, center);
        removed_c.count[bin] = count;
        removed_c.sum[bin] = 0.0;
        removed_c.sum_sq[bin] = (count - 1.0) * sigma * sigma;
        total_px += count;
        weighted_sq += count * sigma * sigma;
    }
    let true_midtone_rms = (weighted_sq / total_px).sqrt();
    let segment_c = Segment {
        first_frame: 0,
        last_frame: 23,
        chunks: 0..1,
        table: TableSums::zeroed(),
        spatial_table: white_spatial_table(true_midtone_rms, 100_000.0, &edges),
        removed: removed_c,
        sigmas: vec![9.0 / 255.0; 24],
        calm_weights: vec![1.0; 24],
        curves: vec![wide_curve; 24],
        curve_calm_weights: vec![1.0; 24],
    };
    let recovered_c =
        segment_luma_strength_with_p1(&segment_c, Some(0.95), &edges).expect("wide ramp strength");
    let ratio_c = recovered_c[2] / wide_curve[2];
    assert!(
        ratio_c <= 1.02,
        "WideRamp StaticFrozen must not over-boost via midtone RMS mismatch, ratio={ratio_c:.4}"
    );

    // Case D: fresh grain (p1 = 0.10 < 0.30).
    let base_d = 1.0 / 255.0;
    let spatial_d = white_spatial_table(2.0 / 255.0, 100_000.0, &edges);
    let boosted_d = apply_persistence_recovery([base_d; CURVE_KNOTS], base_d, &spatial_d, Some(0.10), &edges);
    assert_eq!(boosted_d, [base_d; CURVE_KNOTS], "fresh grain must not boost");

    // Case E: clean static scene (base < MIN_PERSIST_RECOVER_SIGMA).
    let base_e = 0.20 / 255.0;
    let spatial_e = white_spatial_table(1.0 / 255.0, 100_000.0, &edges);
    let boosted_e = apply_persistence_recovery([base_e; CURVE_KNOTS], base_e, &spatial_e, Some(0.80), &edges);
    assert_eq!(
        boosted_e, [base_e; CURVE_KNOTS],
        "clean static scene below sigma floor must not boost"
    );
}

#[test]
fn persistence_recovery_handles_legacy_empty_removed_and_non_finite_p1() {
    let edges = bucket_edges();
    let base = 0.80 / 255.0;
    let curve = [base; CURVE_KNOTS];
    let spatial = white_spatial_table(1.40 / 255.0, 100_000.0, &edges);

    for bad_p1 in [None, Some(f64::NAN), Some(f64::INFINITY), Some(-0.5)] {
        assert_eq!(
            apply_persistence_recovery(curve, base, &spatial, bad_p1, &edges),
            curve,
            "bad p1 {bad_p1:?} must return curve unchanged"
        );
    }
    assert_eq!(
        apply_persistence_recovery(curve, f64::NAN, &spatial, Some(0.70), &edges),
        curve,
        "NaN ref_sigma must return curve unchanged"
    );

    // Legacy v2.0 Segment with empty `removed` must fall back to `base_sigma` and boost cleanly.
    let legacy_segment = Segment {
        first_frame: 0,
        last_frame: 23,
        chunks: 0..1,
        table: TableSums::zeroed(),
        spatial_table: spatial,
        removed: RemovedSums::zeroed(),
        sigmas: vec![base; 24],
        calm_weights: vec![1.0; 24],
        curves: vec![curve; 24],
        curve_calm_weights: vec![1.0; 24],
    };
    let boosted = segment_luma_strength_with_p1(&legacy_segment, Some(0.70), &edges).expect("legacy boost");
    assert!(
        boosted.iter().all(|v| v.is_finite() && *v > base),
        "legacy segment with empty removed must boost cleanly via base_sigma fallback: {boosted:?}"
    );
}
