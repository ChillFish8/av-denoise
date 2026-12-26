use std::f64::consts::PI;

use super::UNBIASED_RIDGES;
use crate::grain::consts::{AR_COEFFS, LAG_COUNT, LAGS};
use crate::grain::fit::{SPECTRUM_STEPS, ar_denominators, ar_spectrum, undo_mean_removal, yule_walker_ridge};
use crate::grain::guard::solve_safe_chroma_ar;

/// Solves a unit-mean normalized AR spectrum directly from an unbiased 46-lag autocovariance
/// `C_total = C_base + C_fgs` WITHOUT calling `undo_mean_removal`, stepping through diagonal
/// ridge values to guard against slightly indefinite finite-window estimates.
pub(super) fn spectrum_from_unbiased_autocov(autocov: &[f64; LAG_COUNT]) -> Option<Vec<f64>> {
    if !autocov[0].is_finite() || autocov[0] <= 0.0 || !autocov.iter().all(|val| val.is_finite()) {
        return None;
    }

    let mut rec = [0.0f64; LAG_COUNT + 1];
    rec[..LAG_COUNT].copy_from_slice(autocov);
    rec[LAG_COUNT] = 1.0;

    for ridge in UNBIASED_RIDGES {
        let Some(weights) = yule_walker_ridge(&rec, ridge) else {
            continue;
        };
        let denoms = ar_denominators(&weights);
        if !denoms.iter().all(|&d| d.is_finite() && d > 1e-6) {
            continue;
        }
        let spec: Vec<f64> = denoms.into_iter().map(|denom| 1.0 / denom).collect();
        let mean = spec.iter().sum::<f64>() / spec.len() as f64;
        if !mean.is_finite() || mean <= 0.0 {
            continue;
        }
        let normalized: Vec<f64> = spec.into_iter().map(|val| val / mean).collect();
        if normalized.iter().all(|val| val.is_finite() && *val > 0.0) {
            return Some(normalized);
        }
    }

    None
}

pub(super) fn spectral_ratio_ar_update(
    cur_weights: &[f64; AR_COEFFS],
    target_spec: &[f64],
    meas_spec: &[f64],
    eta: f64,
) -> Option<[f64; AR_COEFFS]> {
    let cur_spec = ar_spectrum(cur_weights);
    let mut next_spec = vec![0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];
    for i in 0..next_spec.len() {
        let ratio = (target_spec[i] / meas_spec[i].max(1e-4)).clamp(0.5, 2.0);
        next_spec[i] = cur_spec[i] * ratio.powf(eta);
    }

    let r_new = ifft2_64(&next_spec);
    let mut record = vec![0.0f64; LAG_COUNT + 1];
    for (idx, &(dy, dx)) in LAGS.iter().enumerate() {
        let row = dy as usize;
        let col = if dx >= 0 {
            dx as usize
        } else {
            (SPECTRUM_STEPS as i32 + dx) as usize
        };
        record[idx] = r_new[row * SPECTRUM_STEPS + col];
    }
    record[LAG_COUNT] = 1.0;

    solve_safe_chroma_ar(&record)
}

pub(super) fn spectrum_from_record(record: &[f64]) -> Option<Vec<f64>> {
    let corrected = undo_mean_removal(record);
    let weights = yule_walker_ridge(&corrected, 0.0)?;
    let spec = ar_spectrum(&weights);
    let mean = spec.iter().sum::<f64>() / spec.len() as f64;
    if !mean.is_finite() || mean <= 0.0 {
        return None;
    }
    let normalized: Vec<f64> = spec.into_iter().map(|val| val / mean).collect();
    normalized
        .iter()
        .all(|val| val.is_finite() && *val > 0.0)
        .then_some(normalized)
}

pub(super) fn normalized_ar_spectrum(weights: &[f64; AR_COEFFS]) -> Vec<f64> {
    let spec = ar_spectrum(weights);
    let mean = spec.iter().sum::<f64>() / spec.len() as f64;
    if !mean.is_finite() || mean <= 0.0 {
        return vec![1.0; SPECTRUM_STEPS * SPECTRUM_STEPS];
    }

    spec.into_iter().map(|val| val / mean).collect()
}

pub(super) fn log_spectral_distance(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&sa, &sb)| {
            let d = sa.max(1e-6).ln() - sb.max(1e-6).ln();
            d * d
        })
        .sum();
    (sum_sq / a.len() as f64).sqrt()
}

pub(super) fn hv_lag_ratio(record: &[f64]) -> f64 {
    let mut h3 = 0.0f64;
    let mut h6 = 0.0f64;
    let mut v3 = 0.0f64;
    for (i, &(dy, dx)) in LAGS.iter().enumerate() {
        if dy == 0 && dx == 3 {
            h3 = record[i].abs();
        } else if dy == 0 && dx == 6 {
            h6 = record[i].abs();
        } else if dy == 3 && dx == 0 {
            v3 = record[i].abs();
        }
    }
    let zero = record[0].abs().max(1e-12);
    let h = ((h3 + 0.5 * h6) / zero).max(0.01);
    let v = (v3 / zero).max(0.01);
    h / v
}

pub(super) fn hv_ratio_from_spectrum(spec: &[f64]) -> f64 {
    let r = ifft2_64(spec);
    let mut rec = vec![0.0f64; LAG_COUNT + 1];
    for (i, &(dy, dx)) in LAGS.iter().enumerate() {
        let row = dy as usize;
        let col = if dx >= 0 {
            dx as usize
        } else {
            (SPECTRUM_STEPS as i32 + dx) as usize
        };
        rec[i] = r[row * SPECTRUM_STEPS + col];
    }
    rec[LAG_COUNT] = 1.0;
    hv_lag_ratio(&rec)
}

/// 64x64 2D inverse FFT returning the real part of the autocovariance field.
fn ifft2_64(spectrum: &[f64]) -> Vec<f64> {
    debug_assert_eq!(spectrum.len(), SPECTRUM_STEPS * SPECTRUM_STEPS);
    let mut re = spectrum.to_vec();
    let mut im = vec![0.0f64; SPECTRUM_STEPS * SPECTRUM_STEPS];

    for row in 0..SPECTRUM_STEPS {
        let span = row * SPECTRUM_STEPS..(row + 1) * SPECTRUM_STEPS;
        ifft_64(&mut re[span.clone()], &mut im[span]);
    }

    let mut col_re = [0.0f64; SPECTRUM_STEPS];
    let mut col_im = [0.0f64; SPECTRUM_STEPS];
    for col in 0..SPECTRUM_STEPS {
        for row in 0..SPECTRUM_STEPS {
            col_re[row] = re[row * SPECTRUM_STEPS + col];
            col_im[row] = im[row * SPECTRUM_STEPS + col];
        }
        ifft_64(&mut col_re, &mut col_im);
        for row in 0..SPECTRUM_STEPS {
            re[row * SPECTRUM_STEPS + col] = col_re[row];
        }
    }

    re
}

fn ifft_64(re: &mut [f64], im: &mut [f64]) {
    let n = SPECTRUM_STEPS;
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - 6);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut half = 1usize;
    while half < n {
        let step = PI / half as f64;
        let span = half * 2;
        for start in (0..n).step_by(span) {
            for k in 0..half {
                let (sin, cos) = (step * k as f64).sin_cos();
                let even = start + k;
                let odd = even + half;
                let or = re[odd];
                let oi = im[odd];
                let tr = or * cos - oi * sin;
                let ti = or * sin + oi * cos;
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] += tr;
                im[even] += ti;
            }
        }
        half *= 2;
    }

    let inv_n = 1.0 / n as f64;
    for v in re.iter_mut() {
        *v *= inv_n;
    }

    for v in im.iter_mut() {
        *v *= inv_n;
    }
}
