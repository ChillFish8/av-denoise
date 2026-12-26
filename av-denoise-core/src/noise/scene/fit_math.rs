#[cfg(test)]
use std::cmp::Ordering;

/// Threshold below which selection falls back directly to `select_nth_unstable`.
const RADIX_THRESHOLD: usize = 512;

/// Number of bins for an 11-bit radix histogram.
const RADIX_BINS: usize = 2048;

/// Mask for 11-bit radix digits.
const RADIX_MASK: usize = RADIX_BINS - 1;

/// Base white-noise spatial-MAD effective degrees of freedom for `looks = 2..=5`.
const TEMPORAL_DOF_TABLE: [f64; 4] = [31.0, 61.5, 101.0, 142.0];

/// Compile-time capacity for stack-allocated IRLS regression buffers.
pub(super) const MAX_IRLS_POINTS: usize = 24;

/// Maximum Phase 1 Huber IRLS iterations.
const HUBER_ITERS: usize = 5;

/// Maximum Phase 2 Tukey biweight IRLS iterations.
const TUKEY_ITERS: usize = 6;

/// Huber transition threshold (log-sigma) for positive residuals.
const HUBER_DELTA_POS: f64 = 0.45;

/// Tighter Huber transition threshold (log-sigma) for negative residuals.
const HUBER_DELTA_NEG: f64 = 0.30;

/// Normal `Phi^-1(0.75)` scale factor converting MAD to Gaussian standard deviation.
const MAD_TO_SIGMA: f64 = 0.674_489_75;

/// Lower floor on estimated residual scale to prevent zero-MAD collapse on clean synthetic bins.
const TUKEY_SCALE_FLOOR: f64 = 0.16;

/// Standard 95%-Gaussian-efficiency Tukey biweight tuning constant.
const TUKEY_C_EFF95: f64 = 4.685;

/// Minimum adaptive Tukey biweight cutoff in log-sigma units.
const TUKEY_C_MIN: f64 = 0.75;

/// Maximum adaptive Tukey biweight cutoff in log-sigma units.
const TUKEY_C_MAX: f64 = 1.35;

/// Asymmetric tightening multiplier applied to the Tukey cutoff on negative residuals.
const TUKEY_NEG_SCALE: f64 = 0.85;

/// Early-exit infinity-norm convergence tolerance for IRLS parameter updates.
const IRLS_TOL: f64 = 1.0e-6;

/// Shared fixed Tukey biweight loss cutoff used for all candidate models in BIC comparison.
pub(super) const BIC_TUKEY_CUTOFF: f64 = 0.80;

/// Weighting schedule for [solve_irls_ridge].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IrlsMode {
    /// Symmetric Huber into symmetric Tukey biweight, avoiding directional bias on 1-param fits.
    Symmetric,
    /// Asymmetric Huber into asymmetric Tukey biweight with tighter downward outlier rejection.
    DownwardProtected,
    /// Skips Phase 1 Huber and runs asymmetric Tukey biweight directly from `init`.
    WarmTukeyOnly,
}

/// Returns the piecewise-linear saturation hat weights at knots `0.5` and `1.0`.
#[inline(always)]
pub(super) fn sat_hat_pair(saturation: f64) -> (f64, f64) {
    let doubled = 2.0 * saturation - 1.0;
    let mid = (1.0 - doubled.abs()).max(0.0);
    let high = doubled.max(0.0);

    (mid, high)
}

/// Standard normal quantile `Phi^-1(p)` for `p` strictly between 0 and 1.
fn normal_quantile(probability: f64) -> f64 {
    if (probability - 0.15).abs() < 1.0e-12 {
        return -1.036_433_389_493_789_8;
    }

    if (probability - 0.20).abs() < 1.0e-12 {
        return -0.841_621_233_572_914_3;
    }

    if (probability - 0.50).abs() < 1.0e-12 {
        return 0.0;
    }

    // Acklam rational approximation, accurate to < 1.15e-9 across (0, 1).
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    let clamped = probability.clamp(1.0e-12, 1.0 - 1.0e-12);
    let low = 0.02425;
    let high = 1.0 - low;

    if clamped < low {
        let q = (-2.0 * clamped.ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        return num / den;
    }

    if clamped > high {
        let q = (-2.0 * (1.0 - clamped).ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        return -(num / den);
    }

    let q = clamped - 0.5;
    let r = q * q;
    let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
    let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;

    num / den
}

/// Wilson-Hilferty approximation of `Q_quantile(chi2_dof / dof)`.
pub(crate) fn chi2_quantile_factor(dof: f64, quantile: f64) -> f64 {
    let z = normal_quantile(quantile);
    let term = 2.0 / (9.0 * dof.max(1.0));

    (1.0 - term + z * term.sqrt()).max(0.1).powi(3)
}

/// Effective temporal variance degrees of freedom for `median_looks` and spectral slope `r_coarse`.
pub(crate) fn effective_temporal_dof(median_looks: f64, r_coarse: f64) -> f64 {
    let safe_looks = if median_looks.is_finite() {
        median_looks
    } else {
        2.0
    };

    let safe_r = if r_coarse.is_finite() { r_coarse } else { 1.0 };
    let clamped_looks = safe_looks.clamp(2.0, 5.0);
    let pos = clamped_looks - 2.0;
    let lower = (pos.floor() as usize).min(2);
    let blend = pos - lower as f64;
    let base_dof =
        TEMPORAL_DOF_TABLE[lower] + (TEMPORAL_DOF_TABLE[lower + 1] - TEMPORAL_DOF_TABLE[lower]) * blend;
    let correlation_area = (1.0 + 0.5 * (safe_r - 1.0).max(0.0)).clamp(1.0, 4.0);

    base_dof / correlation_area
}

/// Solves `(gram + diag(ridge)) * x = rhs` by Gaussian elimination with partial pivoting.
pub(super) fn solve_dense_ridge<const N: usize>(
    mut gram: [[f64; N]; N],
    mut rhs: [f64; N],
    ridge: [f64; N],
) -> Option<[f64; N]> {
    for i in 0..N {
        gram[i][i] += ridge[i];
    }

    for pivot in 0..N {
        let mut best_row = pivot;
        let mut best_abs = gram[pivot][pivot].abs();
        for (row, gram_row) in gram.iter().enumerate().take(N).skip(pivot + 1) {
            let abs = gram_row[pivot].abs();
            if abs > best_abs {
                best_abs = abs;
                best_row = row;
            }
        }

        if best_abs < 1.0e-12 || !best_abs.is_finite() {
            return None;
        }

        if best_row != pivot {
            gram.swap(pivot, best_row);
            rhs.swap(pivot, best_row);
        }

        let diag = gram[pivot][pivot];
        let pivot_row = gram[pivot];
        let pivot_rhs = rhs[pivot];
        for (row_slice, rhs_val) in gram.iter_mut().zip(rhs.iter_mut()).skip(pivot + 1) {
            let factor = row_slice[pivot] / diag;
            row_slice[pivot] = 0.0;
            for (cell, &pivot_val) in row_slice.iter_mut().zip(pivot_row.iter()).skip(pivot + 1) {
                *cell -= factor * pivot_val;
            }
            *rhs_val -= factor * pivot_rhs;
        }
    }

    let mut solution = [0.0f64; N];
    for row in (0..N).rev() {
        let mut sum = rhs[row];
        for col in row + 1..N {
            sum -= gram[row][col] * solution[col];
        }
        let value = sum / gram[row][row];
        if !value.is_finite() {
            return None;
        }
        solution[row] = value;
    }

    Some(solution)
}

/// Computes the weighted median of `(value, weight)` pairs in place, returning `0.0` when empty.
pub(super) fn weighted_median(pairs: &mut [(f64, f64)]) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }

    let total_weight: f64 = pairs.iter().map(|pair| pair.1).sum();
    if total_weight <= 0.0 || !total_weight.is_finite() {
        return 0.0;
    }

    pairs.sort_by(|left, right| left.0.total_cmp(&right.0));
    let half = 0.5 * total_weight;
    let mut cumulative = 0.0;

    for (idx, pair) in pairs.iter().enumerate() {
        cumulative += pair.1;
        if cumulative > half {
            return pair.0;
        }

        if cumulative == half {
            if idx + 1 < pairs.len() {
                return 0.5 * (pair.0 + pairs[idx + 1].0);
            }

            return pair.0;
        }
    }

    pairs[pairs.len() - 1].0
}

/// Bounded C1-continuous Tukey biweight loss normalized so `rho(r) = r^2 + O(r^4)` near zero.
#[inline]
pub(super) fn tukey_biweight_rho(residual: f64, cutoff: f64) -> f64 {
    let ratio = residual.abs() / cutoff;
    if ratio >= 1.0 {
        return (cutoff * cutoff) / 3.0;
    }

    let one_minus = 1.0 - ratio * ratio;

    ((cutoff * cutoff) / 3.0) * (1.0 - one_minus * one_minus * one_minus)
}

#[inline]
fn dot_product<const N: usize>(left: [f64; N], right: [f64; N]) -> f64 {
    let mut acc = 0.0;
    for i in 0..N {
        acc += left[i] * right[i];
    }

    acc
}

#[inline]
fn huber_weight(residual: f64, delta_pos: f64, delta_neg: f64) -> f64 {
    let delta = if residual >= 0.0 { delta_pos } else { delta_neg };
    let abs_res = residual.abs();
    if abs_res <= delta { 1.0 } else { delta / abs_res }
}

#[inline]
fn tukey_weight(residual: f64, cutoff: f64) -> f64 {
    let ratio = residual.abs() / cutoff;
    if ratio >= 1.0 {
        0.0
    } else {
        let one_minus = 1.0 - ratio * ratio;
        one_minus * one_minus
    }
}

#[inline]
fn max_abs_diff<const N: usize>(left: [f64; N], right: [f64; N]) -> f64 {
    let mut max_diff = 0.0_f64;
    for i in 0..N {
        max_diff = max_diff.max((left[i] - right[i]).abs());
    }

    max_diff
}

/// Fits a regularized linear model via stack-allocated Huber-to-Tukey biweight IRLS.
pub(super) fn solve_irls_ridge<const N: usize>(
    basis: &[[f64; N]],
    targets: &[f64],
    weights: &[f64],
    ridge: [f64; N],
    init: [f64; N],
    mode: IrlsMode,
) -> Option<[f64; N]> {
    debug_assert!(basis.len() <= MAX_IRLS_POINTS);
    debug_assert!(basis.len() == targets.len() && basis.len() == weights.len());

    let len = basis.len();
    if len == 0 || len > MAX_IRLS_POINTS {
        return None;
    }

    let delta_neg = if matches!(mode, IrlsMode::Symmetric) {
        HUBER_DELTA_POS
    } else {
        HUBER_DELTA_NEG
    };

    let neg_scale = if matches!(mode, IrlsMode::Symmetric) {
        1.0
    } else {
        TUKEY_NEG_SCALE
    };

    let mut beta = init;

    if !matches!(mode, IrlsMode::WarmTukeyOnly) {
        for _ in 0..HUBER_ITERS {
            let mut gram = [[0.0_f64; N]; N];
            let mut rhs = [0.0_f64; N];
            for i in 0..len {
                let residual = targets[i] - dot_product(beta, basis[i]);
                let robust_weight = weights[i] * huber_weight(residual, HUBER_DELTA_POS, delta_neg);
                for row in 0..N {
                    rhs[row] += robust_weight * basis[i][row] * targets[i];
                    for col in 0..N {
                        gram[row][col] += robust_weight * basis[i][row] * basis[i][col];
                    }
                }
            }

            let solution = solve_dense_ridge(gram, rhs, ridge)?;
            let diff = max_abs_diff(solution, beta);
            beta = solution;
            if diff < IRLS_TOL {
                break;
            }
        }
    }

    let mut abs_residuals = [(0.0_f64, 0.0_f64); MAX_IRLS_POINTS];
    for i in 0..len {
        let abs_res = (targets[i] - dot_product(beta, basis[i])).abs();
        abs_residuals[i] = (abs_res, weights[i]);
    }
    let mad = weighted_median(&mut abs_residuals[..len]);
    let scale = (mad / MAD_TO_SIGMA).max(TUKEY_SCALE_FLOOR);
    let cutoff = (TUKEY_C_EFF95 * scale).clamp(TUKEY_C_MIN, TUKEY_C_MAX);

    for _ in 0..TUKEY_ITERS {
        let mut gram = [[0.0_f64; N]; N];
        let mut rhs = [0.0_f64; N];
        let mut eff_weight = 0.0;
        for i in 0..len {
            let residual = targets[i] - dot_product(beta, basis[i]);
            let dir_cutoff = if residual >= 0.0 {
                cutoff
            } else {
                neg_scale * cutoff
            };
            let robust_weight = weights[i] * tukey_weight(residual, dir_cutoff);
            eff_weight += robust_weight;
            if robust_weight == 0.0 {
                continue;
            }

            for row in 0..N {
                rhs[row] += robust_weight * basis[i][row] * targets[i];
                for col in 0..N {
                    gram[row][col] += robust_weight * basis[i][row] * basis[i][col];
                }
            }
        }

        if eff_weight <= 1.0e-9 {
            break;
        }

        let Some(solution) = solve_dense_ridge(gram, rhs, ridge) else {
            break;
        };
        let diff = max_abs_diff(solution, beta);
        beta = solution;
        if diff < IRLS_TOL {
            break;
        }
    }

    Some(beta)
}

/// Weighted mean Tukey biweight loss across `basis` and `targets` at a shared `cutoff`.
pub(super) fn robust_rss<const N: usize>(
    basis: &[[f64; N]],
    targets: &[f64],
    weights: &[f64],
    weight_sum: f64,
    beta: [f64; N],
    cutoff: f64,
) -> f64 {
    let mut sum = 0.0;
    for i in 0..basis.len() {
        let residual = targets[i] - dot_product(beta, basis[i]);
        sum += weights[i] * tukey_biweight_rho(residual, cutoff);
    }

    sum / weight_sum
}

/// Maps `f64` to an unsigned key whose integer order matches `f64::total_cmp`.
#[cfg(test)]
#[inline(always)]
pub(super) fn f64_total_key(value: f64) -> u64 {
    let bits = value.to_bits();
    let mask = (((bits as i64) >> 63) as u64) | (1_u64 << 63);
    bits ^ mask
}

/// Recovers the exact `f64` from a key produced by [f64_total_key].
#[cfg(test)]
#[inline(always)]
pub(super) fn f64_from_total_key(key: u64) -> f64 {
    let mask = (((!key as i64) >> 63) as u64) | (1_u64 << 63);
    f64::from_bits(key ^ mask)
}

/// Maps `f32` to an unsigned key whose integer order matches `f32::total_cmp`.
#[inline(always)]
pub(super) fn f32_total_key(value: f32) -> u32 {
    let bits = value.to_bits();
    let mask = (((bits as i32) >> 31) as u32) | (1_u32 << 31);
    bits ^ mask
}

/// Recovers the exact `f32` from a key produced by [f32_total_key].
#[inline(always)]
pub(super) fn f32_from_total_key(key: u32) -> f32 {
    let mask = (((!key as i32) >> 31) as u32) | (1_u32 << 31);
    f32::from_bits(key ^ mask)
}

/// Selects the `lower` (and optionally `lower + 1`) order statistics from `u32` keys via radix bucketing.
fn select_pair_u32(keys: &mut [u32], mut lower: usize, need_upper: bool) -> (u32, u32) {
    let mut slice = keys;

    for shift in [21u32, 10u32] {
        if slice.len() <= RADIX_THRESHOLD {
            break;
        }

        let mut counts = [0u32; RADIX_BINS];
        for &key in slice.iter() {
            let bin = ((key >> shift) as usize) & RADIX_MASK;
            counts[bin] += 1;
        }

        let mut prefix = 0usize;
        let mut bucket = 0usize;
        while bucket < RADIX_BINS {
            let count = counts[bucket] as usize;
            if prefix + count > lower {
                break;
            }
            prefix += count;
            bucket += 1;
        }

        let bucket_count = counts[bucket] as usize;
        let rank_in_bucket = lower - prefix;

        if need_upper && rank_in_bucket + 1 == bucket_count {
            let mut next_bucket = bucket + 1;
            while next_bucket < RADIX_BINS && counts[next_bucket] == 0 {
                next_bucket += 1;
            }

            let b_lo = bucket as u32;
            let b_hi = next_bucket as u32;
            let mut max_lo = 0u32;
            let mut min_hi = u32::MAX;
            for &key in slice.iter() {
                let digit = (key >> shift) & RADIX_MASK as u32;
                if digit == b_lo {
                    max_lo = max_lo.max(key);
                } else if digit == b_hi {
                    min_hi = min_hi.min(key);
                }
            }

            return (max_lo, min_hi);
        }

        if bucket_count < slice.len() {
            let target = bucket as u32;
            let mut write = 0usize;
            for read in 0..slice.len() {
                let key = slice[read];
                if ((key >> shift) & RADIX_MASK as u32) == target {
                    slice[write] = key;
                    write += 1;
                }
            }
            slice = &mut slice[..write];
        }

        lower = rank_in_bucket;
    }

    if slice.len() > RADIX_THRESHOLD {
        let prefix_bits = slice[0] & !0x3FF;
        let mut counts = [0u32; 1024];
        for &key in slice.iter() {
            counts[(key & 0x3FF) as usize] += 1;
        }

        let mut prefix = 0usize;
        let mut bucket = 0usize;
        while bucket < 1024 {
            let count = counts[bucket] as usize;
            if prefix + count > lower {
                break;
            }
            prefix += count;
            bucket += 1;
        }

        let lower_key = prefix_bits | bucket as u32;
        if !need_upper || lower - prefix + 1 < counts[bucket] as usize {
            return (lower_key, lower_key);
        }

        let mut next_bucket = bucket + 1;
        while next_bucket < 1024 && counts[next_bucket] == 0 {
            next_bucket += 1;
        }
        let upper_key = prefix_bits | next_bucket as u32;
        return (lower_key, upper_key);
    }

    let (_, lower_ref, above) = slice.select_nth_unstable(lower);
    let lower_key = *lower_ref;
    if !need_upper || above.is_empty() {
        return (lower_key, lower_key);
    }

    let upper_key = above.iter().copied().min().unwrap_or(lower_key);
    (lower_key, upper_key)
}

/// The `fraction` quantile of total-order `u32` keys, linear between the two nearest ranks.
pub(super) fn quantile_u32_in_place(keys: &mut [u32], fraction: f64) -> f64 {
    if keys.is_empty() {
        return f64::NAN;
    }

    let last = keys.len() - 1;
    let position = fraction * last as f64;
    let lower = position.floor() as usize;
    let blend = position - lower as f64;
    let need_upper = blend > 0.0 && lower < last;

    let (lower_key, upper_key) = select_pair_u32(keys, lower, need_upper);
    let lower_value = f64::from(f32_from_total_key(lower_key));
    if !need_upper {
        return lower_value;
    }

    let upper_value = f64::from(f32_from_total_key(upper_key));

    lower_value + (upper_value - lower_value) * blend
}

/// The median of total-order `u32` keys, the mean of the middle two for an even count.
pub(super) fn median_u32_in_place(keys: &mut [u32]) -> f32 {
    if keys.is_empty() {
        return 0.0;
    }

    let count = keys.len();
    if !count.is_multiple_of(2) {
        let (mid_key, _) = select_pair_u32(keys, count / 2, false);
        let mid = f32_from_total_key(mid_key);
        return (mid + mid) * 0.5;
    }

    let (lower_key, upper_key) = select_pair_u32(keys, count / 2 - 1, true);
    let lower = f32_from_total_key(lower_key);
    let upper = f32_from_total_key(upper_key);

    (lower + upper) * 0.5
}

/// The `fraction` quantile of total-order `u64` keys, linear between the two nearest ranks.
#[cfg(test)]
pub(super) fn quantile_u64_in_place(keys: &mut [u64], fraction: f64) -> f64 {
    if keys.is_empty() {
        return f64::NAN;
    }

    let last = keys.len() - 1;
    let position = fraction * last as f64;
    let lower = position.floor() as usize;
    let blend = position - lower as f64;

    let (_, lower_ref, above) = keys.select_nth_unstable(lower);
    let lower_value = f64_from_total_key(*lower_ref);
    if blend == 0.0 || above.is_empty() {
        return lower_value;
    }

    let upper_key = above.iter().copied().min().unwrap_or(*lower_ref);
    let upper_value = f64_from_total_key(upper_key);

    lower_value + (upper_value - lower_value) * blend
}

/// The `fraction` quantile of `values`, linear between the two nearest ranks, NaN when empty.
#[cfg(test)]
pub(super) fn quantile_in_place(values: &mut [f64], fraction: f64) -> f64 {
    quantile_by(values, fraction, |left, right| {
        f64_total_key(*left).cmp(&f64_total_key(*right))
    })
}

#[cfg(test)]
#[inline(always)]
fn quantile_by<F>(values: &mut [f64], fraction: f64, mut cmp: F) -> f64
where
    F: FnMut(&f64, &f64) -> Ordering,
{
    if values.is_empty() {
        return f64::NAN;
    }

    let last = values.len() - 1;
    let position = fraction * last as f64;
    let lower = position.floor() as usize;

    let (_, lower_ref, above) = values.select_nth_unstable_by(lower, &mut cmp);
    let lower_value = *lower_ref;
    let blend = position - lower as f64;
    if blend == 0.0 || above.is_empty() {
        return lower_value;
    }

    let upper_value = above.iter().copied().min_by(&mut cmp).unwrap_or(lower_value);

    lower_value + (upper_value - lower_value) * blend
}
