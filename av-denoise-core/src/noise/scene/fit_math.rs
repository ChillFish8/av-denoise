use std::cmp::Ordering;

use super::fit::LUMA_KNOTS;

/// The hat function of luma knot `index` at `luma`, 1 at its knot and 0 at its neighbours.
#[inline]
pub(super) fn luma_hat(luma: f64, index: usize) -> f64 {
    let knot = LUMA_KNOTS[index];
    let left = match index {
        0 => knot - 1.0,
        _ => LUMA_KNOTS[index - 1],
    };
    let right = LUMA_KNOTS.get(index + 1).copied().unwrap_or(knot + 1.0);

    let rising = (luma - left) / (knot - left);
    let falling = (right - luma) / (right - knot);

    rising.min(falling).clamp(0.0, 1.0)
}

/// Returns the active segment index and its two non-zero luma hat weights.
#[inline]
pub(super) fn luma_hat_pair(luma: f64) -> (u8, f64, f64) {
    if luma <= 0.0 {
        return (0, (luma + 1.0).clamp(0.0, 1.0), 0.0);
    }

    if luma >= 255.0 {
        return (3, 0.0, (256.0 - luma).clamp(0.0, 1.0));
    }

    let segment = ((luma * (1.0 / 64.0)) as usize).min(3);
    let left = LUMA_KNOTS[segment];
    let inv_span = if segment < 3 { 1.0 / 64.0 } else { 1.0 / 63.0 };
    let w1 = (luma - left) * inv_span;

    (segment as u8, 1.0 - w1, w1)
}

#[inline]
pub(super) fn dot4(left: &[f64; 4], right: &[f64; 4]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3]
}

/// Fast natural logarithm for finite positive values, accurate to better than 1e-9.
#[inline]
pub(super) fn fast_ln(value: f64) -> f64 {
    const SQRT2_HALF_BITS: u64 = 0x3FE6_A09E_667F_3BCD;
    const EXPONENT_BIAS: i64 = 1023;
    const MANTISSA_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
    const ONE_BITS: u64 = 0x3FF0_0000_0000_0000;

    let bits = value.to_bits();
    let mut exponent = ((bits >> 52) as i64) - EXPONENT_BIAS;
    let mut mantissa = f64::from_bits((bits & MANTISSA_MASK) | ONE_BITS);

    if mantissa.to_bits() < SQRT2_HALF_BITS {
        mantissa *= 2.0;
        exponent -= 1;
    } else if mantissa > std::f64::consts::SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }

    let fraction = (mantissa - 1.0) / (mantissa + 1.0);
    let sq = fraction * fraction;
    let poly = 1.0 + sq * (1.0 / 3.0 + sq * (1.0 / 5.0 + sq * (1.0 / 7.0 + sq * (1.0 / 9.0))));

    (exponent as f64) * std::f64::consts::LN_2 + 2.0 * fraction * poly
}

/// Fast exponential for finite log-variance inputs, accurate to better than 1e-8.
#[inline]
pub(super) fn fast_exp(value: f64) -> f64 {
    const LN2_LO: f64 = 2.319_046_813_846_299_6e-17;

    let clamped = value.clamp(-700.0, 700.0);
    let scaled = (clamped * std::f64::consts::LOG2_E).round();
    let remainder = (clamped - scaled * std::f64::consts::LN_2) - scaled * LN2_LO;

    let mut poly = 1.0 / 5040.0;
    poly = poly * remainder + 1.0 / 720.0;
    poly = poly * remainder + 1.0 / 120.0;
    poly = poly * remainder + 1.0 / 24.0;
    poly = poly * remainder + 1.0 / 6.0;
    poly = poly * remainder + 0.5;
    poly = poly * remainder + 1.0;
    poly = poly * remainder + 1.0;

    let pow2 = f64::from_bits(((scaled as i64 + 1023) as u64) << 52);

    poly * pow2
}

/// The median of the usable `values`, each counted by its `weights`.
///
/// It is the smallest value whose cumulative weight reaches half the total, and NaN when no value is
/// usable.
pub(super) fn weighted_median(
    values: &[f64],
    weights: &[f64],
    trust: &[f64],
    pairs: &mut Vec<(f64, f64)>,
) -> f64 {
    pairs.clear();
    for ((&value, &weight), &cell_trust) in values.iter().zip(weights).zip(trust) {
        if cell_trust > 0.0 {
            pairs.push((value, weight));
        }
    }

    weighted_median_in_place(pairs)
}

/// Linear-time weighted median via 3-way quickselect on finite keys.
fn weighted_median_in_place(pairs: &mut [(f64, f64)]) -> f64 {
    if pairs.is_empty() {
        return f64::NAN;
    }

    let total: f64 = pairs.iter().map(|(_, weight)| weight).sum();
    let mut target = 0.5 * total;
    let mut slice = pairs;

    while slice.len() > 1 {
        let pivot = median_of_three_key(slice);
        let (less_end, greater_start) = partition_three_way(slice, pivot);

        let mut less_weight = 0.0;
        for &(_, weight) in &slice[..less_end] {
            less_weight += weight;
        }

        if less_end > 0 && less_weight >= target {
            slice = &mut slice[..less_end];
            continue;
        }

        let mut equal_weight = 0.0;
        for &(_, weight) in &slice[less_end..greater_start] {
            equal_weight += weight;
        }

        if greater_start == slice.len() || less_weight + equal_weight >= target {
            return pivot;
        }

        target -= less_weight + equal_weight;
        slice = &mut slice[greater_start..];
    }

    slice[0].0
}

fn median_of_three_key(slice: &[(f64, f64)]) -> f64 {
    let first = slice[0].0;
    let mid = slice[slice.len() / 2].0;
    let last = slice[slice.len() - 1].0;

    first.max(mid.min(last)).min(mid.max(last))
}

fn partition_three_way(slice: &mut [(f64, f64)], pivot: f64) -> (usize, usize) {
    let mut less = 0;
    let mut index = 0;
    let mut greater = slice.len();

    while index < greater {
        let key = slice[index].0;
        if key < pivot {
            slice.swap(less, index);
            less += 1;
            index += 1;
        } else if key > pivot {
            greater -= 1;
            slice.swap(index, greater);
        } else {
            index += 1;
        }
    }

    (less, greater)
}

#[inline]
fn cmp_finite(left: &f64, right: &f64) -> Ordering {
    if left < right {
        Ordering::Less
    } else if left > right {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// The `fraction` quantile of `values`, linear between the two nearest ranks, NaN when empty.
pub(super) fn quantile_in_place(values: &mut [f64], fraction: f64) -> f64 {
    quantile_by(values, fraction, f64::total_cmp)
}

/// The `fraction` quantile of finite `values`, linear between the two nearest ranks.
pub(super) fn quantile_finite_in_place(values: &mut [f64], fraction: f64) -> f64 {
    quantile_by(values, fraction, cmp_finite)
}

#[inline]
fn quantile_by(values: &mut [f64], fraction: f64, cmp: fn(&f64, &f64) -> Ordering) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }

    let last = values.len() - 1;
    let position = fraction * last as f64;
    let lower = position.floor() as usize;

    let (_, lower_ref, above) = values.select_nth_unstable_by(lower, cmp);
    let lower_value = *lower_ref;
    let upper_value = above.iter().copied().min_by(cmp).unwrap_or(lower_value);
    let blend = position - lower as f64;

    lower_value + (upper_value - lower_value) * blend
}
