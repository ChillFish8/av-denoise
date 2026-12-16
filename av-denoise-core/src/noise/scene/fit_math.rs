#[cfg(test)]
use std::cmp::Ordering;

use super::fit::LUMA_KNOTS;

/// Threshold below which selection falls back directly to `select_nth_unstable`.
const RADIX_THRESHOLD: usize = 512;

/// Number of bins for an 11-bit radix histogram.
const RADIX_BINS: usize = 2048;

/// Mask for 11-bit radix digits.
const RADIX_MASK: usize = RADIX_BINS - 1;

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

/// Returns the active segment index and its two non-zero luma hat weights in `f32`.
#[inline(always)]
pub(super) fn luma_hat_pair_f32(luma: f32) -> (u8, f32, f32) {
    if luma <= 0.0 {
        return (0, (luma + 1.0).clamp(0.0, 1.0), 0.0);
    }

    if luma >= 255.0 {
        return (3, 0.0, (256.0 - luma).clamp(0.0, 1.0));
    }

    let segment = ((luma * (1.0 / 64.0)) as usize).min(3);
    let left = LUMA_KNOTS[segment] as f32;
    let inv_span = if segment < 3 { 1.0 / 64.0 } else { 1.0 / 63.0 };
    let w1 = (luma - left) * inv_span;

    (segment as u8, 1.0 - w1, w1)
}

/// Returns the piecewise-linear saturation hat weights at knots `0.5` and `1.0`.
#[inline(always)]
pub(super) fn sat_hat_pair(saturation: f64) -> (f64, f64) {
    let doubled = 2.0 * saturation - 1.0;
    let mid = (1.0 - doubled.abs()).max(0.0);
    let high = doubled.max(0.0);

    (mid, high)
}

/// Returns the piecewise-linear saturation hat weights at knots `0.5` and `1.0` in `f32`.
#[inline(always)]
pub(super) fn sat_hat_pair_f32(saturation: f32) -> (f32, f32) {
    let doubled = 2.0 * saturation - 1.0;
    let mid = (1.0 - doubled.abs()).max(0.0);
    let high = doubled.max(0.0);

    (mid, high)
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

/// Fast natural logarithm for finite positive `f32` values, accurate to better than 1e-6.
#[inline(always)]
pub(super) fn fast_ln_f32(value: f32) -> f32 {
    const SQRT2_HALF_BITS: u32 = 0x3F35_04F3;
    const ONE_BITS: u32 = 0x3F80_0000;
    const OFFSET: u32 = ONE_BITS - SQRT2_HALF_BITS;
    const MANTISSA_MASK: u32 = 0x007F_FFFF;

    let bits = value.to_bits();
    let adjusted = bits.wrapping_add(OFFSET);
    let exponent = ((adjusted >> 23) as i32) - 127;
    let mantissa = f32::from_bits((adjusted & MANTISSA_MASK) + SQRT2_HALF_BITS);

    let fraction = (mantissa - 1.0) / (mantissa + 1.0);
    let sq = fraction * fraction;
    let poly = 1.0 + sq * (1.0 / 3.0 + sq * (1.0 / 5.0 + sq * (1.0 / 7.0)));

    (exponent as f32) * std::f32::consts::LN_2 + 2.0 * fraction * poly
}

/// Fast exponential for finite `f32` log-variance inputs, accurate to better than 1e-6.
#[inline(always)]
pub(super) fn fast_exp_f32(value: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const MAGIC_ROUND: f32 = 12_582_912.0;
    const MAGIC_BITS: u32 = 0x4B40_0000;

    let clamped = value.clamp(-87.0, 88.0);
    let shifted = clamped * std::f32::consts::LOG2_E + MAGIC_ROUND;
    let scaled = shifted - MAGIC_ROUND;
    let exponent = shifted.to_bits().wrapping_sub(MAGIC_BITS) as i32;
    let remainder = (clamped - scaled * LN2_HI) - scaled * LN2_LO;

    let mut poly = 1.0 / 720.0;
    poly = poly * remainder + 1.0 / 120.0;
    poly = poly * remainder + 1.0 / 24.0;
    poly = poly * remainder + 1.0 / 6.0;
    poly = poly * remainder + 0.5;
    poly = poly * remainder + 1.0;
    poly = poly * remainder + 1.0;

    let pow2 = f32::from_bits(((exponent + 127) as u32) << 23);

    poly * pow2
}

/// The weighted median of precomputed total-order `keys`, each counted by its `weights`.
pub(super) fn weighted_median_keys(keys: &[u32], weights: &[f32], pairs: &mut Vec<(u32, f32)>) -> f64 {
    if keys.is_empty() {
        return f64::NAN;
    }

    if keys.len() <= RADIX_THRESHOLD {
        pairs.clear();
        let mut total = 0.0f64;
        for (&key, &weight) in keys.iter().zip(weights) {
            pairs.push((key, weight));
            total += f64::from(weight);
        }

        return weighted_median_in_place(pairs, 0.5 * total);
    }

    let mut hist = [0.0f64; RADIX_BINS];
    let mut total = 0.0f64;
    for (&key, &weight) in keys.iter().zip(weights) {
        let weight_f64 = f64::from(weight);
        hist[(key >> 21) as usize] += weight_f64;
        total += weight_f64;
    }

    let mut target = 0.5 * total;
    let mut bucket = 0usize;
    let mut prefix = 0.0f64;
    while bucket + 1 < RADIX_BINS && prefix + hist[bucket] < target {
        prefix += hist[bucket];
        bucket += 1;
    }

    target -= prefix;
    let target_bucket = bucket as u32;

    pairs.clear();
    for (&key, &weight) in keys.iter().zip(weights) {
        if (key >> 21) == target_bucket {
            pairs.push((key, weight));
        }
    }

    if pairs.len() > RADIX_THRESHOLD {
        let mut hist2 = [0.0f64; RADIX_BINS];
        for &(key, weight) in pairs.iter() {
            let bin = ((key >> 10) as usize) & RADIX_MASK;
            hist2[bin] += f64::from(weight);
        }

        let mut bucket2 = 0usize;
        let mut prefix2 = 0.0f64;
        while bucket2 + 1 < RADIX_BINS && prefix2 + hist2[bucket2] < target {
            prefix2 += hist2[bucket2];
            bucket2 += 1;
        }

        target -= prefix2;
        let target_bucket2 = bucket2 as u32;
        let mut write = 0usize;
        for read in 0..pairs.len() {
            let pair = pairs[read];
            if ((pair.0 >> 10) & RADIX_MASK as u32) == target_bucket2 {
                pairs[write] = pair;
                write += 1;
            }
        }
        pairs.truncate(write);
    }

    weighted_median_in_place(pairs, target)
}

/// Linear-time weighted median via 3-way quickselect on total-order `u32` keys.
fn weighted_median_in_place(pairs: &mut [(u32, f32)], mut target: f64) -> f64 {
    if pairs.is_empty() {
        return f64::NAN;
    }

    let mut slice = pairs;
    while slice.len() > 1 {
        let first = slice[0].0;
        let mid = slice[slice.len() / 2].0;
        let last = slice[slice.len() - 1].0;
        let pivot = first.max(mid.min(last)).min(mid.max(last));
        let (less_end, greater_start) = partition_three_way_u32(slice, pivot);

        let mut less_weight = 0.0f64;
        for &(_, weight) in &slice[..less_end] {
            less_weight += f64::from(weight);
        }

        if less_end > 0 && less_weight >= target {
            slice = &mut slice[..less_end];
            continue;
        }

        let mut equal_weight = 0.0f64;
        for &(_, weight) in &slice[less_end..greater_start] {
            equal_weight += f64::from(weight);
        }

        if greater_start == slice.len() || less_weight + equal_weight >= target {
            return f64::from(f32_from_total_key(pivot));
        }

        target -= less_weight + equal_weight;
        slice = &mut slice[greater_start..];
    }

    f64::from(f32_from_total_key(slice[0].0))
}

#[inline]
fn partition_three_way_u32(slice: &mut [(u32, f32)], pivot: u32) -> (usize, usize) {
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
