use spirv_std::arch::IndexUnchecked;

use crate::helpers::{
    ffloor,
    ffma,
    plane_inclusive_add,
    read_unchecked,
    sync_cube,
    to_u32_fast,
    udiv_unchecked,
    unroll,
    workgroup_atomic_add_u32,
    workgroup_atomic_load_u32,
    workgroup_atomic_store_u32,
    write_unchecked,
};
use crate::noise::select::{key_value, order_key};

/// Bits of the key each radix pass resolves.
const RADIX_BITS: u32 = 8;

/// Bins in one radix histogram.
pub(super) const RADIX_BINS: u32 = 1 << RADIX_BITS;

/// The mask of one radix digit.
const DIGIT_MASK: u32 = RADIX_BINS - 1;

/// The most subgroups 256 bins span, at a 16-lane minimum subgroup width.
pub(super) const SCAN_SUBGROUPS: usize = 16;

/// Shared state words holding both ranks' prefixes, remaining ranks and the selected count.
pub(super) const QUANTILE_STATE_WORDS: usize = 5;

/// The `quantile` of the selected values, interpolated linearly between the two nearest ranks.
///
/// The selection is the first `count` entries of `values`, or with `FILTERED` only those whose
/// `filter` entry is at or below `limit`. At least one entry must be selected. The shared arrays
/// are scratch. Every unit of the workgroup must call this with the same arguments, bar its own
/// `unit` and `plane_lane`.
#[expect(
    clippy::too_many_arguments,
    reason = "the helper binds the selection, subgroup layout and shared scratch"
)]
#[inline(always)]
pub(super) fn linear_quantile<const UNITS: usize, const FILTERED: bool>(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    values: &[f32],
    filter: &[f32],
    limit: f32,
    count: u32,
    quantile: f32,
    low_bins: &mut [u32; RADIX_BINS as usize],
    high_bins: &mut [u32; RADIX_BINS as usize],
    scan_low: &mut [u32; SCAN_SUBGROUPS],
    scan_high: &mut [u32; SCAN_SUBGROUPS],
    state: &mut [u32; QUANTILE_STATE_WORDS],
) -> f32 {
    let mut fraction = 0.0_f32;

    unroll!(PASS in 0..4 => {
        const SHIFT: u32 = 32 - RADIX_BITS * (PASS + 1);
        const HIGH_MASK: u32 = if PASS == 0 { 0 } else { u32::MAX << (SHIFT + RADIX_BITS) };
        const FIRST: bool = PASS == 0;

        let selection = Selection {
            values,
            filter,
            limit,
            count,
        };
        let digits = RadixDigits {
            shift: SHIFT,
            high_mask: HIGH_MASK,
        };
        let pass_fraction = radix_pass::<UNITS, FILTERED, FIRST>(
            unit,
            plane_dim,
            plane_lane,
            selection,
            digits,
            quantile,
            low_bins,
            high_bins,
            scan_low,
            scan_high,
            state,
        );
        if FIRST {
            fraction = pass_fraction;
        }
    });

    let low_key = read_unchecked(state, 0);
    let high_key = read_unchecked(state, 2);

    sync_cube();

    let low_value = key_value(low_key);
    let high_value = key_value(high_key);
    let span = high_value - low_value;

    ffma(span, fraction, low_value)
}

/// The values one quantile selects from.
#[derive(Copy, Clone)]
struct Selection<'a> {
    /// The values.
    values: &'a [f32],
    /// The entry each value's selection reads, when filtered.
    filter: &'a [f32],
    /// The highest `filter` entry of a selected value.
    limit: f32,
    /// How many of the values the selection spans.
    count: u32,
}

/// Where one radix pass reads its digit from a key.
#[derive(Copy, Clone)]
struct RadixDigits {
    /// How far the pass shifts a key right before taking its digit.
    shift: u32,
    /// The key bits the earlier passes resolved.
    high_mask: u32,
}

/// Resolves one more digit of the lower and the upper rank's keys, leaving each rank's prefix and
/// the rank left inside it in `state`.
///
/// On `FIRST`, derives both target ranks from the histogram total and returns the interpolation
/// fraction between them.
#[expect(
    clippy::too_many_arguments,
    reason = "the helper binds the selection, subgroup layout and shared scratch"
)]
#[inline(always)]
fn radix_pass<const UNITS: usize, const FILTERED: bool, const FIRST: bool>(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    selection: Selection,
    digits: RadixDigits,
    quantile: f32,
    low_bins: &mut [u32; RADIX_BINS as usize],
    high_bins: &mut [u32; RADIX_BINS as usize],
    scan_low: &mut [u32; SCAN_SUBGROUPS],
    scan_high: &mut [u32; SCAN_SUBGROUPS],
    state: &mut [u32; QUANTILE_STATE_WORDS],
) -> f32 {
    let Selection {
        values,
        filter,
        limit,
        count,
    } = selection;
    let low_prefix = if FIRST { 0 } else { read_unchecked(state, 0) };
    let mut low_remaining = if FIRST { 0 } else { read_unchecked(state, 1) };
    let high_prefix = if FIRST { 0 } else { read_unchecked(state, 2) };
    let mut high_remaining = if FIRST { 0 } else { read_unchecked(state, 3) };
    let same_prefix = FIRST || (low_prefix == high_prefix);

    let in_bins = unit < RADIX_BINS;
    if in_bins {
        // SAFETY: a unit below the bin count indexes a bin.
        let low_bin = unsafe { low_bins.index_unchecked_mut(unit as usize) };
        workgroup_atomic_store_u32(low_bin, 0);

        if !same_prefix {
            // SAFETY: as above.
            let high_bin = unsafe { high_bins.index_unchecked_mut(unit as usize) };
            workgroup_atomic_store_u32(high_bin, 0);
        }
    }

    sync_cube();

    let stride = UNITS as u32;
    let last = count.max(1) - 1;
    let first = unit.min(last);
    let mut value = read_unchecked(values, first);
    let mut gate = 0.0_f32;
    if FILTERED {
        gate = read_unchecked(filter, first);
    }

    // Runs of one digit add once, as most keys share their top digits.
    let mut low_digit = 0_u32;
    let mut low_run = 0_u32;
    let mut high_digit = 0_u32;
    let mut high_run = 0_u32;
    let mut index = unit;
    if index < count {
        loop {
            let key = order_key(value);
            let included = !FILTERED | (gate <= limit);
            let digit = (key >> digits.shift) & DIGIT_MASK;
            let high_bits = key & digits.high_mask;

            if included & (FIRST || (high_bits == low_prefix)) {
                if (digit != low_digit) & (low_run > 0) {
                    add_to_bin(low_bins, low_digit, low_run);
                    low_run = 0;
                }

                low_digit = digit;
                low_run += 1;
            }

            if !same_prefix & included & (high_bits == high_prefix) {
                if (digit != high_digit) & (high_run > 0) {
                    add_to_bin(high_bins, high_digit, high_run);
                    high_run = 0;
                }

                high_digit = digit;
                high_run += 1;
            }

            index += stride;

            if index >= count {
                break;
            }

            value = read_unchecked(values, index);
            if FILTERED {
                gate = read_unchecked(filter, index);
            }
        }
    }

    if low_run > 0 {
        add_to_bin(low_bins, low_digit, low_run);
    }

    if high_run > 0 {
        add_to_bin(high_bins, high_digit, high_run);
    }

    sync_cube();

    let bin = if in_bins { unit } else { 0 };
    // SAFETY: `bin` is below the bin count.
    let low_bin = unsafe { low_bins.index_unchecked(bin as usize) };
    let low_count = workgroup_atomic_load_u32(low_bin);
    let low_size = if in_bins { low_count } else { 0 };

    let low_below;
    let high_size;
    let high_below;
    let mut fraction = 0.0_f32;
    if same_prefix {
        let scanned = exclusive_scan_256(unit, plane_dim, plane_lane, low_size, scan_low, state);
        low_below = scanned.0;
        high_size = low_size;
        high_below = low_below;

        if FIRST {
            let selected = scanned.1;
            let last = selected - 1;
            let position = quantile * last as f32;
            let floored = ffloor(position);
            let floor_rank = to_u32_fast(floored);
            let lower = floor_rank.min(last);
            let upper = (lower + 1).min(last);
            low_remaining = lower;
            high_remaining = upper;
            fraction = position - lower as f32;
        }
    } else {
        // SAFETY: `bin` is below the bin count.
        let high_bin = unsafe { high_bins.index_unchecked(bin as usize) };
        let high_count = workgroup_atomic_load_u32(high_bin);
        high_size = if in_bins { high_count } else { 0 };
        let scanned = exclusive_scan_256_pair(
            unit, plane_dim, plane_lane, low_size, high_size, scan_low, scan_high,
        );
        low_below = scanned.0;
        high_below = scanned.1;
    }

    let holds_low = in_bins & (low_remaining >= low_below) & (low_remaining < low_below + low_size);
    if holds_low {
        write_unchecked(state, 0, low_prefix | (unit << digits.shift));
        write_unchecked(state, 1, low_remaining - low_below);
    }

    let holds_high = in_bins & (high_remaining >= high_below) & (high_remaining < high_below + high_size);
    if holds_high {
        write_unchecked(state, 2, high_prefix | (unit << digits.shift));
        write_unchecked(state, 3, high_remaining - high_below);
    }

    sync_cube();

    fraction
}

/// Adds `run` to the shared histogram `bins` at `digit`.
#[inline(always)]
fn add_to_bin(bins: &mut [u32; RADIX_BINS as usize], digit: u32, run: u32) {
    // SAFETY: a digit is masked below the bin count.
    let bin = unsafe { bins.index_unchecked_mut(digit as usize) };
    workgroup_atomic_add_u32(bin, run);
}

/// The exclusive prefix sum of `value` over the first 256 units and the total across all 256 bins,
/// using a two-level subgroup scan.
///
/// Every unit of the workgroup must call this. Units at or above 256 return `(0, total)`.
#[inline(always)]
fn exclusive_scan_256(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    value: u32,
    scan: &mut [u32; SCAN_SUBGROUPS],
    state: &mut [u32; QUANTILE_STATE_WORDS],
) -> (u32, u32) {
    let in_bins = unit < RADIX_BINS;
    let subgroup = udiv_unchecked(unit, plane_dim);
    let mut within = 0_u32;
    if in_bins {
        within = plane_inclusive_add(value);
        if plane_lane + 1 == plane_dim {
            write_unchecked(scan, subgroup, within);
        }
    }

    sync_cube();

    let planes = udiv_unchecked(RADIX_BINS, plane_dim).max(1);
    if unit < plane_dim {
        let active = unit < planes;
        let slot = if active { unit } else { 0 };
        let raw = read_unchecked(scan, slot);
        let total = if active { raw } else { 0 };
        let prefix = plane_inclusive_add(total);
        if active {
            write_unchecked(scan, unit, prefix - total);
        }

        if unit + 1 == planes {
            write_unchecked(state, 4, prefix);
        }
    }

    sync_cube();

    let mut below = 0_u32;
    if in_bins {
        let base = read_unchecked(scan, subgroup);
        below = base + within - value;
    }

    let total = read_unchecked(state, 4);

    (below, total)
}

/// The exclusive prefix sums of `low` and `high` over the first 256 units, in two barriers.
///
/// Every unit of the workgroup must call this. Units at or above 256 return `(0, 0)`.
#[inline(always)]
fn exclusive_scan_256_pair(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    low: u32,
    high: u32,
    scan_low: &mut [u32; SCAN_SUBGROUPS],
    scan_high: &mut [u32; SCAN_SUBGROUPS],
) -> (u32, u32) {
    let in_bins = unit < RADIX_BINS;
    let subgroup = udiv_unchecked(unit, plane_dim);
    let mut within_low = 0_u32;
    let mut within_high = 0_u32;
    if in_bins {
        within_low = plane_inclusive_add(low);
        within_high = plane_inclusive_add(high);
        if plane_lane + 1 == plane_dim {
            write_unchecked(scan_low, subgroup, within_low);
            write_unchecked(scan_high, subgroup, within_high);
        }
    }

    sync_cube();

    let planes = udiv_unchecked(RADIX_BINS, plane_dim).max(1);
    if unit < plane_dim {
        let active = unit < planes;
        let slot = if active { unit } else { 0 };
        let raw_low = read_unchecked(scan_low, slot);
        let raw_high = read_unchecked(scan_high, slot);
        let total_low = if active { raw_low } else { 0 };
        let total_high = if active { raw_high } else { 0 };
        let prefix_low = plane_inclusive_add(total_low);
        let prefix_high = plane_inclusive_add(total_high);
        if active {
            write_unchecked(scan_low, unit, prefix_low - total_low);
            write_unchecked(scan_high, unit, prefix_high - total_high);
        }
    }

    sync_cube();

    let mut below_low = 0_u32;
    let mut below_high = 0_u32;
    if in_bins {
        let base_low = read_unchecked(scan_low, subgroup);
        let base_high = read_unchecked(scan_high, subgroup);
        below_low = base_low + within_low - low;
        below_high = base_high + within_high - high;
    }

    (below_low, below_high)
}
