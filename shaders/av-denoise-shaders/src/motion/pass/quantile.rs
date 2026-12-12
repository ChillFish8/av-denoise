use spirv_std::arch::IndexUnchecked;

use crate::helpers::{
    ffloor,
    ffma,
    plane_ballot,
    plane_ballot_count,
    plane_ballot_exclusive_count,
    plane_inclusive_add,
    plane_min_u32,
    read_unchecked,
    sync_cube,
    sync_cube_storage,
    to_u32_fast,
    udiv_unchecked,
    workgroup_atomic_add_u32,
    workgroup_atomic_load_u32,
    workgroup_atomic_store_u32,
    write_unchecked,
};
use crate::noise::select::key_value;

/// Bits of the key each radix pass resolves.
pub(super) const RADIX_BITS: u32 = 8;

/// Bins in one radix histogram.
pub(super) const RADIX_BINS: u32 = 1 << RADIX_BITS;

/// The mask of one radix digit.
pub(super) const DIGIT_MASK: u32 = RADIX_BINS - 1;

/// Sentinel digit for inactive lanes during subgroup coalescing.
pub(super) const NO_DIGIT: u32 = u32::MAX;

/// The most subgroups 256 bins span, at a 16-lane minimum subgroup width.
pub(super) const SCAN_SUBGROUPS: usize = 16;

/// Interpolates linearly between the floats encoded by `low_key` and `high_key`.
#[inline(always)]
pub(super) fn interpolate_keys(low_key: u32, high_key: u32, fraction: f32) -> f32 {
    let low_value = key_value(low_key);
    let high_value = key_value(high_key);
    let span = high_value - low_value;

    ffma(span, fraction, low_value)
}

/// Computes `(lower, upper, fraction)` for `quantile` across `selected` elements.
#[inline(always)]
pub(super) fn quantile_ranks(selected: u32, quantile: f32) -> (u32, u32, f32) {
    let last = selected - 1;
    let position = quantile * last as f32;
    let floored = ffloor(position);
    let floor_rank = to_u32_fast(floored);
    let lower = floor_rank.min(last);
    let upper = (lower + 1).min(last);
    let fraction = position - lower as f32;

    (lower, upper, fraction)
}

/// Adds `run` to the shared histogram `bins` at `digit`.
#[inline(always)]
pub(super) fn add_to_bin(bins: &mut [u32; RADIX_BINS as usize], digit: u32, run: u32) {
    // SAFETY: a digit is masked below the bin count.
    let bin = unsafe { bins.index_unchecked_mut(digit as usize) };
    workgroup_atomic_add_u32(bin, run);
}

/// Coalesces matching digits across the subgroup before incrementing `bins`.
///
/// Every lane of the subgroup must call this.
#[inline(always)]
pub(super) fn wave_increment_bin(bins: &mut [u32; RADIX_BINS as usize], mut pending: bool, digit: u32) {
    loop {
        let candidate = if pending { digit } else { NO_DIGIT };
        let target = plane_min_u32(candidate);
        if target == NO_DIGIT {
            break;
        }

        let matches = pending & (digit == target);
        let mask = plane_ballot(matches);
        let leader = plane_ballot_exclusive_count(mask) == 0;
        if matches & leader {
            let total = plane_ballot_count(mask);
            add_to_bin(bins, target, total);
        }

        pending &= !matches;
    }
}

/// Resolves one radix pass for a quantile stream stored at `state[state_offset..state_offset + 5]`.
///
/// Reads `hist[low_offset..low_offset + 256]` (and `hist[high_offset..high_offset + 256]` when the
/// lower and upper ranks have diverged) via plain non-atomic loads. Uses workgroup-scope atomics to
/// sum the total count across subgroups. Every unit of the workgroup must call this.
#[expect(
    clippy::too_many_arguments,
    reason = "the helper binds the histogram slice, state offsets, subgroup layout and scan scratch"
)]
#[inline(always)]
pub(super) fn resolve_stream_pass(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    first: bool,
    shift: u32,
    quantile: f32,
    hist: &[u32],
    low_offset: u32,
    high_offset: u32,
    state: &mut [u32],
    state_offset: u32,
    scan_low: &mut [u32; SCAN_SUBGROUPS],
    scan_high: &mut [u32; SCAN_SUBGROUPS],
    shared_total: &mut [u32; 1],
) {
    let low_prefix = if first {
        0
    } else {
        read_unchecked(state, state_offset)
    };
    let mut low_remaining = if first {
        0
    } else {
        read_unchecked(state, state_offset + 1)
    };
    let high_prefix = if first {
        0
    } else {
        read_unchecked(state, state_offset + 2)
    };
    let mut high_remaining = if first {
        0
    } else {
        read_unchecked(state, state_offset + 3)
    };
    let same_prefix = first || (low_prefix == high_prefix);

    let in_bins = unit < RADIX_BINS;
    let bin = if in_bins { unit } else { 0 };
    let low_count = read_unchecked(hist, low_offset + bin);
    let low_size = if in_bins { low_count } else { 0 };

    let low_below;
    let high_size;
    let high_below;
    if same_prefix {
        let scanned = exclusive_scan_256(unit, plane_dim, plane_lane, low_size, scan_low, shared_total);
        low_below = scanned.0;
        high_size = low_size;
        high_below = low_below;

        if first {
            let selected = scanned.1;
            let (lower, upper, fraction) = quantile_ranks(selected, quantile);
            low_remaining = lower;
            high_remaining = upper;
            if unit == 0 {
                let fraction_bits = fraction.to_bits();
                write_unchecked(state, state_offset + 4, fraction_bits);
            }
        }
    } else {
        let high_count = read_unchecked(hist, high_offset + bin);
        high_size = if in_bins { high_count } else { 0 };
        let scanned = exclusive_scan_256_pair(
            unit, plane_dim, plane_lane, low_size, high_size, scan_low, scan_high,
        );
        low_below = scanned.0;
        high_below = scanned.1;
    }

    let holds_low = in_bins & (low_remaining >= low_below) & (low_remaining < low_below + low_size);
    if holds_low {
        write_unchecked(state, state_offset, low_prefix | (unit << shift));
        write_unchecked(state, state_offset + 1, low_remaining - low_below);
    }

    let holds_high = in_bins & (high_remaining >= high_below) & (high_remaining < high_below + high_size);
    if holds_high {
        write_unchecked(state, state_offset + 2, high_prefix | (unit << shift));
        write_unchecked(state, state_offset + 3, high_remaining - high_below);
    }

    sync_cube_storage();
}

/// The exclusive prefix sum of `value` over the first 256 units and the total across all 256 bins.
///
/// Uses workgroup-scope atomics to accumulate the subgroup totals into `shared_total[0]`. Every
/// unit of the workgroup must call this. Units at or above 256 return `(0, total)`.
#[inline(always)]
fn exclusive_scan_256(
    unit: u32,
    plane_dim: u32,
    plane_lane: u32,
    value: u32,
    scan: &mut [u32; SCAN_SUBGROUPS],
    shared_total: &mut [u32; 1],
) -> (u32, u32) {
    if unit == 0 {
        // SAFETY: `shared_total` holds one word.
        let total_slot = unsafe { shared_total.index_unchecked_mut(0) };
        workgroup_atomic_store_u32(total_slot, 0);
    }

    sync_cube();

    let in_bins = unit < RADIX_BINS;
    let subgroup = udiv_unchecked(unit, plane_dim);
    let mut within = 0_u32;
    if in_bins {
        within = plane_inclusive_add(value);
        if plane_lane + 1 == plane_dim {
            write_unchecked(scan, subgroup, within);
            // SAFETY: `shared_total` holds one word.
            let total_slot = unsafe { shared_total.index_unchecked_mut(0) };
            workgroup_atomic_add_u32(total_slot, within);
        }
    }

    sync_cube();

    let planes = udiv_unchecked(RADIX_BINS, plane_dim).max(1);
    if unit < plane_dim {
        let active = unit < planes;
        let slot = if active { unit } else { 0 };
        let raw = read_unchecked(scan, slot);
        let subtotal = if active { raw } else { 0 };
        let prefix = plane_inclusive_add(subtotal);
        if active {
            write_unchecked(scan, unit, prefix - subtotal);
        }
    }

    sync_cube();

    let mut below = 0_u32;
    if in_bins {
        let base = read_unchecked(scan, subgroup);
        below = base + within - value;
    }

    // SAFETY: `shared_total` holds one word.
    let total_slot = unsafe { shared_total.index_unchecked(0) };
    let total = workgroup_atomic_load_u32(total_slot);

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
