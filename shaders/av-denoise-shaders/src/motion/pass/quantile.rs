use spirv_std::arch::IndexUnchecked;

use crate::helpers::{
    ffloor,
    ffma,
    read_unchecked,
    sync_cube,
    to_u32_fast,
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

/// The most rounds [exclusive_scan] unrolls, for a workgroup of up to 1024 units.
const MAX_SCAN_ROUNDS: u32 = 10;

/// How many of the first `count` of `values` sit at or below `limit`.
///
/// `counter` is shared scratch that this overwrites. Every unit of the workgroup must call this
/// with the same arguments, bar its own `unit`.
#[inline(always)]
pub(super) fn count_at_or_below<const UNITS: usize>(
    unit: u32,
    values: &[f32],
    count: u32,
    limit: f32,
    counter: &mut u32,
) -> u32 {
    if unit == 0 {
        workgroup_atomic_store_u32(counter, 0);
    }

    sync_cube();

    let stride = UNITS as u32;
    let last = count.max(1) - 1;
    let first = unit.min(last);
    let mut value = read_unchecked(values, first);

    let mut own = 0_u32;
    let mut index = unit;
    if index < count {
        loop {
            own += u32::from(value <= limit);
            index += stride;

            if index >= count {
                break;
            }

            value = read_unchecked(values, index);
        }
    }

    workgroup_atomic_add_u32(counter, own);

    sync_cube();

    let total = workgroup_atomic_load_u32(counter);

    sync_cube();

    total
}

/// The `quantile` of the selected values, interpolated linearly between the two nearest ranks.
///
/// The selection is the first `count` entries of `values`, or with `FILTERED` only those whose
/// `filter` entry is at or below `limit`. `selected` is the selection's size, at least one. The
/// shared arrays are scratch. Every unit of the workgroup must call this with the same arguments,
/// bar its own `unit`.
#[expect(
    clippy::too_many_arguments,
    reason = "the helper binds the selection and its shared scratch"
)]
#[inline(always)]
pub(super) fn linear_quantile<const UNITS: usize, const FILTERED: bool>(
    unit: u32,
    values: &[f32],
    filter: &[f32],
    limit: f32,
    count: u32,
    selected: u32,
    quantile: f32,
    low_bins: &mut [u32; RADIX_BINS as usize],
    high_bins: &mut [u32; RADIX_BINS as usize],
    scan: &mut [u32; UNITS],
    state: &mut [u32; 4],
) -> f32 {
    let last = selected - 1;
    let position = quantile * last as f32;
    let floored = ffloor(position);
    let floor_rank = to_u32_fast(floored);
    let lower = floor_rank.min(last);
    let upper = (lower + 1).min(last);
    let fraction = position - lower as f32;

    if unit == 0 {
        write_unchecked(state, 0, 0);
        write_unchecked(state, 1, lower);
        write_unchecked(state, 2, 0);
        write_unchecked(state, 3, upper);
    }

    unroll!(PASS in 0..4 => {
        const SHIFT: u32 = 32 - RADIX_BITS * (PASS + 1);
        const HIGH_MASK: u32 = if PASS == 0 { 0 } else { u32::MAX << (SHIFT + RADIX_BITS) };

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
        radix_pass::<UNITS, FILTERED>(unit, selection, digits, low_bins, high_bins, scan, state);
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
#[inline(always)]
fn radix_pass<const UNITS: usize, const FILTERED: bool>(
    unit: u32,
    selection: Selection,
    digits: RadixDigits,
    low_bins: &mut [u32; RADIX_BINS as usize],
    high_bins: &mut [u32; RADIX_BINS as usize],
    scan: &mut [u32; UNITS],
    state: &mut [u32; 4],
) {
    let Selection {
        values,
        filter,
        limit,
        count,
    } = selection;
    let in_bins = unit < RADIX_BINS;
    if in_bins {
        // SAFETY: a unit below the bin count indexes a bin.
        let low_bin = unsafe { low_bins.index_unchecked_mut(unit as usize) };
        workgroup_atomic_store_u32(low_bin, 0);
        // SAFETY: as above.
        let high_bin = unsafe { high_bins.index_unchecked_mut(unit as usize) };
        workgroup_atomic_store_u32(high_bin, 0);
    }

    sync_cube();

    let low_prefix = read_unchecked(state, 0);
    let low_remaining = read_unchecked(state, 1);
    let high_prefix = read_unchecked(state, 2);
    let high_remaining = read_unchecked(state, 3);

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

            if included & (high_bits == low_prefix) {
                if (digit != low_digit) & (low_run > 0) {
                    add_to_bin(low_bins, low_digit, low_run);
                    low_run = 0;
                }

                low_digit = digit;
                low_run += 1;
            }

            if included & (high_bits == high_prefix) {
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
    // SAFETY: as above.
    let high_bin = unsafe { high_bins.index_unchecked(bin as usize) };
    let high_count = workgroup_atomic_load_u32(high_bin);
    let low_size = if in_bins { low_count } else { 0 };
    let high_size = if in_bins { high_count } else { 0 };
    let low_below = exclusive_scan::<UNITS>(unit, low_size, scan);
    let high_below = exclusive_scan::<UNITS>(unit, high_size, scan);

    let holds_low = (low_remaining >= low_below) & (low_remaining < low_below + low_size);
    if holds_low {
        write_unchecked(state, 0, low_prefix | (unit << digits.shift));
        write_unchecked(state, 1, low_remaining - low_below);
    }

    let holds_high = (high_remaining >= high_below) & (high_remaining < high_below + high_size);
    if holds_high {
        write_unchecked(state, 2, high_prefix | (unit << digits.shift));
        write_unchecked(state, 3, high_remaining - high_below);
    }

    sync_cube();
}

/// Adds `run` to the shared histogram `bins` at `digit`.
#[inline(always)]
fn add_to_bin(bins: &mut [u32; RADIX_BINS as usize], digit: u32, run: u32) {
    // SAFETY: a digit is masked below the bin count.
    let bin = unsafe { bins.index_unchecked_mut(digit as usize) };
    workgroup_atomic_add_u32(bin, run);
}

/// The sum of `value` over the units before this one, by a scan across the workgroup.
///
/// Every unit of the workgroup must call this.
#[inline(always)]
fn exclusive_scan<const UNITS: usize>(unit: u32, value: u32, scan: &mut [u32; UNITS]) -> u32 {
    const {
        assert!(UNITS.is_power_of_two(), "the scan doubles its reach each round");
        assert!(
            (UNITS as u32).trailing_zeros() <= MAX_SCAN_ROUNDS,
            "the scan unrolls 10 rounds at most"
        );
    };

    write_unchecked(scan, unit, value);

    sync_cube();

    unroll!(ROUND in 0..10 => {
        const OFFSET: u32 = 1 << ROUND;

        if ROUND < const { (UNITS as u32).trailing_zeros() } {
            let mut add = 0_u32;
            if unit >= OFFSET {
                add = read_unchecked(scan, unit - OFFSET);
            }

            sync_cube();

            let own = read_unchecked(scan, unit);
            write_unchecked(scan, unit, own + add);

            sync_cube();
        }
    });

    let inclusive = read_unchecked(scan, unit);

    inclusive - value
}
