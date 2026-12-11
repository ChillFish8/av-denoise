use cubecl::prelude::*;

/// The order key of `value`, an unsigned integer that sorts as the float does.
#[cube]
fn order_key(value: f32) -> u32 {
    let bits = u32::reinterpret(value);
    let negative = bits >= 0x8000_0000u32;

    select(negative, bits ^ u32::MAX, bits ^ 0x8000_0000u32)
}

/// The float whose order key is `key`.
#[cube]
fn key_value(key: u32) -> f32 {
    let positive = key >= 0x8000_0000u32;
    let bits = select(positive, key ^ 0x8000_0000u32, key ^ u32::MAX);

    f32::reinterpret(bits)
}

/// Bits of the key each radix pass resolves.
const RADIX_BITS: u32 = 8;

/// Bins in one radix histogram.
pub const RADIX_BINS: u32 = 1 << RADIX_BITS;

/// Radix passes that resolve a whole 32 bit key.
const RADIX_PASSES: u32 = 32 / RADIX_BITS;

const DIGIT_MASK: u32 = RADIX_BINS - 1;

/// How many of the first `count` of `values` sit at or below `limit`.
///
/// `counter` is scratch whose first entry this overwrites. Every unit of the cube must call this
/// with the same arguments.
#[cube]
pub(crate) fn count_at_or_below(
    values: &[f32],
    count: u32,
    limit: f32,
    counter: &Shared<[Atomic<u32>]>,
    #[comptime] units: u32,
) -> u32 {
    let unit = UNIT_POS_X;

    if unit == 0 {
        counter[0].store(0u32);
    }

    sync_cube();

    let mut own = 0u32;
    let mut index = unit;
    while index < count {
        own += select(values[index as usize] <= limit, 1u32, 0u32);
        index += units;
    }

    counter[0].fetch_add(own);

    sync_cube();

    let total = counter[0].load();

    sync_cube();

    total
}

/// The `quantile` of the selected values, interpolated linearly between the two nearest ranks.
///
/// The selection is the first `count` entries of `values`, or with `filtered` only those whose
/// `filter` entry is at or below `limit`. `selected` is the selection's size, at least one. The
/// shared slices are scratch. Every unit of the cube must call this with the same arguments.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "the helper binds the selection and its shared scratch"
)]
pub(crate) fn linear_quantile(
    values: &[f32],
    filter: &[f32],
    limit: f32,
    count: u32,
    selected: u32,
    quantile: f32,
    low_bins: &Shared<[Atomic<u32>]>,
    high_bins: &Shared<[Atomic<u32>]>,
    scan: &mut Shared<[u32]>,
    state: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] filtered: bool,
) -> f32 {
    let unit = UNIT_POS_X;
    let last = selected - 1;
    let position = quantile * last as f32;
    let floor_rank = f32::floor(position) as u32;
    let lower = u32::min(floor_rank, last);
    let upper = u32::min(lower + 1, last);
    let fraction = position - lower as f32;

    if unit == 0 {
        state[0] = 0u32;
        state[1] = lower;
        state[2] = 0u32;
        state[3] = upper;
    }

    #[unroll]
    for pass in 0..RADIX_PASSES {
        let shift = comptime!(32 - RADIX_BITS * (pass + 1));
        let high_mask = comptime!(
            if pass == 0 {
                0u32
            } else {
                u32::MAX << (shift + RADIX_BITS)
            }
        );

        if unit < RADIX_BINS {
            low_bins[unit as usize].store(0u32);
            high_bins[unit as usize].store(0u32);
        }

        sync_cube();

        let low_prefix = state[0];
        let low_remaining = state[1];
        let high_prefix = state[2];
        let high_remaining = state[3];

        // Runs of one digit add once, as most keys share their top digits.
        let mut low_digit = 0u32;
        let mut low_run = 0u32;
        let mut high_digit = 0u32;
        let mut high_run = 0u32;
        let mut index = unit;
        while index < count {
            let key = order_key(values[index as usize]);
            let mut included = true;
            if filtered {
                included = filter[index as usize] <= limit;
            }

            let digit = (key >> shift) & DIGIT_MASK;
            let high_bits = key & high_mask;

            if included && high_bits == low_prefix {
                if digit != low_digit && low_run > 0 {
                    low_bins[low_digit as usize].fetch_add(low_run);
                    low_run = 0u32;
                }

                low_digit = digit;
                low_run += 1;
            }

            if included && high_bits == high_prefix {
                if digit != high_digit && high_run > 0 {
                    high_bins[high_digit as usize].fetch_add(high_run);
                    high_run = 0u32;
                }

                high_digit = digit;
                high_run += 1;
            }

            index += units;
        }

        if low_run > 0 {
            low_bins[low_digit as usize].fetch_add(low_run);
        }

        if high_run > 0 {
            high_bins[high_digit as usize].fetch_add(high_run);
        }

        sync_cube();

        let in_bins = unit < RADIX_BINS;
        let bin = select(in_bins, unit, 0u32) as usize;
        let low_count = low_bins[bin].load();
        let high_count = high_bins[bin].load();
        let low_size = select(in_bins, low_count, 0u32);
        let high_size = select(in_bins, high_count, 0u32);
        let low_below = exclusive_scan(low_size, scan, units);
        let high_below = exclusive_scan(high_size, scan, units);

        let holds_low = low_remaining >= low_below && low_remaining < low_below + low_size;
        if holds_low {
            state[0] = low_prefix | (unit << shift);
            state[1] = low_remaining - low_below;
        }

        let holds_high = high_remaining >= high_below && high_remaining < high_below + high_size;
        if holds_high {
            state[2] = high_prefix | (unit << shift);
            state[3] = high_remaining - high_below;
        }

        sync_cube();
    }

    let low_key = state[0];
    let high_key = state[2];

    sync_cube();

    let low_value = key_value(low_key);
    let high_value = key_value(high_key);

    low_value + (high_value - low_value) * fraction
}

/// The sum of `value` over the units before this one, by a scan across the cube.
///
/// Every unit of the cube must call this.
#[cube]
fn exclusive_scan(value: u32, scan: &mut Shared<[u32]>, #[comptime] units: u32) -> u32 {
    let unit = UNIT_POS_X;
    let slot = unit as usize;
    let rounds = comptime!(units.trailing_zeros());
    scan[slot] = value;

    sync_cube();

    #[unroll]
    for round in 0..rounds {
        let offset = comptime!(1u32 << round);
        let mut add = 0u32;
        if unit >= offset {
            add = scan[slot - offset as usize];
        }

        sync_cube();

        scan[slot] += add;

        sync_cube();
    }

    scan[slot] - value
}
