use cubecl::prelude::*;

use super::UNRELATED_PART;
use super::search::{STATS_QUICK_AREA, STATS_QUICK_V};
use crate::collab::MAX_TEMPORAL_RADIUS;
use crate::motion::pass::params::V_FLOOR;

/// Units in the one cube of [pass_cut_flags].
pub const CUT_UNITS: u32 = 256;

/// The most adjacent pairs one window holds.
pub const MAX_WINDOW_STEPS: u32 = 2 * MAX_TEMPORAL_RADIUS;

// One unit writes each ring slice, and a centre holds as many slices as its window has pairs.
const _: () = assert!(MAX_WINDOW_STEPS <= CUT_UNITS);

/// The [PAIR_STATS_WORDS](crate::motion::pass::ring::PAIR_STATS_WORDS) word holding `cut`.
pub const STATS_CUT: u32 = 4;

/// The quantile of the window's quick `v` that a repeat is measured against.
///
/// It is taken at the rank below, so one cut in a four-pair window cannot raise it.
pub const REPEAT_QUANTILE: f32 = 0.75;

/// The share of [REPEAT_QUANTILE]'s value below which a pair's quick `v` marks a repeat.
pub const REPEAT_SHARE: f32 = 0.25;

/// The words of the pooled quick stats, `quick_v`, `quick_area` and 1 when any pair pooled.
pub const POOLED_WORDS: u32 = 3;

/// Flags the centre's lags that cross a scene cut.
///
/// The window holds `steps` adjacent pairs, the pair from frame `s` to `s + 1` in cache slot
/// `(first_slot + s) % slots`. Each pair's quick `v` is read no lower than [V_FLOOR]. A pair
/// is a repeat when its quick `v` is below [REPEAT_SHARE] of the [REPEAT_QUANTILE] of every pair's
/// quick `v`. A block's entry in `step_unrelated` is what its match would cost against unrelated
/// content, and its entry in `step_parts` is the least of that over its parts. A block counts when
/// its part cost is above `cut_part_factor * v` per part pixel, which leaves out blocks that hold
/// bars or other areas flatter than the grain in both frames. A pair is cut when more than
/// `cut_share` of its counted blocks cost more than both `cut_factor * v * n` and `cut_mismatch`
/// times their unrelated cost. A NaN unrelated cost leaves the grain bound alone, and a NaN part
/// cost leaves the block uncounted. Here `v` is the quick `v` of the nearest earlier pair that is
/// not a repeat, or of the nearest later one when no earlier pair qualifies. A pair with neither,
/// or with no counted block, is not cut. `step_unrelated` and `step_parts` share the layout of
/// `step_costs`.
///
/// A lag is cut when any pair between the centre and its frame is cut. Each of the centre's `span`
/// ring slices writes its `cut` word in `out_stats`, the slices `stats_stride` words apart. A slice
/// holds the window's lag that [lag_slice](crate::motion::pass::ring::lag_slice) maps to it, and is
/// cut when the window has no such lag.
///
/// `out_pooled` takes the median quick `v` and quick `area` of the pairs that are not repeats and
/// that no cut separates from the centre, a cut pair included. Its last word is 0 when no pair
/// qualifies.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the flags bind the pair cache, the window's shape and the ring's stats layout"
)]
pub fn pass_cut_flags(
    step_stats: &[f32],
    step_costs: &[f32],
    step_unrelated: &[f32],
    step_parts: &[f32],
    out_stats: &mut [u32],
    out_pooled: &mut [f32],
    steps: u32,
    first_slot: u32,
    slots: u32,
    step_stats_stride: u32,
    step_cost_stride: u32,
    level_blocks: u32,
    centre_index: u32,
    frames: u32,
    span: u32,
    stats_stride: u32,
    cut_share: f32,
    cut_factor: f32,
    cut_mismatch: f32,
    cut_part_factor: f32,
    #[comptime] block_pixels: u32,
) {
    let unit = UNIT_POS_X;
    let mut reference_v = Shared::<[f32]>::new_slice(MAX_WINDOW_STEPS as usize);
    let mut has_reference = Shared::<[u32]>::new_slice(MAX_WINDOW_STEPS as usize);
    let mut is_repeat = Shared::<[u32]>::new_slice(MAX_WINDOW_STEPS as usize);
    let mut eligible = Shared::<[u32]>::new_slice(MAX_WINDOW_STEPS as usize);
    let mut step_cut = Shared::<[u32]>::new_slice(MAX_WINDOW_STEPS as usize);
    let counter = Shared::<[Atomic<u32>]>::new_slice(2usize);

    if unit == 0 {
        pick_references(
            step_stats,
            &mut reference_v,
            &mut has_reference,
            &mut is_repeat,
            steps,
            first_slot,
            slots,
            step_stats_stride,
        );
    }

    sync_cube();

    let pixels = comptime!(block_pixels as f32);
    let part_pixels = comptime!((UNRELATED_PART * UNRELATED_PART) as f32);
    for step in 0..steps {
        let slot = (first_slot + step) % slots;
        let base = slot * step_cost_stride;
        let grain_threshold = cut_factor * reference_v[step as usize] * pixels;
        let part_threshold = cut_part_factor * reference_v[step as usize] * part_pixels;

        if unit == 0 {
            counter[0].store(0u32);
            counter[1].store(0u32);
        }

        sync_cube();

        let mut above = 0u32;
        let mut counted_here = 0u32;
        let mut block = unit;
        while block < level_blocks {
            let cost = step_costs[(base + block) as usize];
            let unrelated = step_unrelated[(base + block) as usize];
            let part_energy = step_parts[(base + block) as usize];
            let mismatch_threshold = cut_mismatch * unrelated;
            let mismatch_higher = mismatch_threshold > grain_threshold;
            let threshold = select(mismatch_higher, mismatch_threshold, grain_threshold);
            let counted = part_energy > part_threshold;
            let mismatched = counted && cost > threshold;
            counted_here += select(counted, 1u32, 0u32);
            above += select(mismatched, 1u32, 0u32);
            block += CUT_UNITS;
        }

        counter[0].fetch_add(above);
        counter[1].fetch_add(counted_here);

        sync_cube();

        if unit == 0 {
            let total = counter[0].load();
            let counted_blocks = counter[1].load();
            let share = cut_share * counted_blocks as f32;
            let crowded = counted_blocks > 0 && total as f32 > share;
            let judged = has_reference[step as usize] == 1;
            step_cut[step as usize] = select(crowded && judged, 1u32, 0u32);
        }

        sync_cube();
    }

    if unit == 0 {
        let mut pooled = 0u32;
        for step in 0..steps {
            let low = u32::min(step, centre_index);
            let high = u32::max(step + 1, centre_index);
            let mut separated = 0u32;
            for between in low..high {
                separated = u32::max(separated, step_cut[between as usize]);
            }

            let usable = is_repeat[step as usize] == 0 && separated == 0;
            eligible[step as usize] = select(usable, 1u32, 0u32);
            pooled += select(usable, 1u32, 0u32);
        }

        let mut pooled_v = 0.0f32;
        let mut pooled_area = 0.0f32;
        if pooled > 0 {
            pooled_v = eligible_median(
                step_stats,
                &eligible,
                steps,
                pooled,
                STATS_QUICK_V,
                first_slot,
                slots,
                step_stats_stride,
            );
            pooled_area = eligible_median(
                step_stats,
                &eligible,
                steps,
                pooled,
                STATS_QUICK_AREA,
                first_slot,
                slots,
                step_stats_stride,
            );
        }

        out_pooled[0] = pooled_v;
        out_pooled[1] = pooled_area;
        out_pooled[2] = select(pooled > 0, 1.0f32, 0.0f32);
    }

    if unit < span {
        // The slice holds lag `unit + 1` or the lag `span + 1` frames before it.
        let later = centre_index as i32 + unit as i32 + 1;
        let earlier = later - span as i32 - 1;
        let later_inside = later < frames as i32;
        let target = select(later_inside, later, earlier);
        let outside = target < 0;
        let low = i32::min(target, centre_index as i32);
        let high = i32::max(target, centre_index as i32);

        let mut cut = select(outside, 1u32, 0u32);
        if !outside {
            for step in low..high {
                cut = u32::max(cut, step_cut[step as usize]);
            }
        }

        out_stats[(unit * stats_stride + STATS_CUT) as usize] = cut;
    }
}

/// Marks each pair's repeat and fills its reference `v`, from the nearest pair that is not a
/// repeat.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "the references bind the pair cache and three per-pair outputs"
)]
fn pick_references(
    step_stats: &[f32],
    reference_v: &mut Shared<[f32]>,
    has_reference: &mut Shared<[u32]>,
    is_repeat: &mut Shared<[u32]>,
    steps: u32,
    first_slot: u32,
    slots: u32,
    step_stats_stride: u32,
) {
    let last = u32::max(steps, 1u32) - 1;
    let position = REPEAT_QUANTILE * last as f32;
    let rank = f32::floor(position) as u32;

    let mut typical = 0.0f32;
    for candidate in 0..steps {
        let value = quick_v(step_stats, candidate, first_slot, slots, step_stats_stride);
        let mut below = 0u32;
        let mut up_to = 0u32;

        for other in 0..steps {
            let other_value = quick_v(step_stats, other, first_slot, slots, step_stats_stride);
            below += select(other_value < value, 1u32, 0u32);
            up_to += select(other_value <= value, 1u32, 0u32);
        }

        if below <= rank && rank < up_to {
            typical = value;
        }
    }

    let limit = REPEAT_SHARE * typical;
    for step in 0..steps {
        let own = quick_v(step_stats, step, first_slot, slots, step_stats_stride);
        let own_repeat = own < limit;
        is_repeat[step as usize] = select(own_repeat, 1u32, 0u32);

        let mut found = 0u32;
        let mut value = 0.0f32;

        let mut earlier = step;
        while earlier > 0 {
            earlier -= 1;
            let candidate = quick_v(step_stats, earlier, first_slot, slots, step_stats_stride);
            let repeat = candidate < limit;
            let usable = found == 0 && !repeat;
            if usable {
                found = 1u32;
                value = candidate;
            }
        }

        let mut later = step + 1;
        while later < steps {
            let candidate = quick_v(step_stats, later, first_slot, slots, step_stats_stride);
            let repeat = candidate < limit;
            let usable = found == 0 && !repeat;
            if usable {
                found = 1u32;
                value = candidate;
            }

            later += 1;
        }

        reference_v[step as usize] = value;
        has_reference[step as usize] = found;
    }
}

/// The quick `v` of the window's pair `step`, no lower than [V_FLOOR].
#[cube]
fn quick_v(step_stats: &[f32], step: u32, first_slot: u32, slots: u32, step_stats_stride: u32) -> f32 {
    let value = step_word(
        step_stats,
        step,
        STATS_QUICK_V,
        first_slot,
        slots,
        step_stats_stride,
    );

    f32::max(value, V_FLOOR)
}

/// One stats word of the window's pair `step`.
#[cube]
fn step_word(
    step_stats: &[f32],
    step: u32,
    word: u32,
    first_slot: u32,
    slots: u32,
    step_stats_stride: u32,
) -> f32 {
    let slot = (first_slot + step) % slots;

    step_stats[(slot * step_stats_stride + word) as usize]
}

/// The median of one stats word over the `count` eligible pairs, interpolated linearly between
/// the two middle ranks.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "the median binds the pair cache, the selection and the word it reads"
)]
fn eligible_median(
    step_stats: &[f32],
    eligible: &Shared<[u32]>,
    steps: u32,
    count: u32,
    word: u32,
    first_slot: u32,
    slots: u32,
    step_stats_stride: u32,
) -> f32 {
    let last = count - 1;
    let position = 0.5f32 * last as f32;
    let lower = f32::floor(position) as u32;
    let upper = u32::min(lower + 1, last);
    let fraction = position - lower as f32;

    let mut low_value = 0.0f32;
    let mut high_value = 0.0f32;
    for candidate in 0..steps {
        let value = step_word(step_stats, candidate, word, first_slot, slots, step_stats_stride);
        let mut below = 0u32;
        let mut up_to = 0u32;

        for other in 0..steps {
            let other_value = step_word(step_stats, other, word, first_slot, slots, step_stats_stride);
            let counted = eligible[other as usize] == 1;
            below += select(counted && other_value < value, 1u32, 0u32);
            up_to += select(counted && other_value <= value, 1u32, 0u32);
        }

        let chosen = eligible[candidate as usize] == 1;
        if chosen && below <= lower && lower < up_to {
            low_value = value;
        }

        if chosen && below <= upper && upper < up_to {
            high_value = value;
        }
    }

    low_value + (high_value - low_value) * fraction
}

/// Writes the pooled quick stats over a lag's `quick_v` and `quick_area` words, when any pair
/// pooled.
#[cube(launch_unchecked)]
pub fn pass_pool_quick(pooled: &[f32], stats: &mut [f32]) {
    if pooled[2] > 0.5f32 {
        stats[STATS_QUICK_V as usize] = pooled[0];
        stats[STATS_QUICK_AREA as usize] = pooled[1];
    }
}
