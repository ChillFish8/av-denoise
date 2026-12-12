use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{atomic_add_relaxed_i32, read_unchecked, sync_cube, write_unchecked};
use crate::sized::sized_entries;

/// How far pass 0 shifts a key right before taking its 11-bit digit.
const SHIFT_0: u32 = 21;

/// How far pass 1 shifts a key right before taking its 11-bit digit.
const SHIFT_1: u32 = 10;

/// How far pass 2 shifts a key right before taking its 10-bit digit.
const SHIFT_2: u32 = 0;

/// The mask of the pass 1 digit.
const MASK_1: u32 = (1 << 11) - 1;

/// The mask of the pass 2 digit.
const MASK_2: u32 = (1 << 10) - 1;

/// Bins in one histogram row, enough for the widest digit.
const SELECT_BINS: u32 = 1 << 11;

/// Threads in one histogram workgroup, one element each.
pub(crate) const SELECT_CUBE_THREADS: u32 = 256;

/// Threads that walk one query's row together.
const SELECT_GROUP_THREADS: u32 = 32;

/// Bins each thread of a group sums.
const SELECT_BINS_PER_THREAD: u32 = SELECT_BINS / SELECT_GROUP_THREADS;

/// The words of one published slot, which are the prefix, the remaining rank, the count and the
/// written flag.
const SELECT_SLOT_WORDS: u32 = 4;

/// Published slots per query, one after each of the first two digits.
const SELECT_SLOTS: u32 = 2;

/// The words of one query in the query table, its tag and its rule.
const SELECT_QUERY_WORDS: u32 = 2;

/// The words of one tag in the tag table, its first query, its query count and its minimum count.
const SELECT_TAG_WORDS: u32 = 3;

/// The written flag of a slot no workgroup resolved, which reads as an empty set.
const SLOT_EMPTY: u32 = 0;

/// The written flag of a resolved slot.
const SLOT_WRITTEN: u32 = 1;

/// The written flag of a query whose tag holds fewer elements than its minimum count.
const SLOT_STOPPED: u32 = 2;

/// The tag that keeps an element out of every query.
pub(crate) const UNTAGGED: u32 = u32::MAX;

/// Most queries one batch answers.
const MAX_QUERIES: u32 = 32;

/// Shared words of the published slot of every query.
pub(crate) const fn out_words(queries: u32) -> usize {
    (queries * SELECT_SLOT_WORDS) as usize
}

/// The order key of `value`, an unsigned integer that sorts as the float does.
///
/// A positive float gets its sign bit set, which lifts it above every negative one. A negative float
/// has every bit flipped, which reverses its order.
#[inline(always)]
pub fn order_key(value: f32) -> u32 {
    let bits = value.to_bits();
    let negative = bits >= 0x8000_0000;

    if negative {
        bits ^ u32::MAX
    } else {
        bits ^ 0x8000_0000
    }
}

/// The float whose order key is `key`.
#[inline(always)]
pub fn key_value(key: u32) -> f32 {
    let positive = key >= 0x8000_0000;
    let bits = if positive {
        key ^ 0x8000_0000
    } else {
        key ^ u32::MAX
    };

    f32::from_bits(bits)
}

/// The 0-based rank `rule` picks from `count` elements, with rules numbered as the host's
/// `RankRule`.
#[inline(always)]
fn rule_rank(rule: u32, count: u32) -> u32 {
    let last = count.max(1) - 1;

    let mut rank = 0;
    rank = if rule == 1 { last } else { rank };
    rank = if rule == 2 { last / 2 } else { rank };
    rank = if rule == 3 { count / 2 } else { rank };
    rank = if rule == 4 { last / 4 } else { rank };
    rank = if rule == 5 { (count + 2) / 4 } else { rank };
    if rule == 6 { last * 2 / 5 } else { rank }
}

/// Sums the [SELECT_BINS_PER_THREAD] bins of `rows` from `bin_start` on.
#[inline(always)]
fn sum_bins(rows: &[i32], bin_start: u32) -> u32 {
    let mut sum = 0_u32;
    let mut bin = 0;
    loop {
        let value = read_unchecked(rows, bin_start + bin);
        sum += value as u32;
        bin += 1;

        if bin >= SELECT_BINS_PER_THREAD {
            break;
        }
    }

    sum
}

/// The sum of the group's lanes below `lane`, and the sum of every lane of the group.
#[inline(always)]
fn group_sums<const CUBE_THREADS: usize>(
    sums: &[u32; CUBE_THREADS],
    group_base: u32,
    lane: u32,
) -> (u32, u32) {
    let mut below = 0_u32;
    let mut total = 0_u32;
    let mut other = 0;
    loop {
        let value = read_unchecked(sums, group_base + other);
        below += if other < lane { value } else { 0 };
        total += value;
        other += 1;

        if other >= SELECT_GROUP_THREADS {
            break;
        }
    }

    (below, total)
}

/// The digit of the bin holding rank `remaining` among this lane's bins, and the rank left inside it.
///
/// `below` counts the elements in the group's lanes below this one.
#[inline(always)]
fn find_digit(rows: &[i32], bin_start: u32, lane: u32, below: u32, remaining: u32) -> (u32, u32) {
    let mut skipped = below;
    let mut digit = 0_u32;
    let mut rest = 0_u32;
    let mut done = false;
    let mut bin = 0;
    loop {
        let value = read_unchecked(rows, bin_start + bin) as u32;
        let hit = !done & (remaining < skipped + value);

        let bin_digit = lane * SELECT_BINS_PER_THREAD + bin;
        let passed = remaining.min(skipped);
        let bin_rest = remaining - passed;

        digit = if hit { bin_digit } else { digit };
        rest = if hit { bin_rest } else { rest };
        done |= hit;
        skipped += value;
        bin += 1;

        if bin >= SELECT_BINS_PER_THREAD {
            break;
        }
    }

    (digit, rest)
}

/// Resolves one digit of every wanted query, leaving `[prefix, remaining rank, count, written]` per
/// query in `out`.
///
/// `row_pass` 0 counts the tag's pass-0 row and takes the rank from the query's rule. A tag below its
/// minimum count is left stopped. A later `row_pass` starts from the slot published after the
/// previous digit and walks that query's own row. An empty or stopped slot is copied without a walk.
///
/// `rows` holds the batch's histogram rows from row `first_row` of its layout on.
///
/// The workgroup splits into groups of 32 threads, and each group walks one query's row per round.
/// Every thread of the workgroup must call this with the same arguments, bar its own `thread`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a shared array or a uniform value"
)]
#[inline(always)]
pub fn resolve_queries<
    const CUBE_THREADS: usize,
    const TAGS: u32,
    const QUERIES: u32,
    const WANTED: usize,
    const OUT: usize,
>(
    thread: u32,
    rows: &[i32],
    first_row: u32,
    state: &[u32],
    queries: &[u32],
    tag_ranges: &[u32],
    wanted: &[u32; WANTED],
    wanted_count: u32,
    row_pass: u32,
    out: &mut [u32; OUT],
    sums: &mut [u32; CUBE_THREADS],
) {
    const {
        assert!(
            CUBE_THREADS.is_multiple_of(SELECT_GROUP_THREADS as usize),
            "a resolving workgroup splits into whole groups"
        );
        assert!(OUT == out_words(QUERIES), "every query needs a published slot");
    };

    let groups = CUBE_THREADS as u32 / SELECT_GROUP_THREADS;
    let group = thread / SELECT_GROUP_THREADS;
    let lane = thread % SELECT_GROUP_THREADS;
    let group_base = group * SELECT_GROUP_THREADS;
    let rounds = wanted_count.div_ceil(groups);

    // A counting walk uses no slot value. Its reads point at slot 1, which no counting launch writes.
    let counting = row_pass == 0;
    let later_slot = row_pass.max(1) - 1;
    let previous_slot = if counting { 1 } else { later_slot };
    let later_rows = TAGS + later_slot * QUERIES;
    let later_shift = if row_pass == 1 { SHIFT_1 } else { SHIFT_2 };
    let shift = if counting { SHIFT_0 } else { later_shift };

    if rounds == 0 {
        return;
    }

    let mut round = 0;
    loop {
        let position = round * groups + group;
        let active = position < wanted_count;
        let pick = if active { position } else { 0 };
        let query = read_unchecked(wanted, pick);
        let tag = read_unchecked(queries, query * SELECT_QUERY_WORDS);
        let rule = read_unchecked(queries, query * SELECT_QUERY_WORDS + 1);
        let min_count = read_unchecked(tag_ranges, tag * SELECT_TAG_WORDS + 2);

        let slot_base = (query * SELECT_SLOTS + previous_slot) * SELECT_SLOT_WORDS;
        let slot_prefix = read_unchecked(state, slot_base);
        let slot_remaining = read_unchecked(state, slot_base + 1);
        let slot_count = read_unchecked(state, slot_base + 2);
        let slot_written = read_unchecked(state, slot_base + 3);

        let prefix = if counting { 0 } else { slot_prefix };
        let walk = counting | (slot_written == SLOT_WRITTEN);
        let walked_row = if counting { tag } else { later_rows + query };
        let row = walked_row - first_row;
        let bin_start = row * SELECT_BINS + lane * SELECT_BINS_PER_THREAD;

        let lane_sum = if walk { sum_bins(rows, bin_start) } else { 0 };
        write_unchecked(sums, thread, lane_sum);

        sync_cube();

        let (below, total) = group_sums(sums, group_base, lane);

        let rank = rule_rank(rule, total);
        let counted_flag = if total < min_count {
            SLOT_STOPPED
        } else {
            SLOT_WRITTEN
        };
        let first_flag = if total == 0 { SLOT_EMPTY } else { counted_flag };

        let count = if counting { total } else { slot_count };
        let remaining = if counting { rank } else { slot_remaining };
        let written = if counting { first_flag } else { slot_written };

        let found = (written == SLOT_WRITTEN) & (remaining < total);
        let in_lane = (remaining >= below) & (remaining < below + lane_sum);
        let out_base = query * SELECT_SLOT_WORDS;

        if active & found & in_lane {
            let (digit, rest) = find_digit(rows, bin_start, lane, below, remaining);

            write_unchecked(out, out_base, prefix | (digit << shift));
            write_unchecked(out, out_base + 1, rest);
            write_unchecked(out, out_base + 2, count);
            write_unchecked(out, out_base + 3, SLOT_WRITTEN);
        }

        if active & !found & (lane == 0) {
            let flag = if written == SLOT_WRITTEN {
                SLOT_EMPTY
            } else {
                written
            };
            let kept = if flag == SLOT_STOPPED { count } else { 0 };

            write_unchecked(out, out_base, 0);
            write_unchecked(out, out_base + 1, 0);
            write_unchecked(out, out_base + 2, kept);
            write_unchecked(out, out_base + 3, flag);
        }

        sync_cube();

        round += 1;

        if round >= rounds {
            break;
        }
    }
}

/// The value and count of `query` after [resolve_queries] has resolved its last digit.
///
/// An empty set gives 0.0 and 0. A tag below its minimum count gives 0.0 and its count.
#[inline(always)]
pub fn select_result<const OUT: usize>(out: &[u32; OUT], query: u32) -> (f32, u32) {
    let base = query * SELECT_SLOT_WORDS;
    let key = read_unchecked(out, base);
    let count = read_unchecked(out, base + 2);
    let written = read_unchecked(out, base + 3);
    let resolved = written == SLOT_WRITTEN;
    let value = key_value(key);

    let result = if resolved { value } else { 0.0 };
    (result, count)
}

/// Zeroes a batch's histogram and empties its state.
///
/// Each calling thread clears every `stride`-th word from `first` on, so the callers' `first`
/// values must cover `0..stride` once each.
#[inline(always)]
pub fn clear_batch<const TAGS: u32, const QUERIES: u32>(
    histogram: &mut [i32],
    state: &mut [u32],
    first: u32,
    stride: u32,
) {
    clear_batch_of(histogram, state, first, stride, TAGS, QUERIES);
}

/// Zeroes the histogram and empties the state of a batch of `tags` tags and `queries` queries.
///
/// Each calling thread clears every `stride`-th word from `first` on, so the callers' `first`
/// values must cover `0..stride` once each.
#[inline(always)]
pub fn clear_batch_of(
    histogram: &mut [i32],
    state: &mut [u32],
    first: u32,
    stride: u32,
    tags: u32,
    queries: u32,
) {
    let histogram_words = (tags + 2 * queries) * SELECT_BINS;
    let state_words = queries * SELECT_SLOTS * SELECT_SLOT_WORDS;

    let mut word = first;
    if word < histogram_words {
        loop {
            write_unchecked(histogram, word, 0);
            word += stride;

            if word >= histogram_words {
                break;
            }
        }
    }

    let mut word = first;
    if word < state_words {
        loop {
            write_unchecked(state, word, SLOT_EMPTY);
            word += stride;

            if word >= state_words {
                break;
            }
        }
    }
}

/// Lists in `wanted` every query whose tag is flagged in `present`, with the count in its last word.
#[inline(always)]
fn find_wanted<const QUERIES: u32, const PRESENT: usize, const WANTED: usize>(
    queries: &[u32],
    present: &[u32; PRESENT],
    wanted: &mut [u32; WANTED],
) {
    let mut found = 0;
    let mut query = 0;
    loop {
        let query_tag = read_unchecked(queries, query * SELECT_QUERY_WORDS);
        let flag = read_unchecked(present, query_tag);
        if flag == 1 {
            write_unchecked(wanted, found, query);
            found += 1;
        }

        query += 1;

        if query >= QUERIES {
            break;
        }
    }

    write_unchecked(wanted, QUERIES, found);
}

/// Push constants for the `noise_select_histogram` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SelectHistogramParams {
    /// The radix pass, 0, 1 or 2.
    pub pass: u32,
}

/// One radix pass of a select batch over 256 elements per workgroup.
///
/// Pass 0 adds each tagged element to its tag's row. Passes 1 and 2 first resolve, from the previous
/// pass's rows, every query whose tag occurs in the workgroup and publish the result to the state.
/// Each element then adds its next digit to the row of each query of its tag whose prefix it
/// matches. Threads past `len` take part in every barrier and resolution and skip only their own
/// element.
///
/// `rows_in` holds the previous pass's rows, read with plain loads, and `rows_out` this pass's rows.
/// Pass 0 never reads `rows_in`. Every branch around a barrier is uniform across the workgroup.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
fn noise_select_histogram<
    const TAGS: u32,
    const QUERIES: u32,
    const PRESENT: usize,
    const WANTED: usize,
    const OUT: usize,
>(
    workgroup_id: UVec3,
    thread_id: u32,
    params: &SelectHistogramParams,
    len: u32,
    keys: &[u32],
    tags: &[u32],
    queries: &[u32],
    tag_ranges: &[u32],
    rows_in: &[i32],
    rows_out: &mut [i32],
    state: &mut [u32],
    present: &mut [u32; PRESENT],
    wanted: &mut [u32; WANTED],
    out: &mut [u32; OUT],
    sums: &mut [u32; SELECT_CUBE_THREADS as usize],
) {
    const {
        assert!(TAGS <= SELECT_CUBE_THREADS, "every tag needs a flag thread");
        assert!(QUERIES <= MAX_QUERIES, "too many queries for one batch");
        assert!(PRESENT == TAGS as usize, "one flag per tag");
        assert!(
            WANTED == QUERIES as usize + 1,
            "one wanted word per query and the count"
        );
    };

    let index = workgroup_id.x * SELECT_CUBE_THREADS + thread_id;
    let in_range = index < len;
    let element = if in_range { index } else { 0 };
    let element_tag = read_unchecked(tags, element);
    let tag = if in_range { element_tag } else { UNTAGGED };
    let key = read_unchecked(keys, element);
    let tagged = tag < TAGS;

    let pass = params.pass;
    if pass == 0 {
        if tagged {
            let bin = key >> SHIFT_0;
            let slot = tag * SELECT_BINS + bin;
            // SAFETY: a tagged element's slot is inside the tag rows the host binds.
            let target = unsafe { rows_out.index_unchecked_mut(slot as usize) };
            atomic_add_relaxed_i32(target, 1);
        }

        return;
    }

    if thread_id < TAGS {
        write_unchecked(present, thread_id, 0);
    }

    sync_cube();

    if tagged {
        write_unchecked(present, tag, 1);
    }

    sync_cube();

    if thread_id == 0 {
        find_wanted::<QUERIES, PRESENT, WANTED>(queries, present, wanted);
    }

    sync_cube();

    let wanted_count = read_unchecked(wanted, QUERIES);
    let row_pass = pass - 1;
    let first_row = if row_pass == 0 { 0 } else { TAGS };

    resolve_queries::<{ SELECT_CUBE_THREADS as usize }, TAGS, QUERIES, WANTED, OUT>(
        thread_id,
        rows_in,
        first_row,
        state,
        queries,
        tag_ranges,
        wanted,
        wanted_count,
        row_pass,
        out,
        sums,
    );

    if thread_id < wanted_count * SELECT_SLOT_WORDS {
        let query = read_unchecked(wanted, thread_id / SELECT_SLOT_WORDS);
        let part = thread_id % SELECT_SLOT_WORDS;
        let slot_base = (query * SELECT_SLOTS + row_pass) * SELECT_SLOT_WORDS;
        let source = query * SELECT_SLOT_WORDS + part;
        let word = read_unchecked(out, source);
        write_unchecked(state, slot_base + part, word);
    }

    if tagged {
        let first = read_unchecked(tag_ranges, tag * SELECT_TAG_WORDS);
        let tag_queries = read_unchecked(tag_ranges, tag * SELECT_TAG_WORDS + 1);

        let second = pass == 2;
        let prefix_shift = if second { SHIFT_1 } else { SHIFT_0 };
        let shift = if second { SHIFT_2 } else { SHIFT_1 };
        let mask = if second { MASK_2 } else { MASK_1 };

        let digit = (key >> shift) & mask;
        let key_prefix = key >> prefix_shift;
        let end = first + tag_queries;

        let mut query = first;
        if query < end {
            loop {
                let base = query * SELECT_SLOT_WORDS;
                let prefix = read_unchecked(out, base) >> prefix_shift;
                let written = read_unchecked(out, base + 3);

                if (written == SLOT_WRITTEN) & (prefix == key_prefix) {
                    let slot = query * SELECT_BINS + digit;
                    // SAFETY: a query's slot is inside the query rows the host binds.
                    let target = unsafe { rows_out.index_unchecked_mut(slot as usize) };
                    atomic_add_relaxed_i32(target, 1);
                }

                query += 1;

                if query >= end {
                    break;
                }
            }
        }
    }
}

/// Emits one `noise_select_histogram` entry per `(suffix, tags, queries)` row, with its shared
/// arrays sized from the row.
macro_rules! histogram_entries {
    ($(($suffix:ident, $tags:literal, $queries:literal)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                noise_select_histogram(
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_index)] thread_id: u32,
                    #[spirv(push_constant)] params: &SelectHistogramParams,
                    #[spirv(spec_constant(id = 0))] len: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] keys: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] tags: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] queries: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tag_ranges: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] rows_in: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] rows_out: &mut [i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] state: &mut [u32],
                    #[spirv(workgroup)] present: &mut [u32; $tags],
                    #[spirv(workgroup)] wanted: &mut [u32; $queries + 1],
                    #[spirv(workgroup)] out: &mut [u32; out_words($queries)],
                    #[spirv(workgroup)] sums: &mut [u32; SELECT_CUBE_THREADS as usize],
                ),
                [($suffix, 256, $tags, $queries, { $tags }, { $queries + 1 }, { out_words($queries) })],
            );
        )*
    };
}

#[cfg(feature = "core-noise")]
histogram_entries!(
    (t1_q1, 1, 1),
    (t2_q4, 2, 4),
    (t4_q11, 4, 11),
    (t5_q10, 5, 10),
    (t5_q12, 5, 12),
    (t8_q16, 8, 16),
);
