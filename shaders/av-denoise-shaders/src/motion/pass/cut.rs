use spirv_std::arch::IndexUnchecked;
use spirv_std::spirv;

use super::{STATS_QUICK_AREA, STATS_QUICK_V, V_FLOOR};
use crate::helpers::{
    ffloor,
    ffma,
    fmax,
    read_unchecked,
    sync_cube,
    to_u32_fast,
    workgroup_atomic_add_u32,
    workgroup_atomic_load_u32,
    workgroup_atomic_store_u32,
    write_unchecked,
};
use crate::noise::STATS_CUT;

/// Units in the one workgroup of [pass_cut_flags].
const CUT_UNITS: u32 = 256;

/// The most adjacent pairs one window holds, twice the largest temporal radius.
const MAX_WINDOW_STEPS: usize = 16;

/// The pixels of one level-1 block, 64 px square.
const BLOCK_PIXELS: f32 = 4096.0;

/// The pixels of one part of a level-1 block, 8 px square.
const PART_PIXELS: f32 = 64.0;

/// The quantile of the window's quick `v` that a repeat is measured against.
const REPEAT_QUANTILE: f32 = 0.75;

/// The share of [REPEAT_QUANTILE]'s value below which a pair's quick `v` marks a repeat.
const REPEAT_SHARE: f32 = 0.25;

const _: () = assert!(
    MAX_WINDOW_STEPS as u32 <= CUT_UNITS,
    "one unit writes each ring slice"
);

/// Push constants for [pass_cut_flags].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CutFlagsParams {
    /// The adjacent pairs of the window.
    pub steps: u32,
    /// The cache slot of the window's first pair.
    pub first_slot: u32,
    /// The slots of the pair cache.
    pub slots: u32,
    /// Words between two slots' pair stats.
    pub step_stats_stride: u32,
    /// Words between two slots' costs, unrelated energies and part energies.
    pub step_cost_stride: u32,
    /// The level-1 blocks of each pair.
    pub level_blocks: u32,
    /// The position of the centre frame in the window.
    pub centre_index: u32,
    /// The frames of the window.
    pub frames: u32,
    /// The ring slices of one centre.
    pub span: u32,
    /// Words between two ring slices' stats.
    pub stats_stride: u32,
    /// The share of a pair's counted blocks that must mismatch for the pair to be cut.
    pub cut_share: f32,
    /// The multiple of the reference `v` per pixel a block's cost must pass.
    pub cut_factor: f32,
    /// The share of its unrelated energy a block's cost must pass.
    pub cut_mismatch: f32,
    /// The multiple of the reference `v` per part pixel every part of a block must pass.
    pub cut_part_factor: f32,
}

/// The pair cache's layout, as every helper reads it.
#[derive(Copy, Clone)]
struct StepLayout {
    /// The cache slot of the window's first pair.
    first_slot: u32,
    /// The slots of the pair cache.
    slots: u32,
    /// Words between two slots' pair stats.
    stride: u32,
}

impl StepLayout {
    /// One stats word of the window's pair `step`.
    #[inline(always)]
    fn word(self, step_stats: &[f32], step: u32, word: u32) -> f32 {
        let slot = (self.first_slot + step) % self.slots;

        read_unchecked(step_stats, slot * self.stride + word)
    }

    /// The quick `v` of the window's pair `step`, no lower than [V_FLOOR].
    #[inline(always)]
    fn quick_v(self, step_stats: &[f32], step: u32) -> f32 {
        let value = self.word(step_stats, step, STATS_QUICK_V);

        fmax(value, V_FLOOR)
    }
}

/// Flags the centre's lags that cross a scene cut and pools the window's quick stats.
///
/// The window holds `steps` adjacent pairs, the pair from frame `s` to `s + 1` in cache slot
/// `(first_slot + s) % slots`. A pair is a repeat when its quick `v` is below [REPEAT_SHARE] of the
/// [REPEAT_QUANTILE] of every pair's quick `v`, each read no lower than [V_FLOOR]. Each pair takes
/// the quick `v` of the nearest earlier pair that is not a repeat as its reference, or of the
/// nearest later one. A block counts when its part energy is above `cut_part_factor * v` per part
/// pixel. A pair is cut when it has a reference and more than `cut_share` of its counted blocks
/// cost more than both `cut_factor * v` per block pixel and `cut_mismatch` times their unrelated
/// energy.
///
/// A lag is cut when any pair between the centre and its frame is cut. Each of the `span` ring
/// slices writes its cut word in `out_stats`, and a slice whose lag the window lacks reads as cut.
/// `out_pooled` takes the median quick `v` and `area` of the pairs that are not repeats and that no
/// cut separates from the centre, then 1 when any pair pooled.
///
/// One workgroup of [CUT_UNITS] units runs. Unit 0 picks the references and pools, and every unit
/// counts its share of each pair's blocks.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a shared array"
)]
pub fn pass_cut_flags(
    #[spirv(local_invocation_index)] unit: u32,
    #[spirv(push_constant)] params: &CutFlagsParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] step_stats: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] step_costs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] step_unrelated: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] step_parts: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_stats: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_pooled: &mut [f32],
    #[spirv(workgroup)] reference_v: &mut [f32; MAX_WINDOW_STEPS],
    #[spirv(workgroup)] has_reference: &mut [u32; MAX_WINDOW_STEPS],
    #[spirv(workgroup)] is_repeat: &mut [u32; MAX_WINDOW_STEPS],
    #[spirv(workgroup)] eligible: &mut [u32; MAX_WINDOW_STEPS],
    #[spirv(workgroup)] step_cut: &mut [u32; MAX_WINDOW_STEPS],
    #[spirv(workgroup)] counter: &mut [u32; 2],
) {
    let steps = params.steps;
    let layout = StepLayout {
        first_slot: params.first_slot,
        slots: params.slots,
        stride: params.step_stats_stride,
    };

    if unit == 0 {
        pick_references(step_stats, layout, steps, reference_v, has_reference, is_repeat);
    }

    sync_cube();

    let mut step = 0_u32;
    if step < steps {
        loop {
            count_step(
                unit,
                params,
                step,
                step_costs,
                step_unrelated,
                step_parts,
                reference_v,
                has_reference,
                step_cut,
                counter,
            );
            step += 1;

            if step >= steps {
                break;
            }
        }
    }

    if unit == 0 {
        pool_quick(
            step_stats,
            layout,
            steps,
            params.centre_index,
            is_repeat,
            step_cut,
            eligible,
            out_pooled,
        );
    }

    if unit < params.span {
        let cut = slice_cut(unit, params, step_cut);
        let word = unit * params.stats_stride + STATS_CUT;
        write_unchecked(out_stats, word, cut);
    }
}

/// Marks each pair's repeat and fills its reference `v`, from the nearest pair that is not a
/// repeat.
#[inline(always)]
fn pick_references(
    step_stats: &[f32],
    layout: StepLayout,
    steps: u32,
    reference_v: &mut [f32; MAX_WINDOW_STEPS],
    has_reference: &mut [u32; MAX_WINDOW_STEPS],
    is_repeat: &mut [u32; MAX_WINDOW_STEPS],
) {
    let last = steps.max(1) - 1;
    let position = REPEAT_QUANTILE * last as f32;
    let floored = ffloor(position);
    let rank = to_u32_fast(floored);

    let mut typical = 0.0_f32;
    let mut candidate = 0_u32;
    if candidate < steps {
        loop {
            let value = layout.quick_v(step_stats, candidate);
            let mut below = 0_u32;
            let mut up_to = 0_u32;

            let mut other = 0_u32;
            loop {
                let other_value = layout.quick_v(step_stats, other);
                below += u32::from(other_value < value);
                up_to += u32::from(other_value <= value);
                other += 1;

                if other >= steps {
                    break;
                }
            }

            if (below <= rank) & (rank < up_to) {
                typical = value;
            }

            candidate += 1;

            if candidate >= steps {
                break;
            }
        }
    }

    let limit = REPEAT_SHARE * typical;
    let mut step = 0_u32;
    if step < steps {
        loop {
            let own = layout.quick_v(step_stats, step);
            let own_repeat = own < limit;
            write_unchecked(is_repeat, step, u32::from(own_repeat));

            let mut found = 0_u32;
            let mut value = 0.0_f32;

            let mut earlier = step;
            if earlier > 0 {
                loop {
                    earlier -= 1;
                    let earlier_value = layout.quick_v(step_stats, earlier);
                    let repeat = earlier_value < limit;
                    let usable = (found == 0) & !repeat;
                    if usable {
                        found = 1;
                        value = earlier_value;
                    }

                    if earlier == 0 {
                        break;
                    }
                }
            }

            let mut later = step + 1;
            if later < steps {
                loop {
                    let later_value = layout.quick_v(step_stats, later);
                    let repeat = later_value < limit;
                    let usable = (found == 0) & !repeat;
                    if usable {
                        found = 1;
                        value = later_value;
                    }

                    later += 1;

                    if later >= steps {
                        break;
                    }
                }
            }

            write_unchecked(reference_v, step, value);
            write_unchecked(has_reference, step, found);
            step += 1;

            if step >= steps {
                break;
            }
        }
    }
}

/// Judges the window's pair `step` and writes its entry of `step_cut`.
///
/// Every unit counts the blocks [CUT_UNITS] apart from its own, and unit 0 adds the counts up.
/// Every unit must call this with the same `step`.
#[expect(
    clippy::too_many_arguments,
    reason = "the count binds the pair's three block arrays, the references and the shared counters"
)]
#[inline(always)]
fn count_step(
    unit: u32,
    params: &CutFlagsParams,
    step: u32,
    step_costs: &[f32],
    step_unrelated: &[f32],
    step_parts: &[f32],
    reference_v: &[f32; MAX_WINDOW_STEPS],
    has_reference: &[u32; MAX_WINDOW_STEPS],
    step_cut: &mut [u32; MAX_WINDOW_STEPS],
    counter: &mut [u32; 2],
) {
    let slot = (params.first_slot + step) % params.slots;
    let base = slot * params.step_cost_stride;
    let reference = read_unchecked(reference_v, step);
    let grain_scale = params.cut_factor * reference;
    let grain_threshold = grain_scale * BLOCK_PIXELS;
    let part_scale = params.cut_part_factor * reference;
    let part_threshold = part_scale * PART_PIXELS;

    if unit == 0 {
        // SAFETY: the counter holds two words.
        let above_counter = unsafe { counter.index_unchecked_mut(0) };
        workgroup_atomic_store_u32(above_counter, 0);
        // SAFETY: the counter holds two words.
        let counted_counter = unsafe { counter.index_unchecked_mut(1) };
        workgroup_atomic_store_u32(counted_counter, 0);
    }

    sync_cube();

    let level_blocks = params.level_blocks;
    let mut above = 0_u32;
    let mut counted_here = 0_u32;
    let mut block = unit;
    if block < level_blocks {
        loop {
            let index = base + block;
            let cost = read_unchecked(step_costs, index);
            let unrelated = read_unchecked(step_unrelated, index);
            let part_energy = read_unchecked(step_parts, index);
            let mismatch_threshold = params.cut_mismatch * unrelated;
            let mismatch_higher = mismatch_threshold > grain_threshold;
            let threshold = if mismatch_higher {
                mismatch_threshold
            } else {
                grain_threshold
            };
            let counted = part_energy > part_threshold;
            let mismatched = counted & (cost > threshold);
            counted_here += u32::from(counted);
            above += u32::from(mismatched);
            block += CUT_UNITS;

            if block >= level_blocks {
                break;
            }
        }
    }

    // SAFETY: the counter holds two words.
    let above_counter = unsafe { counter.index_unchecked_mut(0) };
    workgroup_atomic_add_u32(above_counter, above);
    // SAFETY: the counter holds two words.
    let counted_counter = unsafe { counter.index_unchecked_mut(1) };
    workgroup_atomic_add_u32(counted_counter, counted_here);

    sync_cube();

    if unit == 0 {
        // SAFETY: the counter holds two words.
        let above_counter = unsafe { counter.index_unchecked(0) };
        let total = workgroup_atomic_load_u32(above_counter);
        // SAFETY: the counter holds two words.
        let counted_counter = unsafe { counter.index_unchecked(1) };
        let counted_blocks = workgroup_atomic_load_u32(counted_counter);
        let share = params.cut_share * counted_blocks as f32;
        let crowded = (counted_blocks > 0) & (total as f32 > share);
        let judged = read_unchecked(has_reference, step) == 1;
        let cut = crowded & judged;
        write_unchecked(step_cut, step, u32::from(cut));
    }

    sync_cube();
}

/// Marks the pairs that pool and writes the median of their quick `v` and `area` to `out_pooled`.
///
/// A pair pools when it is not a repeat and no cut lies between it and the centre, its own
/// included.
#[expect(
    clippy::too_many_arguments,
    reason = "the pool binds the pair cache, the per-pair flags and its output"
)]
#[inline(always)]
fn pool_quick(
    step_stats: &[f32],
    layout: StepLayout,
    steps: u32,
    centre_index: u32,
    is_repeat: &[u32; MAX_WINDOW_STEPS],
    step_cut: &[u32; MAX_WINDOW_STEPS],
    eligible: &mut [u32; MAX_WINDOW_STEPS],
    out_pooled: &mut [f32],
) {
    let mut pooled = 0_u32;
    let mut step = 0_u32;
    if step < steps {
        loop {
            let low = step.min(centre_index);
            let high = (step + 1).max(centre_index);
            let mut separated = 0_u32;
            let mut between = low;
            if between < high {
                loop {
                    let cut = read_unchecked(step_cut, between);
                    separated = separated.max(cut);
                    between += 1;

                    if between >= high {
                        break;
                    }
                }
            }

            let repeat = read_unchecked(is_repeat, step);
            let usable = (repeat == 0) & (separated == 0);
            write_unchecked(eligible, step, u32::from(usable));
            pooled += u32::from(usable);
            step += 1;

            if step >= steps {
                break;
            }
        }
    }

    let mut pooled_v = 0.0_f32;
    let mut pooled_area = 0.0_f32;
    if pooled > 0 {
        let selection = Selection { steps, count: pooled };
        pooled_v = eligible_median(step_stats, layout, eligible, selection, STATS_QUICK_V);
        pooled_area = eligible_median(step_stats, layout, eligible, selection, STATS_QUICK_AREA);
    }

    let any_pooled = if pooled > 0 { 1.0 } else { 0.0 };
    write_unchecked(out_pooled, 0, pooled_v);
    write_unchecked(out_pooled, 1, pooled_area);
    write_unchecked(out_pooled, 2, any_pooled);
}

/// The pairs a median runs over.
#[derive(Copy, Clone)]
struct Selection {
    /// The adjacent pairs of the window.
    steps: u32,
    /// The eligible pairs, at least one.
    count: u32,
}

/// The median of one stats word over the eligible pairs, interpolated linearly between the two
/// middle ranks.
#[inline(always)]
fn eligible_median(
    step_stats: &[f32],
    layout: StepLayout,
    eligible: &[u32; MAX_WINDOW_STEPS],
    selection: Selection,
    word: u32,
) -> f32 {
    let steps = selection.steps;
    let last = selection.count - 1;
    let position = 0.5 * last as f32;
    let floored = ffloor(position);
    let lower = to_u32_fast(floored);
    let upper = (lower + 1).min(last);
    let fraction = position - lower as f32;

    let mut low_value = 0.0_f32;
    let mut high_value = 0.0_f32;
    let mut candidate = 0_u32;
    loop {
        let value = layout.word(step_stats, candidate, word);
        let mut below = 0_u32;
        let mut up_to = 0_u32;

        let mut other = 0_u32;
        loop {
            let other_value = layout.word(step_stats, other, word);
            let counted = read_unchecked(eligible, other) == 1;
            below += u32::from(counted & (other_value < value));
            up_to += u32::from(counted & (other_value <= value));
            other += 1;

            if other >= steps {
                break;
            }
        }

        let chosen = read_unchecked(eligible, candidate) == 1;
        if chosen & (below <= lower) & (lower < up_to) {
            low_value = value;
        }

        if chosen & (below <= upper) & (upper < up_to) {
            high_value = value;
        }

        candidate += 1;

        if candidate >= steps {
            break;
        }
    }

    let spread = high_value - low_value;

    ffma(spread, fraction, low_value)
}

/// The cut word of ring slice `slice`, 1 when a cut lies between the centre and the slice's lag or
/// the window lacks that lag.
#[inline(always)]
fn slice_cut(slice: u32, params: &CutFlagsParams, step_cut: &[u32; MAX_WINDOW_STEPS]) -> u32 {
    let centre = params.centre_index as i32;
    let span = params.span as i32;

    // The slice holds lag `slice + 1` or the lag `span + 1` frames before it.
    let later = centre + slice as i32 + 1;
    let earlier = later - span - 1;
    let later_inside = later < params.frames as i32;
    let target = if later_inside { later } else { earlier };
    let outside = target < 0;
    let low = target.min(centre);
    let high = target.max(centre);

    let mut cut = u32::from(outside);
    if !outside {
        let mut step = low;
        if step < high {
            loop {
                let step_flag = read_unchecked(step_cut, step as u32);
                cut = cut.max(step_flag);
                step += 1;

                if step >= high {
                    break;
                }
            }
        }
    }

    cut
}

/// Writes the pooled quick stats over a lag's `quick_v` and `quick_area` words, when any pair
/// pooled.
///
/// `pooled` holds the pooled `quick_v`, `quick_area` and 1 when any pair pooled.
#[spirv(compute(threads(1)))]
pub fn pass_pool_quick(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] pooled: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] stats: &mut [f32],
) {
    let any_pooled = read_unchecked(pooled, 2);
    if any_pooled > 0.5 {
        let quick_v = read_unchecked(pooled, 0);
        let quick_area = read_unchecked(pooled, 1);
        write_unchecked(stats, STATS_QUICK_V, quick_v);
        write_unchecked(stats, STATS_QUICK_AREA, quick_area);
    }
}
