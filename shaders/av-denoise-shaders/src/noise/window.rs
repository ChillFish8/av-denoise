use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{
    DERIVED_H2_INV_NORM,
    DERIVED_NOISE_OFFSET,
    DERIVED_PILOT_H2_INV_NORM,
    DERIVED_SIGMA,
    DERIVED_SIGMA_SCALE,
    DERIVED_WEIGHT_SCALE,
    NOISE_CHANNELS,
    READING_BANDS,
    READING_FLAT_CUT,
    READING_IMMERKAER_LOW,
    READING_RHO,
    READING_SAMPLE_VALID_BASE,
    READING_SIGMA,
    READING_SIGMA_LOW,
    READING_WORDS,
    RESULTS_PER_SLOT,
    SPECTRUM_BANDS,
};
use crate::helpers::{
    clamp_fast,
    fexp,
    ffma,
    flog,
    flog2,
    fmax,
    fpow,
    fsqrt,
    read_unchecked,
    sync_cube,
    unroll,
    write_unchecked,
};

const _: () = assert!(
    NOISE_CHANNELS == 2,
    "the channel unrolls cover exactly two channels"
);

const _: () = assert!(
    SPECTRUM_BANDS == 14,
    "the band unroll covers exactly fourteen bands"
);

/// Threads in the one [noise_window_fold] workgroup.
const FOLD_THREADS: u32 = 256;

/// The most frames one noise window holds.
const NOISE_WINDOW_LEN: u32 = 17;

/// The smallest folded sigma, 0.1 in 8-bit terms.
const SIGMA_FLOOR: f32 = 0.1 / 255.0;

/// The fold settings word of the factor each frame's reading is scaled by.
const FOLD_SIGMA_SCALE: u32 = 0;

/// The fold settings word of the consumer's largest DCT profile gain.
const FOLD_WEIGHT_G_MAX: u32 = 1;

/// The fold settings word of the weight scale's floor.
const FOLD_WEIGHT_FLOOR: u32 = 2;

/// The fold settings word that is 1 when `h2` follows the median chain.
const FOLD_H2_AUTO: u32 = 3;

/// The fold settings word of `h2` per inverse variance.
const FOLD_H2_PER_INVERSE_VARIANCE: u32 = 4;

/// The fold settings word of the fixed `h2`.
const FOLD_H2_FIXED: u32 = 5;

/// The fold settings word of the factor from `h2` to the pilot's `h2`.
const FOLD_PILOT_H2_FACTOR: u32 = 6;

/// The fold settings word of the noise offset per unit of low chain variance.
const FOLD_OFFSET_PER_VARIANCE: u32 = 7;

/// The fold settings word that is 1 when the main pass subtracts the offset.
const FOLD_MAIN_OFFSET: u32 = 8;

/// The fold settings word that turns one channel's Immerkær abs sum into its sigma.
const FOLD_IMMERKAER_FACTOR: u32 = 9;

/// The first fold settings word of the reciprocal widths of the correlation table's segments.
const FOLD_SEGMENT_RECIPROCALS: u32 = 10;

/// The fold settings word that is 1 when the fold writes the DCT band factors.
const FOLD_SPECTRUM: u32 = 13;

/// The derived word of the input noise offset.
const DERIVED_INPUT_NOISE_OFFSET: u32 = DERIVED_NOISE_OFFSET + 1;

/// The derived word of the folded grain correlation.
const DERIVED_RHO: u32 = DERIVED_INPUT_NOISE_OFFSET + 1;

/// The derived word of the DC band factor, followed by one factor per band.
pub(crate) const DERIVED_SPECTRUM: u32 = DERIVED_SIGMA_SCALE + 1;

/// The derived word of the centre frame's flat cut, after the DC term and every band factor.
pub(crate) const DERIVED_FLAT_CUT: u32 = DERIVED_SPECTRUM + SPECTRUM_BANDS + 1;

/// The derived word of the DC log2 band factor (0.0), followed by one `log2(factor)` per band.
pub(crate) const DERIVED_LOG2_SPECTRUM: u32 = DERIVED_FLAT_CUT + 1;

/// The words of one state chain, its valid flag then one sigma per channel.
const STATE_CHAIN_WORDS: u32 = 1 + NOISE_CHANNELS;

/// The state chain fed by the boosted median reading.
const STATE_MEDIAN: u32 = 0;

/// The state chain fed by the boosted lower-quartile reading.
const STATE_LOW: u32 = STATE_MEDIAN + STATE_CHAIN_WORDS;

/// The state chain fed by the unboosted lower-quartile reading.
const STATE_LOW_UNBOOSTED: u32 = STATE_LOW + STATE_CHAIN_WORDS;

/// The state chain of each channel's temporal median alone.
const STATE_TEMPORAL_ONLY: u32 = STATE_LOW_UNBOOSTED + STATE_CHAIN_WORDS;

/// The state word that is 1 when a frame of the window has a sample of channel 0.
const STATE_RHO_VALID: u32 = STATE_TEMPORAL_ONLY + STATE_CHAIN_WORDS;

/// The state word of the windowed correlation.
const STATE_RHO: u32 = STATE_RHO_VALID + 1;

/// The chain fed by the boosted median reading.
const CHAIN_MEDIAN: u32 = 0;

/// The chain fed by the boosted lower-quartile reading.
const CHAIN_LOW: u32 = 1;

/// The chain fed by the unboosted lower-quartile reading.
const CHAIN_LOW_UNBOOSTED: u32 = 2;

/// The chain fed by the temporal median alone, from frames with a sample.
const CHAIN_TEMPORAL_ONLY: u32 = 3;

/// The chains each channel folds.
const CHAINS: u32 = 4;

/// The shared medians of every chain, chain `c` of channel `n` at `c * NOISE_CHANNELS + n`.
const MEDIAN_CHAIN_WORDS: u32 = CHAINS * NOISE_CHANNELS;

/// The shared median of the correlation.
const MEDIAN_RHO: u32 = MEDIAN_CHAIN_WORDS;

/// The first shared band factor, band 0 being `u+v` of 1.
const MEDIAN_BANDS: u32 = MEDIAN_RHO + 1;

/// The shared words the workgroup keeps its medians in.
const MEDIAN_WORDS: u32 = MEDIAN_BANDS + SPECTRUM_BANDS;

const _: () = assert!(
    FOLD_THREADS >= MEDIAN_WORDS,
    "the workgroup takes one median per thread"
);

/// The shared words thread 0 hands the offset tables, the noise offset, the input noise offset
/// and the rho.
const TABLE_INPUTS: u32 = 3;

/// The power a band's centre-to-median ratio is raised to.
const SPECTRUM_POWER: f32 = 1.4;

/// The frame qualifies with any reading.
const GATE_ANY: u32 = 0;

/// The frame qualifies with a sample of the channel.
const GATE_SAMPLE: u32 = 1;

/// The correlation of the correlation table's first point.
const RHO_0: f32 = 0.0;

/// The correlation of the correlation table's second point.
const RHO_1: f32 = 0.3;

/// The correlation of the correlation table's third point.
const RHO_2: f32 = 0.5;

/// The correlation of the correlation table's last point.
const RHO_3: f32 = 0.65;

/// The factor at the correlation table's first point.
const FACTOR_0: f32 = 1.0;

/// The factor at the correlation table's second point.
const FACTOR_1: f32 = 1.05;

/// The factor at the correlation table's third point.
const FACTOR_2: f32 = 1.25;

/// The factor at the correlation table's last point.
const FACTOR_3: f32 = 1.45;

/// The factor gained over the first segment.
const FACTOR_SPAN_0: f32 = FACTOR_1 - FACTOR_0;

/// The factor gained over the second segment.
const FACTOR_SPAN_1: f32 = FACTOR_2 - FACTOR_1;

/// The factor gained over the third segment.
const FACTOR_SPAN_2: f32 = FACTOR_3 - FACTOR_2;

/// One value per frame of a noise window.
type WindowValues = [f32; NOISE_WINDOW_LEN as usize];

/// Push constants for [noise_window_fold].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NoiseWindowFoldParams {
    /// The stream frame the window centres on.
    pub centre: u32,
    /// The oldest stream frame of the window.
    pub first: u32,
    /// The newest stream frame of the window.
    pub last: u32,
    /// Channel 0's scene reading sigma, negative without one.
    pub scene_sigma_0: f32,
    /// Channel 1's scene reading sigma, negative without one.
    pub scene_sigma_1: f32,
}

/// The stream frames one fold reads, and the history slots they sit in.
#[derive(Copy, Clone)]
struct Window {
    /// The stream frame the window centres on.
    centre: u32,
    /// The oldest stream frame of the window.
    first: u32,
    /// The newest stream frame of the window, never before `first`.
    last: u32,
    /// The history slots, so frame `f` sits in slot `f % capacity`.
    capacity: u32,
}

/// The fold settings each frame's reading is combined and scaled with.
#[derive(Copy, Clone)]
struct ReadingScales {
    /// The factor each reading is scaled by.
    sigma_scale: f32,
    /// The factor that turns an Immerkær abs sum into its sigma.
    immerkaer_factor: f32,
    /// The reciprocal width of the correlation table's first segment.
    first_reciprocal: f32,
    /// The reciprocal width of the correlation table's second segment.
    second_reciprocal: f32,
    /// The reciprocal width of the correlation table's third segment.
    third_reciprocal: f32,
}

/// The folded values every downstream derived value is computed from.
#[derive(Copy, Clone)]
struct FoldedNoise {
    /// Channel 0's derived sigma.
    sigma0: f32,
    /// The sum of the squared median chain over the active channels.
    median_sum: f32,
    /// The sum of the squared low chain over the active channels.
    low_sum: f32,
    /// The grain correlation, 0 while unset.
    rho: f32,
}

#[inline(always)]
fn reading_scales(fold_settings: &[f32]) -> ReadingScales {
    ReadingScales {
        sigma_scale: read_unchecked(fold_settings, FOLD_SIGMA_SCALE),
        immerkaer_factor: read_unchecked(fold_settings, FOLD_IMMERKAER_FACTOR),
        first_reciprocal: read_unchecked(fold_settings, FOLD_SEGMENT_RECIPROCALS),
        second_reciprocal: read_unchecked(fold_settings, FOLD_SEGMENT_RECIPROCALS + 1),
        third_reciprocal: read_unchecked(fold_settings, FOLD_SEGMENT_RECIPROCALS + 2),
    }
}

/// Whether the frame in history slot `slot` passes `gate` on channel `channel`.
#[inline(always)]
fn passes(records: &[f32], slot: u32, gate: u32, channel: u32) -> bool {
    let base = slot * READING_WORDS;
    let flag = read_unchecked(records, base + READING_SAMPLE_VALID_BASE + channel);
    let has_sample = flag != 0.0;
    let any_reading = gate == GATE_ANY;

    any_reading | has_sample
}

/// The frames of `window` that pass `gate` on channel `channel`.
#[inline(always)]
fn passing_frames(records: &[f32], window: Window, gate: u32, channel: u32) -> u32 {
    let mut count = 0;
    let mut frame = window.first;

    loop {
        let slot = frame % window.capacity;
        let counted = passes(records, slot, gate, channel);
        count += if counted { 1 } else { 0 };
        frame += 1;

        if frame > window.last {
            break;
        }
    }

    count
}

/// The median of the first `count` entries of `values`, sorting them in place.
///
/// An even count gives the mean of the two middle entries, and a count of 0 gives 0.
#[inline(always)]
fn sorted_median(values: &mut WindowValues, count: u32) -> f32 {
    if count > 1 {
        let mut index = 1;

        loop {
            let key = read_unchecked(values, index);
            let mut position = index;

            loop {
                let below = read_unchecked(values, position - 1);
                let shifts = below > key;

                if shifts {
                    write_unchecked(values, position, below);
                    position -= 1;
                }

                let moving = shifts & (position > 0);
                if !moving {
                    break;
                }
            }

            write_unchecked(values, position, key);
            index += 1;

            if index >= count {
                break;
            }
        }
    }

    let mut median = 0.0;
    if count > 0 {
        let lower = read_unchecked(values, (count - 1) / 2);
        let upper = read_unchecked(values, count / 2);
        median = (lower + upper) * 0.5;
    }

    median
}

/// The median correlation over the frames of `window` with a sample of channel 0.
#[inline(always)]
fn rho_median(records: &[f32], window: Window) -> f32 {
    let mut values: WindowValues = [0.0; NOISE_WINDOW_LEN as usize];
    let mut count = 0;
    let mut frame = window.first;

    loop {
        let slot = frame % window.capacity;
        let sampled = passes(records, slot, GATE_SAMPLE, 0);

        if sampled {
            let rho = read_unchecked(records, slot * READING_WORDS + READING_RHO);
            write_unchecked(&mut values, count, rho);
            count += 1;
        }

        frame += 1;

        if frame > window.last {
            break;
        }
    }

    sorted_median(&mut values, count)
}

/// The threshold factor of band word `word`, 1 or more.
///
/// It is the ratio of the centre frame's band rms to the median over the window frames that
/// measured the band, raised to [SPECTRUM_POWER]. A missing centre reading, a median of 0 or a
/// ratio under 1 gives 1.
#[inline(always)]
fn band_factor(records: &[f32], window: Window, word: u32) -> f32 {
    let mut values: WindowValues = [0.0; NOISE_WINDOW_LEN as usize];
    let mut count = 0;
    let mut frame = window.first;

    loop {
        let slot = frame % window.capacity;
        let rms = read_unchecked(records, slot * READING_WORDS + word);

        if rms > 0.0 {
            write_unchecked(&mut values, count, rms);
            count += 1;
        }

        frame += 1;

        if frame > window.last {
            break;
        }
    }

    let median = sorted_median(&mut values, count);
    let centre_slot = window.centre % window.capacity;
    let centre_rms = read_unchecked(records, centre_slot * READING_WORDS + word);
    let usable = (centre_rms > 0.0) & (median > 0.0);
    let safe_median = if usable { median } else { 1.0 };
    let quotient = centre_rms / safe_median;
    let ratio = fmax(1.0, quotient);
    let factor = fpow(ratio, SPECTRUM_POWER);

    if usable {
        factor
    } else {
        1.0
    }
}

/// The factor that scales a temporal sigma up for grain correlation `rho`.
///
/// It interpolates the correlation table linearly, with `rho` clamped to the table's range. Each
/// segment's fraction multiplies by the host's reciprocal of the segment width.
#[inline(always)]
fn correlation_factor(rho: f32, scales: &ReadingScales) -> f32 {
    let x = clamp_fast(rho, RHO_0, RHO_3);
    let first_fraction = (x - RHO_0) * scales.first_reciprocal;
    let second_fraction = (x - RHO_1) * scales.second_reciprocal;
    let third_fraction = (x - RHO_2) * scales.third_reciprocal;
    let first = ffma(first_fraction, FACTOR_SPAN_0, FACTOR_0);
    let second = ffma(second_fraction, FACTOR_SPAN_1, FACTOR_1);
    let third = ffma(third_fraction, FACTOR_SPAN_2, FACTOR_2);

    let later = if x <= RHO_2 { second } else { third };
    if x <= RHO_1 {
        first
    } else {
        later
    }
}

/// One frame's reading for `chain` on `channel`, as the fold combines and scales it.
///
/// A frame without a sample of `channel` gives the channel's Immerkær reading alone.
#[inline(always)]
fn chain_reading(
    records: &[f32],
    results: &[f32],
    scales: &ReadingScales,
    slot: u32,
    chain: u32,
    channel: u32,
) -> f32 {
    let base = slot * READING_WORDS;
    let flag = read_unchecked(records, base + READING_SAMPLE_VALID_BASE + channel);
    let has_sample = flag != 0.0;
    let rho = read_unchecked(records, base + READING_RHO);
    let factor = correlation_factor(rho, scales);
    let sigma_scale = scales.sigma_scale;

    let abs_sum = read_unchecked(results, slot * RESULTS_PER_SLOT + channel);
    let immerkaer = scales.immerkaer_factor * abs_sum;
    let immerkaer_low = read_unchecked(records, base + READING_IMMERKAER_LOW + channel);
    let sigma = read_unchecked(records, base + READING_SIGMA + channel);
    let sigma_low = read_unchecked(records, base + READING_SIGMA_LOW + channel);

    let boosted_sigma = sigma * factor;
    let boosted = fmax(immerkaer, boosted_sigma);
    let boosted_low_sigma = sigma_low * factor;
    let boosted_low = fmax(immerkaer_low, boosted_low_sigma);
    let unboosted_low = fmax(immerkaer_low, sigma_low);

    let combined = if has_sample { boosted } else { immerkaer };
    let combined_low = if has_sample { boosted_low } else { immerkaer_low };
    let combined_unboosted = if has_sample { unboosted_low } else { immerkaer_low };
    let raw = combined * sigma_scale;
    let raw_low = combined_low * sigma_scale;
    let raw_unboosted = combined_unboosted * sigma_scale;
    let raw_temporal = sigma * sigma_scale;

    let low_reading = if chain == CHAIN_LOW {
        raw_low
    } else {
        raw_unboosted
    };

    let later_reading = if chain == CHAIN_TEMPORAL_ONLY {
        raw_temporal
    } else {
        low_reading
    };

    if chain == CHAIN_MEDIAN {
        raw
    } else {
        later_reading
    }
}

/// The median of `chain` on `channel` over `window`, floored at the sigma floor.
///
/// The temporal-only chain takes only the frames with a sample of `channel`, and gives 0 without
/// one. Every frame's reading is read, so no buffer read sits behind the gate.
#[inline(always)]
fn chain_median(
    records: &[f32],
    results: &[f32],
    scales: &ReadingScales,
    window: Window,
    chain: u32,
    channel: u32,
) -> f32 {
    let mut values: WindowValues = [0.0; NOISE_WINDOW_LEN as usize];
    let gate = if chain == CHAIN_TEMPORAL_ONLY {
        GATE_SAMPLE
    } else {
        GATE_ANY
    };
    let mut count = 0;
    let mut frame = window.first;

    loop {
        let slot = frame % window.capacity;
        let counted = passes(records, slot, gate, channel);
        let reading = chain_reading(records, results, scales, slot, chain, channel);

        if counted {
            write_unchecked(&mut values, count, reading);
            count += 1;
        }

        frame += 1;

        if frame > window.last {
            break;
        }
    }

    let median = sorted_median(&mut values, count);
    let floored = fmax(median, SIGMA_FLOOR);

    if count > 0 {
        floored
    } else {
        0.0
    }
}

/// Writes the workgroup's median of median word `task` into `medians`.
///
/// A chain past the active channels writes 0, and a task past the median words writes nothing.
#[inline(always)]
fn window_median_task(
    records: &[f32],
    results: &[f32],
    fold_settings: &[f32],
    medians: &mut [f32; MEDIAN_WORDS as usize],
    window: Window,
    task: u32,
    channels: u32,
) {
    if task < MEDIAN_CHAIN_WORDS {
        let chain = task / NOISE_CHANNELS;
        let channel = task % NOISE_CHANNELS;
        let mut median = 0.0;

        if channel < channels {
            let scales = reading_scales(fold_settings);
            median = chain_median(records, results, &scales, window, chain, channel);
        }

        write_unchecked(medians, task, median);
    } else if task == MEDIAN_RHO {
        let median = rho_median(records, window);
        write_unchecked(medians, task, median);
    } else if task < MEDIAN_WORDS {
        let band_word = READING_BANDS + task - MEDIAN_BANDS;
        let spectrum_flag = read_unchecked(fold_settings, FOLD_SPECTRUM);
        let mut factor = 1.0;

        if spectrum_flag != 0.0 {
            factor = band_factor(records, window, band_word);
        }

        write_unchecked(medians, task, factor);
    }
}

/// One bit per active channel, set when a frame of `window` has a sample of that channel.
///
/// `sampled` is channel 0's count of such frames.
#[inline(always)]
fn sampled_channels(records: &[f32], window: Window, sampled: u32, channels: u32) -> u32 {
    let mut mask = if sampled > 0 { 1 } else { 0 };

    unroll!(CHANNEL in 1..2 => {
        if CHANNEL < channels {
            let count = passing_frames(records, window, GATE_SAMPLE, CHANNEL);
            let bit = 1 << CHANNEL;
            mask |= if count > 0 { bit } else { 0 };
        }
    });

    mask
}

/// Writes every derived value past the sigmas from `folded`.
///
/// With a `table_radius` above 0 it also puts the noise offsets and the rho in `table_inputs` for
/// [write_offset_tables].
#[inline(always)]
fn write_derived(
    folded: &FoldedNoise,
    fold_settings: &[f32],
    derived: &mut [f32],
    table_inputs: &mut [f32; TABLE_INPUTS as usize],
    channels: u32,
    table_radius: u32,
) {
    let sigma0 = folded.sigma0;
    let g_max = read_unchecked(fold_settings, FOLD_WEIGHT_G_MAX);
    let weight_floor = read_unchecked(fold_settings, FOLD_WEIGHT_FLOOR);
    let norm = sigma0 * sigma0 * g_max * g_max;
    let finite = !norm.is_nan() & !norm.is_infinite();
    let usable = finite & (norm > weight_floor);
    let weight_scale = if usable { norm } else { weight_floor };

    let h2_flag = read_unchecked(fold_settings, FOLD_H2_AUTO);
    let per_inverse_variance = read_unchecked(fold_settings, FOLD_H2_PER_INVERSE_VARIANCE);
    let channel_count = channels as f32;
    let scaled_variance = per_inverse_variance * channel_count;
    let h2_measured = scaled_variance / folded.median_sum;
    let h2_fixed = read_unchecked(fold_settings, FOLD_H2_FIXED);
    let h2 = if h2_flag != 0.0 { h2_measured } else { h2_fixed };
    let pilot_factor = read_unchecked(fold_settings, FOLD_PILOT_H2_FACTOR);
    let pilot_h2 = h2 * pilot_factor;

    let offset_per_variance = read_unchecked(fold_settings, FOLD_OFFSET_PER_VARIANCE);
    let input_offset = offset_per_variance * folded.low_sum;
    let main_flag = read_unchecked(fold_settings, FOLD_MAIN_OFFSET);
    let noise_offset = if main_flag != 0.0 { input_offset } else { 0.0 };
    let rho = folded.rho;

    write_unchecked(derived, DERIVED_WEIGHT_SCALE, weight_scale);
    write_unchecked(derived, DERIVED_H2_INV_NORM, h2);
    write_unchecked(derived, DERIVED_PILOT_H2_INV_NORM, pilot_h2);
    write_unchecked(derived, DERIVED_NOISE_OFFSET, noise_offset);
    write_unchecked(derived, DERIVED_INPUT_NOISE_OFFSET, input_offset);
    write_unchecked(derived, DERIVED_RHO, rho);

    if table_radius > 0 {
        table_inputs[0] = noise_offset;
        table_inputs[1] = input_offset;
        table_inputs[2] = rho;
    }
}

/// Writes the windowed chains and rho into `state`, and every derived value but the flat cut.
///
/// A channel without a sampled frame takes its unboosted low chain as its sigma. Its temporal-only
/// value is the same while another channel holds the chain, and 0 while no channel does. The rho
/// follows channel 0's samples. A non-negative `scene_sigma_0` or `scene_sigma_1` replaces that
/// channel's chains in every derived value, scaled by the sigma scale and floored at the sigma
/// floor like the chains, and the derived values then take a rho of 0.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, shared memory, a window count or a spec constant"
)]
fn write_window_state(
    medians: &[f32; MEDIAN_WORDS as usize],
    fold_settings: &[f32],
    state: &mut [f32],
    derived: &mut [f32],
    table_inputs: &mut [f32; TABLE_INPUTS as usize],
    sampled_mask: u32,
    scene_sigma_0: f32,
    scene_sigma_1: f32,
    channels: u32,
    table_radius: u32,
) {
    let rho_valid = (sampled_mask & 1) != 0;
    let any_sampled = sampled_mask != 0;
    let scene_0_on = scene_sigma_0 >= 0.0;
    let scene_1_on = scene_sigma_1 >= 0.0;
    let any_scene_on = scene_0_on | scene_1_on;
    let sigma_scale = read_unchecked(fold_settings, FOLD_SIGMA_SCALE);
    let unfloored_scene_0 = scene_sigma_0 * sigma_scale;
    let scaled_scene_0 = fmax(unfloored_scene_0, SIGMA_FLOOR);
    let unfloored_scene_1 = scene_sigma_1 * sigma_scale;
    let scaled_scene_1 = fmax(unfloored_scene_1, SIGMA_FLOOR);
    let mut sigma0 = 0.0;

    unroll!(CHANNEL in 0..2 => {
        let median = read_unchecked(medians, CHAIN_MEDIAN * NOISE_CHANNELS + CHANNEL);
        let low = read_unchecked(medians, CHAIN_LOW * NOISE_CHANNELS + CHANNEL);
        let unboosted = read_unchecked(medians, CHAIN_LOW_UNBOOSTED * NOISE_CHANNELS + CHANNEL);
        let temporal = read_unchecked(medians, CHAIN_TEMPORAL_ONLY * NOISE_CHANNELS + CHANNEL);
        let bit = 1 << CHANNEL;
        let channel_sampled = (sampled_mask & bit) != 0;
        let fallback = if any_sampled { unboosted } else { 0.0 };
        let temporal_word = if channel_sampled { temporal } else { fallback };

        write_unchecked(state, STATE_MEDIAN + 1 + CHANNEL, median);
        write_unchecked(state, STATE_LOW + 1 + CHANNEL, low);
        write_unchecked(state, STATE_LOW_UNBOOSTED + 1 + CHANNEL, unboosted);
        write_unchecked(state, STATE_TEMPORAL_ONLY + 1 + CHANNEL, temporal_word);

        let measured = if channel_sampled { temporal } else { unboosted };
        let replaced = if CHANNEL == 0 { scene_0_on } else { scene_1_on };
        let scaled_scene = if CHANNEL == 0 { scaled_scene_0 } else { scaled_scene_1 };
        let sigma = if replaced { scaled_scene } else { measured };
        write_unchecked(derived, DERIVED_SIGMA + CHANNEL, sigma);

        if CHANNEL == 0 {
            sigma0 = sigma;
        }
    });

    let mut median_sum = 0.0;
    let mut low_sum = 0.0;

    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < channels {
            let chain_median = read_unchecked(medians, CHAIN_MEDIAN * NOISE_CHANNELS + CHANNEL);
            let chain_low = read_unchecked(medians, CHAIN_LOW * NOISE_CHANNELS + CHANNEL);
            let replaced = if CHANNEL == 0 { scene_0_on } else { scene_1_on };
            let scaled_scene = if CHANNEL == 0 { scaled_scene_0 } else { scaled_scene_1 };
            let median = if replaced { scaled_scene } else { chain_median };
            let low = if replaced { scaled_scene } else { chain_low };

            median_sum = ffma(median, median, median_sum);
            low_sum = ffma(low, low, low_sum);
        }
    });

    let temporal_flag = if any_sampled { 1.0 } else { 0.0 };
    let rho_flag = if rho_valid { 1.0 } else { 0.0 };
    let median_rho = read_unchecked(medians, MEDIAN_RHO);
    let rho = if rho_valid { median_rho } else { 0.0 };

    write_unchecked(state, STATE_MEDIAN, 1.0);
    write_unchecked(state, STATE_LOW, 1.0);
    write_unchecked(state, STATE_LOW_UNBOOSTED, 1.0);
    write_unchecked(state, STATE_TEMPORAL_ONLY, temporal_flag);
    write_unchecked(state, STATE_RHO_VALID, rho_flag);
    write_unchecked(state, STATE_RHO, rho);

    write_unchecked(derived, DERIVED_SIGMA_SCALE, sigma_scale);
    write_unchecked(derived, DERIVED_SPECTRUM, 1.0);
    write_unchecked(derived, DERIVED_LOG2_SPECTRUM, 0.0);

    unroll!(BAND in 0..14 => {
        let factor = read_unchecked(medians, MEDIAN_BANDS + BAND);
        write_unchecked(derived, DERIVED_SPECTRUM + 1 + BAND, factor);
        write_unchecked(derived, DERIVED_LOG2_SPECTRUM + 1 + BAND, flog2(fmax(factor, 1.0e-6)));
    });

    let folded_rho = if any_scene_on { 0.0 } else { rho };
    let folded = FoldedNoise {
        sigma0,
        median_sum,
        low_sum,
        rho: folded_rho,
    };

    write_derived(
        &folded,
        fold_settings,
        derived,
        table_inputs,
        channels,
        table_radius,
    );
}

/// The share of the noise floor that applies at a candidate `squared` pixels squared from the
/// centre, under grain correlation `rho`.
///
/// The centre gives 0. Every other candidate gives 1 with `rho` at or below 0, and otherwise
/// `1 - rho^distance`.
#[inline(always)]
fn spatial_offset_factor(squared: i32, rho: f32) -> f32 {
    let distance = fsqrt(squared as f32);
    let log_rho = flog(rho);
    let shared = fexp(distance * log_rho);
    let correlated = 1.0 - shared;
    let off_centre = if rho <= 0.0 { 1.0 } else { correlated };

    if squared == 0 {
        0.0
    } else {
        off_centre
    }
}

/// Writes both offset tables of a `radius` search window across the workgroup's threads.
///
/// Thread 0 puts the noise offset, the input noise offset and the rho in `table_inputs` first.
/// Entry `index` holds the candidate at `dx = index % side - radius` and
/// `dy = index / side - radius`, with `side = 2 * radius + 1`. The spatial table scales the noise
/// offset by the factor at the rho, and the pilot table scales the input noise offset by the factor
/// at a rho of 0.
#[inline(always)]
fn write_offset_tables(
    thread_id: u32,
    table_inputs: &[f32; TABLE_INPUTS as usize],
    spatial_table: &mut [f32],
    pilot_table: &mut [f32],
    radius: u32,
) {
    sync_cube();

    let noise_offset = table_inputs[0];
    let input_offset = table_inputs[1];
    let rho = table_inputs[2];
    let side = 2 * radius + 1;
    let entries = side * side;
    let centre = radius as i32;
    let mut index = thread_id;

    if index < entries {
        loop {
            let column = (index % side) as i32;
            let row = (index / side) as i32;
            let dx = column - centre;
            let dy = row - centre;
            let squared = dx * dx + dy * dy;
            let spatial_factor = spatial_offset_factor(squared, rho);
            let pilot_factor = if squared == 0 { 0.0 } else { 1.0 };
            let spatial_value = noise_offset * spatial_factor;
            let pilot_value = input_offset * pilot_factor;

            write_unchecked(spatial_table, index, spatial_value);
            write_unchecked(pilot_table, index, pilot_value);
            index += FOLD_THREADS;

            if index >= entries {
                break;
            }
        }
    }
}

/// Folds the history frames `first..=last` around `centre` into the stream state, the derived
/// values and the offset tables, in one launch.
///
/// Stream frame `frame` sits in history slot `frame % capacity`. Each chain is the median over the
/// window of each frame's reading, combined and scaled as one fold of that frame alone would, and
/// floored at the sigma floor. Every frame feeds the median and low chains. Each channel's
/// temporal-only chain takes only the frames with a sample of that channel. The rho takes only the
/// frames with a sample of channel 0. Each DCT band's factor comes from the centre frame's band rms
/// against the median of the frames that measured the band.
///
/// The threads each take one median between them, then thread 0 writes the state and the derived
/// values, along with the centre frame's flat cut. With a `table_radius` above 0, the workgroup
/// then writes both offset tables. A `table_radius` of 0 leaves both table bindings untouched.
///
/// A `scene_sigma` of 0 or more is the luma sigma of the scene reading, which replaces channel 0's
/// chains in the derived values. A negative one leaves them.
#[cfg(feature = "core-noise")]
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or shared memory"
)]
pub fn noise_window_fold(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &NoiseWindowFoldParams,
    #[spirv(spec_constant(id = 0))] capacity: u32,
    #[spirv(spec_constant(id = 1))] channels: u32,
    #[spirv(spec_constant(id = 2))] table_radius: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] records: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] results: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] fold_settings: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] state: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] derived: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] spatial_table: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] pilot_table: &mut [f32],
    #[spirv(workgroup)] medians: &mut [f32; MEDIAN_WORDS as usize],
    #[spirv(workgroup)] table_inputs: &mut [f32; TABLE_INPUTS as usize],
) {
    let window = Window {
        centre: params.centre,
        first: params.first,
        last: params.last,
        capacity,
    };
    let sampled = passing_frames(records, window, GATE_SAMPLE, 0);
    let first_group = workgroup_id.x == 0;

    if first_group {
        window_median_task(
            records,
            results,
            fold_settings,
            medians,
            window,
            thread_id,
            channels,
        );

        sync_cube();

        if thread_id == 0 {
            let sampled_mask = sampled_channels(records, window, sampled, channels);

            write_window_state(
                medians,
                fold_settings,
                state,
                derived,
                table_inputs,
                sampled_mask,
                params.scene_sigma_0,
                params.scene_sigma_1,
                channels,
                table_radius,
            );

            let centre_slot = params.centre % capacity;
            let flat_cut = read_unchecked(records, centre_slot * READING_WORDS + READING_FLAT_CUT);
            write_unchecked(derived, DERIVED_FLAT_CUT, flat_cut);
        }
    }

    let writes_tables = table_radius > 0;
    if writes_tables & first_group {
        write_offset_tables(thread_id, table_inputs, spatial_table, pilot_table, table_radius);
    }
}
