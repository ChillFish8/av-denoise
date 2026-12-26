use super::sample::{
    IMMERKAER_CHANNEL_QUERIES,
    SAMPLE_CHANNEL_QUERIES,
    SAMPLE_QUERY_ACCEPTED,
    SAMPLE_QUERY_RHO,
    median_from_pair,
    quartile_from_pair,
    sample_query_count,
    sample_tags,
};
use super::select::{resolve_queries, select_result};
use super::{
    LAST_ROW_PASS,
    READING_ACCEPTED,
    READING_IMMERKAER_LOW,
    READING_RHO,
    READING_SAMPLE_VALID_BASE,
    READING_SIGMA,
    READING_SIGMA_LOW,
    READING_STATIC_FRACTION,
    READING_WORDS,
};
use crate::helpers::{sync_cube, unroll, write_unchecked};

/// Push constants for the `noise_sample_finish` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SampleFinishParams {
    /// The reading slot to write.
    pub slot: u32,
    /// The blocks in the frame.
    pub blocks: f32,
    /// The fewest accepted blocks that reach the static fraction.
    pub min_accepted: u32,
}

/// Whether channel `CHANNEL` has its own sample, from the resolved sample batch.
///
/// The channel's accepted blocks must make up at least `min_accepted` and at least one of its sigmas
/// must remain. A channel past the active ones, or any channel without `TEMPORAL`, has no sample.
#[inline(always)]
fn channel_valid<const CHANNEL: u32, const CHANNELS: u32, const TEMPORAL: bool, const OUT: usize>(
    sample_out: &[u32; OUT],
    min_accepted: u32,
) -> bool {
    if !TEMPORAL | (CHANNEL >= CHANNELS) {
        return false;
    }

    let (_, accepted) = select_result(sample_out, SAMPLE_QUERY_ACCEPTED + CHANNEL);
    let (_, sigma_count) = select_result(sample_out, SAMPLE_CHANNEL_QUERIES * CHANNEL);

    (accepted >= min_accepted) & (sigma_count > 0)
}

/// Resolves every query of a slot's batches into the slot's reading.
///
/// The Immerkær words take each channel's lower quartile of its cube sigmas. With `TEMPORAL`, each
/// channel has its own sample by [channel_valid]. Channel 0 also needs at least one accepted block
/// with a correlation. A channel's sample holds its median and lower quartile, and each word of a
/// channel without one is 0. The correlation median and the static fraction need a sample of
/// channel 0. The band words are never touched.
///
/// The last digit never reads `queries` or `tag_ranges`, and without `TEMPORAL` the sample batch is
/// never read. So the compiled entries bind only the first five buffers, or three without
/// `TEMPORAL`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a push constant or a shared array"
)]
#[inline(always)]
pub(super) fn noise_sample_finish<
    const CHANNELS: u32,
    const TEMPORAL: bool,
    const CUBE_THREADS: usize,
    const IMMERKAER_TAGS: u32,
    const IMMERKAER_QUERIES: u32,
    const SAMPLE_TAGS: u32,
    const SAMPLE_QUERIES: u32,
    const WANTED: usize,
    const IMMERKAER_OUT: usize,
    const SAMPLE_OUT: usize,
>(
    thread_id: u32,
    params: &SampleFinishParams,
    immerkaer_histogram: &[i32],
    immerkaer_state: &[u32],
    readings: &mut [f32],
    sample_histogram: &[i32],
    sample_state: &[u32],
    immerkaer_queries: &[u32],
    immerkaer_tag_ranges: &[u32],
    sample_queries: &[u32],
    sample_tag_ranges: &[u32],
    wanted: &mut [u32; WANTED],
    immerkaer_out: &mut [u32; IMMERKAER_OUT],
    sample_out: &mut [u32; SAMPLE_OUT],
    sums: &mut [u32; CUBE_THREADS],
) {
    const {
        assert!(SAMPLE_TAGS == sample_tags(CHANNELS), "the sample batch's tags");
        assert!(
            SAMPLE_QUERIES == sample_query_count(CHANNELS),
            "the sample batch's queries"
        );
        assert!(
            WANTED == max_queries(IMMERKAER_QUERIES, SAMPLE_QUERIES),
            "one wanted word per query of the larger batch"
        );
    };

    if thread_id < WANTED as u32 {
        write_unchecked(wanted, thread_id, thread_id);
    }

    sync_cube();

    resolve_queries::<CUBE_THREADS, IMMERKAER_TAGS, IMMERKAER_QUERIES, WANTED, IMMERKAER_OUT>(
        thread_id,
        immerkaer_histogram,
        0,
        immerkaer_state,
        immerkaer_queries,
        immerkaer_tag_ranges,
        wanted,
        IMMERKAER_QUERIES,
        LAST_ROW_PASS,
        immerkaer_out,
        sums,
    );

    if TEMPORAL {
        resolve_queries::<CUBE_THREADS, SAMPLE_TAGS, SAMPLE_QUERIES, WANTED, SAMPLE_OUT>(
            thread_id,
            sample_histogram,
            0,
            sample_state,
            sample_queries,
            sample_tag_ranges,
            wanted,
            SAMPLE_QUERIES,
            LAST_ROW_PASS,
            sample_out,
            sums,
        );
    }

    if thread_id != 0 {
        return;
    }

    let base = params.slot * READING_WORDS;
    let min_accepted = params.min_accepted;

    let mut accepted = 0_u32;
    let mut correlated = 0_u32;
    if TEMPORAL {
        let (_, accepted_count) = select_result(sample_out, SAMPLE_QUERY_ACCEPTED);
        let (_, rho_count) = select_result(sample_out, SAMPLE_QUERY_RHO);
        accepted = accepted_count;
        correlated = rho_count;
    }

    let channel_0_valid = channel_valid::<0, CHANNELS, TEMPORAL, SAMPLE_OUT>(sample_out, min_accepted);
    let valid = (correlated > 0) & channel_0_valid;

    unroll!(CHANNEL in 0..2 => {
        let first = IMMERKAER_CHANNEL_QUERIES * CHANNEL;
        let (low, count) = select_result(immerkaer_out, first);
        let (high, _) = select_result(immerkaer_out, first + 1);
        let quartile = quartile_from_pair(low, high, count);

        write_unchecked(readings, base + READING_IMMERKAER_LOW + CHANNEL, quartile);
    });

    let static_fraction = accepted as f32 / params.blocks;

    unroll!(CHANNEL in 0..2 => {
        let first = SAMPLE_CHANNEL_QUERIES * CHANNEL;
        let (median_low, _) = select_result(sample_out, first);
        let (median_high, _) = select_result(sample_out, first + 1);
        let (quartile_low, count) = select_result(sample_out, first + 2);
        let (quartile_high, _) = select_result(sample_out, first + 3);
        let sigma = median_from_pair(median_low, median_high);
        let sigma_low = quartile_from_pair(quartile_low, quartile_high, count);

        let channel_kept = if CHANNEL == 0 {
            valid
        } else {
            channel_valid::<CHANNEL, CHANNELS, TEMPORAL, SAMPLE_OUT>(sample_out, min_accepted)
        };

        let kept_word = if channel_kept { 1.0 } else { 0.0 };
        let kept_sigma = if channel_kept { sigma } else { 0.0 };
        let kept_sigma_low = if channel_kept { sigma_low } else { 0.0 };

        write_unchecked(readings, base + READING_SAMPLE_VALID_BASE + CHANNEL, kept_word);
        write_unchecked(readings, base + READING_SIGMA + CHANNEL, kept_sigma);
        write_unchecked(readings, base + READING_SIGMA_LOW + CHANNEL, kept_sigma_low);
    });

    let (rho_low, _) = select_result(sample_out, SAMPLE_QUERY_RHO);
    let (rho_high, _) = select_result(sample_out, SAMPLE_QUERY_RHO + 1);
    let rho = median_from_pair(rho_low, rho_high);
    let kept_rho = if valid { rho } else { 0.0 };
    let kept_fraction = if valid { static_fraction } else { 0.0 };

    write_unchecked(readings, base + READING_RHO, kept_rho);
    write_unchecked(readings, base + READING_STATIC_FRACTION, kept_fraction);
    write_unchecked(readings, base + READING_ACCEPTED, accepted as f32);
}

/// The larger of two query counts.
const fn max_queries(first: u32, second: u32) -> usize {
    if first > second {
        first as usize
    } else {
        second as usize
    }
}

/// The wanted words of a finish with `immerkaer_queries` queries on `channels` channels.
pub(super) const fn wanted_words(immerkaer_queries: u32, channels: u32) -> usize {
    let sample_queries = sample_query_count(channels);
    max_queries(immerkaer_queries, sample_queries)
}
