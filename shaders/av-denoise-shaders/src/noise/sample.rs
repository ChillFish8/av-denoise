use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::select::{
    SELECT_CUBE_THREADS,
    UNTAGGED,
    clear_batch_of,
    order_key,
    out_words,
    resolve_queries,
    select_result,
};
use super::{NOISE_BLOCK, READING_BANDS, READING_WORDS};
use crate::helpers::{clamp_fast, fmax, fsqrt, read_unchecked, sync_cube, unroll, write_unchecked};
use crate::sized::sized_entries;

/// The channels every reading keeps a slot for.
const NOISE_CHANNELS: u32 = 2;

/// Width of one Immerkær cube in pixels.
const IMMERKAER_BLOCK_X: u32 = 32;

/// Height of one Immerkær cube in pixels.
const IMMERKAER_BLOCK_Y: u32 = 8;

/// The Immerkær lanes in each partial, one per channel.
const IMMERKAER_LANES: u32 = NOISE_CHANNELS;

/// Threads in one block derive workgroup, one cube or block each.
const DERIVE_THREADS: u32 = 256;

/// The block value of channel 0's mean residual, after one sigma per channel.
const BLOCK_VALUE_MEAN0: u32 = NOISE_CHANNELS;

/// The block value of channel 0's mean lag-1 product.
const BLOCK_VALUE_MEAN_LAG: u32 = BLOCK_VALUE_MEAN0 + 1;

/// The block value of channel 0's residual variance.
const BLOCK_VALUE_VAR0: u32 = BLOCK_VALUE_MEAN_LAG + 1;

/// The block value of the pixel pair count.
const BLOCK_VALUE_PAIRS: u32 = BLOCK_VALUE_VAR0 + 1;

/// The values block derive keeps per block.
const BLOCK_FIELDS: u32 = BLOCK_VALUE_PAIRS + 1;

/// The sample batch's run of correlation lanes, after one run of sigma lanes per channel.
const SAMPLE_RUN_RHO: u32 = NOISE_CHANNELS;

/// The sample batch's run of channel 0's accepted flag lanes.
const SAMPLE_RUN_ACCEPTED: u32 = SAMPLE_RUN_RHO + 1;

/// The block flag of a block whose mean residual passes the static gate.
const BLOCK_CANDIDATE: u32 = 1;

/// The block flag of a block a channel accepts as static noise.
const BLOCK_ACCEPTED: u32 = 2;

/// The bits each channel's block flags take.
const BLOCK_CHANNEL_FLAG_BITS: u32 = 2;

/// The record lane of a block's moved flag past `2 * channels`.
const MOVED_LANE: u32 = 2;

/// The largest mean residual of a static block.
pub(crate) const STATIC_GATE: f32 = 1.5 / 255.0;

/// The smallest block sigma that counts as measurable noise.
const RHO_SIGMA_GATE: f32 = 0.3 / 255.0;

/// How far past the reference set's lower quartile a block sigma may sit.
const SIGMA_OUTLIER_FACTOR: f32 = 5.0;

/// The reading word of channel 0's Immerkær lower quartile.
const READING_IMMERKAER_LOW: u32 = 0;

/// The reading word of channel 0's sample flag.
const READING_SAMPLE_VALID_BASE: u32 = READING_IMMERKAER_LOW + NOISE_CHANNELS;

/// The reading word of channel 0's median sigma.
const READING_SIGMA: u32 = READING_SAMPLE_VALID_BASE + NOISE_CHANNELS;

/// The reading word of channel 0's lower quartile sigma.
const READING_SIGMA_LOW: u32 = READING_SIGMA + NOISE_CHANNELS;

/// The reading word of the median correlation.
const READING_RHO: u32 = READING_SIGMA_LOW + NOISE_CHANNELS;

/// The reading word of the static fraction.
const READING_STATIC_FRACTION: u32 = READING_RHO + 1;

/// The reading word of the accepted block count.
const READING_ACCEPTED: u32 = READING_STATIC_FRACTION + 1;

/// The immerkaer batch's queries per channel, its quartile pair.
const IMMERKAER_CHANNEL_QUERIES: u32 = 2;

/// The sample batch's queries per channel, its median pair then its quartile pair.
const SAMPLE_CHANNEL_QUERIES: u32 = 4;

/// The immerkaer batch tags each channel's block sets take.
const BLOCK_SET_TAGS: u32 = 2;

/// The immerkaer batch tag of channel 0's reference set.
const TAG_REFERENCE_BASE: u32 = NOISE_CHANNELS;

/// The immerkaer batch tag of channel 0's excluded set.
const TAG_EXCLUDED_BASE: u32 = TAG_REFERENCE_BASE + 1;

/// The immerkaer batch's tags without temporal stats, one per channel.
const IMMERKAER_SPATIAL_TAGS: u32 = NOISE_CHANNELS;

/// The immerkaer batch's queries each channel's block sets take.
const BLOCK_SET_QUERIES: u32 = 5;

/// The query of channel 0's reference lower quartile floor, then its ceiling, first and last.
const IMMERKAER_QUERY_REFERENCE_BASE: u32 = NOISE_CHANNELS * IMMERKAER_CHANNEL_QUERIES;

/// The query whose count is channel 0's excluded candidates.
const IMMERKAER_QUERY_EXCLUDED_BASE: u32 = IMMERKAER_QUERY_REFERENCE_BASE + 4;

/// The sample batch tag of an accepted block's correlation.
const TAG_RHO: u32 = NOISE_CHANNELS;

/// The sample batch tag of channel 0's accepted blocks.
const TAG_ACCEPTED: u32 = TAG_RHO + 1;

/// The query of the correlation's lower median, then its upper median.
const SAMPLE_QUERY_RHO: u32 = NOISE_CHANNELS * SAMPLE_CHANNEL_QUERIES;

/// The query whose count is channel 0's accepted blocks.
const SAMPLE_QUERY_ACCEPTED: u32 = SAMPLE_QUERY_RHO + 2;

/// The radix pass whose digit every resolve here reads, the last.
const LAST_ROW_PASS: u32 = 2;

const _: () = assert!(
    READING_ACCEPTED + 1 == READING_BANDS,
    "the band words follow the accepted count"
);

/// Channel `channel`'s copy of a channel 0 block flag.
const fn channel_flag(flag: u32, channel: u32) -> u32 {
    flag << (BLOCK_CHANNEL_FLAG_BITS * channel)
}

/// The words of one block's stats record.
pub(crate) const fn record_len(channels: u32) -> u32 {
    3 * channels + MOVED_LANE
}

/// The record lane of channel `channel`'s texture.
const fn texture_lane(channels: u32, channel: u32) -> u32 {
    if channel == 0 {
        2 * channels + 1
    } else {
        2 * channels + MOVED_LANE + channel
    }
}

/// The immerkaer batch tag of channel 0's moved texture set.
const fn tag_moved_texture(channels: u32) -> u32 {
    TAG_REFERENCE_BASE + BLOCK_SET_TAGS * channels
}

/// The immerkaer batch's tags with temporal stats.
const fn immerkaer_tags(channels: u32) -> u32 {
    tag_moved_texture(channels) + channels
}

/// The query of channel 0's moved texture threshold.
const fn immerkaer_query_texture(channels: u32) -> u32 {
    IMMERKAER_QUERY_REFERENCE_BASE + BLOCK_SET_QUERIES * channels
}

/// The immerkaer batch's queries with temporal stats.
const fn immerkaer_query_count(channels: u32) -> u32 {
    immerkaer_query_texture(channels) + channels
}

/// The sample batch's tags.
const fn sample_tags(channels: u32) -> u32 {
    TAG_ACCEPTED + channels
}

/// The sample batch's queries.
const fn sample_query_count(channels: u32) -> u32 {
    SAMPLE_QUERY_ACCEPTED + channels
}

/// The mean residual, its variance and the sigma of `pixels` residuals from their two sums.
///
/// The sigma halves the variance, since a residual of two frames carries the noise of both.
/// `sqrt_2` is the square root of two from the host, so the divide stays a divide.
#[inline(always)]
pub(crate) fn residual_sigma(sum_d: f32, sum_d2: f32, pixels: f32, sqrt_2: f32) -> (f32, f32, f32) {
    let mean = sum_d / pixels;
    let mean_square = sum_d2 / pixels;
    let variance = fmax(mean_square - mean * mean, 0.0);
    let sigma = fsqrt(variance) / sqrt_2;

    (mean, variance, sigma)
}

/// The lower quartile from its floor and ceiling elements in a set of `count`.
#[inline(always)]
fn quartile_from_pair(low: f32, high: f32, count: u32) -> f32 {
    let last = count.max(1) - 1;
    let fraction = (last % 4) as f32 * 0.25;

    low + fraction * (high - low)
}

/// The median from its two middle elements.
#[inline(always)]
fn median_from_pair(low: f32, high: f32) -> f32 {
    (low + high) * 0.5
}

/// Push constants for [noise_block_derive].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlockDeriveParams {
    /// The scale that turns a cube's mean abs response into a sigma.
    pub immerkaer_scale: f32,
}

/// Writes each Immerkær cube's sigmas and, with `temporal`, each block's gate, values and lanes.
///
/// Thread `i` writes cube `i`'s channel lanes at `c * cubes + i`, each tagged with its channel, or
/// `UNTAGGED` past the active channels or for a cube with no interior. With `temporal`, it also
/// derives block `i`'s per-channel sigma and channel 0's mean residual, lag-1 mean, variance and pair
/// count. A channel holds the block a candidate when its mean residual passes the static gate. A
/// candidate above the measurable-noise gate joins the channel's reference set and one at or below
/// it the channel's excluded set. A moved candidate above the gate joins the channel's moved texture
/// set. Without `temporal`, `records`, `block_values`, `block_flags` and the sample batch are never
/// touched.
///
/// The grid then clears the histogram and state of the immerkaer batch and, with `temporal`, of the
/// sample batch. The dispatch must hold one thread per cube or block, whichever is more.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn noise_block_derive(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &BlockDeriveParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(spec_constant(id = 3))] temporal_flag: u32,
    #[spirv(spec_constant(id = 4))] sqrt_2_bits: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] records: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] block_values: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] block_flags: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] keys: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] tags: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] immerkaer_histogram: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] immerkaer_state: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] sample_histogram: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 9)] sample_state: &mut [u32],
) {
    let temporal = temporal_flag != 0;
    let sqrt_2 = f32::from_bits(sqrt_2_bits);

    let cubes_x = width.div_ceil(IMMERKAER_BLOCK_X);
    let cubes = cubes_x * height.div_ceil(IMMERKAER_BLOCK_Y);
    let blocks_x = width.div_ceil(NOISE_BLOCK);
    let blocks = blocks_x * height.div_ceil(NOISE_BLOCK);
    let block_threads = if temporal { blocks } else { 0 };
    let workgroups = cubes.max(block_threads).div_ceil(DERIVE_THREADS);

    let index = global_id.x;

    // Every thread reads its cube's partials from a clamped index, so the descriptor loads first.
    let cube = index.min(cubes - 1);
    let sum_0 = read_unchecked(partials, cube * IMMERKAER_LANES);
    let sum_1 = read_unchecked(partials, cube * IMMERKAER_LANES + 1);

    // The geometry comes before the index checks, so a driver does not fold a lone cube's or block's
    // divisors into constants, which round differently from a run-time reciprocal. Threads past the
    // last cube or block wrap here, but only threads under `cubes` or `blocks` use the results.
    let cube_x = index % cubes_x;
    let cube_y = index / cubes_x;
    let tile_x0 = cube_x * IMMERKAER_BLOCK_X;
    let tile_y0 = cube_y * IMMERKAER_BLOCK_Y;
    let tile_x1 = (tile_x0 + IMMERKAER_BLOCK_X).min(width);
    let tile_y1 = (tile_y0 + IMMERKAER_BLOCK_Y).min(height);
    let overlap_x0 = tile_x0.max(1);
    let overlap_y0 = tile_y0.max(1);
    let overlap_x1 = tile_x1.min(width - 1);
    let overlap_y1 = tile_y1.min(height - 1);

    let interior = (overlap_x1 > overlap_x0) & (overlap_y1 > overlap_y0);
    let span_x = if interior { overlap_x1 - overlap_x0 } else { 1 };
    let span_y = if interior { overlap_y1 - overlap_y0 } else { 1 };
    let area = (span_x * span_y) as f32;
    let divisor = 6.0 * area;

    let block_x = index % blocks_x;
    let block_y = index / blocks_x;
    let block_width = NOISE_BLOCK.min(width - block_x * NOISE_BLOCK);
    let block_height = NOISE_BLOCK.min(height - block_y * NOISE_BLOCK);
    let pixels = (block_width * block_height) as f32;
    let pairs = (block_height * (block_width - 1)) as f32;

    if index < cubes {
        let sums = [sum_0, sum_1];

        unroll!(CHANNEL in 0..2 => {
            let sigma = params.immerkaer_scale * sums[CHANNEL as usize] / divisor;
            let active = interior & (CHANNEL < channels);
            let lane = CHANNEL * cubes + index;
            let tag = if active { CHANNEL } else { UNTAGGED };
            let key = order_key(sigma);

            write_unchecked(keys, lane, key);
            write_unchecked(tags, lane, tag);
        });
    }

    if temporal & (index < blocks) {
        derive_block(
            BlockSite {
                index,
                pixels,
                pairs,
                block_lanes: NOISE_CHANNELS * cubes,
                blocks,
                channels,
            },
            sqrt_2,
            records,
            block_values,
            block_flags,
            keys,
            tags,
        );
    }

    let stride = workgroups * DERIVE_THREADS;
    let immerkaer_tag_count = if temporal {
        immerkaer_tags(channels)
    } else {
        IMMERKAER_SPATIAL_TAGS
    };
    let immerkaer_queries = if temporal {
        immerkaer_query_count(channels)
    } else {
        IMMERKAER_QUERY_REFERENCE_BASE
    };

    clear_batch_of(
        immerkaer_histogram,
        immerkaer_state,
        index,
        stride,
        immerkaer_tag_count,
        immerkaer_queries,
    );

    if temporal {
        let sample_tag_count = sample_tags(channels);
        let sample_queries = sample_query_count(channels);
        clear_batch_of(
            sample_histogram,
            sample_state,
            index,
            stride,
            sample_tag_count,
            sample_queries,
        );
    }
}

/// Where one block derive thread writes its block.
#[derive(Copy, Clone)]
struct BlockSite {
    /// The block, also the thread.
    index: u32,
    /// The pixels in the block.
    pixels: f32,
    /// The horizontal neighbour pairs in the block.
    pairs: f32,
    /// The immerkaer lane where the block lanes start, after every cube lane.
    block_lanes: u32,
    /// The blocks in the frame.
    blocks: u32,
    /// The active channels, one or two.
    channels: u32,
}

/// Derives block `site.index`'s values, flags and immerkaer lanes from its record.
#[inline(always)]
fn derive_block(
    site: BlockSite,
    sqrt_2: f32,
    records: &[f32],
    block_values: &mut [f32],
    block_flags: &mut [u32],
    keys: &mut [u32],
    tags: &mut [u32],
) {
    let index = site.index;
    let channels = site.channels;
    let blocks = site.blocks;
    let pixels = site.pixels;
    let pairs = site.pairs;

    let base = index * record_len(channels);
    let value_base = index * BLOCK_FIELDS;
    let moved_flag = read_unchecked(records, base + 2 * channels + MOVED_LANE);
    let moved = moved_flag != 0.0;

    let mut mean0 = 0.0_f32;
    let mut var0 = 0.0_f32;
    let mut flags = 0_u32;

    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < channels {
            let sum_d = read_unchecked(records, base + CHANNEL);
            let sum_d2 = read_unchecked(records, base + channels + CHANNEL);
            let (mean, variance, sigma) = residual_sigma(sum_d, sum_d2, pixels, sqrt_2);

            let candidate = mean.abs() < STATIC_GATE;
            let measurable = sigma > RHO_SIGMA_GATE;
            let reference_tag = TAG_REFERENCE_BASE + BLOCK_SET_TAGS * CHANNEL;
            let excluded_tag = TAG_EXCLUDED_BASE + BLOCK_SET_TAGS * CHANNEL;
            let set_tag = if measurable { reference_tag } else { excluded_tag };
            let lane = site.block_lanes + CHANNEL * blocks + index;
            let sigma_key = order_key(sigma);
            let sigma_tag = if candidate { set_tag } else { UNTAGGED };
            let candidate_flag = channel_flag(BLOCK_CANDIDATE, CHANNEL);

            write_unchecked(block_values, value_base + CHANNEL, sigma);
            write_unchecked(keys, lane, sigma_key);
            write_unchecked(tags, lane, sigma_tag);
            flags |= if candidate { candidate_flag } else { 0 };

            let texture_offset = texture_lane(channels, CHANNEL);
            let texture = read_unchecked(records, base + texture_offset);
            let texture_joins = candidate & measurable & moved;
            let texture_tag = tag_moved_texture(channels) + CHANNEL;
            let texture_slot = site.block_lanes + (channels + CHANNEL) * blocks + index;
            let texture_key = order_key(texture);
            let texture_lane_tag = if texture_joins { texture_tag } else { UNTAGGED };

            write_unchecked(keys, texture_slot, texture_key);
            write_unchecked(tags, texture_slot, texture_lane_tag);

            if CHANNEL == 0 {
                mean0 = mean;
                var0 = variance;
            }
        } else {
            write_unchecked(block_values, value_base + CHANNEL, 0.0);
        }
    });

    let has_pairs = pairs > 0.0;
    let pair_divisor = if has_pairs { pairs } else { 1.0 };
    let lag_sum = read_unchecked(records, base + 2 * channels);
    let lag_mean = lag_sum / pair_divisor;
    let mean_lag = if has_pairs { lag_mean } else { 0.0 };

    write_unchecked(block_values, value_base + BLOCK_VALUE_MEAN0, mean0);
    write_unchecked(block_values, value_base + BLOCK_VALUE_MEAN_LAG, mean_lag);
    write_unchecked(block_values, value_base + BLOCK_VALUE_VAR0, var0);
    write_unchecked(block_values, value_base + BLOCK_VALUE_PAIRS, pairs);
    write_unchecked(block_flags, index, flags);
}

/// Whether channel `CHANNEL` accepts a block of `sigma` and `flags`, from the resolved immerkaer
/// batch.
///
/// The ceiling is the lower quartile of the channel's reference set times [SIGMA_OUTLIER_FACTOR],
/// or 0 for an empty reference. When the channel excluded candidates and its reference has no
/// spread, the ceiling is not trusted and the channel accepts no block. Otherwise it accepts its
/// candidates under the ceiling and above the measurable-noise gate.
#[inline(always)]
fn channel_accepts<const CHANNEL: u32, const OUT: usize>(out: &[u32; OUT], flags: u32, sigma: f32) -> bool {
    let first = IMMERKAER_QUERY_REFERENCE_BASE + BLOCK_SET_QUERIES * CHANNEL;
    let (quartile_low, reference_count) = select_result(out, first);
    let (quartile_high, _) = select_result(out, first + 1);
    let (lowest, _) = select_result(out, first + 2);
    let (highest, _) = select_result(out, first + 3);
    let excluded = IMMERKAER_QUERY_EXCLUDED_BASE + BLOCK_SET_QUERIES * CHANNEL;
    let (_, excluded_count) = select_result(out, excluded);

    let quartile = quartile_from_pair(quartile_low, quartile_high, reference_count);
    let has_reference = reference_count > 0;
    let ceiling = if has_reference {
        quartile * SIGMA_OUTLIER_FACTOR
    } else {
        0.0
    };
    let has_spread = has_reference & (highest > lowest);
    let trusted = (excluded_count == 0) | has_spread;

    let candidate_flag = channel_flag(BLOCK_CANDIDATE, CHANNEL);
    let candidate = (flags & candidate_flag) != 0;
    let under_ceiling = sigma <= ceiling;
    let measurable = sigma > RHO_SIGMA_GATE;

    trusted & candidate & under_ceiling & measurable
}

/// Accepts each channel's candidate blocks under its outlier ceiling and writes every lane of the
/// sample batch.
///
/// Each workgroup resolves every active channel's reference set, excluded count and moved texture
/// threshold from the immerkaer batch. Thread `b` then writes block `b`'s lanes. Each active channel
/// accepts the block by [channel_accepts], which sets the channel's accepted flag and joins the block
/// to the channel's accepted set. The block's sigma joins the channel's set unless the block moved
/// with the channel's texture above the channel's threshold. An empty texture set sets no threshold.
///
/// Channel 0's acceptance is the block's acceptance. Its clamped correlation joins the correlation
/// set when channel 0 accepts it and it has pixel pairs. Every other lane is `UNTAGGED`. Threads past
/// the last block join the resolution and skip their writes.
///
/// The last digit never reads `queries` or `tag_ranges`, so they come last and the compiled entries
/// bind only the first seven buffers.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
fn noise_block_accept<
    const CHANNELS: u32,
    const TAGS: u32,
    const QUERIES: u32,
    const RESOLVED: usize,
    const OUT: usize,
>(
    workgroup_id: UVec3,
    thread_id: u32,
    width: u32,
    height: u32,
    records: &[f32],
    block_values: &[f32],
    block_flags: &mut [u32],
    histogram: &[i32],
    state: &[u32],
    keys: &mut [u32],
    tags: &mut [u32],
    queries: &[u32],
    tag_ranges: &[u32],
    wanted: &mut [u32; RESOLVED],
    out: &mut [u32; OUT],
    sums: &mut [u32; SELECT_CUBE_THREADS as usize],
) {
    const {
        assert!(
            TAGS == immerkaer_tags(CHANNELS),
            "the temporal immerkaer batch's tags"
        );
        assert!(
            QUERIES == immerkaer_query_count(CHANNELS),
            "the temporal immerkaer batch's queries"
        );
        assert!(
            RESOLVED == (QUERIES - IMMERKAER_QUERY_REFERENCE_BASE) as usize,
            "every block set and texture query is resolved"
        );
    };

    let blocks_x = width.div_ceil(NOISE_BLOCK);
    let blocks = blocks_x * height.div_ceil(NOISE_BLOCK);
    let record_words = record_len(CHANNELS);
    let moved_offset = 2 * CHANNELS + MOVED_LANE;
    let resolved = RESOLVED as u32;

    if thread_id < resolved {
        write_unchecked(wanted, thread_id, IMMERKAER_QUERY_REFERENCE_BASE + thread_id);
    }

    sync_cube();

    resolve_queries::<{ SELECT_CUBE_THREADS as usize }, TAGS, QUERIES, RESOLVED, OUT>(
        thread_id,
        histogram,
        0,
        state,
        queries,
        tag_ranges,
        wanted,
        resolved,
        LAST_ROW_PASS,
        out,
        sums,
    );

    let index = workgroup_id.x * SELECT_CUBE_THREADS + thread_id;
    if index >= blocks {
        return;
    }

    let base = index * record_words;
    let value_base = index * BLOCK_FIELDS;
    let flags = read_unchecked(block_flags, index);
    let moved_flag = read_unchecked(records, base + moved_offset);
    let moved = moved_flag != 0.0;

    let mut accepted = false;
    let mut accepted_flags = 0_u32;

    unroll!(CHANNEL in 0..2 => {
        let sigma = read_unchecked(block_values, value_base + CHANNEL);
        let lane = CHANNEL * blocks + index;
        let key = order_key(sigma);

        write_unchecked(keys, lane, key);

        if CHANNEL < CHANNELS {
            let channel_accepted = channel_accepts::<CHANNEL, OUT>(out, flags, sigma);

            let texture_query = immerkaer_query_texture(CHANNELS) + CHANNEL;
            let (threshold, moved_count) = select_result(out, texture_query);
            let texture_offset = texture_lane(CHANNELS, CHANNEL);
            let texture = read_unchecked(records, base + texture_offset);
            let textured = (moved_count > 0) & (texture > threshold);
            let moved_textured = moved & textured;

            let sigma_kept = channel_accepted & !moved_textured;
            let accepted_tag = TAG_ACCEPTED + CHANNEL;
            let accepted_lane = (SAMPLE_RUN_ACCEPTED + CHANNEL) * blocks + index;
            let accepted_flag = channel_flag(BLOCK_ACCEPTED, CHANNEL);
            let sigma_tag = if sigma_kept { CHANNEL } else { UNTAGGED };
            let accepted_lane_tag = if channel_accepted { accepted_tag } else { UNTAGGED };

            write_unchecked(tags, lane, sigma_tag);
            write_unchecked(keys, accepted_lane, 0);
            write_unchecked(tags, accepted_lane, accepted_lane_tag);
            accepted_flags |= if channel_accepted { accepted_flag } else { 0 };

            if CHANNEL == 0 {
                accepted = channel_accepted;
            }
        } else {
            write_unchecked(tags, lane, UNTAGGED);
        }
    });

    write_unchecked(block_flags, index, flags | accepted_flags);

    let mean0 = read_unchecked(block_values, value_base + BLOCK_VALUE_MEAN0);
    let mean_lag = read_unchecked(block_values, value_base + BLOCK_VALUE_MEAN_LAG);
    let var0 = read_unchecked(block_values, value_base + BLOCK_VALUE_VAR0);
    let pairs = read_unchecked(block_values, value_base + BLOCK_VALUE_PAIRS);
    let has_rho = accepted & (pairs > 0.0);
    let variance = if has_rho { var0 } else { 1.0 };
    let rho = (mean_lag - mean0 * mean0) / variance;
    let clamped_rho = clamp_fast(rho, 0.0, 1.0);
    let rho_lane = SAMPLE_RUN_RHO * blocks + index;
    let rho_key = order_key(clamped_rho);
    let rho_tag = if has_rho { TAG_RHO } else { UNTAGGED };

    write_unchecked(keys, rho_lane, rho_key);
    write_unchecked(tags, rho_lane, rho_tag);
}

/// Emits one `noise_block_accept` entry per channel count, with its shared arrays sized for the
/// temporal immerkaer batch.
macro_rules! accept_entries {
    ($(($suffix:ident, $channels:literal)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                noise_block_accept(
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_index)] thread_id: u32,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] records: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] block_values: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] block_flags: &mut [u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] histogram: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] state: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] keys: &mut [u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] tags: &mut [u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] queries: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] tag_ranges: &[u32],
                    #[spirv(workgroup)] wanted: &mut [u32; resolved_words($channels)],
                    #[spirv(workgroup)] out: &mut [u32; out_words(immerkaer_query_count($channels))],
                    #[spirv(workgroup)] sums: &mut [u32; SELECT_CUBE_THREADS as usize],
                ),
                [(
                    $suffix,
                    256,
                    $channels,
                    { immerkaer_tags($channels) },
                    { immerkaer_query_count($channels) },
                    { resolved_words($channels) },
                    { out_words(immerkaer_query_count($channels)) }
                )],
            );
        )*
    };
}

/// The shared words of the queries block accept resolves for `channels` channels.
const fn resolved_words(channels: u32) -> usize {
    let queries = immerkaer_query_count(channels);
    (queries - IMMERKAER_QUERY_REFERENCE_BASE) as usize
}

accept_entries!((c1, 1), (c2, 2));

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
fn noise_sample_finish<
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
const fn wanted_words(immerkaer_queries: u32, channels: u32) -> usize {
    let sample_queries = sample_query_count(channels);
    max_queries(immerkaer_queries, sample_queries)
}

/// Emits one `noise_sample_finish` entry per `(suffix, threads, channels, temporal, immerkaer tags,
/// immerkaer queries)` row, with its shared arrays sized from the row.
macro_rules! finish_entries {
    ($((
        $suffix:ident,
        $threads:literal,
        $channels:literal,
        $temporal:literal,
        $tags:expr,
        $queries:expr
    )),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a push constant or a shared array"
                )]
                noise_sample_finish(
                    #[spirv(local_invocation_index)] thread_id: u32,
                    #[spirv(push_constant)] params: &SampleFinishParams,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] immerkaer_histogram: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] immerkaer_state: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] readings: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sample_histogram: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sample_state: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] immerkaer_queries: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] immerkaer_tag_ranges: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] sample_queries: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] sample_tag_ranges: &[u32],
                    #[spirv(workgroup)] wanted: &mut [u32; wanted_words($queries, $channels)],
                    #[spirv(workgroup)] immerkaer_out: &mut [u32; out_words($queries)],
                    #[spirv(workgroup)] sample_out: &mut [u32; out_words(sample_query_count($channels))],
                    #[spirv(workgroup)] sums: &mut [u32; $threads],
                ),
                [(
                    $suffix,
                    $threads,
                    $channels,
                    $temporal,
                    $threads,
                    { $tags },
                    { $queries },
                    { sample_tags($channels) },
                    { sample_query_count($channels) },
                    { wanted_words($queries, $channels) },
                    { out_words($queries) },
                    { out_words(sample_query_count($channels)) }
                )],
            );
        )*
    };
}

finish_entries!(
    (
        c1_t0_256,
        256,
        1,
        false,
        IMMERKAER_SPATIAL_TAGS,
        IMMERKAER_QUERY_REFERENCE_BASE
    ),
    (
        c1_t0_1024,
        1024,
        1,
        false,
        IMMERKAER_SPATIAL_TAGS,
        IMMERKAER_QUERY_REFERENCE_BASE
    ),
    (
        c2_t0_256,
        256,
        2,
        false,
        IMMERKAER_SPATIAL_TAGS,
        IMMERKAER_QUERY_REFERENCE_BASE
    ),
    (
        c2_t0_1024,
        1024,
        2,
        false,
        IMMERKAER_SPATIAL_TAGS,
        IMMERKAER_QUERY_REFERENCE_BASE
    ),
    (
        c1_t1_256,
        256,
        1,
        true,
        immerkaer_tags(1),
        immerkaer_query_count(1)
    ),
    (
        c1_t1_1024,
        1024,
        1,
        true,
        immerkaer_tags(1),
        immerkaer_query_count(1)
    ),
    (
        c2_t1_256,
        256,
        2,
        true,
        immerkaer_tags(2),
        immerkaer_query_count(2)
    ),
    (
        c2_t1_1024,
        1024,
        2,
        true,
        immerkaer_tags(2),
        immerkaer_query_count(2)
    ),
);
