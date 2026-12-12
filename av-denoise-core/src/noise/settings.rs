use super::NOISE_CHANNELS;
use super::fold::STATE_WORDS;
use super::history::history_capacity;
use super::reading::{
    IMMERKAER_SPATIAL_TAGS,
    READING_WORDS,
    SPECTRUM_QUERIES,
    SPECTRUM_TAGS,
    immerkaer_queries,
    immerkaer_tags,
    sample_queries,
    sample_tags,
};
use super::select::histogram_len;
use super::spatial::{IMMERKAER_LANES, RESULTS_PER_SLOT, partials_len};
use super::spectrum::{SPECTRUM_CELL_WORDS, spectrum_cells};
use super::temporal::temporal_stats_blocks;
use crate::engine::BufferSize;
use crate::engine::align::StorageAlign;

/// The plane geometry one noise state measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoiseShape {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// Look-ahead slots, one stats region and one reading each.
    pub frames: u32,
    /// The temporal radius of the frame ring the readings feed, which sets how far past a window
    /// the history reaches.
    pub ring_radius: u32,
    /// Whether temporal statistics are measured, which needs a temporal radius of at least 1.
    pub temporal: bool,
    /// Whether a scene reading supplies the sigma, skipping legacy spatial and temporal stats.
    pub scene_driven: bool,
    pub align: StorageAlign,
}

/// The block value of channel 0's mean residual, after one sigma per channel.
pub(crate) const BLOCK_VALUE_MEAN0: u32 = NOISE_CHANNELS;
/// The block value of channel 0's mean lag-1 product.
pub(crate) const BLOCK_VALUE_MEAN_LAG: u32 = BLOCK_VALUE_MEAN0 + 1;
/// The block value of channel 0's residual variance.
pub(crate) const BLOCK_VALUE_VAR0: u32 = BLOCK_VALUE_MEAN_LAG + 1;
/// The block value of the pixel pair count.
pub(crate) const BLOCK_VALUE_PAIRS: u32 = BLOCK_VALUE_VAR0 + 1;
/// The `f32` values block derive keeps per block.
pub(crate) const BLOCK_FIELDS: u32 = BLOCK_VALUE_PAIRS + 1;
/// The sample batch's run of correlation lanes, after one run of sigma lanes per channel.
///
/// Each run holds one lane per block, and run `r` starts at lane `r * blocks`.
pub(crate) const SAMPLE_RUN_RHO: u32 = NOISE_CHANNELS;
/// The sample batch's run of channel 0's accepted flag lanes.
///
/// Channel `c`'s run is `c` past it.
pub(crate) const SAMPLE_RUN_ACCEPTED: u32 = SAMPLE_RUN_RHO + 1;
/// The block flag of a block channel 0 accepts as static noise.
#[cfg(test)]
pub(crate) const BLOCK_ACCEPTED: u32 = 2;
/// The bits each channel's block flags take.
#[cfg(test)]
const BLOCK_CHANNEL_FLAG_BITS: u32 = 2;

/// Channel `channel`'s copy of a channel 0 block flag.
#[cfg(test)]
pub(crate) const fn channel_flag(flag: u32, channel: u32) -> u32 {
    flag << (BLOCK_CHANNEL_FLAG_BITS * channel)
}

/// The sample batch's lanes per block.
pub(crate) const fn sample_lanes_per_block(channels: u32) -> u32 {
    SAMPLE_RUN_ACCEPTED + channels
}

/// What one slot's reading measures.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ReadingSettings {
    /// Whether a luma state reads the band rms of each frame's flattest cells.
    pub frame_spectrum: bool,
}

/// Immerkær cubes in a `width` by `height` frame.
pub(super) fn frame_cube_count(width: u32, height: u32) -> u32 {
    let lanes = partials_len(width, height) as u32;
    lanes / IMMERKAER_LANES
}

/// Temporal-stats blocks in one frame of `shape`.
pub(super) fn block_count(shape: NoiseShape) -> u32 {
    frame_block_count(shape.width, shape.height)
}

/// Temporal-stats blocks in a `width` by `height` frame.
pub(super) fn frame_block_count(width: u32, height: u32) -> u32 {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    blocks_x * blocks_y
}

/// The immerkaer batch's lanes for a `width` by `height` frame of `channels` channels.
///
/// There is one lane per cube for each channel plus, with `temporal` stats, two per block for each
/// active channel, its sigma and its texture.
pub(super) fn frame_immerkaer_lanes(width: u32, height: u32, channels: u32, temporal: bool) -> u32 {
    let cubes = frame_cube_count(width, height);
    let block_lanes = if temporal {
        2 * channels * frame_block_count(width, height)
    } else {
        0
    };

    NOISE_CHANNELS * cubes + block_lanes
}

/// The immerkaer batch's tags for `channels` channels, with or without `temporal` stats.
pub(super) fn frame_immerkaer_tags(channels: u32, temporal: bool) -> u32 {
    if temporal {
        immerkaer_tags(channels)
    } else {
        IMMERKAER_SPATIAL_TAGS
    }
}

/// The names one select batch's buffers are sized under.
struct BatchNames {
    keys: &'static str,
    tags: &'static str,
    histogram: &'static str,
}

const IMMERKAER_BATCH: BatchNames = BatchNames {
    keys: "noise immerkaer keys",
    tags: "noise immerkaer tags",
    histogram: "noise immerkaer histogram",
};

const SAMPLE_BATCH: BatchNames = BatchNames {
    keys: "noise sample keys",
    tags: "noise sample tags",
    histogram: "noise sample histogram",
};

const SPECTRUM_BATCH: BatchNames = BatchNames {
    keys: "noise spectrum keys",
    tags: "noise spectrum tags",
    histogram: "noise spectrum histogram",
};

const READINGS: &str = "noise readings";
const SPECTRUM_CELLS: &str = "noise spectrum cells";
const BLOCK_VALUES: &str = "noise block values";
const BLOCK_FLAGS: &str = "noise block flags";
const STREAM_STATE: &str = "noise stream state";
const HISTORY_RECORDS: &str = "noise history records";
const HISTORY_RESULTS: &str = "noise history results";

/// The element count of every reading and stream buffer a noise state for `shape` holds.
///
/// The spectrum buffers are counted on a luma state, which is the most any settings allocate.
pub(crate) fn reading_buffer_sizes(shape: NoiseShape) -> Vec<BufferSize> {
    let frames = u64::from(shape.frames);
    let block_total = block_count(shape);
    let blocks = u64::from(block_total);
    let mut buffers = Vec::new();

    let readings = frames.checked_mul(u64::from(READING_WORDS));
    buffers.push((READINGS, readings));

    if !shape.scene_driven {
        let immerkaer_lane_count =
            frame_immerkaer_lanes(shape.width, shape.height, shape.channels, shape.temporal);
        let immerkaer_len = u64::from(immerkaer_lane_count);
        let immerkaer_tags = frame_immerkaer_tags(shape.channels, shape.temporal);
        let immerkaer_queries = immerkaer_queries(shape.temporal, shape.channels).len() as u32;
        push_batch_sizes(
            &mut buffers,
            &IMMERKAER_BATCH,
            Some(immerkaer_len),
            immerkaer_tags,
            immerkaer_queries,
        );
    }

    if shape.temporal && !shape.scene_driven {
        let values = blocks.checked_mul(u64::from(BLOCK_FIELDS));
        buffers.push((BLOCK_VALUES, values));
        buffers.push((BLOCK_FLAGS, Some(blocks)));

        let sample_lanes = sample_lanes_per_block(shape.channels);
        let sample_len = blocks.checked_mul(u64::from(sample_lanes));
        let sample_tags = sample_tags(shape.channels);
        let sample_queries = sample_queries(shape.channels).len() as u32;
        push_batch_sizes(
            &mut buffers,
            &SAMPLE_BATCH,
            sample_len,
            sample_tags,
            sample_queries,
        );
    }

    if shape.channels == 1 {
        let lanes = spectrum_lanes(shape);
        let cell_words = u64::from(lanes) * u64::from(SPECTRUM_CELL_WORDS);
        buffers.push((SPECTRUM_CELLS, Some(cell_words)));

        let spectrum_len = u64::from(lanes);
        push_batch_sizes(
            &mut buffers,
            &SPECTRUM_BATCH,
            Some(spectrum_len),
            SPECTRUM_TAGS,
            SPECTRUM_QUERIES,
        );
    }

    let state_words = u64::from(STATE_WORDS);
    buffers.push((STREAM_STATE, Some(state_words)));

    let radius = shape.ring_radius;
    let history_slots = u64::from(history_capacity(radius));
    let history_records = history_slots.checked_mul(u64::from(READING_WORDS));
    let history_results = history_slots.checked_mul(RESULTS_PER_SLOT as u64);
    buffers.push((HISTORY_RECORDS, history_records));
    buffers.push((HISTORY_RESULTS, history_results));

    buffers
}

fn push_batch_sizes(
    buffers: &mut Vec<BufferSize>,
    names: &BatchNames,
    len: Option<u64>,
    tag_count: u32,
    query_count: u32,
) {
    let histogram = histogram_len(tag_count, query_count);
    let histogram_words = u64::from(histogram);

    buffers.push((names.keys, len));
    buffers.push((names.tags, len));
    buffers.push((names.histogram, Some(histogram_words)));
}

/// The spectrum batch's lanes, one per whole cell and at least one.
pub(super) fn spectrum_lanes(shape: NoiseShape) -> u32 {
    frame_spectrum_lanes(shape.width, shape.height)
}

/// The spectrum batch's lanes for a `width` by `height` frame, one per whole cell and at least one.
pub(super) fn frame_spectrum_lanes(width: u32, height: u32) -> u32 {
    let cells = spectrum_cells(width, height);
    u32::max(cells, 1)
}
