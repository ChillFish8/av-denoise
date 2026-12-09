pub mod colour;
pub mod colour_fit;
pub mod grain_autocov;
pub mod history;
pub mod ring;
pub mod sample;
pub mod scene;
pub mod select;
pub mod spectrum;
pub mod stats;
pub mod window;

/// The pair stats word that is non-zero for a frame pair across a scene cut.
pub const STATS_CUT: u32 = 4;

/// The side of one grain cell, in pixels.
pub const CELL_SIZE: u32 = 8;

/// The offset of a temporal stats record's moved flag past `2 * channels`.
const MOVED_LANE: u32 = 2;

/// The radix pass whose digit the reading resolves read, the last.
const LAST_ROW_PASS: u32 = 2;

/// The means each block of a colour grid holds, luma then Cb then Cr.
const COLOUR_MEAN_FIELDS: u32 = 3;

/// The Cb and Cr code of a neutral grey.
const CHROMA_CENTRE: f32 = 128.0;

/// The side of one temporal noise block, in pixels.
const NOISE_BLOCK: u32 = 16;

/// The values of one Immerkær results row, one per channel.
const RESULTS_PER_SLOT: u32 = 2;

/// The channels every reading keeps a slot for.
const NOISE_CHANNELS: u32 = 2;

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

/// The diagonal DCT bands of an 8x8 cell a reading holds, `u + v` from 1 to 14.
const SPECTRUM_BANDS: u32 = 14;

/// The first band rms word of a reading.
const READING_BANDS: u32 = READING_ACCEPTED + 1;

/// The reading word holding the AC energy cut of the flattest quarter of the luma cells.
const READING_FLAT_CUT: u32 = READING_BANDS + SPECTRUM_BANDS;

/// The `f32` words of one reading.
const READING_WORDS: u32 = READING_FLAT_CUT + 1;

/// The derived word holding the luma sigma.
const DERIVED_SIGMA: u32 = 0;

/// The derived word holding the sigma scale the sigmas already include.
const DERIVED_SIGMA_SCALE: u32 = 8;

/// The lags a grain autocovariance holds on each axis, from 0 to 7.
const GRAIN_LAGS: u32 = 8;
