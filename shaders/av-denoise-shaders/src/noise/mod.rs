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

/// The pair stats word that is non-zero for a frame pair across a scene cut.
pub const STATS_CUT: u32 = 4;

/// The side of one grain cell, in pixels.
pub const CELL_SIZE: u32 = 8;

/// The side of one temporal noise block, in pixels.
const NOISE_BLOCK: u32 = 16;

/// The values of one Immerkær results row, one per channel.
const RESULTS_PER_SLOT: u32 = 2;

/// The diagonal DCT bands of an 8x8 cell a reading holds, `u + v` from 1 to 14.
const SPECTRUM_BANDS: u32 = 14;

/// The first band rms word of a reading.
const READING_BANDS: u32 = 11;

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
