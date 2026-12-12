#[cfg(any(
    feature = "core-noise",
    feature = "core-collab",
    feature = "core-misc",
    feature = "collab-fused-f32",
    feature = "collab-fused-f16"
))]
pub mod colour;
#[cfg(any(
    feature = "core-noise",
    feature = "core-collab",
    feature = "core-misc",
    feature = "collab-fused-f32",
    feature = "collab-fused-f16"
))]
pub mod colour_fit;
#[cfg(feature = "core-noise")]
pub mod grain_autocov;
#[cfg(feature = "core-noise")]
pub mod history;
#[cfg(feature = "core-noise")]
pub mod ring;
#[cfg(feature = "core-noise")]
pub mod sample;
#[cfg(feature = "core-noise")]
pub mod scene;
#[cfg(any(feature = "core-noise", feature = "core-motion"))]
pub mod select;
#[cfg(feature = "core-noise")]
pub mod spectrum;
#[cfg(feature = "core-noise")]
pub mod stats;
#[cfg(any(
    feature = "core-noise",
    feature = "core-collab",
    feature = "collab-fused-f32",
    feature = "collab-fused-f16"
))]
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
pub(crate) const COLOUR_MEAN_FIELDS: u32 = 3;

/// The Cb and Cr code of a neutral grey.
pub(crate) const CHROMA_CENTRE: f32 = 128.0;

/// The side of one temporal noise block, in pixels.
pub(crate) const NOISE_BLOCK: u32 = 16;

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
pub(crate) const DERIVED_SIGMA: u32 = 0;

/// The derived word of the weight scale.
pub(crate) const DERIVED_WEIGHT_SCALE: u32 = DERIVED_SIGMA + NOISE_CHANNELS;

/// The derived word of `h2`.
pub const DERIVED_H2_INV_NORM: u32 = DERIVED_WEIGHT_SCALE + 1;

/// The derived word of the pilot's `h2`.
pub const DERIVED_PILOT_H2_INV_NORM: u32 = DERIVED_H2_INV_NORM + 1;

/// The derived word of the main pass's noise offset.
pub const DERIVED_NOISE_OFFSET: u32 = DERIVED_PILOT_H2_INV_NORM + 1;

const _: () = assert!(DERIVED_H2_INV_NORM == 3, "the host reads h2 from derived word 3");
const _: () = assert!(
    DERIVED_PILOT_H2_INV_NORM == 4,
    "the host reads the pilot's h2 from derived word 4"
);
const _: () = assert!(
    DERIVED_NOISE_OFFSET == 5,
    "the host reads the noise offset from derived word 5"
);

/// The derived word holding the sigma scale the sigmas already include.
pub(crate) const DERIVED_SIGMA_SCALE: u32 = 8;

/// The lags a grain autocovariance holds on each axis, from 0 to 7.
pub(crate) const GRAIN_LAGS: u32 = 8;
