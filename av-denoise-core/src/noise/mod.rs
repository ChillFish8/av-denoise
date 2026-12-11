pub(crate) mod colour;
pub(crate) mod constants;
mod correlation;
mod derived;
mod estimator;
mod fold;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gpu;
mod grain_autocov;
mod history;
mod reading;
pub(crate) mod scene;
pub(crate) mod select;
#[cfg(test)]
mod snapshot;
mod spatial;
mod state;
#[cfg(test)]
mod stats;
mod temporal;
#[cfg(test)]
pub(crate) mod tests;

pub(crate) use self::correlation::spatial_offset_index;
#[cfg(test)]
pub(crate) use self::correlation::spatial_offset_lut_len;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::correlation::{build_spatial_offset_lut, correlation_factor, spatial_offset_factor};
pub use self::derived::DerivedValues;
pub(crate) use self::derived::{
    DERIVED_H2_INV_NORM,
    DERIVED_NOISE_OFFSET,
    DERIVED_PILOT_H2_INV_NORM,
    DERIVED_WORDS,
    DerivedCoefficients,
    NoiseConsumer,
};
#[cfg(test)]
pub(crate) use self::derived::{DERIVED_SIGMA, DERIVED_SIGMA_SCALE, SPECTRUM_FACTORS};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::estimator::SIGMA_FLOOR;
pub(crate) use self::fold::{FoldSettings, NoiseSettings};
pub(crate) use self::grain_autocov::{GRAIN_AUTOCOV_WORDS, GRAIN_LAGS, grain_lag_weights};
pub(crate) use self::history::{NOISE_WINDOW_LEN, NOISE_WINDOW_RADIUS, WindowBounds, history_capacity};
#[cfg(feature = "avds")]
pub(crate) use self::reading::{
    READING_ACCEPTED,
    READING_IMMERKAER_LOW,
    READING_RHO,
    READING_SAMPLE_VALID_BASE,
    READING_STATIC_FRACTION,
};
pub(crate) use self::reading::{
    READING_AVDS_WORDS,
    READING_SIGMA,
    READING_SIGMA_LOW,
    READING_WORDS,
    TAG_ACCEPTED,
    TAG_RHO,
    sample_queries,
    sample_tags,
};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::snapshot::NoiseSnapshot;
pub(crate) use self::spatial::IMMERKAER_LANES;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::spatial::{partials_len, sigma_from_abs_sum};
pub(crate) use self::state::{
    NoiseShape,
    ReadingSettings,
    SAMPLE_RUN_ACCEPTED,
    SAMPLE_RUN_RHO,
    reading_buffer_sizes,
    sample_lanes_per_block,
};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::temporal::aggregate_temporal_noise_stats;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::temporal::temporal_stats_slot_len;
#[cfg(test)]
pub(crate) use self::temporal::{BLOCK_MOVED_LANE, BLOCK_TEXTURE_LANE};
pub(crate) use self::temporal::{TEMPORAL_NOISE_BLOCK, temporal_stats_blocks, temporal_stats_record_len};

/// The most channels a noise reading holds, which sizes every per-channel slot.
pub(crate) const NOISE_CHANNELS: u32 = 2;
/// The 1D workgroup size for noise reduction and history kernels.
pub(crate) const NOISE_BLOCK_1D: u32 = 256;
/// The horizontal size of one Immerkær partial workgroup.
pub(crate) const IMMERKAER_BLOCK_X: u32 = 32;
/// The vertical size of one Immerkær partial workgroup.
pub(crate) const IMMERKAER_BLOCK_Y: u32 = 8;
