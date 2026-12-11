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
pub(crate) mod kernels;
mod reading;
pub(crate) mod scene;
pub(crate) mod select;
mod slot;
#[cfg(test)]
mod snapshot;
mod spatial;
mod state;
#[cfg(test)]
mod stats;
mod temporal;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::correlation::{build_spatial_offset_lut, correlation_factor, spatial_offset_factor};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::correlation::{spatial_offset_index, spatial_offset_lut_len};
pub use self::derived::DerivedValues;
#[cfg(test)]
pub(crate) use self::derived::SPECTRUM_FACTORS;
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::derived::{
    DERIVED_FLAT_CUT,
    DERIVED_H2_INV_NORM,
    DERIVED_NOISE_OFFSET,
    DERIVED_PILOT_H2_INV_NORM,
    DERIVED_SIGMA,
    DERIVED_SIGMA_SCALE,
    DERIVED_SPECTRUM,
    DERIVED_WEIGHT_SCALE,
    DERIVED_WORDS,
    DerivedCoefficients,
    NoiseConsumer,
};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::estimator::SIGMA_FLOOR;
pub(crate) use self::fold::{FoldSettings, NoiseSettings};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::grain_autocov::{
    GRAIN_AUTOCOV_WORDS,
    GRAIN_LAGS,
    grain_lag_weights,
    launch_grain_autocov,
};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::history::{
    NOISE_WINDOW_LEN,
    NOISE_WINDOW_RADIUS,
    ReadingHistory,
    WindowBounds,
    history_capacity,
};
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
#[expect(unused_imports, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) use self::spatial::{NoiseCtx, run_noise_estimate};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::spatial::{partials_len, sigma_from_abs_sum};
#[expect(unused_imports, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) use self::state::NoiseState;
pub(crate) use self::state::{
    NoiseShape,
    ReadingSettings,
    SAMPLE_RUN_ACCEPTED,
    SAMPLE_RUN_RHO,
    reading_buffer_sizes,
    sample_lanes_per_block,
};
#[expect(unused_imports, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) use self::temporal::StatsMotion;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::temporal::temporal_stats_slot_len;
pub(crate) use self::temporal::{
    BLOCK_MOVED_LANE,
    BLOCK_TEXTURE_LANE,
    COMPENSATION_GAIN_MAX,
    TEMPORAL_NOISE_BLOCK,
    temporal_stats_blocks,
    temporal_stats_record_len,
};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
#[expect(unused_imports, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) use self::temporal::{StillField, temporal_stats_buf_bytes};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
#[expect(unused_imports, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) use self::temporal::{TemporalStatsCtx, aggregate_temporal_noise_stats, run_temporal_noise_stats};

/// The most channels a noise reading holds, which sizes every per-channel slot.
pub(crate) const NOISE_CHANNELS: u32 = 2;

/// Cube X dimension for the Immerkær noise partials kernel.
pub(crate) const IMMERKAER_BLOCK_X: u32 = 32;
/// Cube Y dimension for the Immerkær noise partials kernel.
pub(crate) const IMMERKAER_BLOCK_Y: u32 = 8;

/// Block size for the 1D noise reduce and zero kernels.
pub(crate) const NOISE_BLOCK_1D: u32 = 256;
