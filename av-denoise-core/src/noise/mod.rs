pub(crate) mod colour;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod colour_blocks;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod colour_fit;
mod correlation;
mod derived;
pub(crate) mod fold;
pub(crate) mod grain_autocov;
pub(crate) mod history;
mod reading;
pub(crate) mod scene;
pub(crate) mod select;
pub(crate) mod settings;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod slot;
#[cfg(test)]
mod snapshot;
pub(crate) mod spatial;
pub(crate) mod spectrum;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod state;
#[cfg(test)]
mod stats;
pub(crate) mod temporal;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod temporal_ring;
#[cfg(test)]
pub(crate) mod tests;

pub(crate) use self::correlation::spatial_offset_index;
#[cfg(test)]
pub(crate) use self::correlation::spatial_offset_lut_len;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::correlation::{build_spatial_offset_lut, spatial_offset_factor};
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
pub(crate) use self::derived::{DERIVED_SIGMA, DERIVED_SIGMA_SCALE, SIGMA_FLOOR, SPECTRUM_FACTORS};
pub(crate) use self::fold::{FoldSettings, NoiseSettings};
pub(crate) use self::grain_autocov::{GRAIN_AUTOCOV_WORDS, GRAIN_LAGS, grain_lag_weights};
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use self::history::{NOISE_WINDOW_LEN, history_capacity};
pub(crate) use self::history::{NOISE_WINDOW_RADIUS, WindowBounds};
#[cfg(feature = "avds")]
pub(crate) use self::reading::{
    READING_ACCEPTED,
    READING_IMMERKAER_LOW,
    READING_RHO,
    READING_SAMPLE_VALID_BASE,
    READING_STATIC_FRACTION,
};
pub(crate) use self::reading::{READING_AVDS_WORDS, READING_WORDS};
#[cfg(any(test, feature = "avds"))]
pub(crate) use self::reading::{READING_SIGMA, READING_SIGMA_LOW};
#[cfg(all(feature = "avds", any(test, feature = "bench-api")))]
pub(crate) use self::reading::{TAG_ACCEPTED, TAG_RHO, sample_queries, sample_tags};
pub(crate) use self::settings::{NoiseShape, ReadingSettings, reading_buffer_sizes};
#[cfg(any(test, feature = "bench-api"))]
pub(crate) use self::settings::{SAMPLE_RUN_ACCEPTED, SAMPLE_RUN_RHO, sample_lanes_per_block};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::snapshot::NoiseSnapshot;
pub(crate) use self::spatial::IMMERKAER_LANES;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::spatial::{partials_len, sigma_from_abs_sum};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::temporal::aggregate_temporal_noise_stats;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::temporal::temporal_stats_slot_len;
#[cfg(test)]
pub(crate) use self::temporal::{BLOCK_MOVED_LANE, BLOCK_TEXTURE_LANE};
pub(crate) use self::temporal::{TEMPORAL_NOISE_BLOCK, temporal_stats_blocks, temporal_stats_record_len};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use crate::gpu::WORD_BYTES;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuError};

/// The most channels a noise reading holds, which sizes every per-channel slot.
pub(crate) const NOISE_CHANNELS: u32 = 2;
/// The 1D workgroup size for noise reduction and history kernels.
pub(crate) const NOISE_BLOCK_1D: u32 = 256;
/// The horizontal size of one Immerkær partial workgroup.
pub(crate) const IMMERKAER_BLOCK_X: u32 = 32;
/// The vertical size of one Immerkær partial workgroup.
pub(crate) const IMMERKAER_BLOCK_Y: u32 = 8;

/// The size of one frame of an interleaved ring.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
pub struct FrameGeometry {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
}

/// Fails with a `what` mismatch of kernel `name` unless `range` holds at least `bytes`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn check_bytes(
    name: &'static str,
    what: &'static str,
    bytes: u64,
    range: BufferRange<'_>,
) -> Result<(), GpuError> {
    if range.bytes >= bytes {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name,
        what,
        expected: bytes as usize,
        got: range.bytes as usize,
    })
}
