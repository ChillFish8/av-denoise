use super::NOISE_CHANNELS;
use super::correlation::CORRELATION_FACTOR_TABLE;
use super::derived::{DerivedCoefficients, NoiseConsumer};
use super::spatial::immerkaer_sigma_scale;
use super::state::ReadingSettings;

/// The factor each frame's combined reading is scaled by before the median.
pub(crate) const FOLD_SIGMA_SCALE: u32 = 0;
pub(crate) const FOLD_WEIGHT_G_MAX: u32 = 1;
pub(crate) const FOLD_WEIGHT_FLOOR: u32 = 2;
/// 1.0 when `h2` follows the median chain, 0.0 for a fixed strength.
pub(crate) const FOLD_H2_AUTO: u32 = 3;
pub(crate) const FOLD_H2_PER_INVERSE_VARIANCE: u32 = 4;
pub(crate) const FOLD_H2_FIXED: u32 = 5;
pub(crate) const FOLD_PILOT_H2_FACTOR: u32 = 6;
pub(crate) const FOLD_OFFSET_PER_VARIANCE: u32 = 7;
/// 1.0 when the main pass subtracts the offset.
pub(crate) const FOLD_MAIN_OFFSET: u32 = 8;
/// The factor that turns one channel's Immerkær abs sum into its sigma.
pub(crate) const FOLD_IMMERKAER_FACTOR: u32 = 9;
/// The reciprocal width of each correlation-table segment, 3 words.
pub(crate) const FOLD_SEGMENT_RECIPROCALS: u32 = 10;
/// 1.0 when the fold writes the DCT band factors.
pub(crate) const FOLD_SPECTRUM: u32 = 13;
/// The `f32` words of the fold settings buffer.
pub(crate) const FOLD_WORDS: u32 = 14;

/// The scene sigma a fold takes when no scene reading replaces the luma chains.
pub(super) const NO_SCENE_SIGMA: f32 = -1.0;

/// The words of one chain, its valid flag then one sigma per channel.
pub(crate) const STATE_CHAIN_WORDS: u32 = 1 + NOISE_CHANNELS;
/// The median chain, which drives the strength.
pub(crate) const STATE_MEDIAN: u32 = 0;
/// The low chain, which drives the noise offsets.
pub(crate) const STATE_LOW: u32 = STATE_MEDIAN + STATE_CHAIN_WORDS;
/// The low chain without the correlation boost.
pub(crate) const STATE_LOW_UNBOOSTED: u32 = STATE_LOW + STATE_CHAIN_WORDS;
/// The temporal median alone, each channel over the frames with a sample of that channel.
///
/// The flag is set when any channel has a sampled frame. A channel with none holds its unboosted
/// low value.
pub(crate) const STATE_TEMPORAL_ONLY: u32 = STATE_LOW_UNBOOSTED + STATE_CHAIN_WORDS;
/// 1.0 when a frame of the window has a sample of channel 0, which sets the correlation.
pub(crate) const STATE_RHO_VALID: u32 = STATE_TEMPORAL_ONLY + STATE_CHAIN_WORDS;
pub(crate) const STATE_RHO: u32 = STATE_RHO_VALID + 1;
/// The `f32` words of the stream state.
pub(crate) const STATE_WORDS: u32 = STATE_RHO + 1;

/// How a stream folds its readings.
///
/// The default folds with `sigma_scale` 1.0, zero coefficients and no offset tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FoldSettings {
    pub sigma_scale: f32,
    pub consumer: NoiseConsumer,
    pub coefficients: DerivedCoefficients,
    /// The search radius of the NLM offset tables the fold writes, `None` for no tables.
    pub offset_tables: Option<u32>,
    /// Whether the fold turns the band readings into factors, else every factor is 1.
    pub spectrum: bool,
}

impl Default for FoldSettings {
    fn default() -> Self {
        Self {
            sigma_scale: 1.0,
            consumer: NoiseConsumer::default(),
            coefficients: DerivedCoefficients::default(),
            offset_tables: None,
            spectrum: true,
        }
    }
}

/// The settings a noise state is built with.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct NoiseSettings {
    pub reading: ReadingSettings,
    pub fold: FoldSettings,
}

/// The fold settings buffer's words for `fold` on a `width` by `height` plane.
pub(super) fn fold_words(width: u32, height: u32, fold: FoldSettings) -> [f32; FOLD_WORDS as usize] {
    let coefficients = fold.coefficients;
    let mut words = [0.0f32; FOLD_WORDS as usize];

    let interior = ((width - 2) as f32) * ((height - 2) as f32);
    let immerkaer_divisor = 6.0 * interior;

    words[FOLD_SIGMA_SCALE as usize] = fold.sigma_scale;
    words[FOLD_WEIGHT_G_MAX as usize] = fold.consumer.weight_g_max;
    words[FOLD_WEIGHT_FLOOR as usize] = fold.consumer.weight_floor;
    words[FOLD_H2_AUTO as usize] = flag(coefficients.h2_per_inverse_variance.is_some());
    words[FOLD_H2_PER_INVERSE_VARIANCE as usize] = coefficients.h2_per_inverse_variance.unwrap_or(0.0);
    words[FOLD_H2_FIXED as usize] = coefficients.h2_fixed;
    words[FOLD_PILOT_H2_FACTOR as usize] = coefficients.pilot_h2_factor;
    words[FOLD_OFFSET_PER_VARIANCE as usize] = coefficients.offset_per_variance;
    words[FOLD_MAIN_OFFSET as usize] = flag(coefficients.main_offset);
    words[FOLD_SPECTRUM as usize] = flag(fold.spectrum);
    words[FOLD_IMMERKAER_FACTOR as usize] = immerkaer_sigma_scale() / immerkaer_divisor;

    for (index, segment) in CORRELATION_FACTOR_TABLE.windows(2).enumerate() {
        let width = segment[1].0 - segment[0].0;
        words[FOLD_SEGMENT_RECIPROCALS as usize + index] = 1.0 / width;
    }

    words
}

fn flag(on: bool) -> f32 {
    if on { 1.0 } else { 0.0 }
}
