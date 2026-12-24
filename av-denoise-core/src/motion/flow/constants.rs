/// Pair flag bit marking a detected scene cut between adjacent frames.
pub(crate) const PAIR_FLAG_CUT: u32 = 1 << 0;

/// Pair flag bit marking a held repeat frame with zero motion.
pub(crate) const PAIR_FLAG_REPEAT: u32 = 1 << 1;

/// Pair stats word index holding accumulated pair flags.
#[expect(dead_code, reason = "used by Stage 6 composition and FrameFront")]
pub(crate) const STATS_PAIR_FLAGS: u32 = 0;

/// Shadow-expansion gain in the perceptual log-luma transfer.
#[cfg(test)]
pub(crate) const FLOW_L0_ALPHA: f32 = 16.0;

/// Minimum Ternary Census deadzone in perceptual luma units.
pub(crate) const CENSUS_TAU_MIN: f32 = 1.5 / 255.0;

/// Multiplier converting local `L1` noise sigma to Ternary Census deadzone.
pub(crate) const CENSUS_TAU_SCALE: f32 = 2.0;

/// Resolution threshold above which `L4` (1/32 scale) is added to the guide pyramid.
pub(crate) const L4_RESOLUTION_THRESHOLD: u32 = 2048;

/// Square workgroup side for Stage 0 guide kernels.
pub(crate) const GUIDE_TILE: u32 = 16;
