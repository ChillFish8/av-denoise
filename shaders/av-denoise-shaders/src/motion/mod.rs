pub mod block_match;
#[cfg(feature = "core-motion")]
pub mod block_match_coarse;
#[cfg(feature = "core-motion")]
pub mod block_match_fine;
mod candidates;
#[cfg(feature = "core-motion")]
pub mod chroma_map;
#[cfg(feature = "core-motion")]
pub mod compensate;
#[cfg(feature = "core-motion")]
pub mod flow;
#[cfg(feature = "core-motion")]
pub mod global;
#[cfg(feature = "core-motion")]
mod helpers;
#[cfg(feature = "core-motion")]
pub mod pass;
#[cfg(feature = "core-motion")]
pub mod pyramid;

/// The `f32` words of one pair model in the model ring, `a, b, tx, ty, valid`.
const MODEL_WORDS: u32 = 5;

/// The `f32` words of one camera model, `m00, m01, m10, m11, tx, ty`.
const AFFINE_WORDS: u32 = 6;

/// Pair flag bit marking a detected scene cut between adjacent frames.
pub const PAIR_FLAG_CUT: u32 = 1 << 0;

/// Pair flag bit marking a held repeat frame with zero motion.
pub const PAIR_FLAG_REPEAT: u32 = 1 << 1;
