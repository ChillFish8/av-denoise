pub mod block_match;
pub mod block_match_coarse;
pub mod block_match_fine;
mod candidates;
pub mod chroma_map;
pub mod compensate;
pub mod global;
mod helpers;
pub mod pass;
pub mod pyramid;

/// The `f32` words of one pair model in the model ring, `a, b, tx, ty, valid`.
const MODEL_WORDS: u32 = 5;

/// The `f32` words of one camera model, `m00, m01, m10, m11, tx, ty`.
const AFFINE_WORDS: u32 = 6;
