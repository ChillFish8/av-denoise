pub mod chroma_map;
pub mod compensate;
pub mod global;
mod helpers;
pub mod pass;
pub mod pyramid;

/// The `f32` words of one pair model in the model ring, `a, b, tx, ty, valid`.
const MODEL_WORDS: u32 = 5;
