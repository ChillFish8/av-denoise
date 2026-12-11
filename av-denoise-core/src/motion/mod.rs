mod block_match;
mod chroma_map;
pub(crate) mod constants;
mod context;
mod global;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gpu;
pub(crate) mod pass;
mod pyramid;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::block_match::coarse_level;
pub(crate) use self::chroma_map::{FieldLayout, Subsampling};
pub(crate) use self::context::{MotionCtx, confidence_byte_offset, neighbour_idx_for_k};
pub use self::global::{
    AFFINE_WORDS,
    FIT_BAND_WORDS,
    FIT_INLIER_CAP,
    FIT_LANES,
    FIT_SCALES,
    FIT_STAGE_GATE,
    FIT_STAGE_POLISH,
    FIT_STAGE_SCORE,
    FIT_STAGE_SOLVE,
    FIT_STAGE_WEIGH,
    FIT_STATE_WORDS,
    FIT_THREADS,
    MODEL_WORDS,
    compose_gaps,
};
pub(crate) use self::global::{HIGH_PASS_RADIUS, PRODUCER_BLKSIZE, PRODUCER_STEP};
pub use self::pyramid::MAX_PYRAMID_LEVELS;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::pyramid::level_dims;
pub(crate) use self::pyramid::pyramid_pixels_per_frame;
