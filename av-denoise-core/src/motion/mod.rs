mod block_match;
mod chroma_map;
mod compensate;
pub(crate) mod constants;
mod context;
mod global;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gpu;
pub(crate) mod kernels;
mod luma_ring;
pub(crate) mod pass;
mod pyramid;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::block_match::coarse_level;
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::block_match::{MatchTargets, run_block_search, run_seeded_refine};
#[expect(unused_imports, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) use self::chroma_map::{
    ConfidencePlanes,
    FieldLayout,
    Subsampling,
    map_luma_confidence,
    map_luma_fields,
};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::compensate::run_compensate;
pub(crate) use self::context::{MotionCtx, confidence_byte_offset, neighbour_idx_for_k};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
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
    ModelRing,
    PairModelProducer,
    compose_gaps,
    run_compose_models,
};
pub(crate) use self::global::{
    HIGH_PASS_RADIUS,
    PRODUCER_BLKSIZE,
    PRODUCER_STEP,
    SharedMotion,
    producer_buffer_sizes,
};
pub(crate) use self::luma_ring::{LumaMotionRing, RingRole};
pub use self::pyramid::MAX_PYRAMID_LEVELS;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::pyramid::{level_dims, pyramid_slot_pixels};
#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::pyramid::{pyramid_pixels_per_frame, run_pyramid_build};
