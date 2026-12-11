mod compose;
mod fit;
mod model;
mod producer;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub use self::compose::NO_PAIR;
pub use self::compose::{AFFINE_WORDS, compose_gaps};
#[cfg(test)]
pub use self::fit::MAX_ROLL_TAN;
pub use self::fit::{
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
};
pub use self::model::MODEL_WORDS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::producer::HIGH_PASS_TILE;
pub(crate) use self::producer::{HIGH_PASS_RADIUS, PRODUCER_BLKSIZE, PRODUCER_STEP};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::producer::{PYRAMID_SLOTS, ProducerRun, acquisition_ctx, refit_ctx};
