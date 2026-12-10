mod compose;
mod fit;
mod model;
mod producer;

#[cfg(test)]
mod tests;

pub use self::compose::{AFFINE_WORDS, NO_PAIR, compose_gaps, run_compose_models};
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
    FitScratch,
    MAX_ROLL_TAN,
};
pub(crate) use self::fit::{FitField, FitLaunch, run_model_fit};
pub use self::model::{MODEL_WORDS, ModelRing};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::producer::HIGH_PASS_TILE;
pub use self::producer::PairModelProducer;
pub(crate) use self::producer::{
    HIGH_PASS_RADIUS,
    PRODUCER_BLKSIZE,
    PRODUCER_STEP,
    SharedMotion,
    producer_buffer_sizes,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::producer::{PYRAMID_SLOTS, ProducerRun, acquisition_ctx, refit_ctx};
