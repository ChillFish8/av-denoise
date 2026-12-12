pub(crate) mod compose;
pub(crate) mod fit;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod kernels;
pub(crate) mod producer;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub use self::compose::NO_PAIR;
pub use self::compose::{AFFINE_WORDS, compose_gaps};
#[cfg(test)]
pub use self::fit::MAX_ROLL_TAN;
#[cfg(any(test, feature = "bench-api"))]
pub use self::fit::{
    FIT_INLIER_CAP,
    FIT_STAGE_GATE,
    FIT_STAGE_POLISH,
    FIT_STAGE_SCORE,
    FIT_STAGE_SOLVE,
    FIT_STAGE_WEIGH,
};
pub use self::fit::{FIT_LANES, FIT_THREADS};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::producer::HIGH_PASS_TILE;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::producer::PYRAMID_SLOTS;
pub(crate) use self::producer::{HIGH_PASS_RADIUS, PRODUCER_BLKSIZE, PRODUCER_STEP};

/// The `f32` words of one pair model, `a, b, tx, ty, valid`.
///
/// The model maps a luma position in the older frame to the newer one with
/// `x' = a*x - b*y + tx` and `y' = b*x + a*y + ty`. A zero `valid` word means no motion.
pub const MODEL_WORDS: u32 = 5;
