/// Threads in every fit workgroup, one block each in the sums kernel.
pub const FIT_THREADS: u32 = 256;

/// The weighted sums each fit workgroup reduces.
pub const FIT_LANES: u32 = 8;

/// The `f32` words of the fit's running state.
pub const FIT_STATE_WORDS: u32 = 8;

/// The stage that weighs each block and measures the mean SAD.
pub const FIT_STAGE_WEIGH: u32 = 0;

/// The stage that scores the prior and starts the fit from it when it would be accepted.
pub const FIT_STAGE_GATE: u32 = 1;

/// The stage that solves one reweighted least-squares pass.
pub const FIT_STAGE_SOLVE: u32 = 2;

/// The stage that solves one equal-weight least-squares pass over the previous model's inliers.
pub const FIT_STAGE_POLISH: u32 = 3;

/// The stage that scores the fit against no motion and writes the model.
pub const FIT_STAGE_SCORE: u32 = 4;

/// The `u32` words of the bar bounds the fit bands kernel writes.
pub const FIT_BAND_WORDS: u32 = 4;

/// The residual scale of each reweighting pass, in luma pixels.
///
/// Each pass weights a block by `1 / (1 + (residual / scale)^2)^2` against the previous pass's
/// model, so blocks moving on their own fade out as the scale shrinks.
pub const FIT_SCALES: [f32; 4] = [16.0, 8.0, 4.0, 2.0];

/// The residual, in luma pixels, within which a block counts as an inlier when polishing and
/// scoring.
pub const FIT_INLIER_CAP: f32 = 2.0;

/// The tangent of the largest roll a model may carry, 15 degrees.
#[cfg(test)]
pub const MAX_ROLL_TAN: f32 = 0.267_949_2;
