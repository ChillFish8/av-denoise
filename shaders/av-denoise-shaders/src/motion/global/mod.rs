pub mod bands;
pub mod compose;
pub mod fit;
pub mod fit_chain;
pub mod means;
pub mod model;

use crate::helpers::fmax;

/// Threads in every fit workgroup, one block each in the sums.
const FIT_THREADS: u32 = 256;

/// Band word holding the first block row below the top bar, 0 without one.
const BAND_TOP: u32 = 0;

/// Band word holding the first block row of the bottom bar, the row count without one.
const BAND_BOTTOM: u32 = 1;

/// Band word holding the first block column right of the left bar, 0 without one.
const BAND_LEFT: u32 = 2;

/// Band word holding the first block column of the right bar, the column count without one.
const BAND_RIGHT: u32 = 3;

/// The contrast at which a block keeps half its weight.
///
/// Contrast is how far a block's window mean SAD sits above its winning SAD, relative to the
/// winner. A block of flat grain matches about as well everywhere and lands near 0.
const CONTRAST_HALF_WEIGHT: f32 = 0.25;

/// The smallest winning SAD the contrast divides by.
const CONTRAST_MIN_SAD: f32 = 1e-6;

/// One similarity, `x' = a*x - b*y + tx` and `y' = b*x + a*y + ty`.
#[derive(Copy, Clone)]
struct Similarity {
    /// The zoom times the cosine of the roll.
    a: f32,
    /// The zoom times the sine of the roll.
    b: f32,
    /// The shift along x.
    tx: f32,
    /// The shift along y.
    ty: f32,
}

impl Similarity {
    /// The similarity that moves nothing.
    const IDENTITY: Similarity = Similarity {
        a: 1.0,
        b: 0.0,
        tx: 0.0,
        ty: 0.0,
    };
}

/// How far a block's window mean SAD sits above its winning SAD, relative to the winner.
#[inline(always)]
fn block_contrast(best_sad: f32, mean_sad: f32) -> f32 {
    let gap = fmax(mean_sad - best_sad, 0.0);
    let safe_best = fmax(best_sad, CONTRAST_MIN_SAD);

    gap / safe_best
}
