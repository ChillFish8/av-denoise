use crate::engine::align::StorageAlign;
use crate::motion::{MAX_PYRAMID_LEVELS, MotionCtx};

/// Frames the producer's pyramid holds, the newest and the one before it.
pub(crate) const PYRAMID_SLOTS: u32 = 2;

/// How far either side, in luma pixels, the local mean each frame loses before matching reaches.
///
/// A flickering lamp or a flare changes the brightness of whole regions between two frames, which
/// swamps their SADs. Removing the local mean keeps the detail the match needs.
pub(crate) const HIGH_PASS_RADIUS: u32 = 8;

/// The side of the square workgroup the high-pass kernels run.
pub(crate) const HIGH_PASS_TILE: u32 = 16;

/// The side of each block the producer matches, in luma pixels.
pub(crate) const PRODUCER_BLKSIZE: u32 = 16;

/// The luma pixels between neighbouring blocks, so blocks overlap by half.
pub(crate) const PRODUCER_STEP: u32 = 8;

/// The search radius of the refit match, on each level.
pub(super) const SEARCH_RADIUS: u32 = 4;

/// The pyramid levels of the refit match, a half-size coarse level and full resolution.
pub(super) const REFIT_LEVELS: u32 = 2;

/// The coarse search radius of a pair's first match, on its quarter-resolution level.
const ACQUISITION_COARSE_RADIUS: u32 = 12;

/// How many times wider a coarse block of a pair's first match is than its content-matched size.
///
/// A quarter-resolution block of 4 pixels holds too little detail to tell matches apart.
const ACQUISITION_COARSE_BLOCK_FACTOR: u32 = 2;

/// The refit match's search over a `luma_width` by `luma_height` frame.
pub(crate) fn refit_ctx(luma_width: u32, luma_height: u32, align: StorageAlign) -> MotionCtx {
    MotionCtx::new(
        PRODUCER_BLKSIZE,
        PRODUCER_STEP,
        SEARCH_RADIUS,
        REFIT_LEVELS,
        luma_width,
        luma_height,
        align,
    )
}

/// The deep search a pair's first match runs, on the refit match's block grid and fine radius.
///
/// It searches the most pyramid levels with a wide coarse radius, so a pan of about 50 luma pixels
/// is found without a model to start from.
pub(crate) fn acquisition_ctx(luma_width: u32, luma_height: u32, align: StorageAlign) -> MotionCtx {
    let ctx = MotionCtx::new(
        PRODUCER_BLKSIZE,
        PRODUCER_STEP,
        SEARCH_RADIUS,
        MAX_PYRAMID_LEVELS,
        luma_width,
        luma_height,
        align,
    );

    ctx.with_coarse_search(ACQUISITION_COARSE_RADIUS, ACQUISITION_COARSE_BLOCK_FACTOR)
}

/// The consecutive stream frames taken since the producer last started over.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProducerRun {
    /// The frame the run started on.
    first: u32,
    /// The frame pushed last.
    last: u32,
}

impl ProducerRun {
    /// A run that starts on `frame`.
    pub(crate) fn start(frame: u32) -> Self {
        Self {
            first: frame,
            last: frame,
        }
    }

    /// The run taken on to `frame`.
    pub(crate) fn to(self, frame: u32) -> Self {
        Self {
            first: self.first,
            last: frame,
        }
    }

    /// Whether `frame` follows on from the run, as the next frame or as the last one again.
    ///
    /// A frame comes again when a pass refused its push after the producer took it.
    pub(crate) fn continues_to(&self, frame: u32) -> bool {
        let next = self.last.checked_add(1);
        let repeats = self.last == frame;

        self.first < frame && (repeats || next == Some(frame))
    }
}
