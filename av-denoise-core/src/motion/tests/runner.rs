use crate::engine::align::StorageAlign;
use crate::motion::MotionCtx;

/// The block grid and search of one fine pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FineShape {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The side of one block in pixels.
    pub blksize: u32,
    /// The pixels between blocks.
    pub step: u32,
    /// How far the search reaches either side of its centre.
    pub search_radius: u32,
}

impl FineShape {
    pub(crate) fn blocks_x(&self) -> u32 {
        self.width.div_ceil(self.step)
    }

    pub(crate) fn blocks_y(&self) -> u32 {
        self.height.div_ceil(self.step)
    }

    pub(crate) fn blocks(&self) -> u32 {
        self.blocks_x() * self.blocks_y()
    }
}

/// One fine block-match launch and the buffers it starts from.
pub(crate) struct FineJob<'a> {
    /// The search the launch runs.
    pub shape: FineShape,
    /// Every frame slot, `slot_pixels` values apart.
    pub frames: &'a [f32],
    /// The values between frame slots.
    pub slot_pixels: u32,
    /// The slot of the centre frame.
    pub centre_slot: u32,
    /// The slot of each neighbour's frame.
    pub neighbour_slots: &'a [u32],
    /// The values between neighbours' fields.
    pub mv_stride: u32,
    /// The values between neighbours' SADs.
    pub conf_stride: u32,
    /// The motion field before the launch.
    pub field: &'a [i32],
    /// Whether each search centres on the vector already in `field`.
    pub use_seed: bool,
    /// Each neighbour's camera model, when the search also centres on it.
    pub predictions: Option<&'a [f32]>,
    /// Whether the launch writes each block's winning and window mean SADs.
    pub write_sad: bool,
    /// The SAD buffer before the launch, read back after it.
    pub sad: Option<&'a [f32]>,
}

/// What one fine launch leaves in its buffers.
pub(crate) struct FineOutput {
    /// The motion field.
    pub vectors: Vec<i32>,
    /// The winning SADs, then the window means, or nothing without a SAD buffer.
    pub sad: Vec<f32>,
}

/// The level, block grid and search of one coarse pass, and the fine grid it seeds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CoarseShape {
    /// The level's width in pixels.
    pub level_width: u32,
    /// The level's height in pixels.
    pub level_height: u32,
    /// The side of one coarse block in pixels.
    pub blksize: u32,
    /// The pixels between coarse blocks.
    pub step: u32,
    /// How far the search reaches either side of zero.
    pub search_radius: u32,
    /// 2 raised to the level.
    pub scale: u32,
    /// Fine blocks along x.
    pub fine_blocks_x: u32,
    /// Fine blocks along y.
    pub fine_blocks_y: u32,
    /// The full-resolution pixels between fine blocks.
    pub fine_step: u32,
}

impl CoarseShape {
    pub(crate) fn blocks_x(&self) -> u32 {
        self.level_width.div_ceil(self.step).max(1)
    }

    pub(crate) fn blocks_y(&self) -> u32 {
        self.level_height.div_ceil(self.step).max(1)
    }
}

/// The block size, block spacing, search radius and level scale of one coarse search.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CoarseProfile {
    /// The side of one coarse block in pixels.
    pub blksize: u32,
    /// The pixels between coarse blocks.
    pub step: u32,
    /// How far the search reaches either side of zero.
    pub search_radius: u32,
    /// 2 raised to the level.
    pub scale: u32,
    /// Whether the search also centres on the camera model's prediction.
    pub model_candidate: bool,
}

/// The coarse searches production runs, the camera producer's deep match then its refit match.
pub(crate) const COARSE_PROFILES: [CoarseProfile; 2] = [DEEP_PROFILE, REFIT_PROFILE];

/// The camera producer's deep coarse match.
const DEEP_PROFILE: CoarseProfile = CoarseProfile {
    blksize: 8,
    step: 2,
    search_radius: 12,
    scale: 4,
    model_candidate: false,
};

/// The camera producer's refit coarse match.
pub(crate) const REFIT_PROFILE: CoarseProfile = CoarseProfile {
    blksize: 8,
    step: 4,
    search_radius: 4,
    scale: 2,
    model_candidate: true,
};

/// The camera model that predicts no motion.
pub(crate) const IDENTITY_MODEL: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

impl CoarseProfile {
    /// `neighbours` identity models when the search reads predictions, which adds no window.
    pub(crate) fn identity_predictions(&self, neighbours: usize) -> Option<Vec<f32>> {
        self.model_candidate.then(|| IDENTITY_MODEL.repeat(neighbours))
    }
}

/// One coarse block-match launch and the buffers it starts from.
pub(crate) struct CoarseJob<'a> {
    /// The search the launch runs.
    pub shape: CoarseShape,
    /// Every frame slot of the level, `slot_pixels` values apart after `level_offset` values.
    pub frames: &'a [f32],
    /// Where the level starts in `frames`.
    pub level_offset: u32,
    /// The values between frame slots.
    pub slot_pixels: u32,
    /// The slot of the centre frame.
    pub centre_slot: u32,
    /// The slot of each neighbour's frame.
    pub neighbour_slots: &'a [u32],
    /// The values between neighbours' fields.
    pub mv_stride: u32,
    /// The motion field before the launch.
    pub field: &'a [i32],
    /// Each neighbour's camera model, when the search also centres on it.
    pub predictions: Option<&'a [f32]>,
}

/// One whole block search over a two-frame luma ring.
pub(crate) struct SearchJob<'a> {
    /// The search the pyramid and both passes follow.
    pub ctx: &'a MotionCtx,
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The centre frame, then the neighbour frame it matches against.
    pub frames: &'a [f32],
    /// The neighbour's camera model, when the search also centres on it.
    pub predictions: Option<&'a [f32]>,
}

/// Runs block-match launches on one backend.
pub(crate) trait MatchRunner {
    /// Runs `job` and reads back its field and SAD output.
    fn fine(&self, job: &FineJob<'_>) -> FineOutput;

    /// Runs `job` and reads back its field.
    fn coarse(&self, job: &CoarseJob<'_>) -> Vec<i32>;

    /// Builds the pyramid of `job`'s frames, runs its block search and reads back the field.
    fn block_search(&self, job: &SearchJob<'_>) -> Vec<i32>;

    /// The storage alignment every pyramid slot on this backend follows.
    fn align(&self) -> StorageAlign;

    /// Panics unless `got` holds the SAD sums of `expected` as closely as this backend rounds them.
    fn assert_sad_parity(&self, label: &str, expected: &[f32], got: &[f32]);
}
