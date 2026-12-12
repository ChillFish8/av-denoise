#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    MC_FIT_BANDS,
    MC_FIT_CHAIN,
    MC_FIT_FINISH_GATE,
    MC_FIT_FINISH_POLISH,
    MC_FIT_FINISH_SCORE,
    MC_FIT_FINISH_SOLVE,
    MC_FIT_FINISH_WEIGH,
    MC_FIT_SUMS_GATE,
    MC_FIT_SUMS_POLISH,
    MC_FIT_SUMS_SCORE,
    MC_FIT_SUMS_SOLVE,
    MC_FIT_SUMS_WEIGH,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::{MODEL_WORDS, MotionCtx, spec_values};

/// Threads in every fit workgroup, one block each in the sums kernel.
pub const FIT_THREADS: u32 = 256;

/// The weighted sums each fit workgroup reduces.
pub const FIT_LANES: u32 = 8;

/// The `f32` words of the fit's running state.
#[cfg(any(test, feature = "bench-api"))]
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
#[cfg(test)]
pub const FIT_SCALES: [f32; 4] = [16.0, 8.0, 4.0, 2.0];

/// The residual, in luma pixels, within which a block counts as an inlier when polishing and
/// scoring.
#[cfg(any(test, feature = "bench-api"))]
pub const FIT_INLIER_CAP: f32 = 2.0;

/// The tangent of the largest roll a model may carry, 15 degrees.
#[cfg(test)]
pub const MAX_ROLL_TAN: f32 = 0.267_949_2;

/// The binding slots of `mc_fit_bands`, the field, the SADs, the bands and the line counts.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BANDS_SLOTS: u32 = 4;

/// The binding slots of the `mc_fit_sums` entries.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const SUMS_SLOTS: u32 = 7;

/// The highest binding slots of the `mc_fit_finish` entries, which bind the models last.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FINISH_SLOTS: u32 = 3;

/// The binding slots of `mc_fit_chain`, the field, the SADs, the bands, the weights and the models.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const CHAIN_SLOTS: u32 = 5;

/// The divisor of a block's neighbour agreement, four neighbours plus the prior of one half.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FULL_AGREEMENT: f32 = 4.5;

/// One stage of the fit, a sums entry and the finish entry that reduces it.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct FitStage {
    /// The stage's number.
    stage: u32,
    /// The entry that sums the stage over every block.
    sums: &'static KernelEntry,
    /// The entry that reduces the sums in one workgroup.
    finish: &'static KernelEntry,
}

/// Every stage of the fit, at the index of its stage number.
#[cfg(any(feature = "vulkan", feature = "metal"))]
static FIT_STAGES: [FitStage; 5] = [
    FitStage {
        stage: FIT_STAGE_WEIGH,
        sums: &MC_FIT_SUMS_WEIGH,
        finish: &MC_FIT_FINISH_WEIGH,
    },
    FitStage {
        stage: FIT_STAGE_GATE,
        sums: &MC_FIT_SUMS_GATE,
        finish: &MC_FIT_FINISH_GATE,
    },
    FitStage {
        stage: FIT_STAGE_SOLVE,
        sums: &MC_FIT_SUMS_SOLVE,
        finish: &MC_FIT_FINISH_SOLVE,
    },
    FitStage {
        stage: FIT_STAGE_POLISH,
        sums: &MC_FIT_SUMS_POLISH,
        finish: &MC_FIT_FINISH_POLISH,
    },
    FitStage {
        stage: FIT_STAGE_SCORE,
        sums: &MC_FIT_SUMS_SCORE,
        finish: &MC_FIT_FINISH_SCORE,
    },
];

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_FIT_BANDS.workgroup[0] == FIT_THREADS,
    "mc_fit_bands runs the fit's workgroup"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_FIT_BANDS.binds_densely(BANDS_SLOTS),
    "mc_fit_bands binds the field, the SADs, the bands and the line counts"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_FIT_CHAIN.workgroup[0] == 1024,
    "mc_fit_chain runs a 1024-thread workgroup"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    MC_FIT_CHAIN.binds_densely(CHAIN_SLOTS),
    "mc_fit_chain binds the field, the SADs, the bands, the weights and the models"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = {
    let mut index = 0;
    while index < FIT_STAGES.len() {
        let stage = &FIT_STAGES[index];
        assert!(
            stage.stage == index as u32,
            "every stage sits at its stage number"
        );
        assert!(
            stage.sums.workgroup[0] == FIT_THREADS,
            "every sums entry runs one thread per block on the fit's workgroup"
        );
        assert!(
            stage.sums.binding_slots() == SUMS_SLOTS,
            "every sums entry binds seven slots"
        );
        assert!(
            stage.finish.workgroup[0] == FIT_THREADS,
            "every finish entry runs the fit's workgroup"
        );
        assert!(
            stage.finish.binding_slots() <= FINISH_SLOTS,
            "every finish entry binds at most three slots"
        );
        index += 1;
    }
};

/// The device buffers one fit works in, sized for one block grid.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FitScratch {
    /// Blocks along x.
    blocks_x: u32,
    /// Blocks along y.
    blocks_y: u32,
    /// The four bar bounds the bands kernel writes.
    pub bands: GpuBuffer,
    /// Each block row's moving-block count, then each block column's.
    pub lines: GpuBuffer,
    /// Each block's base weight.
    pub weights: GpuBuffer,
    /// The fit's running state.
    #[cfg(any(test, feature = "bench-api"))]
    pub state: GpuBuffer,
    /// Each sums workgroup's lane totals.
    #[cfg(any(test, feature = "bench-api"))]
    pub partials: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl FitScratch {
    /// Scratch for a grid of `blocks_x` by `blocks_y` blocks.
    pub(crate) fn new(client: &GpuClient, blocks_x: u32, blocks_y: u32) -> Result<Self, GpuError> {
        let blocks = u64::from(blocks_x * blocks_y);
        let line_words = u64::from(blocks_x + blocks_y);
        #[cfg(any(test, feature = "bench-api"))]
        let threads = u64::from(FIT_THREADS);
        let band_bytes = u64::from(FIT_BAND_WORDS) * WORD_BYTES;
        #[cfg(any(test, feature = "bench-api"))]
        let partial_words = blocks.div_ceil(threads) * u64::from(FIT_LANES);
        #[cfg(any(test, feature = "bench-api"))]
        let state_bytes = u64::from(FIT_STATE_WORDS) * WORD_BYTES;

        Ok(Self {
            blocks_x,
            blocks_y,
            bands: client.alloc(band_bytes)?,
            lines: client.alloc(line_words * WORD_BYTES)?,
            weights: client.alloc(blocks * WORD_BYTES)?,
            #[cfg(any(test, feature = "bench-api"))]
            state: client.alloc(state_bytes)?,
            #[cfg(any(test, feature = "bench-api"))]
            partials: client.alloc(partial_words * WORD_BYTES)?,
        })
    }

    /// The sums workgroups one stage launches, one per [FIT_THREADS] blocks.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn partial_count(&self) -> u32 {
        let blocks = self.blocks_x * self.blocks_y;
        blocks.div_ceil(FIT_THREADS)
    }

    /// Fails with a block mismatch of `kernel` unless the scratch is for `ctx`'s grid.
    fn check(&self, kernel: &KernelEntry, ctx: &MotionCtx) -> Result<(), GpuError> {
        let fits = self.blocks_x == ctx.blocks_x && self.blocks_y == ctx.blocks_y;
        if fits {
            return Ok(());
        }

        Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "fit scratch blocks",
            expected: (ctx.blocks_x * ctx.blocks_y) as usize,
            got: (self.blocks_x * self.blocks_y) as usize,
        })
    }
}

/// A motion field to fit a camera model to, with its block statistics.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone, Copy)]
pub(crate) struct FitField<'a> {
    /// The pair slot whose first direction, older to newer, the fit reads.
    pub field: &'a GpuBuffer,
    /// The winning SAD of each block, then its window mean SAD and then its mean sample, each one
    /// [MotionCtx::conf_stride] after the last.
    pub sad: &'a GpuBuffer,
}

/// Queues a similarity camera model fit of one motion field into ring slot `slot` of `models`.
///
/// It runs the bands and then the fused fit chain covering weigh, optional prior gate, four
/// reweighted solve passes, polish and score. A scratch for another grid, or a slot past the
/// ring, is refused.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[expect(
    clippy::too_many_arguments,
    reason = "the fit threads through every buffer and shape the kernels bind"
)]
pub(crate) fn run_model_fit(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    field: FitField<'_>,
    scratch: &FitScratch,
    prior: Option<u32>,
    models: &GpuBuffer,
    slot: u32,
) -> Result<(), GpuError> {
    scratch.check(&MC_FIT_BANDS, ctx)?;

    let prior_slot = prior.unwrap_or(0);
    let highest_slot = slot.max(prior_slot);
    check_model_slot(models, highest_slot)?;

    let launch = FitLaunch {
        client,
        ctx,
        width,
        height,
        field,
        scratch,
        models,
        prior_slot,
        slot,
    };

    launch.bands()?;

    launch.chain(prior.is_some())
}

/// Queues the multi-dispatch camera model fit chain for parity testing against [run_model_fit].
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
#[expect(
    clippy::too_many_arguments,
    reason = "the fit threads through every buffer and shape the kernels bind"
)]
pub(crate) fn run_model_fit_multi(
    client: &GpuClient,
    ctx: &MotionCtx,
    width: u32,
    height: u32,
    field: FitField<'_>,
    scratch: &FitScratch,
    prior: Option<u32>,
    models: &GpuBuffer,
    slot: u32,
) -> Result<(), GpuError> {
    scratch.check(&MC_FIT_BANDS, ctx)?;

    let prior_slot = prior.unwrap_or(0);
    let highest_slot = slot.max(prior_slot);
    check_model_slot(models, highest_slot)?;

    let launch = FitLaunch {
        client,
        ctx,
        width,
        height,
        field,
        scratch,
        models,
        prior_slot,
        slot,
    };

    launch.bands()?;

    launch.stage(FIT_STAGE_WEIGH, FIT_INLIER_CAP)?;

    if prior.is_some() {
        launch.stage(FIT_STAGE_GATE, FIT_INLIER_CAP)?;
    }

    for scale in FIT_SCALES {
        launch.stage(FIT_STAGE_SOLVE, scale)?;
    }

    launch.stage(FIT_STAGE_POLISH, FIT_INLIER_CAP)?;

    launch.stage(FIT_STAGE_SCORE, FIT_INLIER_CAP)
}

/// Fails with a ring mismatch unless `models` holds ring slot `slot`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn check_model_slot(models: &GpuBuffer, slot: u32) -> Result<(), GpuError> {
    let slot_bytes = u64::from(MODEL_WORDS) * WORD_BYTES;
    let slots = models.bytes() / slot_bytes;
    if u64::from(slot) < slots {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: MC_FIT_FINISH_SCORE.name,
        what: "model ring slots",
        expected: slot as usize + 1,
        got: slots as usize,
    })
}

/// The buffers, shapes and slots every dispatch of one fit binds.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FitLaunch<'a> {
    /// The client the fit queues on.
    pub client: &'a GpuClient,
    /// The block grid of the field.
    pub ctx: &'a MotionCtx,
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The field and its block statistics.
    pub field: FitField<'a>,
    /// The buffers the stages pass between them.
    pub scratch: &'a FitScratch,
    /// The model ring.
    pub models: &'a GpuBuffer,
    /// The ring slot the gate reads its prior from.
    pub prior_slot: u32,
    /// The ring slot the score writes.
    pub slot: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl FitLaunch<'_> {
    /// The value of every spec constant the fit entries read, by id.
    fn spec(&self) -> [u32; 8] {
        let means_offset = self.ctx.conf_stride();

        [
            self.width,
            self.height,
            self.ctx.blksize,
            self.ctx.step,
            self.ctx.blocks_x,
            self.ctx.blocks_y,
            means_offset,
            FULL_AGREEMENT.to_bits(),
        ]
    }

    /// The older-to-newer field over the words the kernels read.
    fn field_range(&self) -> BufferRange<'_> {
        let direction_len = self.ctx.pair_direction_len();
        let bytes = u64::from(direction_len) * WORD_BYTES;

        self.field.field.range(0, bytes)
    }

    /// The SAD buffer over the words the kernels read.
    fn sad_range(&self) -> BufferRange<'_> {
        let blocks = self.ctx.blocks_x * self.ctx.blocks_y;
        let means_offset = self.ctx.conf_stride();
        let sad_words = 2 * u64::from(means_offset) + u64::from(blocks);

        self.field.sad.range(0, sad_words * WORD_BYTES)
    }

    /// Queues the bar search, which writes the four band words.
    pub(crate) fn bands(&self) -> Result<(), GpuError> {
        let values = self.spec();
        let spec = spec_values(&MC_FIT_BANDS, &values);
        let bindings = [
            self.field_range(),
            self.sad_range(),
            self.scratch.bands.whole(),
            self.scratch.lines.whole(),
        ];
        let launch = Launch {
            kernel: &MC_FIT_BANDS,
            spec: &spec,
            push: &[],
            bindings: &bindings,
            groups: [1, 1, 1],
        };
        self.client.dispatch(&launch)
    }

    /// Queues the fused single-workgroup fit chain after [bands].
    pub(crate) fn chain(&self, has_prior: bool) -> Result<(), GpuError> {
        let values = self.spec();
        let spec = spec_values(&MC_FIT_CHAIN, &values);
        let push = [u32::from(has_prior), self.prior_slot, self.slot];
        let bindings = [
            self.field_range(),
            self.sad_range(),
            self.scratch.bands.whole(),
            self.scratch.weights.whole(),
            self.models.whole(),
        ];
        let launch = Launch {
            kernel: &MC_FIT_CHAIN,
            spec: &spec,
            push: bytemuck::cast_slice(&push),
            bindings: &bindings,
            groups: [1, 1, 1],
        };
        self.client.dispatch(&launch)
    }

    /// Queues the sums then the finish of `stage` at residual scale `scale`.
    #[cfg(test)]
    pub(crate) fn stage(&self, stage: u32, scale: f32) -> Result<(), GpuError> {
        self.sums(stage, scale)?;

        self.finish(stage)
    }

    /// Queues the per-workgroup sums of `stage` at residual scale `scale`.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn sums(&self, stage: u32, scale: f32) -> Result<(), GpuError> {
        let kernel = FIT_STAGES[stage as usize].sums;
        let values = self.spec();
        let spec = spec_values(kernel, &values);
        // The weigh entry reads neither push word, so its build strips the block.
        let push = [scale.to_bits(), self.prior_slot];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push);
        let used_push = &push_bytes[..kernel.push_bytes as usize];
        let bindings = [
            self.field_range(),
            self.sad_range(),
            self.scratch.bands.whole(),
            self.scratch.weights.whole(),
            self.scratch.state.whole(),
            self.models.whole(),
            self.scratch.partials.whole(),
        ];
        let partial_count = self.scratch.partial_count();
        let launch = Launch {
            kernel,
            spec: &spec,
            push: used_push,
            bindings: &bindings,
            groups: [partial_count, 1, 1],
        };
        self.client.dispatch(&launch)
    }

    /// Queues the one-workgroup reduction and update of `stage`.
    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn finish(&self, stage: u32) -> Result<(), GpuError> {
        let kernel = FIT_STAGES[stage as usize].finish;
        let values = self.spec();
        let spec = spec_values(kernel, &values);
        let partial_count = self.scratch.partial_count();
        let push = [partial_count, self.prior_slot, self.slot];
        let all_bindings = [
            self.scratch.partials.whole(),
            self.scratch.state.whole(),
            self.models.whole(),
        ];
        let slots = kernel.binding_slots() as usize;
        let launch = Launch {
            kernel,
            spec: &spec,
            push: bytemuck::cast_slice(&push),
            bindings: &all_bindings[..slots],
            groups: [1, 1, 1],
        };
        self.client.dispatch(&launch)
    }
}
