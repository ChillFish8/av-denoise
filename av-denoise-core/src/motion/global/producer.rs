#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::compose::run_compose_models;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::fit::{FitField, FitScratch, run_model_fit};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::kernels::{high_pass_into, run_block_means, run_model_identity};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::engine::io::{IngestTarget, ingest};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::block_match::{MatchTargets, run_block_search};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pyramid::{PyramidSlot, pyramid_pixels_per_frame, run_pyramid_downscale};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::{AFFINE_WORDS, MODEL_WORDS};
use crate::motion::{MAX_PYRAMID_LEVELS, MotionCtx};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::ChannelMode;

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

/// Fits one camera model per adjacent frame pair from the luma plane, into a model ring.
///
/// Each frame loses its local mean first, so a change of lighting does not swamp the match. Each
/// push matches the new frame against the one before it, fits a model to the block vectors,
/// matches again around that model and fits once more. The first match runs a deep search, so a
/// fast pan is found without a model to start from. Each model depends on its own pair alone, and
/// the first frame of a run writes identity.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct PairModelProducer {
    /// The search the refit match runs.
    ctx: MotionCtx,
    /// The deep search of the first match, on the same block grid as `ctx`.
    deep_ctx: MotionCtx,
    /// The luma width in pixels.
    width: u32,
    /// The luma height in pixels.
    height: u32,
    /// The sample format of every pushed plane.
    input: SampleFormat,
    /// The slots of the model ring.
    depth: u32,
    /// The model ring, [MODEL_WORDS] words per slot.
    models: GpuBuffer,
    /// The buffers the fit works in.
    scratch: FitScratch,
    /// The high-passed pyramid of the newest frame and the one before it.
    pyramid: GpuBuffer,
    /// One single-slot table per pyramid slot.
    slot_tables: Vec<GpuBuffer>,
    /// One single-entry gap table per ring slot.
    gap_tables: Vec<GpuBuffer>,
    /// The one-step prediction the refit match searches around.
    predictions: GpuBuffer,
    /// The pair's older-to-newer block vectors.
    field: GpuBuffer,
    /// Each block's winning SAD, window mean SAD and mean sample, one confidence stride apart.
    ///
    /// The mean sample is of the newer frame, which matches the older one on every still block.
    sad: GpuBuffer,
    /// The newest frame's normalised luma before the high-pass.
    luma: GpuBuffer,
    /// The newest frame's luma averaged along each row.
    luma_rows: GpuBuffer,
    /// The buffer bound for the plane the ingest never reads.
    plane_placeholder: GpuBuffer,
    /// The frames taken since the producer last started over.
    run: Option<ProducerRun>,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl PairModelProducer {
    /// A producer fitting `luma_width` by `luma_height` frames into a ring `depth` slots deep.
    pub(crate) fn new(
        client: &GpuClient,
        luma_width: u32,
        luma_height: u32,
        input: SampleFormat,
        depth: u32,
    ) -> Result<Self, GpuError> {
        let alignment = client.properties().storage_offset_alignment;
        let align = StorageAlign::new(alignment);
        let ctx = refit_ctx(luma_width, luma_height, align);
        let deep_ctx = acquisition_ctx(luma_width, luma_height, align);

        // Each level spans every frame slot before the next starts, so the shallow search reads the
        // deep pyramid's leading levels as its own.
        let levels = deep_ctx.pyramid_levels;
        let pyramid_pixels = pyramid_pixels_per_frame(luma_width, luma_height, levels, align);
        let pyramid_words = pyramid_pixels as u64 * u64::from(PYRAMID_SLOTS);

        let mut slot_tables = Vec::with_capacity(PYRAMID_SLOTS as usize);
        for slot in 0..PYRAMID_SLOTS {
            let table = client.upload_read_only(&[slot])?;
            slot_tables.push(table);
        }

        let mut gap_tables = Vec::with_capacity(depth as usize);
        for slot in 0..depth {
            let table = client.upload_read_only(&[slot])?;
            gap_tables.push(table);
        }

        let plane_bytes = u64::from(luma_width) * u64::from(luma_height) * WORD_BYTES;
        let field_bytes = ctx.pair_direction_bytes();
        let sad_bytes = 3 * ctx.confidence_bytes_per_neighbour();
        let predictions_bytes = u64::from(AFFINE_WORDS) * WORD_BYTES;
        let model_words = vec![0.0_f32; (depth * MODEL_WORDS) as usize];
        let scratch = FitScratch::new(client, ctx.blocks_x, ctx.blocks_y)?;

        Ok(Self {
            ctx,
            deep_ctx,
            width: luma_width,
            height: luma_height,
            input,
            depth,
            models: client.upload(&model_words)?,
            scratch,
            pyramid: client.alloc(pyramid_words * WORD_BYTES)?,
            slot_tables,
            gap_tables,
            predictions: client.alloc(predictions_bytes)?,
            field: client.alloc(field_bytes)?,
            sad: client.alloc(sad_bytes)?,
            luma: client.alloc(plane_bytes)?,
            luma_rows: client.alloc(plane_bytes)?,
            plane_placeholder: client.alloc(WORD_BYTES)?,
            run: None,
        })
    }

    /// The model ring, [MODEL_WORDS] words per slot.
    pub(crate) fn models(&self) -> &GpuBuffer {
        &self.models
    }

    /// The slots the pair model ring holds.
    #[cfg(test)]
    pub(crate) fn depth(&self) -> u32 {
        self.depth
    }

    /// Starts over, so the next frame pushed writes identity.
    pub(crate) fn reset(&mut self) {
        self.run = None;
    }

    /// Queues the fit of the pair from stream frame `frame - 1` to `frame` into its ring slot.
    ///
    /// `luma` is the frame's luma plane in the input sample format. A frame that does not follow
    /// the last one pushed starts a new run and writes identity.
    pub(crate) fn push(&mut self, client: &GpuClient, luma: &GpuBuffer, frame: u32) -> Result<(), GpuError> {
        let newer_slot = frame % PYRAMID_SLOTS;
        self.build_pyramid(client, luma, newer_slot)?;

        let slot = frame % self.depth;
        let run = self.run.filter(|run| run.continues_to(frame));
        let Some(run) = run else {
            self.run = Some(ProducerRun::start(frame));
            return run_model_identity(client, &self.models, slot);
        };

        self.run = Some(run.to(frame));

        let older_slot = (frame - 1) % PYRAMID_SLOTS;

        self.match_pair(client, &self.deep_ctx, older_slot, newer_slot, false)?;
        self.fit(client, None, slot)?;

        self.predict(client, slot)?;
        self.match_pair(client, &self.ctx, older_slot, newer_slot, true)?;

        self.fit(client, Some(slot), slot)
    }

    /// Normalises `luma`, measures its block means, and writes it high-passed into pyramid slot
    /// `slot` with its coarser levels.
    fn build_pyramid(&self, client: &GpuClient, luma: &GpuBuffer, slot: u32) -> Result<(), GpuError> {
        let pixels = self.width * self.height;
        let bias = ChannelMode::Luma.float_bias();
        let target = IngestTarget {
            ring: &self.luma,
            offset: 0,
            pixels,
            channels: 1,
            bias,
        };
        let planes = std::slice::from_ref(luma);
        ingest(client, planes, self.input, &self.plane_placeholder, target)?;

        run_block_means(client, &self.ctx, self.width, self.height, &self.luma, &self.sad)?;

        let pyramid_slot = PyramidSlot {
            width: self.width,
            height: self.height,
            frame_count: PYRAMID_SLOTS,
            slot,
            align: self.deep_ctx.align,
        };
        let level0 = pyramid_slot.range(&self.pyramid, 0);
        high_pass_into(
            client,
            &self.luma,
            &self.luma_rows,
            level0,
            self.width,
            self.height,
        )?;

        run_pyramid_downscale(
            client,
            &self.deep_ctx,
            self.width,
            self.height,
            PYRAMID_SLOTS,
            slot,
            &self.pyramid,
        )
    }

    /// Composes the one-step prediction of the model in ring slot `slot`.
    fn predict(&self, client: &GpuClient, slot: u32) -> Result<(), GpuError> {
        let gaps = &self.gap_tables[slot as usize];

        run_compose_models(client, &self.models, gaps, &self.predictions, 1, 0, 1)
    }

    /// Matches the older frame's blocks into the newer frame with the search of `ctx`, also around
    /// the prediction when `seeded`.
    ///
    /// The seeded match keeps its raw vectors, because the refit reads sub-pixel motion from how
    /// they spread between neighbouring whole pixels.
    fn match_pair(
        &self,
        client: &GpuClient,
        ctx: &MotionCtx,
        older_slot: u32,
        newer_slot: u32,
        seeded: bool,
    ) -> Result<(), GpuError> {
        let predictions = seeded.then_some(&self.predictions);
        let mv_len = ctx.pair_direction_len() as usize;
        let targets = MatchTargets {
            pyramid: &self.pyramid,
            frame_count: PYRAMID_SLOTS,
            centre_slot: older_slot,
            neighbour_slots: &self.slot_tables[newer_slot as usize],
            neighbours: 1,
            mv_field: &self.field,
            mv_len,
            predictions,
            sad: Some(&self.sad),
        };

        run_block_search(client, ctx, self.width, self.height, &targets)
    }

    /// Fits the matched field into ring slot `slot`, starting from ring slot `prior` when given.
    fn fit(&self, client: &GpuClient, prior: Option<u32>, slot: u32) -> Result<(), GpuError> {
        let field = FitField {
            field: &self.field,
            sad: &self.sad,
        };

        run_model_fit(
            client,
            &self.ctx,
            self.width,
            self.height,
            field,
            &self.scratch,
            prior,
            &self.models,
            slot,
        )
    }
}
