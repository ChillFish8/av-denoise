use super::gpu_align;
use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_sum_parity, assert_within};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
use crate::motion::block_match::{
    CoarseLevel,
    CoarseSearch,
    FineEntry,
    FineGeometry,
    FineSearch,
    MatchTargets,
    SeedGrid,
    coarse_level,
    coarse_variant,
    fine_variant,
    queue_coarse,
    queue_coarse_entry,
    queue_fine_entry,
    run_block_search,
};
use crate::motion::pyramid::run_pyramid_build;
use crate::motion::tests::runner::{CoarseJob, FineJob, FineOutput, IDENTITY_MODEL, MatchRunner, SearchJob};
use crate::motion::{MotionCtx, pyramid_pixels_per_frame};
use crate::testing::test_gpu_client;

/// Runs the rust-gpu entries.
///
/// A job with no production entry of its own runs the nearest one that gives the same vectors. A
/// search without predictions centres on the identity model, which adds no window, and a fine
/// search without a SAD output writes its SADs to a scratch buffer.
pub(crate) struct Runner {
    /// The rust-gpu client every launch runs on.
    client: GpuClient,
    /// The fine entry every fine job runs, or `None` for the production entry its shape names.
    fine_entry: Option<&'static KernelEntry>,
    /// The coarse entry every coarse job runs, or `None` for the production entry its shape names.
    coarse_entry: Option<&'static KernelEntry>,
}

impl Runner {
    pub(crate) fn new() -> Runner {
        Runner {
            client: test_gpu_client(),
            fine_entry: None,
            coarse_entry: None,
        }
    }

    /// A runner whose every fine job runs `kernel`.
    pub(crate) fn with_fine_entry(kernel: &'static KernelEntry) -> Runner {
        Runner {
            client: test_gpu_client(),
            fine_entry: Some(kernel),
            coarse_entry: None,
        }
    }

    /// A runner whose every coarse job runs `kernel`.
    pub(crate) fn with_coarse_entry(kernel: &'static KernelEntry) -> Runner {
        Runner {
            client: test_gpu_client(),
            fine_entry: None,
            coarse_entry: Some(kernel),
        }
    }

    pub(crate) fn client(&self) -> &GpuClient {
        &self.client
    }

    fn try_fine(&self, job: &FineJob<'_>) -> Result<FineOutput, GpuError> {
        let client = &self.client;
        let shape = job.shape;
        let neighbours = job.neighbour_slots.len() as u32;
        let frames = client.upload_read_only(job.frames)?;
        let neighbour_slots = client.upload_read_only(job.neighbour_slots)?;
        let mv_field = client.upload(job.field)?;
        let predictions = upload_predictions(client, job.predictions)?;

        let model_candidate = job.predictions.is_some();
        let plain = fine_variant(shape.blksize, shape.search_radius, false, model_candidate);
        let writes_sad = job.write_sad || plain.is_err();
        let sad_len = 2 * neighbours * job.conf_stride;
        let scratch = vec![f32::NAN; sad_len as usize];
        let sad_values = job.sad.unwrap_or(&scratch);
        let sad = client.upload(sad_values)?;

        let kernel = match self.fine_entry {
            Some(kernel) => kernel,
            None => {
                let variant = fine_variant(shape.blksize, shape.search_radius, writes_sad, model_candidate)?;
                variant.kernel
            },
        };
        let targets = MatchTargets {
            pyramid: &frames,
            frame_count: job.frames.len() as u32 / job.slot_pixels,
            centre_slot: job.centre_slot,
            neighbour_slots: &neighbour_slots,
            neighbours,
            mv_field: &mv_field,
            mv_len: job.field.len(),
            predictions: predictions.as_ref(),
            sad: writes_sad.then_some(&sad),
        };
        let geometry = FineGeometry {
            width: shape.width,
            height: shape.height,
            slot_pixels: job.slot_pixels,
            blksize: shape.blksize,
            step: shape.step,
            blocks_x: shape.blocks_x(),
            blocks_y: shape.blocks_y(),
            mv_stride: job.mv_stride,
            conf_stride: job.conf_stride,
        };
        let search = FineSearch {
            search_radius: shape.search_radius,
            use_seed: u32::from(job.use_seed),
        };
        let entry = FineEntry { kernel, search };
        queue_fine_entry(client, &geometry, &targets, entry)?;

        let vectors = client.read(&mv_field)?;
        let sad = match job.sad {
            Some(_) => client.read(&sad)?,
            None => Vec::new(),
        };

        Ok(FineOutput { vectors, sad })
    }

    fn try_coarse(&self, job: &CoarseJob<'_>) -> Result<Vec<i32>, GpuError> {
        let client = &self.client;
        let shape = job.shape;
        let neighbours = job.neighbour_slots.len();
        let frames = client.upload_read_only(job.frames)?;
        let neighbour_slots = client.upload_read_only(job.neighbour_slots)?;
        let mv_field = client.upload(job.field)?;

        let level = CoarseLevel {
            width: shape.level_width,
            height: shape.level_height,
            level_offset: job.level_offset,
            slot_pixels: job.slot_pixels,
            scale: shape.scale,
            blksize: shape.blksize,
            step: shape.step,
            blocks_x: shape.blocks_x(),
            blocks_y: shape.blocks_y(),
        };
        let identity = IDENTITY_MODEL.repeat(neighbours);
        let plain = coarse_variant(&level, shape.search_radius, false);
        let prediction_words = match (job.predictions, plain) {
            (Some(words), _) => Some(words),
            (None, Ok(_)) => None,
            (None, Err(_)) => Some(identity.as_slice()),
        };
        let predictions = upload_predictions(client, prediction_words)?;

        let slot_values = job.frames.len() as u32 - job.level_offset;
        let targets = MatchTargets {
            pyramid: &frames,
            frame_count: slot_values / job.slot_pixels,
            centre_slot: job.centre_slot,
            neighbour_slots: &neighbour_slots,
            neighbours: neighbours as u32,
            mv_field: &mv_field,
            mv_len: job.field.len(),
            predictions: predictions.as_ref(),
            sad: None,
        };
        let grid = SeedGrid {
            blocks_x: shape.fine_blocks_x,
            blocks_y: shape.fine_blocks_y,
            step: shape.fine_step,
            mv_stride: job.mv_stride,
        };
        let search = CoarseSearch {
            level,
            search_radius: shape.search_radius,
            grid,
        };
        match self.coarse_entry {
            Some(kernel) => queue_coarse_entry(client, kernel, &search, &targets)?,
            None => queue_coarse(client, &search, &targets)?,
        }

        client.read(&mv_field)
    }

    fn try_block_search(&self, job: &SearchJob<'_>) -> Result<Vec<i32>, GpuError> {
        let client = &self.client;
        let ctx = job.ctx;
        let ring = client.upload_read_only(job.frames)?;
        let pyramid_pixels = pyramid_pixels_per_frame(job.width, job.height, ctx.pyramid_levels, ctx.align);
        let pyramid_bytes = 2 * pyramid_pixels as u64 * WORD_BYTES;
        let pyramid = client.alloc(pyramid_bytes)?;

        for slot in 0..2 {
            run_pyramid_build(client, ctx, job.width, job.height, 2, slot, &ring, &pyramid, 1)?;
        }

        let neighbour_table = [1u32];
        let neighbour_slots = client.upload_read_only(&neighbour_table)?;
        let mv_len = ctx.mv_stride() as usize;
        let zeros = vec![0i32; mv_len];
        let mv_field = client.upload(&zeros)?;

        let prediction_words = search_predictions(ctx, job);
        let predictions = upload_predictions(client, prediction_words)?;
        let model_candidate = prediction_words.is_some();
        let plain = fine_variant(ctx.blksize, ctx.search_radius, false, model_candidate);
        let sad_len = 2 * ctx.conf_stride() as usize;
        let scratch = vec![f32::NAN; sad_len];
        let sad = client.upload(&scratch)?;

        let targets = MatchTargets {
            pyramid: &pyramid,
            frame_count: 2,
            centre_slot: 0,
            neighbour_slots: &neighbour_slots,
            neighbours: 1,
            mv_field: &mv_field,
            mv_len,
            predictions: predictions.as_ref(),
            sad: plain.is_err().then_some(&sad),
        };
        run_block_search(client, ctx, job.width, job.height, &targets)?;

        client.read(&mv_field)
    }
}

impl MatchRunner for Runner {
    fn fine(&self, job: &FineJob<'_>) -> FineOutput {
        let output = self.try_fine(job);
        output.expect("the rust-gpu fine match runs")
    }

    fn coarse(&self, job: &CoarseJob<'_>) -> Vec<i32> {
        let field = self.try_coarse(job);
        field.expect("the rust-gpu coarse match runs")
    }

    fn block_search(&self, job: &SearchJob<'_>) -> Vec<i32> {
        let field = self.try_block_search(job);
        field.expect("the rust-gpu block search runs")
    }

    fn align(&self) -> StorageAlign {
        gpu_align(&self.client)
    }

    fn assert_sad_parity(&self, label: &str, expected: &[f32], got: &[f32]) {
        if self.fine_entry.is_some() {
            let api = self.client.api();
            assert_sum_parity(api, label, expected, got);
            return;
        }

        // The 64-thread fine matcher splits even and odd rows across two lanes before adding them,
        // so its f32 sum rounds within a few ULPs of the sequential 16-row CPU sum.
        let largest = expected.iter().copied().fold(0.0_f32, f32::max);
        let tolerance = (largest * 1.0e-5).max(1.0e-6);
        assert_within(label, expected, got, tolerance);
    }
}

/// The predictions `job`'s search runs with, the identity model when its coarse pass needs one.
fn search_predictions<'a>(ctx: &MotionCtx, job: &SearchJob<'a>) -> Option<&'a [f32]> {
    if job.predictions.is_some() {
        return job.predictions;
    }

    let level = coarse_level(ctx, job.width, job.height, 2)?;
    let plain = coarse_variant(&level, ctx.coarse_search_radius, false);
    if plain.is_ok() {
        return None;
    }

    Some(&IDENTITY_MODEL)
}

fn upload_predictions(client: &GpuClient, words: Option<&[f32]>) -> Result<Option<GpuBuffer>, GpuError> {
    let Some(words) = words else {
        return Ok(None);
    };

    let buffer = client.upload_read_only(words)?;
    Ok(Some(buffer))
}
