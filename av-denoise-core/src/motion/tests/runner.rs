use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
use crate::motion::kernels::{
    BLOCK_MATCH_THREADS,
    coarse_match_threads,
    mc_block_match_coarse,
    mc_block_match_fine,
};
use crate::motion::{MatchTargets, MotionCtx, pyramid_pixels_per_frame, run_block_search, run_pyramid_build};
use crate::tune::gpu::{bind, read_f32, read_i32, zeroed_words};
use crate::tune::tests::fixtures::upload;
use crate::tune::tests::runtime::test_client;

/// The storage alignment of every CubeCL pyramid slot in these tests.
const CUBECL_ALIGN_BYTES: u64 = 32;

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

/// Runs the CubeCL kernels.
pub(crate) struct CubeclRunner {
    /// The CubeCL client every launch runs on.
    client: Client,
    /// The threads of every workgroup, or `None` for the ones production launches.
    threads: Option<u32>,
}

impl CubeclRunner {
    pub(crate) fn new() -> CubeclRunner {
        CubeclRunner {
            client: test_client(),
            threads: None,
        }
    }

    /// A runner whose every workgroup has `threads` threads.
    pub(crate) fn with_threads(threads: u32) -> CubeclRunner {
        CubeclRunner {
            client: test_client(),
            threads: Some(threads),
        }
    }
}

impl MatchRunner for CubeclRunner {
    fn fine(&self, job: &FineJob<'_>) -> FineOutput {
        let client = &self.client;
        let shape = job.shape;
        let frames = upload(client, job.frames);
        let slot_bytes = u32::as_bytes(job.neighbour_slots);
        let neighbour_slots = client.create_from_slice(slot_bytes);
        let field_bytes = i32::as_bytes(job.field);
        let mv_field = client.create_from_slice(field_bytes);
        let placeholder = [0.0f32];
        let predictions = job.predictions.unwrap_or(&placeholder);
        let prediction_words = upload(client, predictions);
        let sad_values = job.sad.unwrap_or(&placeholder);
        let sad = upload(client, sad_values);

        let neighbours = job.neighbour_slots.len() as u32;
        let threads = self.threads.unwrap_or(BLOCK_MATCH_THREADS);
        let blocks_x = shape.blocks_x();
        let blocks_y = shape.blocks_y();
        let cube_count = CubeCount::new_3d(blocks_x, blocks_y, neighbours);
        let cube_dim = CubeDim::new_1d(threads);
        let use_seed = u32::from(job.use_seed);
        let model_candidate = job.predictions.is_some();
        let frames_arg = bind(&frames, job.frames.len());
        let slots_arg = bind(&neighbour_slots, job.neighbour_slots.len());
        let field_arg = bind(&mv_field, job.field.len());
        let sad_arg = bind(&sad, sad_values.len());
        let predictions_arg = bind(&prediction_words, predictions.len());

        // SAFETY: every binding covers the values its buffer was allocated with.
        unsafe {
            mc_block_match_fine::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                frames_arg,
                slots_arg,
                field_arg,
                sad_arg,
                predictions_arg,
                job.centre_slot,
                job.write_sad,
                model_candidate,
                shape.width,
                shape.height,
                job.slot_pixels,
                shape.blksize,
                shape.step,
                shape.search_radius,
                use_seed,
                blocks_x,
                job.mv_stride,
                job.conf_stride,
            );
        }

        let vectors = read_i32(client, &mv_field, job.field.len()).expect("the field reads back");
        let sad = match job.sad {
            Some(values) => read_f32(client, &sad, values.len()).expect("the SAD reads back"),
            None => Vec::new(),
        };

        FineOutput { vectors, sad }
    }

    fn coarse(&self, job: &CoarseJob<'_>) -> Vec<i32> {
        let client = &self.client;
        let shape = job.shape;
        let frames = upload(client, job.frames);
        let slot_bytes = u32::as_bytes(job.neighbour_slots);
        let neighbour_slots = client.create_from_slice(slot_bytes);
        let field_bytes = i32::as_bytes(job.field);
        let mv_field = client.create_from_slice(field_bytes);
        let placeholder = [0.0f32];
        let predictions = job.predictions.unwrap_or(&placeholder);
        let prediction_words = upload(client, predictions);

        let neighbours = job.neighbour_slots.len() as u32;
        let production_threads = coarse_match_threads(shape.search_radius);
        let threads = self.threads.unwrap_or(production_threads);
        let blocks_x = shape.blocks_x();
        let blocks_y = shape.blocks_y();
        let cube_count = CubeCount::new_3d(blocks_x, blocks_y, neighbours);
        let cube_dim = CubeDim::new_1d(threads);
        let model_candidate = job.predictions.is_some();
        let frames_arg = bind(&frames, job.frames.len());
        let slots_arg = bind(&neighbour_slots, job.neighbour_slots.len());
        let field_arg = bind(&mv_field, job.field.len());
        let predictions_arg = bind(&prediction_words, predictions.len());

        // SAFETY: every binding covers the values its buffer was allocated with.
        unsafe {
            mc_block_match_coarse::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                frames_arg,
                slots_arg,
                field_arg,
                predictions_arg,
                job.centre_slot,
                model_candidate,
                shape.level_width,
                shape.level_height,
                job.level_offset,
                job.slot_pixels,
                shape.blksize,
                shape.step,
                shape.search_radius,
                shape.scale,
                shape.fine_blocks_x,
                shape.fine_blocks_y,
                shape.fine_step,
                job.mv_stride,
            );
        }

        read_i32(client, &mv_field, job.field.len()).expect("the field reads back")
    }

    fn block_search(&self, job: &SearchJob<'_>) -> Vec<i32> {
        let client = &self.client;
        let ctx = job.ctx;
        let ring = upload(client, job.frames);
        let pyramid_pixels = pyramid_pixels_per_frame(job.width, job.height, ctx.pyramid_levels, ctx.align);
        let pyramid = client.empty(2 * pyramid_pixels * size_of::<f32>());

        for slot in 0..2 {
            let built = run_pyramid_build(client, ctx, job.width, job.height, 2, slot, &ring, &pyramid, 1);
            built.expect("the pyramid builds");
        }

        let neighbour_table = [1u32];
        let neighbour_bytes = u32::as_bytes(&neighbour_table);
        let neighbour_slots = client.create_from_slice(neighbour_bytes);
        let mv_len = ctx.mv_stride() as usize;
        let mv_field = zeroed_words(client, mv_len);
        let predictions = job.predictions.map(|words| upload(client, words));

        let targets = MatchTargets {
            pyramid: &pyramid,
            frame_count: 2,
            centre_slot: 0,
            neighbour_slots: &neighbour_slots,
            neighbours: 1,
            mv_field: &mv_field,
            mv_len,
            predictions: predictions.as_ref(),
            sad: None,
        };
        run_block_search(client, ctx, job.width, job.height, &targets);

        read_i32(client, &mv_field, mv_len).expect("the field reads back")
    }

    fn align(&self) -> StorageAlign {
        StorageAlign::new(CUBECL_ALIGN_BYTES)
    }

    fn assert_sad_parity(&self, label: &str, expected: &[f32], got: &[f32]) {
        let expected_bits: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();
        let got_bits: Vec<u32> = got.iter().map(|value| value.to_bits()).collect();
        assert_eq!(got_bits, expected_bits, "{label}");
    }
}
