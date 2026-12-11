use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::gpu::compose::run_compose_models;
use crate::motion::gpu::fit::{GpuFitField, GpuFitLaunch, GpuFitScratch, run_model_fit};
use crate::motion::{
    AFFINE_WORDS,
    FIT_INLIER_CAP,
    FIT_STAGE_GATE,
    FIT_STAGE_POLISH,
    FIT_STAGE_SCORE,
    FIT_STAGE_SOLVE,
    FIT_STAGE_WEIGH,
    MODEL_WORDS,
    MotionCtx,
    compose_gaps,
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const FIT_BLKSIZE: u32 = 16;
const FIT_STEP: u32 = 8;
const FIT_SEARCH_RADIUS: u32 = 4;
const FIT_LEVELS: u32 = 2;
const FIT_RING_DEPTH: u32 = 4;
const PRIOR_SLOT: u32 = 0;
const FIT_SLOT: u32 = 1;
const SOLVE_SCALE: f32 = 4.0;
const PAN_X: f64 = 3.0;
const PAN_Y: f64 = -2.0;
const ROLL: f64 = 0.004;
const ZOOM: f64 = 1.002;
const GROUP_VECTOR: [i32; 2] = [-9, 5];
const GROUP_COLUMNS: std::ops::Range<u32> = 40..80;
const GROUP_ROWS: std::ops::Range<u32> = 30..60;
const COMPOSE_RING_DEPTH: u32 = 32;
const COMPOSE_FIRST_FRAME: u32 = 100;
const STAGE_NAMES: [&str; 5] = ["weigh", "gate", "solve", "polish", "score"];

/// One fit launch a bench row times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitRow {
    Bands,
    Sums(u32),
    Finish(u32),
    Chain,
}

impl FitRow {
    pub const ALL: [FitRow; 12] = [
        FitRow::Bands,
        FitRow::Sums(FIT_STAGE_WEIGH),
        FitRow::Sums(FIT_STAGE_GATE),
        FitRow::Sums(FIT_STAGE_SOLVE),
        FitRow::Sums(FIT_STAGE_POLISH),
        FitRow::Sums(FIT_STAGE_SCORE),
        FitRow::Finish(FIT_STAGE_WEIGH),
        FitRow::Finish(FIT_STAGE_GATE),
        FitRow::Finish(FIT_STAGE_SOLVE),
        FitRow::Finish(FIT_STAGE_POLISH),
        FitRow::Finish(FIT_STAGE_SCORE),
        FitRow::Chain,
    ];

    pub fn name(self) -> String {
        match self {
            FitRow::Bands => "mc_fit_bands_1080p".to_string(),
            FitRow::Sums(stage) => {
                let stage_name = STAGE_NAMES[stage as usize];
                format!("mc_fit_sums_{stage_name}_1080p")
            },
            FitRow::Finish(stage) => {
                let stage_name = STAGE_NAMES[stage as usize];
                format!("mc_fit_finish_{stage_name}_1080p")
            },
            FitRow::Chain => "mc_fit_chain_1080p".to_string(),
        }
    }
}

fn stage_scale(stage: u32) -> f32 {
    match stage {
        FIT_STAGE_SOLVE => SOLVE_SCALE,
        _ => FIT_INLIER_CAP,
    }
}

struct FitInputs {
    ctx: MotionCtx,
    pair: Vec<i32>,
    sad: Vec<f32>,
    ring: Vec<f32>,
}

impl FitInputs {
    fn new(align: StorageAlign) -> Self {
        let ctx = MotionCtx::new(
            FIT_BLKSIZE,
            FIT_STEP,
            FIT_SEARCH_RADIUS,
            FIT_LEVELS,
            WIDTH,
            HEIGHT,
            align,
        );
        let pair = pair_words(&ctx);
        let sad = sad_words(&ctx);
        let ring = prior_ring();

        Self { ctx, pair, sad, ring }
    }
}

fn hashed_unit(index: u32, seed: u32) -> f32 {
    let mut state = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    state ^= state >> 16;
    state = state.wrapping_mul(0x7FEB_352D);
    state ^= state >> 15;

    (state >> 8) as f32 / (1u32 << 24) as f32
}

#[derive(Clone, Copy)]
struct CameraTerms {
    a: f64,
    b: f64,
}

impl CameraTerms {
    fn camera() -> Self {
        let roll_cos = ROLL.cos();
        let roll_sin = ROLL.sin();

        Self {
            a: ZOOM * roll_cos,
            b: ZOOM * roll_sin,
        }
    }
}

fn pair_words(ctx: &MotionCtx) -> Vec<i32> {
    let stride_bytes = ctx.pair_direction_bytes() as usize;
    let stride = stride_bytes / size_of::<i32>();
    let mut values = vec![0i32; 2 * stride];
    let CameraTerms { a, b } = CameraTerms::camera();
    let half = f64::from(ctx.blksize) / 2.0;
    let centre_x = f64::from(WIDTH) / 2.0;
    let centre_y = f64::from(HEIGHT) / 2.0;

    for row in 0..ctx.blocks_y {
        for col in 0..ctx.blocks_x {
            let block = (row * ctx.blocks_x + col) as usize;
            let point_x = f64::from(col * ctx.step) + half - centre_x;
            let point_y = f64::from(row * ctx.step) + half - centre_y;
            let moved_x = (a - 1.0) * point_x - b * point_y + PAN_X;
            let moved_y = b * point_x + (a - 1.0) * point_y + PAN_Y;
            let rounded_x = moved_x.round();
            let rounded_y = moved_y.round();
            let camera_vector = [rounded_x as i32, rounded_y as i32];
            let in_group = GROUP_COLUMNS.contains(&col) && GROUP_ROWS.contains(&row);
            let vector = if in_group { GROUP_VECTOR } else { camera_vector };

            values[2 * block] = vector[0];
            values[2 * block + 1] = vector[1];
        }
    }

    values
}

fn sad_words(ctx: &MotionCtx) -> Vec<f32> {
    let stride = ctx.conf_stride() as usize;
    let blocks = ctx.blocks_x * ctx.blocks_y;
    let mut values = vec![0.0f32; 3 * stride];

    for block in 0..blocks {
        let index = block as usize;
        let best = 1.0 + 4.0 * hashed_unit(block, 1);
        let contrast = 2.0 + hashed_unit(block, 2);
        values[index] = best;
        values[stride + index] = best * contrast;
        values[2 * stride + index] = 0.25 + 0.5 * hashed_unit(block, 3);
    }

    values
}

fn prior_ring() -> Vec<f32> {
    let mut words = vec![0.0f32; (FIT_RING_DEPTH * MODEL_WORDS) as usize];
    let CameraTerms { a, b } = CameraTerms::camera();
    let centre_x = f64::from(WIDTH) / 2.0;
    let centre_y = f64::from(HEIGHT) / 2.0;
    let mapped_x = a * centre_x - b * centre_y;
    let mapped_y = b * centre_x + a * centre_y;
    let tx = PAN_X + centre_x - mapped_x;
    let ty = PAN_Y + centre_y - mapped_y;
    let base = (PRIOR_SLOT * MODEL_WORDS) as usize;

    words[base] = a as f32;
    words[base + 1] = b as f32;
    words[base + 2] = tx as f32;
    words[base + 3] = ty as f32;
    words[base + 4] = 1.0;

    words
}

/// The rust-gpu buffers of one benched fit, with one whole fit already run through them.
pub struct GpuFitFixture {
    ctx: MotionCtx,
    pair: GpuBuffer,
    sad: GpuBuffer,
    scratch: GpuFitScratch,
    ring: GpuBuffer,
}

impl GpuFitFixture {
    pub fn new(client: &GpuClient) -> Result<Self, GpuError> {
        let align = StorageAlign::from_gpu_client(client);
        let inputs = FitInputs::new(align);
        let pair = client.upload(&inputs.pair)?;
        let sad = client.upload(&inputs.sad)?;
        let ring = client.upload(&inputs.ring)?;
        let scratch = GpuFitScratch::new(client, inputs.ctx.blocks_x, inputs.ctx.blocks_y)?;

        let fixture = Self {
            ctx: inputs.ctx,
            pair,
            sad,
            scratch,
            ring,
        };
        fixture.run(client, FitRow::Chain)?;

        Ok(fixture)
    }

    /// Queues `row`'s dispatches.
    pub fn run(&self, client: &GpuClient, row: FitRow) -> Result<(), GpuError> {
        let field = GpuFitField {
            field: &self.pair,
            sad: &self.sad,
        };

        if row == FitRow::Chain {
            return run_model_fit(
                client,
                &self.ctx,
                WIDTH,
                HEIGHT,
                field,
                &self.scratch,
                Some(PRIOR_SLOT),
                &self.ring,
                FIT_SLOT,
            );
        }

        let launch = GpuFitLaunch {
            client,
            ctx: &self.ctx,
            width: WIDTH,
            height: HEIGHT,
            field,
            scratch: &self.scratch,
            models: &self.ring,
            prior_slot: PRIOR_SLOT,
            slot: FIT_SLOT,
        };

        match row {
            FitRow::Bands => launch.bands(),
            FitRow::Sums(stage) => {
                let scale = stage_scale(stage);
                launch.sums(stage, scale)
            },
            FitRow::Finish(stage) => launch.finish(stage),
            FitRow::Chain => Ok(()),
        }
    }
}

/// One production shape of the composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposeRow {
    pub neighbours: u32,
    pub max_steps: u32,
    pub past_neighbours: u32,
}

impl ComposeRow {
    pub const ALL: [ComposeRow; 3] = [
        ComposeRow {
            neighbours: 1,
            max_steps: 1,
            past_neighbours: 0,
        },
        ComposeRow {
            neighbours: 16,
            max_steps: 1,
            past_neighbours: 0,
        },
        ComposeRow {
            neighbours: 16,
            max_steps: 16,
            past_neighbours: 8,
        },
    ];

    pub fn name(self) -> String {
        let neighbours = self.neighbours;
        let max_steps = self.max_steps;
        format!("mc_compose_models_n{neighbours}_s{max_steps}")
    }

    fn gaps(self) -> Vec<u32> {
        let frame_count = self.neighbours + 1;
        let last_frame = COMPOSE_FIRST_FRAME + frame_count;
        let frames: Vec<u32> = (COMPOSE_FIRST_FRAME..last_frame).collect();
        let centre = self.past_neighbours as usize;
        let max_steps = self.max_steps as usize;

        if max_steps > 1 {
            return compose_gaps(&frames, centre, max_steps, COMPOSE_RING_DEPTH);
        }

        frames
            .windows(2)
            .flat_map(|pair| compose_gaps(pair, 0, 1, COMPOSE_RING_DEPTH))
            .collect()
    }
}

fn compose_ring() -> Vec<f32> {
    let mut words = Vec::with_capacity((COMPOSE_RING_DEPTH * MODEL_WORDS) as usize);
    for slot in 0..COMPOSE_RING_DEPTH {
        let a = 1.0 + 0.002 * (hashed_unit(slot, 4) - 0.5);
        let b = 0.004 * (hashed_unit(slot, 5) - 0.5);
        let tx = 8.0 * (hashed_unit(slot, 6) - 0.5);
        let ty = 8.0 * (hashed_unit(slot, 7) - 0.5);
        words.extend_from_slice(&[a, b, tx, ty, 1.0]);
    }

    words
}

/// The rust-gpu buffers of one benched composition.
pub struct GpuComposeFixture {
    ring: GpuBuffer,
    gaps: GpuBuffer,
    out: GpuBuffer,
}

impl GpuComposeFixture {
    pub fn new(client: &GpuClient, row: ComposeRow) -> Result<Self, GpuError> {
        let ring_words = compose_ring();
        let gap_table = row.gaps();
        let out_words = vec![0.0f32; (row.neighbours * AFFINE_WORDS) as usize];

        Ok(Self {
            ring: client.upload(&ring_words)?,
            gaps: client.upload(&gap_table)?,
            out: client.upload(&out_words)?,
        })
    }

    pub fn run(&self, client: &GpuClient, row: ComposeRow) -> Result<(), GpuError> {
        run_compose_models(
            client,
            &self.ring,
            &self.gaps,
            &self.out,
            row.neighbours,
            row.past_neighbours,
            row.max_steps,
        )
    }
}
