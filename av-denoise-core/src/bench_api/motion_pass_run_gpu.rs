use super::motion_pass::CutFlagsWords;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::gpu::pass::cut::{CutWindow, GpuCutOutputs, GpuStepCache, run_cut_flags};
use crate::motion::gpu::pass::run::{GpuMotionPass, GpuWindowFrames};
use crate::motion::pass::constants::POOLED_WORDS;
use crate::motion::pass::params::PassParams;
use crate::motion::pass::ring::PAIR_STATS_WORDS;

/// The temporal radius the pass run bench measures.
const RUN_RADIUS: u32 = 2;

/// The camera model that moves nothing.
const IDENTITY: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The cut flags of a radius 2 window over the pair cache of [CutFlagsWords], on rust-gpu.
pub struct BenchCutFlags {
    /// The adjacent pairs of the window.
    steps: u32,
    /// The level-1 blocks of each pair.
    blocks: u32,
    /// Each pair's stats.
    stats: GpuBuffer,
    /// Each pair's level-1 costs.
    costs: GpuBuffer,
    /// Each pair's level-1 unrelated energies.
    unrelated: GpuBuffer,
    /// Each pair's least part energies.
    parts: GpuBuffer,
    /// The ring stats of one centre, one slice per pair.
    ring_stats: GpuBuffer,
    /// The pooled quick stats.
    pooled: GpuBuffer,
}

impl BenchCutFlags {
    /// Uploads `words` and allocates the outputs.
    pub fn new(client: &GpuClient, words: &CutFlagsWords) -> Result<Self, GpuError> {
        let ring_bytes = u64::from(words.steps) * PAIR_STATS_WORDS * WORD_BYTES;
        let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;

        Ok(Self {
            steps: words.steps,
            blocks: words.blocks,
            stats: client.upload(&words.stats)?,
            costs: client.upload(&words.costs)?,
            unrelated: client.upload(&words.unrelated)?,
            parts: client.upload(&words.parts)?,
            ring_stats: client.alloc(ring_bytes)?,
            pooled: client.alloc(pooled_bytes)?,
        })
    }

    /// Queues the cut flags once, with the centre in the middle of the window.
    pub fn run(&self, client: &GpuClient) -> Result<(), GpuError> {
        let stats_stride = PAIR_STATS_WORDS as u32;
        let cache = GpuStepCache {
            stats: &self.stats,
            costs: &self.costs,
            unrelated: &self.unrelated,
            parts: &self.parts,
            slots: self.steps,
            stats_stride,
            cost_stride: self.blocks,
            level_blocks: self.blocks,
        };
        let window = CutWindow {
            first_slot: 0,
            frames: self.steps + 1,
            centre_index: self.steps / 2,
        };
        let outputs = GpuCutOutputs {
            ring_stats: self.ring_stats.whole(),
            stats_stride,
            span: self.steps,
            pooled: &self.pooled,
        };
        let params = PassParams::default();

        run_cut_flags(client, &cache, &window, &outputs, &params)
    }
}

/// A stream of frames and a rust-gpu motion pass that runs one more centre per launch.
pub struct BenchPassRun {
    /// The pass, its ring one window deep.
    pass: GpuMotionPass,
    /// The frames the stream cycles through.
    frames: Vec<GpuBuffer>,
    /// One identity model per lag of a window.
    lag_cameras: GpuBuffer,
    /// One identity model per adjacent pair of a window.
    step_cameras: GpuBuffer,
    /// The centre the last launch ran.
    centre: u64,
}

impl BenchPassRun {
    /// Cycles through `frames` with identity cameras, and runs the first centre so each launch
    /// blurs one new frame and measures one new pair.
    ///
    /// The grain stats reduce on `cube_threads` threads.
    pub fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        frames: &[&[f32]],
        cube_threads: u32,
    ) -> Result<Self, anyhow::Error> {
        let depth = 2 * RUN_RADIUS + 1;
        let params = PassParams::default();
        let pass = GpuMotionPass::new(client, width, height, RUN_RADIUS, depth, params, cube_threads)?;

        let mut buffers = Vec::with_capacity(frames.len());
        for frame in frames {
            let buffer = client.upload(frame)?;
            buffers.push(buffer);
        }

        let camera_words: Vec<f32> = (0..2 * RUN_RADIUS).flat_map(|_| IDENTITY).collect();
        let lag_cameras = client.upload(&camera_words)?;
        let step_cameras = client.upload(&camera_words)?;

        let mut run = Self {
            pass,
            frames: buffers,
            lag_cameras,
            step_cameras,
            centre: u64::from(RUN_RADIUS),
        };
        run.run(client)?;

        Ok(run)
    }

    /// Queues the pass for the next centre frame.
    pub fn launch(&mut self, client: &GpuClient) -> Result<(), anyhow::Error> {
        self.centre += 1;

        self.run(client)
    }

    fn run(&mut self, client: &GpuClient) -> Result<(), anyhow::Error> {
        let reach = u64::from(RUN_RADIUS);
        let first = self.centre - reach;
        let last = self.centre + reach;
        let cycle = self.frames.len() as u64;
        for frame in first..=last {
            let index = (frame % cycle) as usize;
            self.pass.add_frame(client, frame, &self.frames[index])?;
        }

        let window = GpuWindowFrames {
            first,
            frames: (last + 1 - first) as u32,
            lag_cameras: &self.lag_cameras,
            step_cameras: &self.step_cameras,
        };

        self.pass.run_centre(client, self.centre, &window)
    }
}
