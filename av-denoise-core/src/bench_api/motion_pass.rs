use std::fs;
use std::path::Path;

use anyhow::{Context, ensure};
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::align::StorageAlign;
use crate::engine::{DevicePlane, SampleFormat};
use crate::motion::PairModelProducer;
use crate::motion::pass::fine::{FineInputs, run_recalculate, run_subpixel};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::{LevelGuide, coarse_dims, gaussian_weights, run_downsample};
use crate::motion::pass::kernels::{CUT_UNITS, POOLED_WORDS, pass_cut_flags};
use crate::motion::pass::params::{COARSE, FINE, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, PassRing, RingLayout, pass_reach, window_lags};
use crate::motion::pass::run::{MotionPass, WindowFrames};
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};
use crate::motion::pass::stats::{
    Level3Inputs,
    QuickInputs,
    StatsScratch,
    run_level3_stats,
    run_quick_noise,
};
use crate::motion::pass::unrelated::{UnrelatedInputs, UnrelatedOutputs, run_unrelated_energy};
use crate::nl4d::params::Nl4dParams;
use crate::nlmeans::denoiser::{PassCameras, lookahead_depth_for, pass_window, ring_depth};

/// Camera model slots kept beyond one pass window.
const MODEL_MARGIN: u32 = 2;

/// The grain variance the fixtures report, white grain of 4 code values on the blur 1.0 guide.
const FIXTURE_V: f32 = 2.0e-5;

/// The grain area the fixtures report, white grain on the blur 1.0 guide.
const FIXTURE_AREA: f32 = 60.0;

/// The block size of motion pass level `level_index`, where 0 is the coarsest.
pub fn pass_level_block(level_index: usize) -> u32 {
    LEVELS[level_index].block
}

/// The motion pass levels from coarsest to finest.
pub fn pass_level_count() -> usize {
    LEVELS.len()
}

/// The pixels between neighbouring blocks of motion pass level `level_index`.
pub fn pass_level_step(level_index: usize) -> u32 {
    LEVELS[level_index].step
}

/// The pixels between neighbouring fine blocks.
pub fn pass_fine_step() -> u32 {
    FINE.step
}

/// The quantile of the quick estimate's block variances that becomes `quick_v`.
pub fn pass_guide_quantile() -> f32 {
    PassParams::default().guide_quantile
}

/// The block grid of motion pass level `level_index` over a `width` by `height` frame, as blocks
/// across and down.
pub fn pass_level_grid_dims(level_index: usize, width: u32, height: u32) -> (u32, u32) {
    let grid = PassGrid::for_level(width, height, &LEVELS[level_index]);

    (grid.blocks_x, grid.blocks_y)
}

/// The normalised Gaussian taps of motion pass level `level_index`'s guide blur.
pub fn pass_level_weights(level_index: usize) -> Vec<f32> {
    let level = LEVELS[level_index];
    gaussian_weights(level.blur)
}

/// One frame plane and the guide one motion pass level builds from it.
#[derive(Clone)]
pub struct PassGuideFixture {
    builder: LevelGuide,
    width: u32,
    height: u32,
    plane: Handle,
    scratch: Handle,
    guide: Handle,
}

impl PassGuideFixture {
    pub fn new(client: &Client, width: u32, height: u32, plane: &[f32], level_index: usize) -> Self {
        let level = LEVELS[level_index];
        let builder = LevelGuide::new(client, &level);
        let plane_bytes = f32::as_bytes(plane);
        let plane = client.create_from_slice(plane_bytes);
        let plane_len = (width * height) as usize;
        let scratch = client.empty(plane_len * size_of::<f32>());
        let guide = client.empty(plane_len * size_of::<f32>());

        Self {
            builder,
            width,
            height,
            plane,
            scratch,
            guide,
        }
    }

    pub fn launch(&self, client: &Client) {
        self.builder.run(
            client,
            &self.plane,
            self.width,
            self.height,
            &self.scratch,
            &self.guide,
        );
    }
}

/// One frame's level-1 guide and the coarse guide averaged down from it.
#[derive(Clone)]
pub struct PassDownsampleFixture {
    width: u32,
    height: u32,
    guide: Handle,
    coarse: Handle,
}

impl PassDownsampleFixture {
    pub fn new(client: &Client, width: u32, height: u32, plane: &[f32]) -> Self {
        let plane_bytes = f32::as_bytes(plane);
        let plane = client.create_from_slice(plane_bytes);
        let guide = level_guide(client, &plane, width, height, &LEVELS[0]);
        let (coarse_width, coarse_height) = coarse_dims(width, height);
        let coarse_len = (coarse_width * coarse_height) as usize;
        let coarse = client.empty(coarse_len * size_of::<f32>());

        Self {
            width,
            height,
            guide,
            coarse,
        }
    }

    pub fn launch(&self, client: &Client) {
        run_downsample(client, &self.guide, self.width, self.height, &self.coarse);
    }
}

/// Which motion pass level a [PassSearchFixture] searches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassSearchLevel {
    /// The coarse level before level 1.
    Coarse,
    /// Level `index + 1` of levels 1 to 3.
    Level(usize),
}

/// Where a [PassSearchFixture]'s level starts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FixtureStarts {
    Coarse,
    Camera,
    Parent,
}

/// A frame pair's guides and buffers for one motion pass level's search, seeded by the coarser
/// levels.
#[derive(Clone)]
pub struct PassSearchFixture {
    level: LevelSpec,
    starts: FixtureStarts,
    width: u32,
    height: u32,
    centre: Handle,
    neighbour: Handle,
    parent: Option<Handle>,
    unused: Handle,
    camera: Handle,
    stats: Handle,
    vectors: Handle,
    costs: Handle,
}

impl PassSearchFixture {
    /// Builds the guides of every level up to `level` and runs the coarser levels once to seed
    /// it, with an identity camera.
    pub fn new(
        client: &Client,
        width: u32,
        height: u32,
        centre: &[f32],
        neighbour: &[f32],
        level: PassSearchLevel,
    ) -> Result<Self, anyhow::Error> {
        let centre_bytes = f32::as_bytes(centre);
        let centre_plane = client.create_from_slice(centre_bytes);
        let neighbour_bytes = f32::as_bytes(neighbour);
        let neighbour_plane = client.create_from_slice(neighbour_bytes);
        let camera_words = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
        let camera_bytes = f32::as_bytes(&camera_words);
        let camera = client.create_from_slice(camera_bytes);
        let stats_words = [FIXTURE_V, FIXTURE_AREA, FIXTURE_V, FIXTURE_AREA, 0.0];
        let stats_bytes = f32::as_bytes(&stats_words);
        let stats = client.create_from_slice(stats_bytes);
        let unused = client.empty(size_of::<i32>());

        let (coarse_width, coarse_height) = coarse_dims(width, height);
        let coarse_len = (coarse_width * coarse_height) as usize;
        let first_centre = level_guide(client, &centre_plane, width, height, &LEVELS[0]);
        let first_neighbour = level_guide(client, &neighbour_plane, width, height, &LEVELS[0]);
        let coarse_centre = client.empty(coarse_len * size_of::<f32>());
        let coarse_neighbour = client.empty(coarse_len * size_of::<f32>());
        run_downsample(client, &first_centre, width, height, &coarse_centre);
        run_downsample(client, &first_neighbour, width, height, &coarse_neighbour);

        let coarse_grid = PassGrid::for_level(coarse_width, coarse_height, &COARSE);
        let coarse_blocks = coarse_grid.blocks() as usize;
        let coarse_vectors = client.empty(coarse_blocks * 2 * size_of::<i32>());
        let coarse_costs = client.empty(coarse_blocks * size_of::<f32>());
        let coarse = Self {
            level: COARSE,
            starts: FixtureStarts::Coarse,
            width: coarse_width,
            height: coarse_height,
            centre: coarse_centre,
            neighbour: coarse_neighbour,
            parent: None,
            unused: unused.clone(),
            camera: camera.clone(),
            stats: stats.clone(),
            vectors: coarse_vectors,
            costs: coarse_costs,
        };
        coarse.launch(client)?;

        let PassSearchLevel::Level(level_index) = level else {
            return Ok(coarse);
        };

        let mut fixture = coarse;
        for (index, level) in LEVELS[..=level_index].iter().enumerate() {
            let first = index == 0;
            let centre_guide = level_guide(client, &centre_plane, width, height, level);
            let neighbour_guide = level_guide(client, &neighbour_plane, width, height, level);
            let grid = PassGrid::for_level(width, height, level);
            let blocks = grid.blocks() as usize;
            let vectors = client.empty(blocks * 2 * size_of::<i32>());
            let costs = client.empty(blocks * size_of::<f32>());
            let starts = if first {
                FixtureStarts::Camera
            } else {
                FixtureStarts::Parent
            };

            let current = Self {
                level: *level,
                starts,
                width,
                height,
                centre: centre_guide,
                neighbour: neighbour_guide,
                parent: Some(fixture.vectors),
                unused: unused.clone(),
                camera: camera.clone(),
                stats: stats.clone(),
                vectors,
                costs,
            };
            current.launch(client)?;
            fixture = current;
        }

        Ok(fixture)
    }

    pub fn launch(&self, client: &Client) -> Result<(), anyhow::Error> {
        let parent = self.parent.as_ref();
        let starts = match self.starts {
            FixtureStarts::Coarse => LevelStarts::Coarse,
            FixtureStarts::Camera => LevelStarts::Camera {
                seeds: None,
                coarse: parent,
            },
            FixtureStarts::Parent => {
                let parent = parent.expect("a child level has a parent");
                LevelStarts::Parent(parent)
            },
        };
        let inputs = LevelInputs {
            centre: &self.centre,
            neighbour: &self.neighbour,
            starts,
            unused: &self.unused,
            camera: &self.camera,
            camera_index: 0,
            guide_stats: &self.stats,
            width: self.width,
            height: self.height,
            params: PassParams::default(),
        };
        let outputs = LevelOutputs {
            vectors: &self.vectors,
            costs: &self.costs,
        };

        run_level_search(client, &self.level, &inputs, &outputs)
    }
}

fn level_guide(client: &Client, plane: &Handle, width: u32, height: u32, level: &LevelSpec) -> Handle {
    let builder = LevelGuide::new(client, level);
    let plane_len = (width * height) as usize;
    let scratch = client.empty(plane_len * size_of::<f32>());
    let guide = client.empty(plane_len * size_of::<f32>());
    builder.run(client, plane, width, height, &scratch, &guide);

    guide
}

/// Which grain measurement a [PassStatsFixture] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassStatsKind {
    /// The quick estimate before level 1.
    Quick,
    /// The measurement from the level-3 field.
    Level3,
}

/// A frame pair's blur 1.0 guides, a level-3 field and the buffers one grain measurement fills.
#[derive(Clone)]
pub struct PassStatsFixture {
    kind: PassStatsKind,
    width: u32,
    height: u32,
    centre: Handle,
    neighbour: Handle,
    camera: Handle,
    vectors: Handle,
    scratch: StatsScratch,
    stats: Handle,
}

impl PassStatsFixture {
    /// Builds the blur 1.0 guides of both planes, with an identity camera and every level-3 vector
    /// set to `vector`.
    pub fn new(
        client: &Client,
        width: u32,
        height: u32,
        centre: &[f32],
        neighbour: &[f32],
        vector: [i32; 2],
        kind: PassStatsKind,
    ) -> Self {
        let level = &LEVELS[LEVELS.len() - 1];
        let centre_bytes = f32::as_bytes(centre);
        let centre_plane = client.create_from_slice(centre_bytes);
        let neighbour_bytes = f32::as_bytes(neighbour);
        let neighbour_plane = client.create_from_slice(neighbour_bytes);
        let centre_guide = level_guide(client, &centre_plane, width, height, level);
        let neighbour_guide = level_guide(client, &neighbour_plane, width, height, level);

        let camera_words = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
        let camera_bytes = f32::as_bytes(&camera_words);
        let camera = client.create_from_slice(camera_bytes);
        let grid = PassGrid::for_level(width, height, level);
        let vector_words: Vec<i32> = (0..grid.blocks()).flat_map(|_| vector).collect();
        let vector_bytes = i32::as_bytes(&vector_words);
        let vectors = client.create_from_slice(vector_bytes);
        let stats_words = [0.0f32; PAIR_STATS_WORDS as usize];
        let stats_bytes = f32::as_bytes(&stats_words);
        let stats = client.create_from_slice(stats_bytes);
        let scratch = StatsScratch::new(client, width, height);

        Self {
            kind,
            width,
            height,
            centre: centre_guide,
            neighbour: neighbour_guide,
            camera,
            vectors,
            scratch,
            stats,
        }
    }

    pub fn launch(&self, client: &Client) -> Result<(), anyhow::Error> {
        match self.kind {
            PassStatsKind::Quick => {
                let inputs = QuickInputs {
                    centre: &self.centre,
                    neighbour: &self.neighbour,
                    camera: &self.camera,
                    camera_index: 0,
                    width: self.width,
                    height: self.height,
                    quantile: PassParams::default().guide_quantile,
                };

                run_quick_noise(client, &inputs, &self.scratch, &self.stats)
            },
            PassStatsKind::Level3 => {
                let inputs = Level3Inputs {
                    vectors: &self.vectors,
                    centre: &self.centre,
                    neighbour: &self.neighbour,
                    width: self.width,
                    height: self.height,
                };

                run_level3_stats(client, &inputs, &self.scratch, &self.stats)
            },
        }
    }
}

/// Which fine level kernel a [PassFineFixture] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassFineKind {
    /// The recalculation of the level-3 field on the fine grid.
    Recalculate,
    /// The sub-pixel offsets of the fine field.
    Subpixel,
}

/// The ring slice the fine bench writes.
const FINE_LAG: i32 = 1;

/// A frame pair's level-3 field, grain stats and ring, ready for one fine level kernel.
#[derive(Clone)]
pub struct PassFineFixture {
    kind: PassFineKind,
    search: PassSearchFixture,
    ring: PassRing,
}

impl PassFineFixture {
    /// Runs the three levels and the level-3 grain stats once, and the recalculation once when
    /// the fixture times the sub-pixel offsets.
    pub fn new(
        client: &Client,
        width: u32,
        height: u32,
        centre: &[f32],
        neighbour: &[f32],
        kind: PassFineKind,
    ) -> Result<Self, anyhow::Error> {
        let last_level = LEVELS.len() - 1;
        let level = PassSearchLevel::Level(last_level);
        let search = PassSearchFixture::new(client, width, height, centre, neighbour, level)?;
        let grid = PassGrid::for_level(width, height, &FINE);
        let ring = PassRing::new(client, grid, 2, 1);
        let stats_offset = ring.stats_offset(0, FINE_LAG) as u64;
        let stats = ring.stats.clone().offset_start(stats_offset);
        let scratch = StatsScratch::new(client, width, height);

        let level3 = Level3Inputs {
            vectors: &search.vectors,
            centre: &search.centre,
            neighbour: &search.neighbour,
            width,
            height,
        };
        run_level3_stats(client, &level3, &scratch, &stats)?;

        let fixture = Self { kind, search, ring };
        if kind == PassFineKind::Subpixel {
            let inputs = fixture.inputs();
            run_recalculate(client, &inputs, &fixture.ring, 0, FINE_LAG)?;
        }

        Ok(fixture)
    }

    fn inputs(&self) -> FineInputs<'_> {
        FineInputs {
            parent: &self.search.vectors,
            centre: &self.search.centre,
            neighbour: &self.search.neighbour,
            width: self.search.width,
            height: self.search.height,
            params: PassParams::default(),
        }
    }

    pub fn launch(&self, client: &Client) -> Result<(), anyhow::Error> {
        let inputs = self.inputs();

        match self.kind {
            PassFineKind::Recalculate => run_recalculate(client, &inputs, &self.ring, 0, FINE_LAG),
            PassFineKind::Subpixel => run_subpixel(client, &inputs, &self.ring, 0, FINE_LAG),
        }
    }
}

/// Which cut kernel a [PassCutFixture] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassCutKind {
    /// The unrelated energy of one pair's level-1 field.
    Unrelated,
    /// The cut flags and pooled quick stats of a window.
    Flags,
}

/// The adjacent pairs of the cut flags bench's window, a radius 2 window.
const CUT_STEPS: u32 = 4;

/// A frame pair's level-1 field, its unrelated and part energies and a window of pairs that repeat
/// them.
#[derive(Clone)]
pub struct PassCutFixture {
    kind: PassCutKind,
    search: PassSearchFixture,
    unrelated: Handle,
    parts: Handle,
    step_stats: Handle,
    step_costs: Handle,
    step_unrelated: Handle,
    step_parts: Handle,
    ring_stats: Handle,
    pooled: Handle,
}

impl PassCutFixture {
    /// Runs level 1 and the unrelated energy once, and gives every pair of the window the same
    /// quick stats, costs and energies.
    pub fn new(
        client: &Client,
        width: u32,
        height: u32,
        centre: &[f32],
        neighbour: &[f32],
        kind: PassCutKind,
    ) -> Result<Self, anyhow::Error> {
        let level = PassSearchLevel::Level(0);
        let search = PassSearchFixture::new(client, width, height, centre, neighbour, level)?;
        let blocks = PassGrid::for_level(width, height, &LEVELS[0]).blocks() as usize;
        let unrelated = client.empty(blocks * size_of::<f32>());
        let parts = client.empty(blocks * size_of::<f32>());
        let inputs = UnrelatedInputs {
            vectors: &search.vectors,
            centre: &search.centre,
            neighbour: &search.neighbour,
            width,
            height,
        };
        let outputs = UnrelatedOutputs {
            energies: &unrelated,
            part_energies: &parts,
        };
        run_unrelated_energy(client, &inputs, &LEVELS[0], &outputs);

        let costs_bytes = client.read_one(search.costs.clone())?;
        let costs = f32::from_bytes(&costs_bytes);
        let unrelated_bytes = client.read_one(unrelated.clone())?;
        let energies = f32::from_bytes(&unrelated_bytes);
        let parts_bytes = client.read_one(parts.clone())?;
        let part_energies = f32::from_bytes(&parts_bytes);
        let steps = CUT_STEPS as usize;
        let step_cost_words = costs.repeat(steps);
        let step_unrelated_words = energies.repeat(steps);
        let step_part_words = part_energies.repeat(steps);
        let pair_stats = [FIXTURE_V, FIXTURE_AREA, FIXTURE_V, FIXTURE_AREA, 0.0];
        let step_stats_words = pair_stats.repeat(steps);

        let step_cost_bytes = f32::as_bytes(&step_cost_words);
        let step_costs = client.create_from_slice(step_cost_bytes);
        let step_unrelated_bytes = f32::as_bytes(&step_unrelated_words);
        let step_unrelated = client.create_from_slice(step_unrelated_bytes);
        let step_part_bytes = f32::as_bytes(&step_part_words);
        let step_parts = client.create_from_slice(step_part_bytes);
        let step_stats_bytes = f32::as_bytes(&step_stats_words);
        let step_stats = client.create_from_slice(step_stats_bytes);
        let ring_stats = client.empty(steps * PAIR_STATS_WORDS as usize * size_of::<u32>());
        let pooled = client.empty(POOLED_WORDS as usize * size_of::<f32>());

        Ok(Self {
            kind,
            search,
            unrelated,
            parts,
            step_stats,
            step_costs,
            step_unrelated,
            step_parts,
            ring_stats,
            pooled,
        })
    }

    pub fn launch(&self, client: &Client) {
        match self.kind {
            PassCutKind::Unrelated => {
                let inputs = UnrelatedInputs {
                    vectors: &self.search.vectors,
                    centre: &self.search.centre,
                    neighbour: &self.search.neighbour,
                    width: self.search.width,
                    height: self.search.height,
                };
                let outputs = UnrelatedOutputs {
                    energies: &self.unrelated,
                    part_energies: &self.parts,
                };

                run_unrelated_energy(client, &inputs, &LEVELS[0], &outputs);
            },
            PassCutKind::Flags => self.launch_flags(client),
        }
    }

    fn launch_flags(&self, client: &Client) {
        let level = &LEVELS[0];
        let grid = PassGrid::for_level(self.search.width, self.search.height, level);
        let blocks = grid.blocks() as u32;
        let steps = CUT_STEPS;
        let params = PassParams::default();
        let block_pixels = level.block * level.block;
        let stats_stride = PAIR_STATS_WORDS as u32;
        let step_words = (steps * blocks) as usize;
        let stats_words = (steps * stats_stride) as usize;

        unsafe {
            let step_stats_arg = BufferArg::from_raw_parts(self.step_stats.clone(), stats_words);
            let step_costs_arg = BufferArg::from_raw_parts(self.step_costs.clone(), step_words);
            let step_unrelated_arg = BufferArg::from_raw_parts(self.step_unrelated.clone(), step_words);
            let step_parts_arg = BufferArg::from_raw_parts(self.step_parts.clone(), step_words);
            let ring_stats_arg = BufferArg::from_raw_parts(self.ring_stats.clone(), stats_words);
            let pooled_arg = BufferArg::from_raw_parts(self.pooled.clone(), POOLED_WORDS as usize);

            pass_cut_flags::launch_unchecked(
                client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(CUT_UNITS),
                step_stats_arg,
                step_costs_arg,
                step_unrelated_arg,
                step_parts_arg,
                ring_stats_arg,
                pooled_arg,
                steps,
                0,
                steps,
                stats_stride,
                blocks,
                blocks,
                steps / 2,
                steps + 1,
                steps,
                stats_stride,
                params.cut_share,
                params.cut_factor,
                params.cut_mismatch,
                params.cut_part_factor,
                block_pixels,
            );
        }
    }
}

/// The temporal radius the pass run bench measures.
const RUN_RADIUS: u32 = 2;

/// A stream of frames and a motion pass that runs one more centre per launch.
pub struct PassRunFixture {
    pass: MotionPass,
    frames: Vec<Handle>,
    lag_cameras: Handle,
    step_cameras: Handle,
    centre: u64,
}

impl PassRunFixture {
    /// Cycles through `frames` with identity cameras, and runs the first centre so each launch
    /// blurs one new frame and measures one new pair.
    pub fn new(client: &Client, width: u32, height: u32, frames: &[&[f32]]) -> Result<Self, anyhow::Error> {
        let reach = RUN_RADIUS as usize;
        let depth = 2 * RUN_RADIUS + 1;
        let pass = MotionPass::new(client, width, height, RUN_RADIUS, depth, PassParams::default())?;
        let handles = frames
            .iter()
            .map(|frame| {
                let bytes = f32::as_bytes(frame);
                client.create_from_slice(bytes)
            })
            .collect();
        let identity = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
        let camera_words: Vec<f32> = (0..2 * reach).flat_map(|_| identity).collect();
        let camera_bytes = f32::as_bytes(&camera_words);
        let lag_cameras = client.create_from_slice(camera_bytes);
        let step_cameras = client.create_from_slice(camera_bytes);

        let mut fixture = Self {
            pass,
            frames: handles,
            lag_cameras,
            step_cameras,
            centre: RUN_RADIUS as u64,
        };
        fixture.run(client)?;

        Ok(fixture)
    }

    /// Runs the pass for the next centre frame.
    pub fn launch(&mut self, client: &Client) -> Result<(), anyhow::Error> {
        self.centre += 1;

        self.run(client)
    }

    fn run(&mut self, client: &Client) -> Result<(), anyhow::Error> {
        let reach = u64::from(RUN_RADIUS);
        let first = self.centre - reach;
        let cycle = self.frames.len() as u64;
        let last = self.centre + reach;
        for frame in first..=last {
            let index = (frame % cycle) as usize;
            self.pass.add_frame(client, frame, &self.frames[index]);
        }

        let window = WindowFrames {
            first,
            frames: (last + 1 - first) as u32,
            lag_cameras: &self.lag_cameras,
            step_cameras: &self.step_cameras,
        };

        self.pass.run_centre(client, self.centre, &window)
    }
}

/// The bytes of the motion pass ring a default nl4d front holds for `width` by `height` frames.
pub fn pass_ring_bytes(client: &Client, width: u32, height: u32) -> u64 {
    let mut params = Nl4dParams::default();
    let radius = params.temporal_radius;
    params.nlm.temporal_radius = radius;
    let lookahead = lookahead_depth_for(&params.nlm) as u32;
    let depth = ring_depth(radius, lookahead);
    let reach = pass_reach(radius);
    let grid = PassGrid::for_level(width, height, &FINE);
    let align = StorageAlign::from_client(client);
    let layout = RingLayout::new(&grid, reach, depth, align);

    layout.memory_bytes()
}

/// One lag's pass fields for one centre frame, one entry per fine block in row order.
#[derive(Debug, Clone, PartialEq)]
pub struct LagFields {
    pub lag: i32,
    /// Each block's whole-pixel vector as `dx, dy`.
    pub vectors: Vec<i32>,
    /// Each block's sub-pixel offset as `dx, dy`.
    pub offsets: Vec<f32>,
    pub costs: Vec<f32>,
    /// The pair's `quick_v`, `quick_area`, `v`, `area` and `cut` words.
    pub stats: Vec<f32>,
}

/// One centre frame's pass fields for every lag of its window.
#[derive(Debug, Clone, PartialEq)]
pub struct CentreFields {
    pub centre: u64,
    /// The first frame of the window the pass ran over.
    pub first: u64,
    pub lags: Vec<LagFields>,
}

/// The fine block grid of a `width` by `height` frame, as blocks across and down.
pub fn fine_grid_dims(width: u32, height: u32) -> (u32, u32) {
    let grid = PassGrid::for_level(width, height, &FINE);

    (grid.blocks_x, grid.blocks_y)
}

/// Runs the motion pass over a clip as a front does and reads back every centre's fields.
///
/// Each frame is a `width` by `height` luma plane between 0 and 1. Frames upload one at a time as
/// windows reach them. Every adjacent pair gets a fitted camera model, and each centre runs over the
/// same window a front's own pass uses.
pub fn pass_fields(
    client: &Client,
    width: u32,
    height: u32,
    frames: &[Vec<f32>],
    temporal_radius: u32,
) -> Result<Vec<CentreFields>, anyhow::Error> {
    ensure!(!frames.is_empty(), "the clip holds no frames");

    let reach = pass_reach(temporal_radius);
    let model_depth = 2 * reach + 1 + MODEL_MARGIN;
    let mut producer = PairModelProducer::new(client, width, height, SampleFormat::F32, model_depth);

    let params = PassParams::default();
    let mut pass = MotionPass::new(client, width, height, temporal_radius, 1, params)?;
    let cameras = PassCameras::new(client, reach);

    let grid = PassGrid::for_level(width, height, &FINE);
    let blocks = grid.blocks() as usize;
    let clip_frames = frames.len() as u64;
    let mut next_frame = 0u64;
    let mut centres = Vec::with_capacity(frames.len());

    for centre in 0..clip_frames {
        let (first, window_frames) = pass_window(centre, u64::from(reach), clip_frames);
        let end = first + u64::from(window_frames);
        while next_frame < end {
            let samples = &frames[next_frame as usize];
            let bytes = f32::as_bytes(samples);
            let plane = client.create_from_slice(bytes);
            let luma = DevicePlane::new(&plane, width, height);
            producer.push(&luma, next_frame as u32)?;
            pass.add_frame(client, next_frame, &plane);
            next_frame += 1;
        }

        let models = producer.ring();
        cameras.compose(client, models, centre, first, window_frames);

        let window = WindowFrames {
            first,
            frames: window_frames,
            lag_cameras: &cameras.lag_cameras,
            step_cameras: &cameras.step_cameras,
        };
        pass.run_centre(client, centre, &window)?;

        let fields = read_centre(client, pass.ring(), blocks, centre, first, window_frames)?;
        centres.push(fields);
    }

    Ok(centres)
}

/// Runs [pass_fields] and writes the fields into `out_dir`.
///
/// `fields.json` holds the grid and each centre's window and lags. `vectors.i32`, `offsets.f32`,
/// `costs.f32` and `stats.f32` hold the fields in native byte order, centre by centre and lag by
/// lag in that order.
pub fn dump_fields(
    client: &Client,
    width: u32,
    height: u32,
    frames: &[Vec<f32>],
    temporal_radius: u32,
    out_dir: &Path,
) -> Result<(), anyhow::Error> {
    let centres = pass_fields(client, width, height, frames, temporal_radius)?;
    let (blocks_x, blocks_y) = fine_grid_dims(width, height);

    let mut vectors = Vec::new();
    let mut offsets = Vec::new();
    let mut costs = Vec::new();
    let mut stats = Vec::new();
    let mut entries = Vec::with_capacity(centres.len());

    for centre in &centres {
        let lags: Vec<i32> = centre.lags.iter().map(|fields| fields.lag).collect();
        for fields in &centre.lags {
            vectors.extend_from_slice(&fields.vectors);
            offsets.extend_from_slice(&fields.offsets);
            costs.extend_from_slice(&fields.costs);
            stats.extend_from_slice(&fields.stats);
        }

        let entry = serde_json::json!({
            "centre": centre.centre,
            "first": centre.first,
            "lags": lags,
        });
        entries.push(entry);
    }

    let header = serde_json::json!({
        "width": width,
        "height": height,
        "blocks_x": blocks_x,
        "blocks_y": blocks_y,
        "block": FINE.block,
        "step": FINE.step,
        "temporal_radius": temporal_radius,
        "stats_words": PAIR_STATS_WORDS,
        "centres": entries,
    });
    let header_text = serde_json::to_string_pretty(&header)?;
    let vector_bytes = i32::as_bytes(&vectors);
    let offset_bytes = f32::as_bytes(&offsets);
    let cost_bytes = f32::as_bytes(&costs);
    let stats_bytes = f32::as_bytes(&stats);

    fs::create_dir_all(out_dir).with_context(|| format!("failed to create {}", out_dir.display()))?;
    write_file(out_dir, "fields.json", header_text.as_bytes())?;
    write_file(out_dir, "vectors.i32", vector_bytes)?;
    write_file(out_dir, "offsets.f32", offset_bytes)?;
    write_file(out_dir, "costs.f32", cost_bytes)?;
    write_file(out_dir, "stats.f32", stats_bytes)?;

    Ok(())
}

fn write_file(out_dir: &Path, name: &str, bytes: &[u8]) -> Result<(), anyhow::Error> {
    let path = out_dir.join(name);

    fs::write(&path, bytes).with_context(|| format!("failed to write {}", path.display()))
}

/// Reads one centre's fields for every lag of its window back from `ring`, which holds `blocks`
/// fine blocks per lag.
fn read_centre(
    client: &Client,
    ring: &PassRing,
    blocks: usize,
    centre: u64,
    first: u64,
    frames: u32,
) -> Result<CentreFields, anyhow::Error> {
    let vector_bytes = client.read_one(ring.vectors.clone())?;
    let offset_bytes = client.read_one(ring.offsets.clone())?;
    let cost_bytes = client.read_one(ring.costs.clone())?;
    let stats_bytes = client.read_one(ring.stats.clone())?;
    let vector_words = i32::from_bytes(&vector_bytes);
    let offset_words = f32::from_bytes(&offset_bytes);
    let cost_words = f32::from_bytes(&cost_bytes);
    let stats_words = f32::from_bytes(&stats_bytes);

    let slot = ring.slot(centre);
    let word = size_of::<u32>();
    let centre_index = (centre - first) as u32;
    let lags = window_lags(centre_index, frames);
    let mut lag_fields = Vec::with_capacity(lags.len());

    for lag in lags {
        let vector_start = ring.vector_offset(slot, lag) / word;
        let vector_end = vector_start + 2 * blocks;
        let cost_start = ring.cost_offset(slot, lag) / word;
        let cost_end = cost_start + blocks;
        let stats_start = ring.stats_offset(slot, lag) / word;
        let stats_end = stats_start + PAIR_STATS_WORDS as usize;

        let fields = LagFields {
            lag,
            vectors: vector_words[vector_start..vector_end].to_vec(),
            offsets: offset_words[vector_start..vector_end].to_vec(),
            costs: cost_words[cost_start..cost_end].to_vec(),
            stats: stats_words[stats_start..stats_end].to_vec(),
        };
        lag_fields.push(fields);
    }

    Ok(CentreFields {
        centre,
        first,
        lags: lag_fields,
    })
}
