use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::motion::pass::fine::{FineInputs, run_recalculate, run_subpixel};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::LevelGuide;
use crate::motion::pass::params::{FINE, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, PassRing, pass_lags};
use crate::motion::pass::run::{MotionPass, WindowFrames};
use crate::motion::pass::search::{LevelInputs, LevelOutputs, run_level_search};
use crate::motion::pass::stats::{
    Level3Inputs,
    QuickInputs,
    StatsScratch,
    run_level3_stats,
    run_quick_noise,
};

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

/// A frame pair's guides and buffers for one motion pass level's search, seeded by the coarser
/// levels.
#[derive(Clone)]
pub struct PassSearchFixture {
    level: LevelSpec,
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
    /// Builds the guides of every level up to `level_index` and runs the coarser levels once to
    /// seed it, with an identity camera.
    pub fn new(
        client: &Client,
        width: u32,
        height: u32,
        centre: &[f32],
        neighbour: &[f32],
        level_index: usize,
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

        let mut fixture: Option<Self> = None;
        for level in &LEVELS[..=level_index] {
            let centre_guide = level_guide(client, &centre_plane, width, height, level);
            let neighbour_guide = level_guide(client, &neighbour_plane, width, height, level);
            let grid = PassGrid::for_level(width, height, level);
            let blocks = grid.blocks() as usize;
            let vectors = client.empty(blocks * 2 * size_of::<i32>());
            let costs = client.empty(blocks * size_of::<f32>());
            let parent = fixture.map(|coarser| coarser.vectors);

            let current = Self {
                level: *level,
                width,
                height,
                centre: centre_guide,
                neighbour: neighbour_guide,
                parent,
                unused: unused.clone(),
                camera: camera.clone(),
                stats: stats.clone(),
                vectors,
                costs,
            };
            current.launch(client)?;
            fixture = Some(current);
        }

        let built = fixture.expect("every level index covers at least one level");
        Ok(built)
    }

    pub fn launch(&self, client: &Client) -> Result<(), anyhow::Error> {
        let inputs = LevelInputs {
            centre: &self.centre,
            neighbour: &self.neighbour,
            parent: self.parent.as_ref(),
            seeds: None,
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
        let search = PassSearchFixture::new(client, width, height, centre, neighbour, last_level)?;
        let grid = PassGrid::for_level(width, height, &FINE);
        let lags = pass_lags(2);
        let ring = PassRing::new(client, grid, &lags, 1);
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
        let planes: Vec<Handle> = (first..=self.centre + reach)
            .map(|frame| {
                let index = (frame % cycle) as usize;
                self.frames[index].clone()
            })
            .collect();
        let window = WindowFrames {
            first,
            planes: &planes,
            lag_cameras: &self.lag_cameras,
            step_cameras: &self.step_cameras,
        };

        self.pass.run_centre(client, self.centre, &window)
    }
}
