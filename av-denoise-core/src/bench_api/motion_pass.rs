use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::LevelGuide;
use crate::motion::pass::params::{LEVELS, LevelSpec, PassParams};
use crate::motion::pass::ring::PAIR_STATS_WORDS;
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
