use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{FIXTURE_AREA, FIXTURE_V, level_guide};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::{coarse_dims, run_downsample};
use crate::motion::pass::params::{COARSE, COARSE_SCALE, COARSE_STEP, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};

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
    /// Around the camera and zero on the coarse guide.
    Coarse,
    /// Around the camera, zero and the coarse field.
    Camera,
    /// Around the coarser level's field.
    Parent,
}

/// A frame pair's guides and buffers for one motion pass level's search, seeded by the coarser
/// levels.
#[derive(Clone)]
pub struct PassSearchFixture {
    /// The level the fixture searches.
    level: LevelSpec,
    /// Where the level's search starts.
    starts: FixtureStarts,
    /// The guides' width in pixels.
    pub(super) width: u32,
    /// The guides' height in pixels.
    pub(super) height: u32,
    /// The centre frame's guide.
    pub(super) centre: Handle,
    /// The neighbour frame's guide.
    pub(super) neighbour: Handle,
    /// The coarser level's field, absent on the coarse level.
    parent: Option<Handle>,
    /// One word bound in place of a parent or seeds the level does not read.
    unused: Handle,
    /// One identity camera model.
    camera: Handle,
    /// The pair stats words.
    stats: Handle,
    /// Two `i32` words per block.
    pub(super) vectors: Handle,
    /// One `f32` per block.
    pub(super) costs: Handle,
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

/// Which `pass_level_search` entry a level search bench row times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelSearchRow {
    /// The coarse level of a lag, 24 coarse pixels either side of its starts.
    Coarse,
    /// The coarse level of adjacent frames, 12 coarse pixels either side of its starts.
    CoarseStep,
    /// Level 1 from the camera, zero and the coarse field.
    Level1,
    /// Level 1 from the camera, zero, its seeds and the coarse field.
    Level1Seeded,
    /// Level 2 from level 1's field.
    Level2,
    /// Level 3 from level 2's field.
    Level3,
}

impl LevelSearchRow {
    /// Every row, in production's search order.
    pub const ALL: [LevelSearchRow; 6] = [
        LevelSearchRow::Coarse,
        LevelSearchRow::CoarseStep,
        LevelSearchRow::Level1,
        LevelSearchRow::Level1Seeded,
        LevelSearchRow::Level2,
        LevelSearchRow::Level3,
    ];

    pub(crate) fn level(self) -> LevelSpec {
        match self {
            LevelSearchRow::Coarse => COARSE,
            LevelSearchRow::CoarseStep => COARSE_STEP,
            LevelSearchRow::Level1 | LevelSearchRow::Level1Seeded => LEVELS[0],
            LevelSearchRow::Level2 => LEVELS[1],
            LevelSearchRow::Level3 => LEVELS[2],
        }
    }

    /// Whether the row searches the coarse guide.
    pub fn on_coarse_guide(self) -> bool {
        matches!(self, LevelSearchRow::Coarse | LevelSearchRow::CoarseStep)
    }

    /// Whether the row's parent field is the coarse level's, in coarse pixels.
    pub(crate) fn coarse_parent(self) -> bool {
        matches!(self, LevelSearchRow::Level1 | LevelSearchRow::Level1Seeded)
    }

    /// The motion pass level whose guide the row searches, or whose guide the coarse guide
    /// averages.
    pub fn guide_level(self) -> usize {
        match self {
            LevelSearchRow::Level2 => 1,
            LevelSearchRow::Level3 => 2,
            _ => 0,
        }
    }

    /// The size of the guide the row searches over a `width` by `height` frame.
    pub fn guide_dims(self, width: u32, height: u32) -> (u32, u32) {
        if self.on_coarse_guide() {
            return coarse_dims(width, height);
        }

        (width, height)
    }

    /// The row's block grid over its `width` by `height` guide, as blocks across and down.
    pub fn grid_dims(self, width: u32, height: u32) -> (u32, u32) {
        let level = self.level();
        let grid = PassGrid::for_level(width, height, &level);

        (grid.blocks_x, grid.blocks_y)
    }

    /// The bench row's name.
    pub fn name(self) -> &'static str {
        match self {
            LevelSearchRow::Coarse => "pass_level_search/coarse",
            LevelSearchRow::CoarseStep => "pass_level_search/coarse_step",
            LevelSearchRow::Level1 => "pass_level_search/64",
            LevelSearchRow::Level1Seeded => "pass_level_search/64_seeded",
            LevelSearchRow::Level2 => "pass_level_search/32",
            LevelSearchRow::Level3 => "pass_level_search/16",
        }
    }
}

/// The inputs of one level search row as plain words, the same on every backend.
pub struct LevelSearchData {
    /// The entry the row times.
    pub row: LevelSearchRow,
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The centre frame's guide.
    pub centre: Vec<f32>,
    /// The neighbour frame's guide.
    pub neighbour: Vec<f32>,
    /// One camera model, the pan between the frames.
    pub camera: Vec<f32>,
    /// The pair stats words.
    pub stats: Vec<f32>,
    /// The parent field, every block at the pan in the parent's own pixels.
    pub parent: Vec<i32>,
    /// One extra start per block, every one 2 px right of the pan.
    pub seeds: Vec<i32>,
}

impl LevelSearchData {
    /// The inputs of `row` over its `width` by `height` guides, with the camera and the fields at
    /// `pan`.
    pub fn new(
        row: LevelSearchRow,
        width: u32,
        height: u32,
        centre: Vec<f32>,
        neighbour: Vec<f32>,
        pan: [i32; 2],
    ) -> Self {
        let (blocks_x, blocks_y) = row.grid_dims(width, height);
        let parent_blocks = blocks_x.div_ceil(2) * blocks_y.div_ceil(2);
        let scale = COARSE_SCALE as i32;
        let [pan_x, pan_y] = pan;
        let parent_vector = if row.coarse_parent() {
            [pan_x / scale, pan_y / scale]
        } else {
            pan
        };
        let seed_vector = [pan_x + 2, pan_y];

        let camera = vec![1.0, 0.0, 0.0, 1.0, pan_x as f32, pan_y as f32];
        let stats = vec![FIXTURE_V, FIXTURE_AREA, FIXTURE_V, FIXTURE_AREA, 0.0];
        let parent = (0..parent_blocks).flat_map(|_| parent_vector).collect();
        let seeds = (0..blocks_x * blocks_y).flat_map(|_| seed_vector).collect();

        Self {
            row,
            width,
            height,
            centre,
            neighbour,
            camera,
            stats,
            parent,
            seeds,
        }
    }
}

/// One level search row's buffers on CubeCL.
#[derive(Clone)]
pub struct LevelSearchFixture {
    /// The entry the row times.
    row: LevelSearchRow,
    /// The guide's width in pixels.
    width: u32,
    /// The guide's height in pixels.
    height: u32,
    /// The centre frame's guide.
    centre: Handle,
    /// The neighbour frame's guide.
    neighbour: Handle,
    /// The parent field.
    parent: Handle,
    /// One extra start per block.
    seeds: Handle,
    /// One word bound in place of a parent or seeds the row does not read.
    unused: Handle,
    /// One camera model.
    camera: Handle,
    /// The pair stats words.
    stats: Handle,
    /// Two `i32` words per block.
    vectors: Handle,
    /// One `f32` per block.
    costs: Handle,
}

impl LevelSearchFixture {
    /// Uploads `data` and allocates the row's outputs.
    pub fn new(client: &Client, data: &LevelSearchData) -> Self {
        let (blocks_x, blocks_y) = data.row.grid_dims(data.width, data.height);
        let blocks = (blocks_x * blocks_y) as usize;
        let word = size_of::<f32>();
        let centre_bytes = f32::as_bytes(&data.centre);
        let neighbour_bytes = f32::as_bytes(&data.neighbour);
        let parent_bytes = i32::as_bytes(&data.parent);
        let seeds_bytes = i32::as_bytes(&data.seeds);
        let camera_bytes = f32::as_bytes(&data.camera);
        let stats_bytes = f32::as_bytes(&data.stats);

        Self {
            row: data.row,
            width: data.width,
            height: data.height,
            centre: client.create_from_slice(centre_bytes),
            neighbour: client.create_from_slice(neighbour_bytes),
            parent: client.create_from_slice(parent_bytes),
            seeds: client.create_from_slice(seeds_bytes),
            unused: client.empty(word),
            camera: client.create_from_slice(camera_bytes),
            stats: client.create_from_slice(stats_bytes),
            vectors: client.empty(blocks * 2 * word),
            costs: client.empty(blocks * word),
        }
    }

    pub fn launch(&self, client: &Client) -> Result<(), anyhow::Error> {
        let starts = match self.row {
            LevelSearchRow::Coarse | LevelSearchRow::CoarseStep => LevelStarts::Coarse,
            LevelSearchRow::Level1 => LevelStarts::Camera {
                seeds: None,
                coarse: Some(&self.parent),
            },
            LevelSearchRow::Level1Seeded => LevelStarts::Camera {
                seeds: Some(&self.seeds),
                coarse: Some(&self.parent),
            },
            LevelSearchRow::Level2 | LevelSearchRow::Level3 => LevelStarts::Parent(&self.parent),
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
        let level = self.row.level();

        run_level_search(client, &level, &inputs, &outputs)
    }
}
