use super::{FIXTURE_AREA, FIXTURE_V};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::coarse_dims;
use crate::motion::pass::params::{COARSE, COARSE_SCALE, COARSE_STEP, LEVELS, LevelSpec};

/// Which `pass_level_search` entry a level search bench row times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelSearchRow {
    Coarse,
    CoarseStep,
    Level1,
    Level1Seeded,
    Level2,
    Level3,
}

impl LevelSearchRow {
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

    pub fn on_coarse_guide(self) -> bool {
        matches!(self, LevelSearchRow::Coarse | LevelSearchRow::CoarseStep)
    }

    pub(crate) fn coarse_parent(self) -> bool {
        matches!(self, LevelSearchRow::Level1 | LevelSearchRow::Level1Seeded)
    }

    pub fn guide_level(self) -> usize {
        match self {
            LevelSearchRow::Level2 => 1,
            LevelSearchRow::Level3 => 2,
            _ => 0,
        }
    }

    pub fn guide_dims(self, width: u32, height: u32) -> (u32, u32) {
        if self.on_coarse_guide() {
            return coarse_dims(width, height);
        }

        (width, height)
    }

    pub fn grid_dims(self, width: u32, height: u32) -> (u32, u32) {
        let level = self.level();
        let grid = PassGrid::for_level(width, height, &level);

        (grid.blocks_x, grid.blocks_y)
    }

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

/// The inputs of one level search row as plain words.
pub struct LevelSearchData {
    pub row: LevelSearchRow,
    pub width: u32,
    pub height: u32,
    pub centre: Vec<f32>,
    pub neighbour: Vec<f32>,
    pub camera: Vec<f32>,
    pub stats: Vec<f32>,
    pub parent: Vec<i32>,
    pub seeds: Vec<i32>,
}

impl LevelSearchData {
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
