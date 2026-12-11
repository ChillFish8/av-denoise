use super::{FIXTURE_AREA, FIXTURE_V};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVEL3, LEVELS};
use crate::motion::pass::ring::RingLayout;

/// The frames a benched fine ring reaches either side of its centre.
pub(crate) const FINE_RING_REACH: u32 = 2;

/// The ring slice the fine rows write, the first of centre slot 0.
pub(crate) const FINE_ROW_LAG: i32 = 1;

const PARENT_MISS_EVERY: usize = 4;
const PARENT_MISS: [i32; 2] = [2, -2];
const EDGE_EVERY: usize = 7;
const EDGE_OFFSET: [i32; 2] = [3, -3];

/// Which fine level or cut kernel a fine bench row times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FineRow {
    Recalculate,
    Subpixel,
    Unrelated,
}

impl FineRow {
    pub const ALL: [FineRow; 3] = [FineRow::Unrelated, FineRow::Recalculate, FineRow::Subpixel];

    pub fn guide_level(self) -> usize {
        match self {
            FineRow::Unrelated => 0,
            FineRow::Recalculate | FineRow::Subpixel => LEVELS.len() - 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FineRow::Recalculate => "pass_recalculate",
            FineRow::Subpixel => "pass_subpixel",
            FineRow::Unrelated => "pass_unrelated_energy",
        }
    }
}

/// The inputs of one fine bench row as plain words.
pub struct FineData {
    pub row: FineRow,
    pub width: u32,
    pub height: u32,
    pub centre: Vec<f32>,
    pub neighbour: Vec<f32>,
    pub parent: Vec<i32>,
    pub vectors: Vec<i32>,
    pub stats: Vec<f32>,
}

impl FineData {
    pub fn new(
        row: FineRow,
        width: u32,
        height: u32,
        centre: Vec<f32>,
        neighbour: Vec<f32>,
        pan: [i32; 2],
    ) -> Self {
        let level3_grid = PassGrid::for_level(width, height, &LEVEL3);
        let level3_blocks = level3_grid.blocks();
        let parent = scattered_field(level3_blocks, pan, PARENT_MISS_EVERY, PARENT_MISS);
        let level = if row == FineRow::Unrelated {
            &LEVELS[0]
        } else {
            &FINE
        };
        let grid = PassGrid::for_level(width, height, level);
        let blocks = grid.blocks();
        let vectors = scattered_field(blocks, pan, EDGE_EVERY, EDGE_OFFSET);
        let stats = vec![FIXTURE_V, FIXTURE_AREA, FIXTURE_V, FIXTURE_AREA, 0.0];

        Self {
            row,
            width,
            height,
            centre,
            neighbour,
            parent,
            vectors,
            stats,
        }
    }

    pub(crate) fn ring_words(&self, layout: &RingLayout) -> RingWords {
        let word = size_of::<u32>() as u64;
        let vector_bytes = layout.vector_bytes();
        let stats_bytes = layout.stats_bytes();
        let vector_words = (vector_bytes / word) as usize;
        let stats_words = (stats_bytes / word) as usize;
        let row_vectors = self.vectors.len();
        let row_stats = self.stats.len();
        let mut vectors = vec![0; vector_words];
        let mut stats = vec![0.0; stats_words];
        vectors[..row_vectors].copy_from_slice(&self.vectors);
        stats[..row_stats].copy_from_slice(&self.stats);

        RingWords { vectors, stats }
    }
}

pub(crate) struct RingWords {
    pub(crate) vectors: Vec<i32>,
    pub(crate) stats: Vec<f32>,
}

fn scattered_field(blocks: u64, pan: [i32; 2], every: usize, offset: [i32; 2]) -> Vec<i32> {
    let [pan_x, pan_y] = pan;
    let mut words = Vec::with_capacity(blocks as usize * 2);
    for index in 0..blocks as usize {
        let moved = index % every == 0;
        let [shift_x, shift_y] = if moved { offset } else { [0, 0] };
        words.push(pan_x + shift_x);
        words.push(pan_y + shift_y);
    }

    words
}
