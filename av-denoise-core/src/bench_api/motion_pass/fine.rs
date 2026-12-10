use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{FIXTURE_AREA, FIXTURE_V};
use crate::motion::pass::fine::{FineInputs, run_recalculate, run_subpixel};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVEL3, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::ring::{PassRing, RingLayout};
use crate::motion::pass::unrelated::{UnrelatedInputs, UnrelatedOutputs, run_unrelated_energy};

/// The frames a benched fine ring reaches either side of its centre.
pub(crate) const FINE_RING_REACH: u32 = 2;

/// The ring slice the fine rows write, the first of centre slot 0.
pub(crate) const FINE_ROW_LAG: i32 = 1;

/// One level-3 block in this many sits [PARENT_MISS] off the pan.
const PARENT_MISS_EVERY: usize = 4;

/// How far a missed level-3 block sits from the pan, enough to fail the recalculation's
/// threshold.
const PARENT_MISS: [i32; 2] = [2, -2];

/// One block of the row's field in this many sits [EDGE_OFFSET] off the pan.
const EDGE_EVERY: usize = 7;

/// How far an edge block sits from the pan, enough to narrow its neighbours' windows.
const EDGE_OFFSET: [i32; 2] = [3, -3];

/// Which fine level or cut kernel a fine bench row times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FineRow {
    /// The recalculation of the level-3 field on the fine grid.
    Recalculate,
    /// The sub-pixel offsets of the fine field.
    Subpixel,
    /// The unrelated energy of the level-1 field.
    Unrelated,
}

impl FineRow {
    /// Every row, in production's order.
    pub const ALL: [FineRow; 3] = [FineRow::Unrelated, FineRow::Recalculate, FineRow::Subpixel];

    /// The motion pass level whose guides the row reads.
    pub fn guide_level(self) -> usize {
        match self {
            FineRow::Unrelated => 0,
            FineRow::Recalculate | FineRow::Subpixel => LEVELS.len() - 1,
        }
    }

    /// The bench row's name.
    pub fn name(self) -> &'static str {
        match self {
            FineRow::Recalculate => "pass_recalculate",
            FineRow::Subpixel => "pass_subpixel",
            FineRow::Unrelated => "pass_unrelated_energy",
        }
    }
}

/// The inputs of one fine bench row as plain words, the same on every backend.
pub struct FineData {
    /// The entry the row times.
    pub row: FineRow,
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The centre frame's guide.
    pub centre: Vec<f32>,
    /// The neighbour frame's guide.
    pub neighbour: Vec<f32>,
    /// The level-3 field, with one block in [PARENT_MISS_EVERY] off the pan.
    pub parent: Vec<i32>,
    /// The field the row reads, level 1's for the unrelated energy and the fine grid's otherwise,
    /// with one block in [EDGE_EVERY] off the pan.
    pub vectors: Vec<i32>,
    /// The pair stats words.
    pub stats: Vec<f32>,
}

impl FineData {
    /// The inputs of `row` over its `width` by `height` guides, with the fields near `pan`.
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

    /// The ring vector and stats words, with this row's words in the first slice.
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

/// Every word of a benched ring's vectors and stats.
pub(crate) struct RingWords {
    /// The vector words of every slice.
    pub(crate) vectors: Vec<i32>,
    /// The stats words of every slice.
    pub(crate) stats: Vec<f32>,
}

/// `blocks` vectors at `pan`, with every `every`th block moved by `offset`.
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

/// One fine bench row's buffers on CubeCL.
#[derive(Clone)]
pub struct FineFixture {
    /// The entry the row times.
    row: FineRow,
    /// The guide's width in pixels.
    width: u32,
    /// The guide's height in pixels.
    height: u32,
    /// The centre frame's guide.
    centre: Handle,
    /// The neighbour frame's guide.
    neighbour: Handle,
    /// The level-3 field.
    parent: Handle,
    /// The level-1 field the unrelated energy reads.
    level_vectors: Handle,
    /// One `f32` per level-1 block.
    energies: Handle,
    /// One `f32` per level-1 block.
    part_energies: Handle,
    /// The ring the fine rows read and write.
    ring: PassRing,
}

impl FineFixture {
    /// Uploads `data` and allocates the row's outputs.
    pub fn new(client: &Client, data: &FineData) -> Self {
        let fine_grid = PassGrid::for_level(data.width, data.height, &FINE);
        let level_grid = PassGrid::for_level(data.width, data.height, &LEVELS[0]);
        let level_blocks = level_grid.blocks() as usize;
        let word = size_of::<f32>();
        let mut ring = PassRing::new(client, fine_grid, FINE_RING_REACH, 1);
        let layout = ring.layout();
        let ring_words = data.ring_words(layout);
        let ring_vector_bytes = i32::as_bytes(&ring_words.vectors);
        let ring_stats_bytes = f32::as_bytes(&ring_words.stats);
        ring.vectors = client.create_from_slice(ring_vector_bytes);
        ring.stats = client.create_from_slice(ring_stats_bytes);

        let centre_bytes = f32::as_bytes(&data.centre);
        let neighbour_bytes = f32::as_bytes(&data.neighbour);
        let parent_bytes = i32::as_bytes(&data.parent);
        let vector_bytes = i32::as_bytes(&data.vectors);

        Self {
            row: data.row,
            width: data.width,
            height: data.height,
            centre: client.create_from_slice(centre_bytes),
            neighbour: client.create_from_slice(neighbour_bytes),
            parent: client.create_from_slice(parent_bytes),
            level_vectors: client.create_from_slice(vector_bytes),
            energies: client.empty(level_blocks * word),
            part_energies: client.empty(level_blocks * word),
            ring,
        }
    }

    pub fn launch(&self, client: &Client) -> Result<(), anyhow::Error> {
        let fine = FineInputs {
            parent: &self.parent,
            centre: &self.centre,
            neighbour: &self.neighbour,
            width: self.width,
            height: self.height,
            params: PassParams::default(),
        };

        match self.row {
            FineRow::Recalculate => run_recalculate(client, &fine, &self.ring, 0, FINE_ROW_LAG),
            FineRow::Subpixel => run_subpixel(client, &fine, &self.ring, 0, FINE_ROW_LAG),
            FineRow::Unrelated => {
                self.launch_unrelated(client, &LEVELS[0]);
                Ok(())
            },
        }
    }

    fn launch_unrelated(&self, client: &Client, level: &LevelSpec) {
        let inputs = UnrelatedInputs {
            vectors: &self.level_vectors,
            centre: &self.centre,
            neighbour: &self.neighbour,
            width: self.width,
            height: self.height,
        };
        let outputs = UnrelatedOutputs {
            energies: &self.energies,
            part_energies: &self.part_energies,
        };

        run_unrelated_energy(client, &inputs, level, &outputs);
    }
}
