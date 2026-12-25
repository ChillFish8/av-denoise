use super::motion_pass::{
    FINE_RING_REACH,
    FINE_ROW_LAG,
    FineData,
    FineRow,
    LevelSearchData,
    LevelSearchRow,
    PassStatsKind,
};
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::AFFINE_WORDS;
use crate::motion::pass::PassRingBuffers;
use crate::motion::pass::clear::clear_slice;
use crate::motion::pass::fine::{FineInputs, RecalcScratch, run_recalculate, run_subpixel_cell_aligned};
use crate::motion::pass::gather::{Gather, GatherShape, launch_gather};
use crate::motion::pass::grid::{PassGrid, fine_motion_ctx};
pub use crate::motion::pass::guide::{FusedGuides, LevelGuide, run_downsample};
use crate::motion::pass::params::{FINE, LEVEL3, LEVELS, PassParams};
pub use crate::motion::pass::plane::run_frame_plane;
pub use crate::motion::pass::pool::apply_pooled;
use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout};
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};
use crate::motion::pass::seed::extrapolate_seeds;
use crate::motion::pass::stats::{
    Level3Inputs,
    QuickInputs,
    ResidualLaunch,
    StatsFinish,
    StatsScratch,
    VectorSource,
    queue_finish,
    queue_quick_search,
    queue_scope,
    run_level3_stats,
    run_quick_noise,
};
use crate::motion::pass::unrelated::{UnrelatedInputs, UnrelatedOutputs, run_unrelated_energy};

/// The frames a benched ring reaches either side of its centre, enough for lag 3.
const RING_REACH: u32 = 2;

/// The search radius of the benched fine grid, which no benched kernel reads.
const FINE_RADIUS: u32 = 2;

/// The guide builder of motion pass level `level_index`, where 0 is the coarsest.
pub fn pass_guide(client: &GpuClient, level_index: usize) -> Result<LevelGuide, GpuError> {
    let level = LEVELS[level_index];

    LevelGuide::new(client, &level)
}

/// The fused guide builder covering all three motion pass levels (`r=6`, `r=5`, `r=3`).
pub fn pass_fused_guides(client: &GpuClient) -> Result<FusedGuides, GpuError> {
    FusedGuides::new(client, &LEVELS)
}

/// The storage alignment of `client`.
fn client_align(client: &GpuClient) -> StorageAlign {
    let alignment = client.properties().storage_offset_alignment;

    StorageAlign::new(alignment)
}

/// A motion pass ring one centre slot deep over a `width` by `height` frame.
pub struct BenchPassRing {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    vectors: GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    offsets: GpuBuffer,
    /// Each fine block's match cost.
    costs: GpuBuffer,
    /// The pair stats of each lag.
    stats: GpuBuffer,
    /// Where each lag sits in the buffers.
    layout: RingLayout,
    /// The fine grid of the frame.
    fine: PassGrid,
    /// The frame width in pixels.
    width: u32,
    /// The frame height in pixels.
    height: u32,
}

impl BenchPassRing {
    /// A ring whose vectors hold a deterministic field between -16 and 16.
    pub fn new(client: &GpuClient, width: u32, height: u32) -> Result<Self, GpuError> {
        let fine = PassGrid::for_level(width, height, &FINE);
        let align = client_align(client);
        let layout = RingLayout::new(&fine, RING_REACH, 1, align);
        let word = size_of::<u32>() as u64;
        let vector_words = (layout.vector_bytes() / word) as i32;
        let vector_values: Vec<i32> = (0..vector_words).map(|index| (index * 7919) % 33 - 16).collect();

        let vectors = client.upload(&vector_values)?;
        let offsets = client.alloc(layout.vector_bytes())?;
        let costs = client.alloc(layout.cost_bytes())?;
        let stats = client.alloc(layout.stats_bytes())?;

        Ok(Self {
            vectors,
            offsets,
            costs,
            stats,
            layout,
            fine,
            width,
            height,
        })
    }

    fn buffers(&self) -> PassRingBuffers<'_> {
        PassRingBuffers {
            vectors: &self.vectors,
            offsets: &self.offsets,
            confidence: &self.costs,
            stats: &self.stats,
            layout: &self.layout,
        }
    }

    /// Queues zeros over everything but the cut word of ring slice `slice`.
    pub fn clear_slice(&self, client: &GpuClient, slice: u32) -> Result<(), GpuError> {
        let ring = self.buffers();

        clear_slice(client, &ring, 0, slice, &self.fine)
    }

    /// Queues level 1's seeds for `lag` into `seeds`, which holds [Self::seed_words] words.
    pub fn extrapolate_seeds(&self, client: &GpuClient, lag: i32, seeds: &GpuBuffer) -> Result<(), GpuError> {
        let ring = self.buffers();

        extrapolate_seeds(client, &ring, 0, lag, self.width, self.height, seeds)
    }

    /// The `i32` words of level 1's seeds.
    pub fn seed_words(&self) -> usize {
        let grid = PassGrid::for_level(self.width, self.height, &LEVELS[0]);

        grid.blocks() as usize * 2
    }
}

/// The pass ring a gather reads, its lag table and the fields it writes.
pub struct BenchGather {
    /// The ring's whole-pixel vectors.
    pub vectors: GpuBuffer,
    /// The ring's match costs.
    pub costs: GpuBuffer,
    /// The ring's pair stats.
    pub stats: GpuBuffer,
    /// The lag table, one entry per row.
    pub table: GpuBuffer,
    /// The lags the table lists.
    pub rows: u32,
    /// The whole-pixel vectors, one field per row.
    pub out_vectors: GpuBuffer,
    /// The match confidence, one field per row.
    pub out_confidence: GpuBuffer,
}

/// The `i32` words between two gathered vector fields and the `f32` words between two
/// confidence fields of a `width` by `height` frame on `client`.
pub fn gather_strides(client: &GpuClient, width: u32, height: u32) -> (u32, u32) {
    let align = client_align(client);
    let grid = fine_motion_ctx(width, height, FINE_RADIUS, align);

    (grid.mv_stride(), grid.conf_stride())
}

/// Queues the gather of `gather`'s lags into fields laid out on the fine grid of a `width` by
/// `height` frame.
pub fn gather_lags(
    client: &GpuClient,
    gather: &BenchGather,
    width: u32,
    height: u32,
    recalc_k: f32,
) -> Result<(), GpuError> {
    let align = client_align(client);
    let grid = fine_motion_ctx(width, height, FINE_RADIUS, align);
    let shape = GatherShape::of_grid(&grid);
    let views = Gather {
        vectors: &gather.vectors,
        costs: &gather.costs,
        stats: &gather.stats,
        table: &gather.table,
        rows: gather.rows,
        out_vectors: &gather.out_vectors,
        out_confidence: &gather.out_confidence,
    };

    launch_gather(client, &views, shape, recalc_k)
}

/// One kernel of a grain measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsStage {
    /// The quick estimate's block search.
    QuickSearch,
    /// The quick estimate's camera-motion residuals over the area grid.
    ResidualArea,
    /// The level-3 field's residuals.
    ResidualLevel3,
    /// The scope over the area grid's gates.
    ScopeArea,
    /// The scope over the level-3 grid's gates.
    ScopeLevel3,
    /// The reduction to the quick stats.
    FinishQuick,
    /// The reduction to the level-3 stats.
    FinishLevel3,
}

impl StatsStage {
    /// The kernels before this one, which leave the arrays it reads.
    pub fn earlier(self) -> &'static [StatsStage] {
        match self {
            StatsStage::QuickSearch | StatsStage::ResidualArea | StatsStage::ResidualLevel3 => &[],
            StatsStage::ScopeArea => &[StatsStage::ResidualArea],
            StatsStage::ScopeLevel3 => &[StatsStage::ResidualLevel3],
            StatsStage::FinishQuick => &[
                StatsStage::QuickSearch,
                StatsStage::ResidualArea,
                StatsStage::ScopeArea,
            ],
            StatsStage::FinishLevel3 => &[StatsStage::ResidualLevel3, StatsStage::ScopeLevel3],
        }
    }
}

/// Every kernel of a `kind` grain measurement, in the order production queues them.
pub fn stats_chain(kind: PassStatsKind) -> &'static [StatsStage] {
    match kind {
        PassStatsKind::Quick => &[
            StatsStage::QuickSearch,
            StatsStage::ResidualArea,
            StatsStage::ScopeArea,
            StatsStage::FinishQuick,
        ],
        PassStatsKind::Level3 => &[
            StatsStage::ResidualLevel3,
            StatsStage::ScopeLevel3,
            StatsStage::FinishLevel3,
        ],
    }
}

/// The camera model of a frame pair panned by `pan` whole pixels.
pub fn pan_camera(pan: [i32; 2]) -> [f32; AFFINE_WORDS as usize] {
    let [pan_x, pan_y] = pan;

    [1.0, 0.0, 0.0, 1.0, pan_x as f32, pan_y as f32]
}

/// A frame pair's guides, a level-3 field and the buffers one grain measurement fills.
pub struct BenchStats {
    /// The centre frame's blur 1.0 guide.
    centre: GpuBuffer,
    /// The neighbour frame's blur 1.0 guide.
    neighbour: GpuBuffer,
    /// One camera model, the pan between the frames.
    camera: GpuBuffer,
    /// The level-3 field, every block set to one vector.
    vectors: GpuBuffer,
    /// The per-block arrays the kernels fill.
    scratch: StatsScratch,
    /// The pair stats the finishes write.
    stats: GpuBuffer,
    /// The frame width in pixels.
    width: u32,
    /// The frame height in pixels.
    height: u32,
}

impl BenchStats {
    /// Uploads both guides with the camera and every level-3 vector set to `pan`, reducing on
    /// `cube_threads` threads.
    pub fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        guides: [&[f32]; 2],
        pan: [i32; 2],
        cube_threads: u32,
    ) -> Result<Self, GpuError> {
        let [centre, neighbour] = guides;
        let camera_words = pan_camera(pan);
        let grid = PassGrid::for_level(width, height, &LEVEL3);
        let vector_words: Vec<i32> = (0..grid.blocks()).flat_map(|_| pan).collect();
        let stats_words = [0.0_f32; PAIR_STATS_WORDS as usize];

        Ok(Self {
            centre: client.upload(centre)?,
            neighbour: client.upload(neighbour)?,
            camera: client.upload(&camera_words)?,
            vectors: client.upload(&vector_words)?,
            scratch: StatsScratch::new(client, width, height, cube_threads)?,
            stats: client.upload(&stats_words)?,
            width,
            height,
        })
    }

    fn quick_inputs(&self) -> QuickInputs<'_> {
        QuickInputs {
            centre: &self.centre,
            neighbour: &self.neighbour,
            camera: &self.camera,
            camera_index: 0,
            width: self.width,
            height: self.height,
            quantile: PassParams::default().guide_quantile,
        }
    }

    /// Queues one whole grain measurement of `kind`.
    pub fn run(&self, client: &GpuClient, kind: PassStatsKind) -> Result<(), GpuError> {
        let stats = self.stats.whole();
        match kind {
            PassStatsKind::Quick => {
                let inputs = self.quick_inputs();

                run_quick_noise(client, &inputs, &self.scratch, stats)
            },
            PassStatsKind::Level3 => {
                let inputs = Level3Inputs {
                    vectors: &self.vectors,
                    centre: &self.centre,
                    neighbour: &self.neighbour,
                    width: self.width,
                    height: self.height,
                };

                run_level3_stats(client, &inputs, &self.scratch, stats)
            },
        }
    }

    /// Queues the kernels before `stage` once, so the scratch holds what `stage` reads.
    pub fn prime(&self, client: &GpuClient, stage: StatsStage) -> Result<(), GpuError> {
        for &earlier_stage in stage.earlier() {
            self.run_stage(client, earlier_stage)?;
        }

        Ok(())
    }

    /// Queues the one kernel `stage`.
    pub fn run_stage(&self, client: &GpuClient, stage: StatsStage) -> Result<(), GpuError> {
        let quick = self.quick_inputs();
        let quick_finish = StatsFinish::quick(self.width, self.height, quick.quantile);
        let level3_finish = StatsFinish::level3(self.width, self.height);
        let stats = self.stats.whole();

        let never_pooled = &self.scratch.never_pooled;
        match stage {
            StatsStage::QuickSearch => queue_quick_search(client, &quick, &self.scratch, never_pooled),
            StatsStage::ResidualArea => {
                let source = VectorSource::Camera {
                    camera: &self.camera,
                    index: 0,
                };

                self.residuals(source).queue(client, &self.scratch, never_pooled)
            },
            StatsStage::ResidualLevel3 => {
                let source = VectorSource::Vectors(&self.vectors);

                self.residuals(source).queue(client, &self.scratch, never_pooled)
            },
            StatsStage::ScopeArea => queue_scope(client, &self.scratch, &quick_finish, never_pooled),
            StatsStage::ScopeLevel3 => queue_scope(client, &self.scratch, &level3_finish, never_pooled),
            StatsStage::FinishQuick => {
                queue_finish(client, &self.scratch, &quick_finish, never_pooled, stats)
            },
            StatsStage::FinishLevel3 => {
                queue_finish(client, &self.scratch, &level3_finish, never_pooled, stats)
            },
        }
    }

    fn residuals<'a>(&'a self, source: VectorSource<'a>) -> ResidualLaunch<'a> {
        ResidualLaunch {
            centre: &self.centre,
            neighbour: &self.neighbour,
            source,
            width: self.width,
            height: self.height,
        }
    }
}

/// One level search row's buffers on rust-gpu.
pub struct BenchLevelSearch {
    /// The entry the row times.
    row: LevelSearchRow,
    /// The guide's width in pixels.
    width: u32,
    /// The guide's height in pixels.
    height: u32,
    /// The centre frame's guide.
    centre: GpuBuffer,
    /// The neighbour frame's guide.
    neighbour: GpuBuffer,
    /// The parent field.
    parent: GpuBuffer,
    /// One extra start per block.
    seeds: GpuBuffer,
    /// One camera model.
    camera: GpuBuffer,
    /// The pair stats words.
    stats: GpuBuffer,
    /// Two `i32` words per block.
    vectors: GpuBuffer,
    /// One `f32` per block.
    costs: GpuBuffer,
}

impl BenchLevelSearch {
    /// Uploads `data` and allocates the row's outputs.
    pub fn new(client: &GpuClient, data: &LevelSearchData) -> Result<Self, GpuError> {
        let (blocks_x, blocks_y) = data.row.grid_dims(data.width, data.height);
        let blocks = u64::from(blocks_x * blocks_y);

        Ok(Self {
            row: data.row,
            width: data.width,
            height: data.height,
            centre: client.upload(&data.centre)?,
            neighbour: client.upload(&data.neighbour)?,
            parent: client.upload(&data.parent)?,
            seeds: client.upload(&data.seeds)?,
            camera: client.upload(&data.camera)?,
            stats: client.upload(&data.stats)?,
            vectors: client.alloc(blocks * 2 * WORD_BYTES)?,
            costs: client.alloc(blocks * WORD_BYTES)?,
        })
    }

    /// Queues the row's search once.
    pub fn run(&self, client: &GpuClient) -> Result<(), GpuError> {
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
            camera: &self.camera,
            camera_index: 0,
            guide_stats: self.stats.whole(),
            width: self.width,
            height: self.height,
            params: PassParams::default(),
        };
        let outputs = LevelOutputs {
            vectors: self.vectors.whole(),
            costs: self.costs.whole(),
        };
        let level = self.row.level();

        run_level_search(client, &level, &inputs, &outputs)
    }
}

/// One fine bench row's buffers on rust-gpu.
pub struct BenchFine {
    /// The entry the row times.
    row: FineRow,
    /// The guide's width in pixels.
    width: u32,
    /// The guide's height in pixels.
    height: u32,
    /// The centre frame's guide.
    centre: GpuBuffer,
    /// The neighbour frame's guide.
    neighbour: GpuBuffer,
    /// The level-3 field.
    parent: GpuBuffer,
    /// The level-1 field the unrelated energy reads.
    level_vectors: GpuBuffer,
    /// One `f32` per level-1 block.
    energies: GpuBuffer,
    /// One `f32` per level-1 block.
    part_energies: GpuBuffer,
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    ring_vectors: GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    ring_offsets: GpuBuffer,
    /// Each fine block's match cost.
    ring_costs: GpuBuffer,
    /// The pair stats of each lag.
    ring_stats: GpuBuffer,
    /// Where each lag sits in the ring.
    layout: RingLayout,
    /// Worklist and indirect dispatch arguments for fine recalculation.
    recalc_scratch: RecalcScratch,
}

impl BenchFine {
    /// Uploads `data` and allocates the row's outputs.
    pub fn new(client: &GpuClient, data: &FineData) -> Result<Self, GpuError> {
        let fine_grid = PassGrid::for_level(data.width, data.height, &FINE);
        let level_grid = PassGrid::for_level(data.width, data.height, &LEVELS[0]);
        let level_bytes = level_grid.blocks() * WORD_BYTES;
        let align = client_align(client);
        let layout = RingLayout::new(&fine_grid, FINE_RING_REACH, 1, align);
        let ring_words = data.ring_words(&layout);
        let vector_bytes = layout.vector_bytes();
        let cost_bytes = layout.cost_bytes();

        Ok(Self {
            row: data.row,
            width: data.width,
            height: data.height,
            centre: client.upload(&data.centre)?,
            neighbour: client.upload(&data.neighbour)?,
            parent: client.upload(&data.parent)?,
            level_vectors: client.upload(&data.vectors)?,
            energies: client.alloc(level_bytes)?,
            part_energies: client.alloc(level_bytes)?,
            ring_vectors: client.upload(&ring_words.vectors)?,
            ring_offsets: client.alloc(vector_bytes)?,
            ring_costs: client.alloc(cost_bytes)?,
            ring_stats: client.upload(&ring_words.stats)?,
            layout,
            recalc_scratch: RecalcScratch::new(client, data.width, data.height)?,
        })
    }

    /// Queues the row's kernel once.
    pub fn run(&self, client: &GpuClient) -> Result<(), GpuError> {
        let fine = FineInputs {
            parent: &self.parent,
            centre: &self.centre,
            neighbour: &self.neighbour,
            width: self.width,
            height: self.height,
            params: PassParams::default(),
        };
        let ring = PassRingBuffers {
            vectors: &self.ring_vectors,
            offsets: &self.ring_offsets,
            confidence: &self.ring_costs,
            stats: &self.ring_stats,
            layout: &self.layout,
        };

        match self.row {
            FineRow::Recalculate => {
                run_recalculate(client, &fine, &self.recalc_scratch, &ring, 0, FINE_ROW_LAG)
            },
            FineRow::Subpixel => run_subpixel_cell_aligned(client, &fine, &ring, 0, FINE_ROW_LAG),
            FineRow::Unrelated => self.run_unrelated(client),
        }
    }

    fn run_unrelated(&self, client: &GpuClient) -> Result<(), GpuError> {
        let inputs = UnrelatedInputs {
            vectors: &self.level_vectors,
            centre: &self.centre,
            neighbour: &self.neighbour,
            width: self.width,
            height: self.height,
        };
        let outputs = UnrelatedOutputs {
            energies: self.energies.whole(),
            part_energies: self.part_energies.whole(),
        };

        run_unrelated_energy(client, &inputs, &LEVELS[0], &outputs)
    }
}
