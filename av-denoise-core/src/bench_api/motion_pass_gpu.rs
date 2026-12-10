use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::gpu::pass::PassRingBuffers;
use crate::motion::gpu::pass::clear::clear_slice;
use crate::motion::gpu::pass::gather::{GatherShape, GpuGather, launch_gather};
pub use crate::motion::gpu::pass::guide::{GpuLevelGuide, run_downsample};
pub use crate::motion::gpu::pass::plane::run_frame_plane;
pub use crate::motion::gpu::pass::pool::apply_pooled;
use crate::motion::gpu::pass::seed::extrapolate_seeds;
use crate::motion::pass::grid::{PassGrid, fine_motion_ctx};
use crate::motion::pass::params::{FINE, LEVELS};
use crate::motion::pass::ring::RingLayout;

/// The frames a benched ring reaches either side of its centre, enough for lag 3.
const RING_REACH: u32 = 2;

/// The search radius of the benched fine grid, which no benched kernel reads.
const FINE_RADIUS: u32 = 2;

/// The guide builder of motion pass level `level_index`, where 0 is the coarsest.
pub fn pass_guide(client: &GpuClient, level_index: usize) -> Result<GpuLevelGuide, GpuError> {
    let level = LEVELS[level_index];

    GpuLevelGuide::new(client, &level)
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
            costs: &self.costs,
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
    let views = GpuGather {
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
