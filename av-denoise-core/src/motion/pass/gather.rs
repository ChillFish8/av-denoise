use crate::gpu::shader_index::{PASS_GATHER_LAGS, PASS_GATHER_SUBPIXEL};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};
use crate::motion::MotionCtx;

/// Threads per workgroup of the lag gather.
const GATHER_UNITS: u32 = 64;

const _: () = assert!(
    PASS_GATHER_LAGS.workgroup[0] == GATHER_UNITS,
    "pass_gather_lags runs one thread per block"
);
const _: () = assert!(
    PASS_GATHER_SUBPIXEL.workgroup[0] == GATHER_UNITS,
    "pass_gather_subpixel runs one thread per block"
);

/// The pass ring a gather reads, its lag table and the fields it writes.
pub(crate) struct Gather<'a> {
    /// The ring's whole-pixel vectors, two `i32` words per block.
    pub vectors: &'a GpuBuffer,
    /// The ring's match costs.
    pub costs: &'a GpuBuffer,
    /// The ring's pair stats.
    pub stats: &'a GpuBuffer,
    /// The lag table, one entry per row.
    pub table: &'a GpuBuffer,
    /// The lags the table lists, one gather row each.
    pub rows: u32,
    /// The whole-pixel vectors, one field per row.
    pub out_vectors: &'a GpuBuffer,
    /// The match confidence, one field per row.
    pub out_confidence: &'a GpuBuffer,
}

/// The blocks of the fine grid a gather's fields share and the strides between its rows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GatherShape {
    /// The blocks of one field.
    pub blocks: u32,
    /// `i32` words between two rows' vector fields.
    pub vector_stride: u32,
    /// `f32` words between two rows' confidence fields.
    pub confidence_stride: u32,
}

impl GatherShape {
    /// The shape of fields laid out as `grid`'s motion fields and confidence.
    pub(crate) fn of_grid(grid: &MotionCtx) -> Self {
        Self {
            blocks: grid.blocks_x * grid.blocks_y,
            vector_stride: grid.mv_stride(),
            confidence_stride: grid.conf_stride(),
        }
    }
}

/// Queues the copy of each row's lag into its field of `gather`, with each block's confidence.
///
/// `recalc_k` is the recalculation's margin in grain spreads.
pub(crate) fn launch_gather(
    client: &GpuClient,
    gather: &Gather<'_>,
    shape: GatherShape,
    recalc_k: f32,
) -> Result<(), GpuError> {
    let blocks = shape.blocks;
    let spec = [blocks, shape.vector_stride, shape.confidence_stride];
    let push = [recalc_k];
    let bindings = [
        gather.vectors.whole(),
        gather.costs.whole(),
        gather.stats.whole(),
        gather.table.whole(),
        gather.out_vectors.whole(),
        gather.out_confidence.whole(),
    ];
    let groups = blocks.div_ceil(GATHER_UNITS);
    let launch = Launch {
        kernel: &PASS_GATHER_LAGS,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, gather.rows, 1],
    };

    client.dispatch(&launch)
}

/// The pass ring a sub-pixel gather reads, its lag table and the field it writes.
pub(crate) struct GatherSubpixel<'a> {
    /// The ring's whole-pixel vectors, two `i32` words per block.
    pub vectors: &'a GpuBuffer,
    /// The ring's sub-pixel offsets, two `f32` words per block.
    pub offsets: &'a GpuBuffer,
    /// The lag table, one entry per row.
    pub table: &'a GpuBuffer,
    /// The lags the table lists, one gather row each.
    pub rows: u32,
    /// The combined sub-pixel vectors, two `f32` words per block, one field per row.
    pub out_subpixel: &'a GpuBuffer,
}

/// Queues the gather of each row's whole-pixel vectors and sub-pixel offsets into `out_subpixel`.
pub(crate) fn launch_gather_subpixel(
    client: &GpuClient,
    gather: &GatherSubpixel<'_>,
    shape: GatherShape,
) -> Result<(), GpuError> {
    let blocks = shape.blocks;
    let spec = [blocks, shape.vector_stride];
    let bindings = [
        gather.vectors.whole(),
        gather.offsets.whole(),
        gather.table.whole(),
        gather.out_subpixel.whole(),
    ];
    let groups = blocks.div_ceil(GATHER_UNITS);
    let launch = Launch {
        kernel: &PASS_GATHER_SUBPIXEL,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: [groups, gather.rows, 1],
    };

    client.dispatch(&launch)
}
