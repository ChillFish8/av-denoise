use super::constants::{LK_UNITS, SEARCH_UNITS};
use super::grid::PassGrid;
use super::params::{FINE, LEVEL3, PassParams};
use super::ring::PAIR_STATS_WORDS;
use super::search::SSD_LOOP_BASE;
use super::{PassRingBuffers, check_centre_slot, check_lag, check_ring_blocks};
use crate::gpu::shader_index::{PASS_RECALCULATE, PASS_SUBPIXEL};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};

/// The binding slots of `pass_recalculate`.
const RECALC_SLOTS: u32 = 6;

/// The binding slots of `pass_subpixel`.
const SUBPIXEL_SLOTS: u32 = 5;

/// The only radius `pass_recalculate` searches, in pixels.
const RECALC_RADIUS: u32 = 2;

const _: () = assert!(
    PASS_RECALCULATE.workgroup[0] == SEARCH_UNITS,
    "pass_recalculate runs the search kernel's units"
);
const _: () = assert!(
    PASS_SUBPIXEL.workgroup[0] == LK_UNITS,
    "pass_subpixel runs the Lucas-Kanade units"
);
const _: () = assert!(
    PASS_RECALCULATE.binding_slots() == RECALC_SLOTS,
    "pass_recalculate binds its six slots"
);
const _: () = assert!(
    PASS_SUBPIXEL.binding_slots() == SUBPIXEL_SLOTS,
    "pass_subpixel binds its five slots"
);
const _: () = assert!(
    FINE.block == 8 && FINE.step == 4,
    "the fine entries are sized for 8 px blocks 4 px apart"
);
const _: () = assert!(
    LEVEL3.block == 16 && LEVEL3.step == 8,
    "pass_recalculate inherits from 16 px blocks 8 px apart"
);

/// What the fine level reads.
pub(crate) struct FineInputs<'a> {
    /// The level-3 vectors, two `i32` words per block of the level-3 grid.
    pub parent: &'a GpuBuffer,
    /// The centre frame's blur 1.0 guide.
    pub centre: &'a GpuBuffer,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: &'a GpuBuffer,
    /// The guide's width in pixels.
    pub width: u32,
    /// The guide's height in pixels.
    pub height: u32,
    /// The knobs of the recalculation and the sub-pixel refinement.
    pub params: PassParams,
}

/// Where one centre slot and lag sit in the ring, in bytes.
struct FineSlice {
    /// The fine grid's blocks.
    blocks: u64,
    /// The start of the slice's vectors and offsets.
    vector_offset: u64,
    /// The start of the slice's costs.
    cost_offset: u64,
    /// The start of the slice's pair stats.
    stats_offset: u64,
}

impl FineSlice {
    /// The slice of `centre_slot` and `lag` for a `width` by `height` frame.
    ///
    /// A slot or lag past the ring, or a ring whose slices hold fewer than the frame's fine
    /// blocks, is refused.
    fn new(
        kernel: &KernelEntry,
        ring: &PassRingBuffers<'_>,
        size: (u32, u32),
        centre_slot: u32,
        lag: i32,
    ) -> Result<Self, GpuError> {
        let (width, height) = size;
        let grid = PassGrid::for_level(width, height, &FINE);
        let blocks = grid.blocks();

        check_centre_slot(kernel, ring.layout, centre_slot)?;
        check_lag(kernel, ring.layout, lag)?;
        check_ring_blocks(kernel, ring.layout, blocks)?;

        Ok(Self {
            blocks,
            vector_offset: ring.layout.vector_offset(centre_slot, lag) as u64,
            cost_offset: ring.layout.cost_offset(centre_slot, lag) as u64,
            stats_offset: ring.layout.stats_offset(centre_slot, lag) as u64,
        })
    }

    fn vector_bytes(&self) -> u64 {
        self.blocks * 2 * WORD_BYTES
    }

    fn cost_bytes(&self) -> u64 {
        self.blocks * WORD_BYTES
    }
}

/// Queues the fine level for one centre slot and lag, writing its vectors, costs and offsets.
///
/// It reads the pair's level-3 `v` and `area` from the slice's stats.
#[cfg(test)]
pub(crate) fn run_fine(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    run_recalculate(client, inputs, ring, centre_slot, lag)?;
    run_subpixel(client, inputs, ring, centre_slot, lag)
}

/// Queues the fine level for one centre slot and lag with cell-aligned sub-pixel offsets.
///
/// It reads the pair's level-3 `v` and `area` from the slice's stats.
pub(crate) fn run_fine_cell_aligned(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    run_recalculate(client, inputs, ring, centre_slot, lag)?;
    run_subpixel_cell_aligned(client, inputs, ring, centre_slot, lag)
}

/// Queues the recalculation of the level-3 field on the fine grid into the ring's vectors and
/// costs.
///
/// A search radius other than [RECALC_RADIUS] is refused. So is a slot or lag past the ring, or a
/// ring too small for the frame.
pub(crate) fn run_recalculate(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    let kernel = &PASS_RECALCULATE;
    let params = inputs.params;
    if params.recalc_radius != RECALC_RADIUS {
        let radius = params.recalc_radius;
        let variant = format!("a recalculation {radius} px either side");
        return Err(GpuError::MissingVariant {
            name: kernel.name,
            variant,
        });
    }

    let width = inputs.width;
    let height = inputs.height;
    let slice = FineSlice::new(kernel, ring, (width, height), centre_slot, lag)?;
    let grid = PassGrid::for_level(width, height, &FINE);
    let parent_grid = PassGrid::for_level(width, height, &LEVEL3);
    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let parent_bytes = parent_grid.blocks() * 2 * WORD_BYTES;
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let vector_bytes = slice.vector_bytes();
    let cost_bytes = slice.cost_bytes();

    let push = [
        width,
        height,
        params.lambda_flat.to_bits(),
        params.ratio_knee.to_bits(),
        params.lambda_min.to_bits(),
        params.recalc_k.to_bits(),
        SSD_LOOP_BASE,
    ];
    let bindings = [
        inputs.centre.range(0, guide_bytes),
        inputs.neighbour.range(0, guide_bytes),
        inputs.parent.range(0, parent_bytes),
        ring.stats.range(slice.stats_offset, stats_bytes),
        ring.vectors.range(slice.vector_offset, vector_bytes),
        ring.costs.range(slice.cost_offset, cost_bytes),
    ];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [grid.blocks_x, grid.blocks_y, 1],
    };

    client.dispatch(&launch)
}

/// Queues the sub-pixel offsets of the ring's fine vectors into the ring's offsets.
///
/// A slot or lag past the ring, or a ring too small for the frame, is refused.
#[cfg(test)]
pub(crate) fn run_subpixel(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    dispatch_subpixel(client, inputs, ring, centre_slot, lag, false)
}

/// Queues the sub-pixel offsets on the stride-8 cell grid into the ring's offsets.
///
/// A slot or lag past the ring, or a ring too small for the frame, is refused.
pub(crate) fn run_subpixel_cell_aligned(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    dispatch_subpixel(client, inputs, ring, centre_slot, lag, true)
}

fn dispatch_subpixel(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
    cell_aligned: bool,
) -> Result<(), GpuError> {
    let kernel = &PASS_SUBPIXEL;
    let width = inputs.width;
    let height = inputs.height;
    let slice = FineSlice::new(kernel, ring, (width, height), centre_slot, lag)?;
    let grid = PassGrid::for_level(width, height, &FINE);
    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let vector_bytes = slice.vector_bytes();
    let params = inputs.params;
    let groups_x = if cell_aligned {
        grid.blocks_x.div_ceil(2)
    } else {
        grid.blocks_x
    };
    let groups_y = if cell_aligned {
        grid.blocks_y.div_ceil(2)
    } else {
        grid.blocks_y
    };

    let push = [
        width,
        height,
        params.lk_rounds,
        params.lk_edge_px,
        params.lk_clip.to_bits(),
        grid.blocks_x,
        grid.blocks_y,
        u32::from(cell_aligned),
    ];
    let bindings = [
        inputs.centre.range(0, guide_bytes),
        inputs.neighbour.range(0, guide_bytes),
        ring.vectors.range(slice.vector_offset, vector_bytes),
        ring.stats.range(slice.stats_offset, stats_bytes),
        ring.offsets.range(slice.vector_offset, vector_bytes),
    ];
    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups_x, groups_y, 1],
    };

    client.dispatch(&launch)
}
