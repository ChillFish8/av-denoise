use super::constants::LK_UNITS;
use super::grid::PassGrid;
use super::params::{FINE, LEVEL3, PassParams};
#[cfg(any(test, feature = "bench-api"))]
use super::ring::PAIR_STATS_WORDS;
use super::search::SSD_LOOP_BASE;
use super::{PassRingBuffers, check_centre_slot, check_lag, check_ring_blocks};
use crate::gpu::shader_index::{PASS_RECALCULATE_GATE, PASS_RECALCULATE_SEARCH, PASS_SUBPIXEL};
use crate::gpu::{
    BufferRange,
    GpuBuffer,
    GpuClient,
    GpuError,
    IndirectLaunch,
    KernelEntry,
    Launch,
    WORD_BYTES,
};

/// Threads in one workgroup of `pass_recalculate_gate`.
const RECALC_GATE_UNITS: u32 = 256;

/// Fine blocks evaluated by one workgroup of `pass_recalculate_gate`.
const RECALC_GATE_BLOCKS_PER_WG: u32 = 32;

/// The binding slots of `pass_recalculate_gate`.
const RECALC_GATE_SLOTS: u32 = 8;

/// Threads in one workgroup of `pass_recalculate_search`.
const RECALC_SEARCH_UNITS: u32 = 64;

/// The binding slots of `pass_recalculate_search`.
const RECALC_SEARCH_SLOTS: u32 = 7;

/// The words of the indirect dispatch buffer `[x, y, z, count]`.
const RECALC_INDIRECT_WORDS: u64 = 4;

/// Initial indirect dispatch arguments before `pass_recalculate_gate` accumulates failing blocks.
const RECALC_INDIRECT_RESET: [u32; 4] = [0, 1, 1, 0];

/// The binding slots of `pass_subpixel`.
const SUBPIXEL_SLOTS: u32 = 5;

/// The only radius `pass_recalculate_search` searches, in pixels.
const RECALC_RADIUS: u32 = 2;

const _: () = assert!(
    PASS_RECALCULATE_GATE.workgroup[0] == RECALC_GATE_UNITS,
    "pass_recalculate_gate runs 256 threads per workgroup"
);
const _: () = assert!(
    PASS_RECALCULATE_GATE.binding_slots() == RECALC_GATE_SLOTS,
    "pass_recalculate_gate binds its eight slots"
);
const _: () = assert!(
    PASS_RECALCULATE_SEARCH.workgroup[0] == RECALC_SEARCH_UNITS,
    "pass_recalculate_search runs 64 threads per workgroup"
);
const _: () = assert!(
    PASS_RECALCULATE_SEARCH.binding_slots() == RECALC_SEARCH_SLOTS,
    "pass_recalculate_search binds its seven slots"
);
const _: () = assert!(
    PASS_SUBPIXEL.workgroup[0] == LK_UNITS,
    "pass_subpixel runs the Lucas-Kanade units"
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

/// Reusable scratch buffers for the two-pass fine recalculation.
pub(crate) struct RecalcScratch {
    /// Compacted fine block indices that failed the inheritance gate.
    pub(crate) worklist: GpuBuffer,
    /// Indirect dispatch arguments `[x, y, z, count]` for `pass_recalculate_search`.
    pub(crate) indirect: GpuBuffer,
}

impl RecalcScratch {
    /// Allocates recalculation scratch buffers for a `width` by `height` frame.
    pub(crate) fn new(client: &GpuClient, width: u32, height: u32) -> Result<Self, GpuError> {
        let grid = PassGrid::for_level(width, height, &FINE);
        let blocks = grid.blocks();
        let worklist = client.alloc(blocks * WORD_BYTES)?;
        let indirect = client.alloc(RECALC_INDIRECT_WORDS * WORD_BYTES)?;

        Ok(Self { worklist, indirect })
    }
}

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
    #[cfg(any(test, feature = "bench-api"))]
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
            #[cfg(any(test, feature = "bench-api"))]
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
    scratch: &RecalcScratch,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    run_recalculate(client, inputs, scratch, ring, centre_slot, lag)?;
    run_subpixel(client, inputs, ring, centre_slot, lag)
}

/// Resets the indirect dispatch arguments in `scratch` before [run_recalculate_gate].
pub(crate) fn reset_recalculate(client: &GpuClient, scratch: &RecalcScratch) -> Result<(), GpuError> {
    client.write_small(&scratch.indirect, &RECALC_INDIRECT_RESET)
}

/// Queues the two-pass recalculation of the level-3 field on the fine grid into the ring's vectors
/// and costs.
///
/// A search radius other than [RECALC_RADIUS] is refused. So is a slot or lag past the ring, or a
/// ring too small for the frame.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn run_recalculate(
    client: &GpuClient,
    inputs: &FineInputs,
    scratch: &RecalcScratch,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    let slice = FineSlice::new(
        &PASS_RECALCULATE_GATE,
        ring,
        (inputs.width, inputs.height),
        centre_slot,
        lag,
    )?;
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let stats = ring.stats.range(slice.stats_offset, stats_bytes);
    reset_recalculate(client, scratch)?;
    run_recalculate_gate(client, inputs, scratch, ring, stats, centre_slot, lag)?;
    run_recalculate_search(client, inputs, scratch, ring, stats, centre_slot, lag)
}

/// Queues `pass_recalculate_gate` reading pair stats from `stats`, assuming [reset_recalculate]
/// has already reset `scratch.indirect`.
pub(crate) fn run_recalculate_gate(
    client: &GpuClient,
    inputs: &FineInputs,
    scratch: &RecalcScratch,
    ring: &PassRingBuffers<'_>,
    stats: BufferRange<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    let gate_kernel = &PASS_RECALCULATE_GATE;
    let search_kernel = &PASS_RECALCULATE_SEARCH;
    let params = inputs.params;
    if params.recalc_radius != RECALC_RADIUS {
        let radius = params.recalc_radius;
        let variant = format!("a recalculation {radius} px either side");
        return Err(GpuError::MissingVariant {
            name: search_kernel.name,
            variant,
        });
    }

    let width = inputs.width;
    let height = inputs.height;
    let slice = FineSlice::new(gate_kernel, ring, (width, height), centre_slot, lag)?;
    let grid = PassGrid::for_level(width, height, &FINE);
    let parent_grid = PassGrid::for_level(width, height, &LEVEL3);
    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let parent_bytes = parent_grid.blocks() * 2 * WORD_BYTES;
    let vector_bytes = slice.vector_bytes();
    let cost_bytes = slice.cost_bytes();
    let worklist_bytes = slice.blocks * WORD_BYTES;

    let gate_push = [
        width,
        height,
        grid.blocks_x,
        grid.blocks_y,
        params.recalc_k.to_bits(),
        SSD_LOOP_BASE,
    ];
    let gate_bindings = [
        inputs.centre.range(0, guide_bytes),
        inputs.neighbour.range(0, guide_bytes),
        inputs.parent.range(0, parent_bytes),
        stats,
        ring.vectors.range(slice.vector_offset, vector_bytes),
        ring.costs.range(slice.cost_offset, cost_bytes),
        scratch.worklist.range(0, worklist_bytes),
        scratch.indirect.whole(),
    ];
    let gate_groups = (slice.blocks as u32).div_ceil(RECALC_GATE_BLOCKS_PER_WG);
    let gate_launch = Launch {
        kernel: gate_kernel,
        spec: &[],
        push: bytemuck::cast_slice(&gate_push),
        bindings: &gate_bindings,
        groups: [gate_groups, 1, 1],
    };

    client.dispatch(&gate_launch)
}

/// Returns the fine vectors and costs slices in `ring` for `centre_slot` and `lag`.
pub(crate) fn recalculate_output_ranges<'a>(
    ring: &'a PassRingBuffers<'_>,
    dims: (u32, u32),
    centre_slot: u32,
    lag: i32,
) -> Result<(BufferRange<'a>, BufferRange<'a>), GpuError> {
    let slice = FineSlice::new(&PASS_RECALCULATE_SEARCH, ring, dims, centre_slot, lag)?;
    let vector_bytes = slice.vector_bytes();
    let cost_bytes = slice.cost_bytes();
    let vectors = ring.vectors.range(slice.vector_offset, vector_bytes);
    let costs = ring.costs.range(slice.cost_offset, cost_bytes);

    Ok((vectors, costs))
}

/// Queues `pass_recalculate_search` with an explicit kernel entry and optional output override.
#[expect(
    clippy::too_many_arguments,
    reason = "recalculate search dispatch forwards slice coordinates and optional output override"
)]
pub(crate) fn dispatch_recalculate_search_entry(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    inputs: &FineInputs,
    scratch: &RecalcScratch,
    ring: &PassRingBuffers<'_>,
    stats: BufferRange<'_>,
    centre_slot: u32,
    lag: i32,
    outputs_override: Option<(BufferRange<'_>, BufferRange<'_>)>,
) -> Result<(), GpuError> {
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
    let worklist_bytes = slice.blocks * WORD_BYTES;
    let (out_vectors, out_costs) = match outputs_override {
        Some(ranges) => ranges,
        None => recalculate_output_ranges(ring, (width, height), centre_slot, lag)?,
    };

    let search_push = [
        width,
        height,
        grid.blocks_x,
        grid.blocks_y,
        params.lambda_flat.to_bits(),
        params.ratio_knee.to_bits(),
        params.lambda_min.to_bits(),
        SSD_LOOP_BASE,
    ];
    let search_bindings = [
        inputs.centre.range(0, guide_bytes),
        inputs.neighbour.range(0, guide_bytes),
        inputs.parent.range(0, parent_bytes),
        stats,
        scratch.worklist.range(0, worklist_bytes),
        out_vectors,
        out_costs,
    ];
    let search_launch = IndirectLaunch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&search_push),
        bindings: &search_bindings,
        indirect: &scratch.indirect,
        indirect_offset: 0,
    };

    client.dispatch_indirect(&search_launch)
}

/// Queues `pass_recalculate_search` reading pair stats from `stats`, after [run_recalculate_gate].
pub(crate) fn run_recalculate_search(
    client: &GpuClient,
    inputs: &FineInputs,
    scratch: &RecalcScratch,
    ring: &PassRingBuffers<'_>,
    stats: BufferRange<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    dispatch_recalculate_search_entry(
        client,
        &PASS_RECALCULATE_SEARCH,
        inputs,
        scratch,
        ring,
        stats,
        centre_slot,
        lag,
        None,
    )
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
    let slice = FineSlice::new(
        &PASS_SUBPIXEL,
        ring,
        (inputs.width, inputs.height),
        centre_slot,
        lag,
    )?;
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let stats = ring.stats.range(slice.stats_offset, stats_bytes);

    dispatch_subpixel(client, inputs, ring, stats, centre_slot, lag, false)
}

/// Queues the sub-pixel offsets on the stride-8 cell grid into the ring's offsets.
///
/// A slot or lag past the ring, or a ring too small for the frame, is refused.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn run_subpixel_cell_aligned(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    let slice = FineSlice::new(
        &PASS_SUBPIXEL,
        ring,
        (inputs.width, inputs.height),
        centre_slot,
        lag,
    )?;
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let stats = ring.stats.range(slice.stats_offset, stats_bytes);

    dispatch_subpixel(client, inputs, ring, stats, centre_slot, lag, true)
}

/// Queues the sub-pixel offsets on the stride-8 cell grid into the ring's offsets, reading pair
/// stats from `stats`.
pub(crate) fn run_subpixel_cell_aligned_with_stats(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    stats: BufferRange<'_>,
    centre_slot: u32,
    lag: i32,
) -> Result<(), GpuError> {
    dispatch_subpixel(client, inputs, ring, stats, centre_slot, lag, true)
}

/// Returns the sub-pixel offsets slice in `ring` for `centre_slot` and `lag`.
pub(crate) fn subpixel_offsets_range<'a>(
    ring: &'a PassRingBuffers<'_>,
    dims: (u32, u32),
    centre_slot: u32,
    lag: i32,
) -> Result<BufferRange<'a>, GpuError> {
    let slice = FineSlice::new(&PASS_SUBPIXEL, ring, dims, centre_slot, lag)?;
    let vector_bytes = slice.vector_bytes();

    Ok(ring.offsets.range(slice.vector_offset, vector_bytes))
}

/// Queues the sub-pixel refinement with an explicit kernel entry and optional output override.
#[expect(
    clippy::too_many_arguments,
    reason = "motion subpixel dispatch forwards slice coordinates and optional output override"
)]
pub(crate) fn dispatch_subpixel_entry(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    stats: BufferRange<'_>,
    centre_slot: u32,
    lag: i32,
    cell_aligned: bool,
    offsets_override: Option<BufferRange<'_>>,
) -> Result<(), GpuError> {
    let width = inputs.width;
    let height = inputs.height;
    let slice = FineSlice::new(kernel, ring, (width, height), centre_slot, lag)?;
    let grid = PassGrid::for_level(width, height, &FINE);
    let guide_bytes = u64::from(width * height) * WORD_BYTES;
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
    let offsets = match offsets_override {
        Some(range) => range,
        None => subpixel_offsets_range(ring, (width, height), centre_slot, lag)?,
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
        stats,
        offsets,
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

fn dispatch_subpixel(
    client: &GpuClient,
    inputs: &FineInputs,
    ring: &PassRingBuffers<'_>,
    stats: BufferRange<'_>,
    centre_slot: u32,
    lag: i32,
    cell_aligned: bool,
) -> Result<(), GpuError> {
    dispatch_subpixel_entry(
        client,
        &PASS_SUBPIXEL,
        inputs,
        ring,
        stats,
        centre_slot,
        lag,
        cell_aligned,
        None,
    )
}
