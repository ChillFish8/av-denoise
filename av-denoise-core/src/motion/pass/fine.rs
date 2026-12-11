#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use anyhow::ensure;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grid::PassGrid;
use super::kernels::{LK_UNITS, SEARCH_UNITS, pass_recalculate, pass_subpixel};
use super::params::{FINE, LEVEL3, PassParams};
use super::ring::{PAIR_STATS_WORDS, PassRing};

/// What the fine level reads.
pub(crate) struct FineInputs<'a> {
    /// The level-3 vectors, two `i32` words per block of the level-3 grid.
    pub parent: &'a Handle,
    /// The centre frame's blur 1.0 guide.
    pub centre: &'a Handle,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: &'a Handle,
    pub width: u32,
    pub height: u32,
    pub params: PassParams,
}

/// The ring slice one centre slot and lag write, bound at its byte offsets.
struct FineSlice {
    vectors: Handle,
    offsets: Handle,
    costs: Handle,
    stats: Handle,
}

impl FineSlice {
    fn new(ring: &PassRing, grid: &PassGrid, centre_slot: u32, lag: i32) -> Result<Self, anyhow::Error> {
        let blocks = grid.blocks();
        let vector_room = u64::from(ring.vector_stride());
        let cost_room = u64::from(ring.cost_stride());
        ensure!(
            vector_room >= blocks * 2 && cost_room >= blocks,
            "the ring holds fewer than the frame's {blocks} fine blocks"
        );

        let vector_offset = ring.vector_offset(centre_slot, lag) as u64;
        let offset_offset = ring.offset_offset(centre_slot, lag) as u64;
        let cost_offset = ring.cost_offset(centre_slot, lag) as u64;
        let stats_offset = ring.stats_offset(centre_slot, lag) as u64;

        Ok(Self {
            vectors: ring.vectors.clone().offset_start(vector_offset),
            offsets: ring.offsets.clone().offset_start(offset_offset),
            costs: ring.costs.clone().offset_start(cost_offset),
            stats: ring.stats.clone().offset_start(stats_offset),
        })
    }
}

/// Runs the fine level for one centre slot and lag, writing its vectors, costs and offsets.
///
/// It reads the pair's level-3 `v` and `area` from the slice's stats.
pub(crate) fn run_fine(
    client: &Client,
    inputs: &FineInputs,
    ring: &PassRing,
    centre_slot: u32,
    lag: i32,
) -> Result<(), anyhow::Error> {
    run_recalculate(client, inputs, ring, centre_slot, lag)?;
    run_subpixel(client, inputs, ring, centre_slot, lag)
}

/// Recalculates the level-3 field on the fine grid into the ring's vectors and costs.
pub(crate) fn run_recalculate(
    client: &Client,
    inputs: &FineInputs,
    ring: &PassRing,
    centre_slot: u32,
    lag: i32,
) -> Result<(), anyhow::Error> {
    let width = inputs.width;
    let height = inputs.height;
    let grid = PassGrid::for_level(width, height, &FINE);
    let parent_grid = PassGrid::for_level(width, height, &LEVEL3);
    let slice = FineSlice::new(ring, &grid, centre_slot, lag)?;

    let guide_len = (width * height) as usize;
    let blocks = grid.blocks() as usize;
    let parent_len = (parent_grid.blocks() * 2) as usize;
    let stats_len = PAIR_STATS_WORDS as usize;
    let cube_count = CubeCount::new_2d(grid.blocks_x, grid.blocks_y);
    let dim = CubeDim::new_1d(SEARCH_UNITS);
    let params = inputs.params;

    unsafe {
        let centre_arg = BufferArg::from_raw_parts(inputs.centre.clone(), guide_len);
        let neighbour_arg = BufferArg::from_raw_parts(inputs.neighbour.clone(), guide_len);
        let parent_arg = BufferArg::from_raw_parts(inputs.parent.clone(), parent_len);
        let stats_arg = BufferArg::from_raw_parts(slice.stats, stats_len);
        let vectors_arg = BufferArg::from_raw_parts(slice.vectors, blocks * 2);
        let costs_arg = BufferArg::from_raw_parts(slice.costs, blocks);

        pass_recalculate::launch_unchecked(
            client,
            cube_count,
            dim,
            centre_arg,
            neighbour_arg,
            parent_arg,
            stats_arg,
            vectors_arg,
            costs_arg,
            width,
            height,
            params.lambda_flat,
            params.ratio_knee,
            params.lambda_min,
            params.recalc_k,
            FINE.block,
            FINE.step,
            LEVEL3.block,
            LEVEL3.step,
            params.recalc_radius,
        );
    }

    Ok(())
}

/// Finds the sub-pixel offsets of the ring's fine vectors into the ring's offsets.
pub(crate) fn run_subpixel(
    client: &Client,
    inputs: &FineInputs,
    ring: &PassRing,
    centre_slot: u32,
    lag: i32,
) -> Result<(), anyhow::Error> {
    let width = inputs.width;
    let height = inputs.height;
    let grid = PassGrid::for_level(width, height, &FINE);
    let slice = FineSlice::new(ring, &grid, centre_slot, lag)?;

    let guide_len = (width * height) as usize;
    let blocks = grid.blocks() as usize;
    let stats_len = PAIR_STATS_WORDS as usize;
    let cube_count = CubeCount::new_2d(grid.blocks_x, grid.blocks_y);
    let dim = CubeDim::new_1d(LK_UNITS);
    let params = inputs.params;

    unsafe {
        let centre_arg = BufferArg::from_raw_parts(inputs.centre.clone(), guide_len);
        let neighbour_arg = BufferArg::from_raw_parts(inputs.neighbour.clone(), guide_len);
        let vectors_arg = BufferArg::from_raw_parts(slice.vectors, blocks * 2);
        let stats_arg = BufferArg::from_raw_parts(slice.stats, stats_len);
        let offsets_arg = BufferArg::from_raw_parts(slice.offsets, blocks * 2);

        pass_subpixel::launch_unchecked(
            client,
            cube_count,
            dim,
            centre_arg,
            neighbour_arg,
            vectors_arg,
            stats_arg,
            offsets_arg,
            width,
            height,
            params.lk_rounds,
            params.lk_edge_px,
            params.lk_clip,
            FINE.block,
            FINE.step,
        );
    }

    Ok(())
}
