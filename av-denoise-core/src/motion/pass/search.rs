use anyhow::ensure;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grid::PassGrid;
use super::kernels::{SEARCH_UNITS, pass_level_search};
use super::params::{LevelSpec, PassParams};
use super::ring::PAIR_STATS_WORDS;
use crate::motion::AFFINE_WORDS;

/// What one level's search reads.
pub(crate) struct LevelInputs<'a> {
    /// The centre frame's guide for the level.
    pub centre: &'a Handle,
    /// The neighbour frame's guide for the level.
    pub neighbour: &'a Handle,
    /// The coarser level's vectors, or `None` on the first level.
    pub parent: Option<&'a Handle>,
    /// One extra start per block of the first level, two `i32` words each.
    pub seeds: Option<&'a Handle>,
    /// One word bound in place of a parent or seeds the launch does not read.
    pub unused: &'a Handle,
    /// Camera models of [AFFINE_WORDS](crate::motion::AFFINE_WORDS) words each.
    pub camera: &'a Handle,
    /// The model of this neighbour within `camera`.
    pub camera_index: u32,
    /// The pair's [PAIR_STATS_WORDS](super::ring::PAIR_STATS_WORDS) words.
    pub guide_stats: &'a Handle,
    /// The frame width.
    pub width: u32,
    /// The frame height.
    pub height: u32,
    pub params: PassParams,
}

/// Where one level's search writes.
pub(crate) struct LevelOutputs<'a> {
    /// Two `i32` words per block, the vector in pixels.
    pub vectors: &'a Handle,
    /// One `f32` per block, the winning vector's SSD on the guide.
    pub costs: &'a Handle,
}

/// Runs one level of the motion search over every block of the level's grid.
///
/// A child level's grid must step half as far as its parent's. Only the first level takes seeds.
pub(crate) fn run_level_search(
    client: &Client,
    level: &LevelSpec,
    inputs: &LevelInputs,
    outputs: &LevelOutputs,
) -> Result<(), anyhow::Error> {
    let block = level.block;
    let step = level.step;
    let radius = level.radius;
    ensure!(
        block >= step && step > 0,
        "level block {block} must cover its step {step}"
    );

    let grid = PassGrid::for_level(inputs.width, inputs.height, level);
    let guide_len = (inputs.width * inputs.height) as usize;
    let blocks = grid.blocks() as usize;
    let first = inputs.parent.is_none();
    let seeded = inputs.seeds.is_some();
    ensure!(first || !seeded, "only the first level takes seeds");

    let (seeds, seeds_len) = match inputs.seeds {
        Some(handle) => (handle.clone(), blocks * 2),
        None => (inputs.unused.clone(), 1),
    };

    let parent_blocks_x = grid.blocks_x.div_ceil(2);
    let parent_blocks_y = grid.blocks_y.div_ceil(2);
    let parent_len = (parent_blocks_x * parent_blocks_y * 2) as usize;
    let (parent, parent_len) = match inputs.parent {
        Some(handle) => (handle.clone(), parent_len),
        None => (inputs.unused.clone(), 1),
    };

    let camera_len = ((inputs.camera_index + 1) * AFFINE_WORDS) as usize;
    let stats_len = PAIR_STATS_WORDS as usize;
    let cube_count = CubeCount::new_2d(grid.blocks_x, grid.blocks_y);
    let dim = CubeDim::new_1d(SEARCH_UNITS);
    let params = inputs.params;

    unsafe {
        let centre_arg = BufferArg::from_raw_parts(inputs.centre.clone(), guide_len);
        let neighbour_arg = BufferArg::from_raw_parts(inputs.neighbour.clone(), guide_len);
        let parent_arg = BufferArg::from_raw_parts(parent, parent_len);
        let seeds_arg = BufferArg::from_raw_parts(seeds, seeds_len);
        let camera_arg = BufferArg::from_raw_parts(inputs.camera.clone(), camera_len);
        let stats_arg = BufferArg::from_raw_parts(inputs.guide_stats.clone(), stats_len);
        let vectors_arg = BufferArg::from_raw_parts(outputs.vectors.clone(), blocks * 2);
        let costs_arg = BufferArg::from_raw_parts(outputs.costs.clone(), blocks);

        pass_level_search::launch_unchecked(
            client,
            cube_count,
            dim,
            centre_arg,
            neighbour_arg,
            parent_arg,
            seeds_arg,
            camera_arg,
            stats_arg,
            vectors_arg,
            costs_arg,
            inputs.width,
            inputs.height,
            inputs.camera_index,
            params.lambda_flat,
            params.ratio_knee,
            params.lambda_min,
            block,
            step,
            radius,
            first,
            seeded,
        );
    }

    Ok(())
}
