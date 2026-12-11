#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use anyhow::ensure;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grid::PassGrid;
use super::kernels::{SEARCH_UNITS, pass_level_search};
use super::params::{COARSE_SCALE, LevelSpec, PassParams};
use super::ring::PAIR_STATS_WORDS;
use crate::motion::AFFINE_WORDS;

/// Where one level's search starts.
#[derive(Clone, Copy)]
pub(crate) enum LevelStarts<'a> {
    /// Around the camera and zero on the coarse guide, with the camera as predictor.
    Coarse,
    /// Around the camera and zero, with the camera as predictor.
    Camera {
        /// One extra start per block, two `i32` words each.
        seeds: Option<&'a Handle>,
        /// The coarse level's vectors. Each block also starts at the one of its coarse block's 3x3
        /// neighbourhood that matches it best.
        coarse: Option<&'a Handle>,
    },
    /// Around the coarser level's vectors, with the median of their 3x3 neighbourhood as predictor.
    Parent(&'a Handle),
}

/// What one level's search reads.
pub(crate) struct LevelInputs<'a> {
    /// The centre frame's guide for the level.
    pub centre: &'a Handle,
    /// The neighbour frame's guide for the level.
    pub neighbour: &'a Handle,
    /// Where the level's search starts.
    pub starts: LevelStarts<'a>,
    /// One word bound in place of a parent or seeds the launch does not read.
    pub unused: &'a Handle,
    /// Camera models of [AFFINE_WORDS](crate::motion::AFFINE_WORDS) words each.
    pub camera: &'a Handle,
    /// The model of this neighbour within `camera`.
    pub camera_index: u32,
    /// The pair's [PAIR_STATS_WORDS](super::ring::PAIR_STATS_WORDS) words.
    pub guide_stats: &'a Handle,
    /// The guide's width, the coarse guide's on the coarse level.
    pub width: u32,
    /// The guide's height, the coarse guide's on the coarse level.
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
/// A level that starts from a parent must step half as far as the parent's grid.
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
    let parent_blocks_x = grid.blocks_x.div_ceil(2);
    let parent_blocks_y = grid.blocks_y.div_ceil(2);
    let parent_len = (parent_blocks_x * parent_blocks_y * 2) as usize;
    let unused = (inputs.unused.clone(), 1);

    let (camera_led, scale, seeds, parent) = match inputs.starts {
        LevelStarts::Coarse => (true, COARSE_SCALE, None, None),
        LevelStarts::Camera { seeds, coarse } => (true, 1, seeds, coarse),
        LevelStarts::Parent(parent) => (false, 1, None, Some(parent)),
    };
    let seeded = seeds.is_some();
    let parented = camera_led && parent.is_some();
    let parent_scale = if parented { COARSE_SCALE } else { 1 };

    let (seeds, seeds_len) = match seeds {
        Some(handle) => (handle.clone(), blocks * 2),
        None => unused.clone(),
    };
    let (parent, parent_len) = match parent {
        Some(handle) => (handle.clone(), parent_len),
        None => unused,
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
            camera_led,
            seeded,
            parented,
            scale,
            parent_scale,
        );
    }

    Ok(())
}
