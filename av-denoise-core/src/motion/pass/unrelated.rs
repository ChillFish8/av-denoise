#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grid::PassGrid;
use super::kernels::{UNRELATED_UNITS, pass_unrelated_energy};
use super::params::LevelSpec;

/// What the unrelated energy of one level's field reads.
pub(crate) struct UnrelatedInputs<'a> {
    /// The level's vectors, two `i32` words per block of the level's grid.
    pub vectors: &'a Handle,
    /// The centre frame's guide at the level's blur.
    pub centre: &'a Handle,
    /// The neighbour frame's guide at the level's blur.
    pub neighbour: &'a Handle,
    pub width: u32,
    pub height: u32,
}

/// Where the unrelated energy of one level's field goes, each one word per block of the level's
/// grid.
pub(crate) struct UnrelatedOutputs<'a> {
    /// Each block's unrelated energy.
    pub energies: &'a Handle,
    /// The least unrelated energy over each block's parts.
    pub part_energies: &'a Handle,
}

/// Writes each block's unrelated energy and the least over its parts to `outputs`.
pub(crate) fn run_unrelated_energy(
    client: &Client,
    inputs: &UnrelatedInputs,
    level: &LevelSpec,
    outputs: &UnrelatedOutputs,
) {
    let grid = PassGrid::for_level(inputs.width, inputs.height, level);
    let blocks = grid.blocks() as usize;
    let guide_len = (inputs.width * inputs.height) as usize;

    unsafe {
        let centre_arg = BufferArg::from_raw_parts(inputs.centre.clone(), guide_len);
        let neighbour_arg = BufferArg::from_raw_parts(inputs.neighbour.clone(), guide_len);
        let vectors_arg = BufferArg::from_raw_parts(inputs.vectors.clone(), blocks * 2);
        let energies_arg = BufferArg::from_raw_parts(outputs.energies.clone(), blocks);
        let part_energies_arg = BufferArg::from_raw_parts(outputs.part_energies.clone(), blocks);
        let cube_count = CubeCount::new_2d(grid.blocks_x, grid.blocks_y);
        let dim = CubeDim::new_1d(UNRELATED_UNITS);

        pass_unrelated_energy::launch_unchecked(
            client,
            cube_count,
            dim,
            centre_arg,
            neighbour_arg,
            vectors_arg,
            energies_arg,
            part_energies_arg,
            inputs.width,
            inputs.height,
            level.block,
            level.step,
        );
    }
}
