#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use anyhow::ensure;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grid::PassGrid;
use super::kernels::{
    SEARCH_UNITS,
    pass_quick_search,
    pass_residual_stats,
    pass_stats_finish,
    pass_stats_scope,
};
use super::params::{LEVEL3, LevelSpec};
use super::ring::PAIR_STATS_WORDS;
use crate::motion::AFFINE_WORDS;
use crate::noise::select::SELECT_CUBE_THREADS;

/// Threads in a cube that resolves a quantile batch, capped at 1024.
pub(crate) fn resolve_cube_threads(client: &Client) -> u32 {
    let units = client.properties().hardware.max_units_per_cube;

    if units >= 1024 { 1024 } else { SELECT_CUBE_THREADS }
}

/// The blocks of the quick estimate's search, touching without overlap.
pub(crate) const QUICK_LEVEL: LevelSpec = LevelSpec {
    block: 16,
    step: 16,
    radius: 3,
    blur: 1.0,
};

/// The blocks of the quick estimate's grain area, touching without overlap.
pub(crate) const AREA_LEVEL: LevelSpec = LevelSpec {
    block: 8,
    step: 8,
    radius: 0,
    blur: 1.0,
};

/// The per-block arrays the grain stats fill before reducing them, sized for one frame.
#[derive(Clone)]
pub(crate) struct StatsScratch {
    width: u32,
    height: u32,
    block_values: Handle,
    energies: Handle,
    rhos: Handle,
    /// Each block's energy, or a value past the inside limit when its footprint leaves the frame.
    gates: Handle,
    /// One word bound in place of a vector source the kernel does not read.
    unused: Handle,
}

impl StatsScratch {
    pub(crate) fn new(client: &Client, width: u32, height: u32) -> Self {
        let quick_grid = PassGrid::for_level(width, height, &QUICK_LEVEL);
        let area_grid = PassGrid::for_level(width, height, &AREA_LEVEL);
        let level3_grid = PassGrid::for_level(width, height, &LEVEL3);
        let word = size_of::<f32>();
        let quick_blocks = quick_grid.blocks() as usize;
        let residual_blocks = area_grid.blocks().max(level3_grid.blocks()) as usize;

        Self {
            width,
            height,
            block_values: client.empty(quick_blocks * word),
            energies: client.empty(residual_blocks * word),
            rhos: client.empty(residual_blocks * word),
            gates: client.empty(residual_blocks * word),
            unused: client.empty(word),
        }
    }

    fn check(&self, width: u32, height: u32) -> Result<(), anyhow::Error> {
        let fits = self.width == width && self.height == height;
        ensure!(
            fits,
            "stats scratch is for {}x{}, not {width}x{height}",
            self.width,
            self.height,
        );

        Ok(())
    }
}

/// What the quick estimate reads.
pub(crate) struct QuickInputs<'a> {
    /// The centre frame's blur 1.0 guide.
    pub centre: &'a Handle,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: &'a Handle,
    /// Camera models of [AFFINE_WORDS](crate::motion::AFFINE_WORDS) words each.
    pub camera: &'a Handle,
    /// The model of this neighbour within `camera`.
    pub camera_index: u32,
    pub width: u32,
    pub height: u32,
    /// The quantile of the per-block variances that becomes `quick_v`.
    pub quantile: f32,
}

/// What the level-3 measurement reads.
pub(crate) struct Level3Inputs<'a> {
    /// The level-3 vectors, two `i32` words per block of the level-3 grid.
    pub vectors: &'a Handle,
    /// The centre frame's blur 1.0 guide.
    pub centre: &'a Handle,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: &'a Handle,
    pub width: u32,
    pub height: u32,
}

/// Writes the pair's `quick_v` and `quick_area` to `out_stats`.
///
/// `quick_v` is the `quantile` of `mean(diff^2) / 2` over 16 px blocks, each searched 3 px either
/// side of the camera's motion. `quick_area` comes from the camera-motion residual of 8 px blocks,
/// as `((1 + rho) / (1 - rho))^2` with `rho` the calm half's median lag-1 autocorrelation. The
/// calm half is the blocks whose residual energy is at or below the median.
///
/// The area counts only blocks whose centre and moved footprints lie inside the frame, or every
/// block when none does.
pub(crate) fn run_quick_noise(
    client: &Client,
    inputs: &QuickInputs,
    scratch: &StatsScratch,
    out_stats: &Handle,
) -> Result<(), anyhow::Error> {
    let width = inputs.width;
    let height = inputs.height;
    scratch.check(width, height)?;

    let quick_grid = PassGrid::for_level(width, height, &QUICK_LEVEL);
    let area_grid = PassGrid::for_level(width, height, &AREA_LEVEL);
    let guide_len = (width * height) as usize;
    let camera_len = ((inputs.camera_index + 1) * AFFINE_WORDS) as usize;
    let quick_blocks = quick_grid.blocks() as u32;
    let area_blocks = area_grid.blocks() as u32;

    unsafe {
        let centre_arg = BufferArg::from_raw_parts(inputs.centre.clone(), guide_len);
        let neighbour_arg = BufferArg::from_raw_parts(inputs.neighbour.clone(), guide_len);
        let camera_arg = BufferArg::from_raw_parts(inputs.camera.clone(), camera_len);
        let values_arg = BufferArg::from_raw_parts(scratch.block_values.clone(), quick_blocks as usize);
        let cube_count = CubeCount::new_2d(quick_grid.blocks_x, quick_grid.blocks_y);
        let dim = CubeDim::new_1d(SEARCH_UNITS);

        pass_quick_search::launch_unchecked(
            client,
            cube_count,
            dim,
            centre_arg,
            neighbour_arg,
            camera_arg,
            values_arg,
            width,
            height,
            inputs.camera_index,
            QUICK_LEVEL.block,
            QUICK_LEVEL.radius,
        );
    }

    let residuals = ResidualLaunch {
        centre: inputs.centre,
        neighbour: inputs.neighbour,
        camera: inputs.camera,
        camera_len,
        camera_index: inputs.camera_index,
        vectors: &scratch.unused,
        vector_len: 1,
        width,
        height,
    };
    residuals.launch(client, scratch, &area_grid, &AREA_LEVEL, true);

    finish(
        client,
        scratch,
        quick_blocks,
        area_blocks,
        inputs.quantile,
        out_stats,
        true,
    );

    Ok(())
}

/// Writes the pair's level-3 `v` and `area` to `out_stats`, from the level-3 field.
///
/// Each 16 px block of the level-3 grid gives the residual of its own vector, mean removed. `v`
/// is half the calm half's median residual energy. `area` is `((1 + rho) / (1 - rho))^2` with
/// `rho` the calm half's median lag-1 autocorrelation. The calm half is the blocks whose residual
/// energy is at or below the median.
///
/// Only blocks whose centre and moved footprints lie inside the frame count, or every block when
/// none does.
pub(crate) fn run_level3_stats(
    client: &Client,
    inputs: &Level3Inputs,
    scratch: &StatsScratch,
    out_stats: &Handle,
) -> Result<(), anyhow::Error> {
    let width = inputs.width;
    let height = inputs.height;
    scratch.check(width, height)?;

    let grid = PassGrid::for_level(width, height, &LEVEL3);
    let blocks = grid.blocks() as u32;

    let residuals = ResidualLaunch {
        centre: inputs.centre,
        neighbour: inputs.neighbour,
        camera: &scratch.unused,
        camera_len: 1,
        camera_index: 0,
        vectors: inputs.vectors,
        vector_len: (blocks * 2) as usize,
        width,
        height,
    };
    residuals.launch(client, scratch, &grid, &LEVEL3, false);

    finish(client, scratch, 1, blocks, 0.0, out_stats, false);

    Ok(())
}

/// The bindings of one [pass_residual_stats] launch.
struct ResidualLaunch<'a> {
    centre: &'a Handle,
    neighbour: &'a Handle,
    camera: &'a Handle,
    camera_len: usize,
    camera_index: u32,
    vectors: &'a Handle,
    vector_len: usize,
    width: u32,
    height: u32,
}

impl ResidualLaunch<'_> {
    fn launch(
        &self,
        client: &Client,
        scratch: &StatsScratch,
        grid: &PassGrid,
        level: &LevelSpec,
        from_camera: bool,
    ) {
        let guide_len = (self.width * self.height) as usize;
        let blocks = grid.blocks() as usize;
        let units = level.block * level.block;

        unsafe {
            let centre_arg = BufferArg::from_raw_parts(self.centre.clone(), guide_len);
            let neighbour_arg = BufferArg::from_raw_parts(self.neighbour.clone(), guide_len);
            let camera_arg = BufferArg::from_raw_parts(self.camera.clone(), self.camera_len);
            let vectors_arg = BufferArg::from_raw_parts(self.vectors.clone(), self.vector_len);
            let energies_arg = BufferArg::from_raw_parts(scratch.energies.clone(), blocks);
            let rhos_arg = BufferArg::from_raw_parts(scratch.rhos.clone(), blocks);
            let gates_arg = BufferArg::from_raw_parts(scratch.gates.clone(), blocks);
            let cube_count = CubeCount::new_2d(grid.blocks_x, grid.blocks_y);
            let dim = CubeDim::new_1d(units);

            pass_residual_stats::launch_unchecked(
                client,
                cube_count,
                dim,
                centre_arg,
                neighbour_arg,
                camera_arg,
                vectors_arg,
                energies_arg,
                rhos_arg,
                gates_arg,
                self.width,
                self.height,
                self.camera_index,
                level.block,
                level.step,
                from_camera,
            );
        }
    }
}

/// Reduces the scratch arrays to the pair's stats words, one cube per launch.
fn finish(
    client: &Client,
    scratch: &StatsScratch,
    value_count: u32,
    residual_count: u32,
    quantile: f32,
    out_stats: &Handle,
    quick: bool,
) {
    let stats_len = PAIR_STATS_WORDS as usize;
    let units = resolve_cube_threads(client);

    unsafe {
        let energies_arg = BufferArg::from_raw_parts(scratch.energies.clone(), residual_count as usize);
        let gates_arg = BufferArg::from_raw_parts(scratch.gates.clone(), residual_count as usize);
        let cube_count = CubeCount::new_1d(1);
        let dim = CubeDim::new_1d(units);

        pass_stats_scope::launch_unchecked(
            client,
            cube_count,
            dim,
            energies_arg,
            gates_arg,
            residual_count,
            units,
        );
    }

    unsafe {
        let values_arg = BufferArg::from_raw_parts(scratch.block_values.clone(), value_count as usize);
        let energies_arg = BufferArg::from_raw_parts(scratch.energies.clone(), residual_count as usize);
        let rhos_arg = BufferArg::from_raw_parts(scratch.rhos.clone(), residual_count as usize);
        let gates_arg = BufferArg::from_raw_parts(scratch.gates.clone(), residual_count as usize);
        let stats_arg = BufferArg::from_raw_parts(out_stats.clone(), stats_len);
        let cube_count = CubeCount::new_1d(1);
        let dim = CubeDim::new_1d(units);

        pass_stats_finish::launch_unchecked(
            client,
            cube_count,
            dim,
            values_arg,
            value_count,
            energies_arg,
            rhos_arg,
            gates_arg,
            residual_count,
            quantile,
            stats_arg,
            units,
            quick,
        );
    }
}
