use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::motion_pass::{
    PassStatsKind,
    pass_guide_quantile,
    pass_level_block,
    pass_level_count,
    pass_level_grid_dims,
    pass_level_step,
};
use av_denoise_core::bench_api::motion_pass_gpu::{
    BenchStats,
    StatsStage,
    pan_camera,
    pass_guide,
    stats_chain,
};
use av_denoise_core::bench_api::noise_select::resolve_cube_threads;
use av_denoise_core::bench_api::pass_kernels::{
    AFFINE_WORDS,
    AREA_BLOCK,
    PAIR_STATS_WORDS,
    QUICK_BLOCK,
    QUICK_RADIUS,
    SEARCH_UNITS,
    pass_quick_search,
    pass_residual_stats,
    pass_stats_finish,
    pass_stats_scope,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::pass_search::{PAN, grained_plane};
use crate::kernels::{HEIGHT, WIDTH, block_sync};

/// Every kernel of the grain measurements, each timed on its own.
const STAGES: [StatsStage; 7] = [
    StatsStage::QuickSearch,
    StatsStage::ResidualArea,
    StatsStage::ResidualLevel3,
    StatsStage::ScopeArea,
    StatsStage::ScopeLevel3,
    StatsStage::FinishQuick,
    StatsStage::FinishLevel3,
];

/// The pan between the frames, which the camera and every level-3 vector hold.
const PAN_VECTOR: [i32; 2] = [PAN as i32, 0];

/// What one stats row times, one kernel or a whole measurement.
#[derive(Debug, Clone, Copy)]
enum StatsRow {
    /// One kernel, after the kernels before it ran once.
    Stage(StatsStage),
    /// Every kernel of one measurement.
    Chain(PassStatsKind),
}

/// The blur 1.0 guides of a 1080p frame pair, centre then neighbour.
struct StatsGuides {
    /// The centre frame's guide.
    centre: Vec<f32>,
    /// The neighbour frame's guide, panned by [PAN].
    neighbour: Vec<f32>,
}

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let guides = match stats_guides(gpu) {
        Ok(guides) => guides,
        Err(error) => {
            println!("  pass_stats rows: guide setup error: {error}");
            return;
        },
    };
    let cube_threads = resolve_cube_threads(cubecl);

    let stage_rows = STAGES.map(StatsRow::Stage);
    let chain_rows = [PassStatsKind::Quick, PassStatsKind::Level3].map(StatsRow::Chain);
    let rows = stage_rows.into_iter().chain(chain_rows);
    for row in rows {
        let bench = StatsBench {
            client: cubecl.clone(),
            row,
            centre: guides.centre.clone(),
            neighbour: guides.neighbour.clone(),
            cube_threads,
        };
        let launch = stats_launch(gpu, &guides, row, cube_threads);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// The blur 1.0 guides of two grained planes [PAN] pixels apart, built on rust-gpu.
fn stats_guides(gpu: &GpuClient) -> Result<StatsGuides, GpuError> {
    let centre_plane = grained_plane(0, 1);
    let neighbour_plane = grained_plane(PAN, 2);
    let centre = guide_of(gpu, &centre_plane)?;
    let neighbour = guide_of(gpu, &neighbour_plane)?;

    Ok(StatsGuides { centre, neighbour })
}

/// The blur 1.0 guide of the 1080p `plane`, read back.
fn guide_of(gpu: &GpuClient, plane: &[f32]) -> Result<Vec<f32>, GpuError> {
    let level3 = pass_level_count() - 1;
    let builder = pass_guide(gpu, level3)?;
    let source = gpu.upload_read_only(plane)?;
    let plane_bytes = u64::from(WIDTH * HEIGHT) * WORD_BYTES;
    let scratch = gpu.alloc(plane_bytes)?;
    let guide = gpu.alloc(plane_bytes)?;

    builder.run(gpu, &source, WIDTH, HEIGHT, &scratch, &guide)?;

    gpu.read(&guide)
}

/// A grain measurement's rust-gpu buffers, primed for `row`.
fn stats_launch(
    gpu: &GpuClient,
    guides: &StatsGuides,
    row: StatsRow,
    cube_threads: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let planes = [guides.centre.as_slice(), guides.neighbour.as_slice()];
    let stats = BenchStats::new(gpu, WIDTH, HEIGHT, planes, PAN_VECTOR, cube_threads)?;
    if let StatsRow::Stage(stage) = row {
        stats.prime(gpu, stage)?;
    }

    let launch = move |gpu: &GpuClient| match row {
        StatsRow::Stage(stage) => stats.run_stage(gpu, stage),
        StatsRow::Chain(kind) => stats.run(gpu, kind),
    };

    Ok(launch)
}

/// A 1080p frame pair's guides, the pan camera, a level-3 field and the per-block arrays.
#[derive(Clone)]
struct StatsInput {
    /// The centre guide.
    centre: Handle,
    /// The neighbour guide.
    neighbour: Handle,
    /// One camera model, the pan between the frames.
    camera: Handle,
    /// The level-3 field, every block set to [PAN_VECTOR].
    vectors: Handle,
    /// Each quick block's grain variance.
    block_values: Handle,
    /// Each block's residual energy.
    energies: Handle,
    /// Each block's residual lag-1 autocorrelation.
    rhos: Handle,
    /// Each block's gate.
    gates: Handle,
    /// One word bound in place of a vector source the kernel does not read.
    unused: Handle,
    /// The pair stats the finishes write.
    stats: Handle,
}

/// A buffer bound to a kernel with the number of words it holds.
struct Bound<'a> {
    /// The buffer.
    handle: &'a Handle,
    /// The words the kernel may read.
    len: usize,
}

/// The grid and sources of one `pass_residual_stats` launch.
struct ResidualShape<'a> {
    /// The blocks across and down.
    blocks: (u32, u32),
    /// The side of one block in pixels.
    block: u32,
    /// The pixels between neighbouring blocks.
    step: u32,
    /// The camera models, or the unused word.
    camera: Bound<'a>,
    /// The level-3 vectors, or the unused word.
    vectors: Bound<'a>,
}

/// The grain measurement kernels over a 1080p frame pair, on CubeCL.
struct StatsBench {
    /// The CubeCL client the kernels run on.
    client: Client,
    /// What the row times.
    row: StatsRow,
    /// The centre guide.
    centre: Vec<f32>,
    /// The neighbour guide.
    neighbour: Vec<f32>,
    /// The scope and finish workgroup size.
    cube_threads: u32,
}

impl StatsBench {
    fn quick_blocks(&self) -> (u32, u32) {
        let blocks_x = WIDTH.div_ceil(QUICK_BLOCK);
        let blocks_y = HEIGHT.div_ceil(QUICK_BLOCK);

        (blocks_x, blocks_y)
    }

    fn area_blocks(&self) -> (u32, u32) {
        let blocks_x = WIDTH.div_ceil(AREA_BLOCK);
        let blocks_y = HEIGHT.div_ceil(AREA_BLOCK);

        (blocks_x, blocks_y)
    }

    fn level3_blocks(&self) -> (u32, u32) {
        let level3 = pass_level_count() - 1;

        pass_level_grid_dims(level3, WIDTH, HEIGHT)
    }

    fn area_count(&self) -> u32 {
        let (blocks_x, blocks_y) = self.area_blocks();

        blocks_x * blocks_y
    }

    fn level3_count(&self) -> u32 {
        let (blocks_x, blocks_y) = self.level3_blocks();

        blocks_x * blocks_y
    }

    fn run_stage(&self, input: &StatsInput, stage: StatsStage) {
        match stage {
            StatsStage::QuickSearch => self.quick_search(input),
            StatsStage::ResidualArea => {
                let shape = self.area_shape(input);
                self.residuals(input, &shape, true);
            },
            StatsStage::ResidualLevel3 => {
                let shape = self.level3_shape(input);
                self.residuals(input, &shape, false);
            },
            StatsStage::ScopeArea => {
                let count = self.area_count();
                self.scope(input, count);
            },
            StatsStage::ScopeLevel3 => {
                let count = self.level3_count();
                self.scope(input, count);
            },
            StatsStage::FinishQuick => self.finish(input, true),
            StatsStage::FinishLevel3 => self.finish(input, false),
        }
    }

    fn quick_search(&self, input: &StatsInput) {
        let (blocks_x, blocks_y) = self.quick_blocks();
        let pixels = (WIDTH * HEIGHT) as usize;
        let blocks = (blocks_x * blocks_y) as usize;

        unsafe {
            let centre = BufferArg::from_raw_parts(input.centre.clone(), pixels);
            let neighbour = BufferArg::from_raw_parts(input.neighbour.clone(), pixels);
            let camera = BufferArg::from_raw_parts(input.camera.clone(), AFFINE_WORDS);
            let values = BufferArg::from_raw_parts(input.block_values.clone(), blocks);

            pass_quick_search::launch_unchecked(
                &self.client,
                CubeCount::new_2d(blocks_x, blocks_y),
                CubeDim::new_1d(SEARCH_UNITS),
                centre,
                neighbour,
                camera,
                values,
                WIDTH,
                HEIGHT,
                0,
                QUICK_BLOCK,
                QUICK_RADIUS,
            );
        }
    }

    /// The area grid, whose vectors come from the camera.
    fn area_shape<'a>(&self, input: &'a StatsInput) -> ResidualShape<'a> {
        ResidualShape {
            blocks: self.area_blocks(),
            block: AREA_BLOCK,
            step: AREA_BLOCK,
            camera: Bound {
                handle: &input.camera,
                len: AFFINE_WORDS,
            },
            vectors: Bound {
                handle: &input.unused,
                len: 1,
            },
        }
    }

    /// The level-3 grid, whose vectors come from the field.
    fn level3_shape<'a>(&self, input: &'a StatsInput) -> ResidualShape<'a> {
        let level3 = pass_level_count() - 1;
        let level3_blocks = self.level3_count() as usize;

        ResidualShape {
            blocks: self.level3_blocks(),
            block: pass_level_block(level3),
            step: pass_level_step(level3),
            camera: Bound {
                handle: &input.unused,
                len: 1,
            },
            vectors: Bound {
                handle: &input.vectors,
                len: 2 * level3_blocks,
            },
        }
    }

    fn residuals(&self, input: &StatsInput, shape: &ResidualShape, from_camera: bool) {
        let (blocks_x, blocks_y) = shape.blocks;
        let blocks = (blocks_x * blocks_y) as usize;
        let pixels = (WIDTH * HEIGHT) as usize;
        let units = shape.block * shape.block;

        unsafe {
            let centre = BufferArg::from_raw_parts(input.centre.clone(), pixels);
            let neighbour = BufferArg::from_raw_parts(input.neighbour.clone(), pixels);
            let camera = BufferArg::from_raw_parts(shape.camera.handle.clone(), shape.camera.len);
            let vectors = BufferArg::from_raw_parts(shape.vectors.handle.clone(), shape.vectors.len);
            let energies = BufferArg::from_raw_parts(input.energies.clone(), blocks);
            let rhos = BufferArg::from_raw_parts(input.rhos.clone(), blocks);
            let gates = BufferArg::from_raw_parts(input.gates.clone(), blocks);

            pass_residual_stats::launch_unchecked(
                &self.client,
                CubeCount::new_2d(blocks_x, blocks_y),
                CubeDim::new_1d(units),
                centre,
                neighbour,
                camera,
                vectors,
                energies,
                rhos,
                gates,
                WIDTH,
                HEIGHT,
                0,
                shape.block,
                shape.step,
                from_camera,
            );
        }
    }

    fn scope(&self, input: &StatsInput, count: u32) {
        let units = self.cube_threads;

        unsafe {
            let energies = BufferArg::from_raw_parts(input.energies.clone(), count as usize);
            let gates = BufferArg::from_raw_parts(input.gates.clone(), count as usize);

            pass_stats_scope::launch_unchecked(
                &self.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(units),
                energies,
                gates,
                count,
                units,
            );
        }
    }

    /// The reduction to the quick stats, or to the level-3 stats.
    fn finish(&self, input: &StatsInput, quick: bool) {
        let (quick_x, quick_y) = self.quick_blocks();
        let value_count = if quick { quick_x * quick_y } else { 1 };
        let count = if quick {
            self.area_count()
        } else {
            self.level3_count()
        };
        let quantile = if quick { pass_guide_quantile() } else { 0.0 };
        let units = self.cube_threads;

        unsafe {
            let values = BufferArg::from_raw_parts(input.block_values.clone(), value_count as usize);
            let energies = BufferArg::from_raw_parts(input.energies.clone(), count as usize);
            let rhos = BufferArg::from_raw_parts(input.rhos.clone(), count as usize);
            let gates = BufferArg::from_raw_parts(input.gates.clone(), count as usize);
            let stats = BufferArg::from_raw_parts(input.stats.clone(), PAIR_STATS_WORDS);

            pass_stats_finish::launch_unchecked(
                &self.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(units),
                values,
                value_count,
                energies,
                rhos,
                gates,
                count,
                quantile,
                stats,
                units,
                quick,
            );
        }
    }
}

impl Benchmark for StatsBench {
    type Input = StatsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let (quick_x, quick_y) = self.quick_blocks();
        let level3_count = self.level3_count();
        let level3_blocks = level3_count as usize;
        let area_count = self.area_count();
        let residual_blocks = area_count.max(level3_count) as usize;
        let word = size_of::<f32>();

        let camera_words = pan_camera(PAN_VECTOR);
        let vector_words: Vec<i32> = (0..level3_blocks).flat_map(|_| PAN_VECTOR).collect();
        let stats_words = [0.0_f32; PAIR_STATS_WORDS];
        let centre_bytes = f32::as_bytes(&self.centre);
        let neighbour_bytes = f32::as_bytes(&self.neighbour);
        let camera_bytes = f32::as_bytes(&camera_words);
        let vector_bytes = i32::as_bytes(&vector_words);
        let stats_bytes = f32::as_bytes(&stats_words);
        let value_bytes = (quick_x * quick_y) as usize * word;
        let residual_bytes = residual_blocks * word;

        let input = StatsInput {
            centre: self.client.create_from_slice(centre_bytes),
            neighbour: self.client.create_from_slice(neighbour_bytes),
            camera: self.client.create_from_slice(camera_bytes),
            vectors: self.client.create_from_slice(vector_bytes),
            block_values: self.client.empty(value_bytes),
            energies: self.client.empty(residual_bytes),
            rhos: self.client.empty(residual_bytes),
            gates: self.client.empty(residual_bytes),
            unused: self.client.empty(word),
            stats: self.client.create_from_slice(stats_bytes),
        };

        if let StatsRow::Stage(stage) = self.row {
            for &earlier in stage.earlier() {
                self.run_stage(&input, earlier);
            }
        }

        input
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        match self.row {
            StatsRow::Stage(stage) => self.run_stage(&input, stage),
            StatsRow::Chain(kind) => {
                for &stage in stats_chain(kind) {
                    self.run_stage(&input, stage);
                }
            },
        }

        Ok(())
    }

    fn name(&self) -> String {
        let name = match self.row {
            StatsRow::Stage(StatsStage::QuickSearch) => "pass_quick_search",
            StatsRow::Stage(StatsStage::ResidualArea) => "pass_residual_stats/area",
            StatsRow::Stage(StatsStage::ResidualLevel3) => "pass_residual_stats/level3",
            StatsRow::Stage(StatsStage::ScopeArea) => "pass_stats_scope/area",
            StatsRow::Stage(StatsStage::ScopeLevel3) => "pass_stats_scope/level3",
            StatsRow::Stage(StatsStage::FinishQuick) => "pass_stats_finish/quick",
            StatsRow::Stage(StatsStage::FinishLevel3) => "pass_stats_finish/level3",
            StatsRow::Chain(PassStatsKind::Quick) => "pass_stats/quick",
            StatsRow::Chain(PassStatsKind::Level3) => "pass_stats/level3",
        };

        name.to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
