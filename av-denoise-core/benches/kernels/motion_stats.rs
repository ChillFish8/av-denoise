use av_denoise_core::bench_api::io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::motion_pass::{PassStatsKind, pass_level_count};
use av_denoise_core::bench_api::motion_pass_kernels::{BenchStats, StatsStage, pass_guide};

use super::{HEIGHT, PAN, WIDTH, grained_plane, measure_or_report};

const STAGES: [StatsStage; 7] = [
    StatsStage::QuickSearch,
    StatsStage::ResidualArea,
    StatsStage::ResidualLevel3,
    StatsStage::ScopeArea,
    StatsStage::ScopeLevel3,
    StatsStage::FinishQuick,
    StatsStage::FinishLevel3,
];

const PAN_VECTOR: [i32; 2] = [PAN as i32, 0];

#[derive(Debug, Clone, Copy)]
enum StatsRow {
    Stage(StatsStage),
    Chain(PassStatsKind),
}

impl StatsRow {
    fn name(self) -> &'static str {
        match self {
            StatsRow::Stage(StatsStage::QuickSearch) => "pass_quick_search",
            StatsRow::Stage(StatsStage::ResidualArea) => "pass_residual_stats/area",
            StatsRow::Stage(StatsStage::ResidualLevel3) => "pass_residual_stats/level3",
            StatsRow::Stage(StatsStage::ScopeArea) => "pass_stats_scope/area",
            StatsRow::Stage(StatsStage::ScopeLevel3) => "pass_stats_scope/level3",
            StatsRow::Stage(StatsStage::FinishQuick) => "pass_stats_finish/quick",
            StatsRow::Stage(StatsStage::FinishLevel3) => "pass_stats_finish/level3",
            StatsRow::Chain(PassStatsKind::Quick) => "pass_stats/quick",
            StatsRow::Chain(PassStatsKind::Level3) => "pass_stats/level3",
        }
    }
}

struct StatsGuides {
    centre: Vec<f32>,
    neighbour: Vec<f32>,
}

pub fn run_all(gpu: &GpuClient) {
    let guides = match stats_guides(gpu) {
        Ok(guides) => guides,
        Err(error) => {
            println!("  pass_stats rows: guide setup error: {error}");
            return;
        },
    };
    let cube_threads = gpu.properties().max_workgroup_size[0].min(256);

    let stage_rows = STAGES.map(StatsRow::Stage);
    let chain_rows = [PassStatsKind::Quick, PassStatsKind::Level3].map(StatsRow::Chain);
    let rows = stage_rows.into_iter().chain(chain_rows);
    for row in rows {
        let launch = stats_launch(gpu, &guides, row, cube_threads);
        measure_or_report(row.name(), gpu, launch);
    }
}

fn stats_guides(gpu: &GpuClient) -> Result<StatsGuides, GpuError> {
    let centre_plane = grained_plane(0, 1);
    let neighbour_plane = grained_plane(PAN, 2);
    let centre = guide_of(gpu, &centre_plane)?;
    let neighbour = guide_of(gpu, &neighbour_plane)?;

    Ok(StatsGuides { centre, neighbour })
}

fn guide_of(gpu: &GpuClient, plane: &[f32]) -> Result<Vec<f32>, GpuError> {
    let level3 = pass_level_count() - 1;
    let builder = pass_guide(gpu, level3)?;
    let source = gpu.upload(plane)?;
    let plane_bytes = u64::from(WIDTH * HEIGHT) * WORD_BYTES;
    let scratch = gpu.alloc(plane_bytes)?;
    let guide = gpu.alloc(plane_bytes)?;

    builder.run(gpu, &source, WIDTH, HEIGHT, &scratch, &guide)?;

    gpu.read(&guide)
}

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
