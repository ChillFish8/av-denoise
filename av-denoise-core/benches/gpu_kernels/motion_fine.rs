use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion_pass::{FineData, FineRow};
use av_denoise_core::bench_api::motion_pass_gpu::BenchFine;

use super::motion_search::{GuidePair, PAN_VECTOR, guide_pair};
use super::{PAN, grained_plane, measure_or_report};

pub fn run_all(gpu: &GpuClient) {
    for row in FineRow::ALL {
        let pair = match row_guides(gpu, row) {
            Ok(pair) => pair,
            Err(error) => {
                println!("  {}: guide setup error: {error}", row.name());
                continue;
            },
        };
        let data = FineData::new(
            row,
            pair.width,
            pair.height,
            pair.centre,
            pair.neighbour,
            PAN_VECTOR,
        );

        let name = row.name();
        let launch = fine_launch(gpu, &data);
        measure_or_report(name, gpu, launch);
    }
}

fn row_guides(gpu: &GpuClient, row: FineRow) -> Result<GuidePair, GpuError> {
    let centre_plane = grained_plane(0, 1);
    let neighbour_plane = grained_plane(PAN, 2);
    let centre_source = gpu.upload(&centre_plane)?;
    let neighbour_source = gpu.upload(&neighbour_plane)?;
    let level_index = row.guide_level();

    guide_pair(gpu, &centre_source, &neighbour_source, level_index)
}

fn fine_launch(
    gpu: &GpuClient,
    data: &FineData,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fine = BenchFine::new(gpu, data)?;

    let launch = move |gpu: &GpuClient| fine.run(gpu);

    Ok(launch)
}
