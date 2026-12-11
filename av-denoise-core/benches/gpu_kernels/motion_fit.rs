use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion_fit::{ComposeRow, FitRow, GpuComposeFixture, GpuFitFixture};

use super::measure_or_report;

pub fn run_all(gpu: &GpuClient) {
    for row in FitRow::ALL {
        let name = row.name();
        let launch = fit_launch(gpu, row);
        measure_or_report(&name, gpu, launch);
    }

    for row in ComposeRow::ALL {
        let name = row.name();
        let launch = compose_launch(gpu, row);
        measure_or_report(&name, gpu, launch);
    }
}

fn fit_launch(gpu: &GpuClient, row: FitRow) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fixture = GpuFitFixture::new(gpu)?;

    let launch = move |gpu: &GpuClient| fixture.run(gpu, row);

    Ok(launch)
}

fn compose_launch(
    gpu: &GpuClient,
    row: ComposeRow,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fixture = GpuComposeFixture::new(gpu, row)?;

    let launch = move |gpu: &GpuClient| fixture.run(gpu, row);

    Ok(launch)
}
