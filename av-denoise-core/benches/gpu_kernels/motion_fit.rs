use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion_fit::{
    ComposeRow,
    CubeclComposeFixture,
    CubeclFitFixture,
    FitRow,
    GpuComposeFixture,
    GpuFitFixture,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::block_sync;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for row in FitRow::ALL {
        let bench = FitBench {
            client: cubecl.clone(),
            row,
        };
        let launch = fit_launch(gpu, row);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    for row in ComposeRow::ALL {
        let bench = ComposeBench {
            client: cubecl.clone(),
            row,
        };
        let launch = compose_launch(gpu, row);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// The rust-gpu launch of one fit row, on a fixture built once.
fn fit_launch(gpu: &GpuClient, row: FitRow) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fixture = GpuFitFixture::new(gpu)?;

    let launch = move |gpu: &GpuClient| fixture.run(gpu, row);

    Ok(launch)
}

/// The rust-gpu launch of one compose row, on a fixture built once.
fn compose_launch(
    gpu: &GpuClient,
    row: ComposeRow,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fixture = GpuComposeFixture::new(gpu, row)?;

    let launch = move |gpu: &GpuClient| fixture.run(gpu, row);

    Ok(launch)
}

/// One dispatch, or the whole chain, of a 1080p camera-model fit on CubeCL.
struct FitBench {
    /// The CubeCL client the fit runs on.
    client: Client,
    /// The launch the row times.
    row: FitRow,
}

impl Benchmark for FitBench {
    type Input = CubeclFitFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        CubeclFitFixture::new(&self.client)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        input.run(&self.client, self.row);

        Ok(())
    }

    fn name(&self) -> String {
        self.row.name()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// One production shape of the camera-model composition on CubeCL.
struct ComposeBench {
    /// The CubeCL client the composition runs on.
    client: Client,
    /// The shape the row times.
    row: ComposeRow,
}

impl Benchmark for ComposeBench {
    type Input = CubeclComposeFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        CubeclComposeFixture::new(&self.client, self.row)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        input.run(&self.client, self.row);

        Ok(())
    }

    fn name(&self) -> String {
        self.row.name()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
