use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::motion_pass::{FineData, FineFixture, FineRow};
use av_denoise_core::bench_api::motion_pass_gpu::BenchFine;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::compare_or_report;
use super::motion_search::{GuidePair, PAN_VECTOR, guide_pair};
use crate::kernels::block_sync;
use crate::kernels::pass_search::{PAN, grained_plane};

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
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

        let bench = FineBench {
            client: cubecl.clone(),
            data,
        };
        let launch = fine_launch(gpu, &bench.data);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// The guides `row` reads, of two grained 1080p planes [PAN] pixels apart, built on rust-gpu.
fn row_guides(gpu: &GpuClient, row: FineRow) -> Result<GuidePair, GpuError> {
    let centre_plane = grained_plane(0, 1);
    let neighbour_plane = grained_plane(PAN, 2);
    let centre_source = gpu.upload(&centre_plane)?;
    let neighbour_source = gpu.upload(&neighbour_plane)?;
    let level_index = row.guide_level();

    guide_pair(gpu, &centre_source, &neighbour_source, level_index)
}

/// The rust-gpu launch of one row, with its buffers built once.
fn fine_launch(
    gpu: &GpuClient,
    data: &FineData,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let fine = BenchFine::new(gpu, data)?;

    let launch = move |gpu: &GpuClient| fine.run(gpu);

    Ok(launch)
}

/// One fine level or cut entry over a 1080p frame pair's guides, on CubeCL.
struct FineBench {
    /// The CubeCL client the kernel runs on.
    client: Client,
    /// The row's inputs.
    data: FineData,
}

impl Benchmark for FineBench {
    type Input = FineFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        FineFixture::new(&self.client, &self.data)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let launched = input.launch(&self.client);

        launched.map_err(|error| error.to_string())
    }

    fn name(&self) -> String {
        let name = self.data.row.name();

        name.to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
