use av_denoise_core::bench_api::IMMERKAER_LANES;
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::noise_gpu::{FrameGeometry, run_noise_estimate};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::{compare, print_setup_error};
use crate::kernels::noise_partial::NoisePartialBench;
use crate::kernels::{BLOCK_X, BLOCK_Y, HEIGHT, WIDTH, make_synthetic_frame};

/// The channel count of the chroma frame `NoisePartialBench` measures.
const CHROMA_CHANNELS: u32 = 2;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let bench = NoisePartialBench {
        client: cubecl.clone(),
    };
    let name = bench.name();

    let launch = noise_estimate_launch(gpu);
    match launch {
        Ok(launch) => compare(&name, cubecl, &bench, gpu, launch),
        Err(error) => print_setup_error(&name, error),
    }
}

/// A `run_noise_estimate` launch on the 1080p chroma frame `NoisePartialBench` reads.
fn noise_estimate_launch(gpu: &GpuClient) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame_data = make_synthetic_frame(WIDTH, HEIGHT, CHROMA_CHANNELS);
    let input = gpu.upload(&frame_data)?;
    let cubes = WIDTH.div_ceil(BLOCK_X) * HEIGHT.div_ceil(BLOCK_Y);
    let partials_bytes = u64::from(cubes * IMMERKAER_LANES) * 4;
    let partials = gpu.alloc(partials_bytes)?;
    let results_bytes = u64::from(IMMERKAER_LANES) * 4;
    let results = gpu.alloc(results_bytes)?;
    let geometry = FrameGeometry {
        width: WIDTH,
        height: HEIGHT,
    };

    let launch = move |gpu: &GpuClient| {
        run_noise_estimate(
            gpu,
            &input,
            partials.whole(),
            results.whole(),
            geometry,
            CHROMA_CHANNELS,
            0,
        )
    };

    Ok(launch)
}
