use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError};
use av_denoise_core::bench_api::nlmeans_gpu::{NlmGeometry, run_bilateral};
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::bilateral::BilateralBench;
use crate::kernels::{BILATERAL_SIGMA_R, CHANNELS, HEIGHT, WIDTH, make_synthetic_frame};

/// The spatial sigmas with a row each, the default radius 6 and the largest radius 22.
const SIGMAS_S: [f32; 2] = [3.0, 11.0];

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for sigma_s in SIGMAS_S {
        for &(channels, channel_name) in CHANNELS {
            let bench = BilateralBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                sigma_s,
            };
            let launch = bilateral_launch(gpu, channels, sigma_s);
            compare_or_report(cubecl, &bench, gpu, launch);
        }
    }
}

/// The rust-gpu launch of one bilateral row, filtering slot 0 of a one-frame ring.
fn bilateral_launch(
    gpu: &GpuClient,
    channels: u32,
    sigma_s: f32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let geometry = NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
    };
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let input = gpu.upload(&frame)?;
    let output = gpu.upload(&frame)?;

    let launch =
        move |gpu: &GpuClient| run_bilateral(gpu, geometry, &input, &output, 0, sigma_s, BILATERAL_SIGMA_R);

    Ok(launch)
}
