use av_denoise_core::bench_api::collab::kernels::aggregate::kaiser_window;
use av_denoise_core::bench_api::collab_gpu::{CollabAccumulators, CollabFrame};
use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::collab_aggregate::{CollabNormaliseBench, CollabZeroAccumBench};
use crate::kernels::{CHANNELS, HEIGHT, WIDTH};

/// Runs every collab and nl4d row, CubeCL against rust-gpu.
pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, channel_name) in CHANNELS {
        let bench = CollabNormaliseBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = normalise_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let bench = CollabZeroAccumBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = zero_accum_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// The 1080p frame both rows run on.
fn frame(channels: u32) -> CollabFrame {
    CollabFrame {
        width: WIDTH,
        height: HEIGHT,
        channels,
    }
}

/// A `run_collab_normalise` launch on the accumulators `CollabNormaliseBench` fills.
fn normalise_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = frame(channels);
    let pixels = frame.pixels() as usize;
    let accum_data: Vec<i32> = (0..pixels * channels as usize)
        .map(|index| (index % 97) as i32 * 8192)
        .collect();
    let wsum_data: Vec<i32> = (0..pixels)
        .map(|index| ((index % 31) + 20) as i32 * 8192)
        .collect();
    let window = kaiser_window(2.0);

    let accum = gpu.upload(&accum_data)?;
    let wsum = gpu.upload_read_only(&wsum_data)?;
    let kaiser = gpu.upload_read_only(&window)?;
    let output_bytes = accum_data.len() as u64 * WORD_BYTES;
    let output = gpu.alloc(output_bytes)?;

    let launch = move |gpu: &GpuClient| {
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_normalise(&accumulators, &kaiser, &output, 0, frame)
    };

    Ok(launch)
}

/// A `run_collab_zero_accum` launch over one region, as `CollabZeroAccumBench` clears.
fn zero_accum_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame = frame(channels);
    let pixels = frame.pixels();
    let accum_bytes = u64::from(pixels * channels) * WORD_BYTES;
    let wsum_bytes = u64::from(pixels) * WORD_BYTES;
    let accum = gpu.alloc(accum_bytes)?;
    let wsum = gpu.alloc(wsum_bytes)?;

    let launch = move |gpu: &GpuClient| {
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        gpu.run_collab_zero_accum(&accumulators, 0, pixels, channels)
    };

    Ok(launch)
}
