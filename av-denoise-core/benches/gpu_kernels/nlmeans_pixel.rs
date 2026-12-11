use av_denoise_core::bench_api::MAX_GRID_1D;
use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::kernels::gpu_zero_buffers;
use av_denoise_core::bench_api::nlmeans_gpu::{
    AccumBuffers,
    AccumulateShape,
    NlmGeometry,
    run_accumulate,
    run_distance,
    run_distance_pair,
    run_finish,
    zero_accumulators,
};
use av_denoise_core::bench_api::tune_sites::AccumulateCandidate;
use av_denoise_core::tune::SiteCandidate;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::compare_or_report;
use crate::kernels::accumulate::AccumulateBench;
use crate::kernels::distance::DistanceBench;
use crate::kernels::distance_pair::DistancePairBench;
use crate::kernels::finish::FinishBench;
use crate::kernels::{BLOCK_1D, CHANNELS, HEIGHT, Q_X, Q_Y, WIDTH, block_sync, make_synthetic_frame};

/// The weight every pixel of the accumulate rows carries, as the CubeCL row sets it.
const ACCUMULATE_WEIGHT: f32 = 0.5;

/// The running pixel sum of the finish rows, as the CubeCL row sets it.
const FINISH_ACCUM: f32 = 0.25;

/// The weight sum of the finish rows, as the CubeCL row sets it.
const FINISH_WEIGHT_SUM: f32 = 1.0;

/// The largest weight of the finish rows, as the CubeCL row sets it.
const FINISH_MAX_WEIGHT: f32 = 0.8;

/// The original pixel's weight share of the finish rows, as the CubeCL row sets it.
const FINISH_WREF: f32 = 1.0;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &(channels, _) in CHANNELS {
        let bench = ZeroAccumulatorsBench {
            client: cubecl.clone(),
            channels,
        };
        let launch = zero_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        for &candidate in AccumulateCandidate::ALL {
            let bench = AccumulateBench {
                client: cubecl.clone(),
                channels,
                channel_name,
                candidate,
            };
            let shape = AccumulateShape::from(candidate);
            let launch = accumulate_launch(gpu, shape, channels);
            compare_or_report(cubecl, &bench, gpu, launch);
        }
    }

    for &(channels, channel_name) in CHANNELS {
        let bench = FinishBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = finish_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let bench = DistanceBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = distance_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let bench = DistancePairBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let launch = distance_pair_launch(gpu, channels);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

fn geometry(channels: u32) -> NlmGeometry {
    NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
    }
}

/// Running sums of one 1080p frame, each word set to its own value.
fn filled_sums(
    gpu: &GpuClient,
    channels: u32,
    accum: f32,
    weight_sum: f32,
    max_weight: f32,
) -> Result<AccumBuffers, GpuError> {
    let pixels = (WIDTH * HEIGHT) as usize;
    let accum_values = vec![accum; pixels * channels as usize];
    let sum_values = vec![weight_sum; pixels];
    let max_values = vec![max_weight; pixels];

    Ok(AccumBuffers {
        accum: gpu.upload(&accum_values)?,
        weight_sum: gpu.upload(&sum_values)?,
        max_weight: gpu.upload(&max_values)?,
    })
}

/// One 1080p synthetic frame on the GPU.
fn frame_buffer(gpu: &GpuClient, channels: u32) -> Result<GpuBuffer, GpuError> {
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);

    gpu.upload(&frame)
}

/// One pixel-sized buffer on the GPU.
fn pixel_buffer(gpu: &GpuClient) -> Result<GpuBuffer, GpuError> {
    let pixel_bytes = u64::from(WIDTH * HEIGHT) * WORD_BYTES;

    gpu.alloc(pixel_bytes)
}

fn zero_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let sums = filled_sums(gpu, channels, 0.0, 0.0, 0.0)?;

    let launch = move |gpu: &GpuClient| zero_accumulators(gpu, &sums);
    Ok(launch)
}

fn accumulate_launch(
    gpu: &GpuClient,
    shape: AccumulateShape,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let input = frame_buffer(gpu, channels)?;
    let weight_values = vec![ACCUMULATE_WEIGHT; (WIDTH * HEIGHT) as usize];
    let weights = gpu.upload(&weight_values)?;
    let sums = filled_sums(gpu, channels, 0.0, 0.0, 0.0)?;
    let frame_geometry = geometry(channels);

    let launch = move |gpu: &GpuClient| {
        run_accumulate(gpu, shape, frame_geometry, &input, &weights, &sums, 0, (Q_X, Q_Y))
    };
    Ok(launch)
}

fn finish_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let input = frame_buffer(gpu, channels)?;
    let frame_bytes = u64::from(WIDTH * HEIGHT * channels) * WORD_BYTES;
    let output = gpu.alloc(frame_bytes)?;
    let sums = filled_sums(gpu, channels, FINISH_ACCUM, FINISH_WEIGHT_SUM, FINISH_MAX_WEIGHT)?;
    let frame_geometry = geometry(channels);

    let launch =
        move |gpu: &GpuClient| run_finish(gpu, frame_geometry, &input, &output, &sums, 0, 0, FINISH_WREF);
    Ok(launch)
}

fn distance_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frames = frame_buffer(gpu, channels)?;
    let dist = pixel_buffer(gpu)?;
    let frame_geometry = geometry(channels);

    let launch = move |gpu: &GpuClient| run_distance(gpu, frame_geometry, &frames, &dist, 0, (Q_X, Q_Y));
    Ok(launch)
}

fn distance_pair_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frames = frame_buffer(gpu, channels)?;
    let dist_fwd = pixel_buffer(gpu)?;
    let dist_bwd = pixel_buffer(gpu)?;
    let frame_geometry = geometry(channels);

    let launch = move |gpu: &GpuClient| {
        run_distance_pair(
            gpu,
            frame_geometry,
            &frames,
            &dist_fwd,
            &dist_bwd,
            0,
            0,
            0,
            (Q_X, Q_Y),
        )
    };
    Ok(launch)
}

/// The three accumulator buffers of one 1080p frame.
#[derive(Clone)]
struct ZeroInput {
    /// The weighted pixel sum, one word per channel of every pixel.
    accum: Handle,
    /// The sum of the weights, one word per pixel.
    weight_sum: Handle,
    /// The largest weight seen, one word per pixel.
    max_weight: Handle,
}

/// One CubeCL `gpu_zero_buffers` of a 1080p frame's accumulators, on the production grid.
struct ZeroAccumulatorsBench {
    /// The CubeCL client the zero runs on.
    client: Client,
    /// The number of interleaved channels, 1 for luma or 2 for chroma.
    channels: u32,
}

impl Benchmark for ZeroAccumulatorsBench {
    type Input = ZeroInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let pixels = (WIDTH * HEIGHT) as usize;
        let accum_bytes = pixels * self.channels as usize * size_of::<f32>();
        let pixel_bytes = pixels * size_of::<f32>();

        ZeroInput {
            accum: self.client.empty(accum_bytes),
            weight_sum: self.client.empty(pixel_bytes),
            max_weight: self.client.empty(pixel_bytes),
        }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let pixels = WIDTH * HEIGHT;
        let accum_len = pixels * self.channels;
        let grid = accum_len.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
        let total_threads = grid * BLOCK_1D;
        let cube_count = CubeCount::new_1d(grid);
        let cube_dim = CubeDim::new_1d(BLOCK_1D);

        unsafe {
            let accum_arg = BufferArg::from_raw_parts(args.accum, accum_len as usize);
            let sum_arg = BufferArg::from_raw_parts(args.weight_sum, pixels as usize);
            let max_arg = BufferArg::from_raw_parts(args.max_weight, pixels as usize);

            gpu_zero_buffers::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                accum_arg,
                sum_arg,
                max_arg,
                accum_len,
                pixels,
                total_threads,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("nlm_zero_accumulators/1080p_c{}", self.channels)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
