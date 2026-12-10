use av_denoise_core::SampleFormat;
use av_denoise_core::bench_api::MAX_GRID_1D;
use av_denoise_core::bench_api::engine_kernels::copy_words;
use av_denoise_core::bench_api::gpu_io::{
    self,
    GpuBuffer,
    GpuClient,
    GpuEgressSource,
    GpuError,
    GpuIngestTarget,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{compare, print_setup_error};
use crate::kernels::egress::{EGRESS_CASES, EgressBench, EgressFormat};
use crate::kernels::ingest::{INGEST_CASES, IngestBench, IngestFormat};
use crate::kernels::{BLOCK_1D, CHANNELS, HEIGHT, WIDTH, block_sync, make_synthetic_frame};

/// The bias the f32 benches add or subtract, as `bench_kernels` uses.
const BIAS: f32 = 0.5;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for (width, height, channels, channel_name, format) in INGEST_CASES {
        let bench = IngestBench {
            client: cubecl.clone(),
            width,
            height,
            channels,
            channel_name,
            format,
        };
        let name = bench.name();
        let sample_format = ingest_sample_format(format);

        let launch = ingest_launch(gpu, width * height, channels, sample_format);
        match launch {
            Ok(launch) => compare(&name, cubecl, &bench, gpu, launch),
            Err(error) => print_setup_error(&name, error),
        }
    }

    for (width, height, channels, channel_name, format) in EGRESS_CASES {
        let bench = EgressBench {
            client: cubecl.clone(),
            width,
            height,
            channels,
            channel_name,
            format,
        };
        let name = bench.name();
        let sample_format = egress_sample_format(format);

        let launch = egress_launch(gpu, width, height, channels, sample_format);
        match launch {
            Ok(launch) => compare(&name, cubecl, &bench, gpu, launch),
            Err(error) => print_setup_error(&name, error),
        }
    }

    for &(channels, channel_name) in CHANNELS {
        let bench = CopyWordsBench {
            client: cubecl.clone(),
            channels,
            channel_name,
        };
        let name = bench.name();

        let launch = copy_launch(gpu, channels);
        match launch {
            Ok(launch) => compare(&name, cubecl, &bench, gpu, launch),
            Err(error) => print_setup_error(&name, error),
        }
    }
}

fn ingest_sample_format(format: IngestFormat) -> SampleFormat {
    match format {
        IngestFormat::U8 => SampleFormat::U8,
        IngestFormat::U16Ten => SampleFormat::U16 { depth: 10 },
        IngestFormat::F32 => SampleFormat::F32,
    }
}

fn egress_sample_format(format: EgressFormat) -> SampleFormat {
    match format {
        EgressFormat::U8 => SampleFormat::U8,
        EgressFormat::U16Ten => SampleFormat::U16 { depth: 10 },
        EgressFormat::F32 => SampleFormat::F32,
    }
}

/// A `gpu_io::ingest` launch on planes filled as `IngestBench` fills them.
fn ingest_launch(
    gpu: &GpuClient,
    pixels: u32,
    channels: u32,
    format: SampleFormat,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let plane_bytes = format.plane_bytes(pixels as u64) as usize;
    let plane_data = vec![0x5Au8; plane_bytes];
    let planes = (0..channels)
        .map(|_| gpu.upload_read_only(&plane_data))
        .collect::<Result<Vec<GpuBuffer>, GpuError>>()?;
    let ring_bytes = u64::from(pixels * channels) * 4;
    let ring = gpu.alloc(ring_bytes)?;
    let placeholder = gpu.alloc(4)?;

    let launch = move |gpu: &GpuClient| {
        let target = GpuIngestTarget {
            ring: &ring,
            offset: 0,
            pixels,
            channels,
            bias: BIAS,
        };
        gpu_io::ingest(gpu, &planes, format, &placeholder, target)
    };

    Ok(launch)
}

/// A `gpu_io::egress` launch on the frame `EgressBench` writes out.
fn egress_launch(
    gpu: &GpuClient,
    width: u32,
    height: u32,
    channels: u32,
    format: SampleFormat,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let pixels = width * height;
    let frame_data = make_synthetic_frame(width, height, channels);
    let frame = gpu.upload(&frame_data)?;
    let plane_bytes = format.plane_bytes(pixels as u64);
    let planes = (0..channels)
        .map(|_| gpu.alloc(plane_bytes))
        .collect::<Result<Vec<GpuBuffer>, GpuError>>()?;
    let placeholder = gpu.alloc(4)?;

    let launch = move |gpu: &GpuClient| {
        let source = GpuEgressSource {
            frame: &frame,
            pixels,
            channels,
            bias: BIAS,
        };
        gpu_io::egress(gpu, source, &planes, format, &placeholder)
    };

    Ok(launch)
}

/// A `gpu_io::copy` launch over a 1080p frame of `channels` channels.
fn copy_launch(
    gpu: &GpuClient,
    channels: u32,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let frame_data = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let source = gpu.upload(&frame_data)?;
    let target = gpu.alloc(source.bytes())?;
    let words = frame_data.len();

    let launch = move |gpu: &GpuClient| gpu_io::copy(gpu, &source, &target, words);
    Ok(launch)
}

#[derive(Clone)]
pub struct CopyWordsInput {
    source: Handle,
    target: Handle,
}

/// The CubeCL `copy_words` over a 1080p frame, launched as the engine launches it.
pub struct CopyWordsBench {
    client: Client,
    channels: u32,
    channel_name: &'static str,
}

impl CopyWordsBench {
    fn words(&self) -> u32 {
        WIDTH * HEIGHT * self.channels
    }
}

impl Benchmark for CopyWordsBench {
    type Input = CopyWordsInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let frame = make_synthetic_frame(WIDTH, HEIGHT, self.channels);
        let frame_bytes = f32::as_bytes(&frame);
        let source = self.client.create_from_slice(frame_bytes);
        let target = self.client.empty(frame_bytes.len());

        CopyWordsInput { source, target }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let words = self.words();
        let groups = words.div_ceil(BLOCK_1D).clamp(1, MAX_GRID_1D);
        let total_threads = groups * BLOCK_1D;
        let len = words as usize;

        unsafe {
            copy_words::launch_unchecked(
                &self.client,
                CubeCount::new_1d(groups),
                CubeDim::new_1d(BLOCK_1D),
                BufferArg::from_raw_parts(args.source, len),
                BufferArg::from_raw_parts(args.target, len),
                words,
                total_threads,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        format!("copy_words_1080p_{}", self.channel_name)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
