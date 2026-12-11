use av_denoise_core::SampleFormat;
use av_denoise_core::bench_api::gpu_io::{
    self,
    GpuBuffer,
    GpuClient,
    GpuEgressSource,
    GpuError,
    GpuIngestTarget,
};

use super::{CHANNELS, HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

/// The bias the f32 benches add or subtract.
const BIAS: f32 = 0.5;

const IO_CASES: [(u32, u32, u32, &str, &str, SampleFormat); 3] = [
    (1920, 1080, 1, "luma", "u8", SampleFormat::U8),
    (960, 540, 2, "chroma", "u16_10", SampleFormat::U16 { depth: 10 }),
    (1920, 1080, 1, "luma", "f32", SampleFormat::F32),
];

pub fn run_all(gpu: &GpuClient) {
    for (width, height, channels, channel_name, format_name, sample_format) in IO_CASES {
        let name = format!("ingest_{format_name}_{width}x{height}_{channel_name}");
        let launch = ingest_launch(gpu, width * height, channels, sample_format);
        measure_or_report(&name, gpu, launch);
    }

    for (width, height, channels, channel_name, format_name, sample_format) in IO_CASES {
        let name = format!("egress_{format_name}_{width}x{height}_{channel_name}");
        let launch = egress_launch(gpu, width, height, channels, sample_format);
        measure_or_report(&name, gpu, launch);
    }

    for &(channels, channel_name) in CHANNELS {
        let name = format!("copy_words_1080p_{channel_name}");
        let launch = copy_launch(gpu, channels);
        measure_or_report(&name, gpu, launch);
    }
}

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
