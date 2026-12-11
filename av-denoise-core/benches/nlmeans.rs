use std::hint::black_box;
use std::time::{Duration, Instant};

use av_denoise_core::PrefilterMode;
use av_denoise_core::bench_api::gpu_io::{GpuClient, WORD_BYTES};
use av_denoise_core::bench_api::nlmeans_gpu::{
    AccumBuffers,
    AccumulateShape,
    NlmGeometry,
    run_accumulate,
    run_bilateral,
    run_finish,
};
use av_denoise_core::bench_api::{ChannelMode, Device, GpuNlmDenoiser, HostIo, NlmParams};
use clap::Parser;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

const WARMUP_KERNEL: usize = 5;
const ITERS_KERNEL: usize = 100;

const WARMUP_PIPELINE: usize = 2;
const ITERS_PIPELINE: usize = 500;

const BILATERAL_SIGMA_S: f32 = 3.0;
const BILATERAL_SIGMA_R: f32 = 0.02;

const DENOISE_VARIANTS: &[(PrefilterMode, &str)] = &[
    (PrefilterMode::None, ""),
    (
        PrefilterMode::Bilateral {
            sigma_s: BILATERAL_SIGMA_S,
            sigma_r: BILATERAL_SIGMA_R,
        },
        "_rclip_bilateral",
    ),
    (PrefilterMode::NlmSpatial { strength_scale: 1.0 }, "_nlm_pilot"),
];

fn make_synthetic_frame(width: u32, height: u32, channels: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height * channels) as usize);

    for y in 0..height {
        for x in 0..width {
            let base = 0.5 + 0.2 * (x as f32 * 0.05).sin() * (y as f32 * 0.03).cos();

            for channel in 0..channels {
                let seed = (y * width + x) * channels + channel;
                let hash = seed
                    .wrapping_mul(2654435761)
                    .wrapping_add(seed.wrapping_mul(340573321));
                let noise = (hash as f32 / u32::MAX as f32 - 0.5) * 0.1;
                let sample = (base + noise).clamp(0.0, 1.0);
                data.push(sample);
            }
        }
    }

    data
}

struct BenchResult {
    name: String,
    backend: String,
    iterations: usize,
    fps: f64,
    mean_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

impl BenchResult {
    fn print(&self) {
        println!(
            "[{:<7}] {:<60} {:>4} iters  {:>9.2} fps  {:>7.2} ms/frame  \
             (min: {:>6.2}, max: {:>6.2})",
            self.backend, self.name, self.iterations, self.fps, self.mean_ms, self.min_ms, self.max_ms,
        );
    }
}

fn run_bench(
    name: &str,
    backend: &str,
    client: &GpuClient,
    warmup: usize,
    iterations: usize,
    mut step: impl FnMut(),
) -> BenchResult {
    for _ in 0..warmup {
        step();
        client.sync().expect("sync failed");
    }

    let mut times = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        step();
        client.sync().expect("sync failed");
        let elapsed = start.elapsed();
        times.push(elapsed);
    }

    let total: Duration = times.iter().sum();
    let min = times.iter().min().unwrap();
    let max = times.iter().max().unwrap();
    let mean = total / iterations as u32;
    let fps = iterations as f64 / total.as_secs_f64();

    BenchResult {
        name: name.to_string(),
        backend: backend.to_string(),
        iterations,
        fps,
        mean_ms: mean.as_secs_f64() * 1000.0,
        min_ms: min.as_secs_f64() * 1000.0,
        max_ms: max.as_secs_f64() * 1000.0,
    }
}

fn bench_accumulate(client: &GpuClient, backend: &str, channels: u32, channel_name: &str) -> BenchResult {
    let geometry = NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
    };
    let pixels = (WIDTH * HEIGHT) as usize;
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let input = client.upload(&frame).expect("upload input");
    let weights_data = vec![0.5f32; pixels];
    let weights = client.upload(&weights_data).expect("upload weights");
    let sums = AccumBuffers::alloc(client, geometry).expect("alloc sums");
    let name = format!("accumulate_1080p_{channel_name}");

    run_bench(&name, backend, client, WARMUP_KERNEL, ITERS_KERNEL, || {
        run_accumulate(
            client,
            AccumulateShape::Block32x8,
            geometry,
            &input,
            &weights,
            &sums,
            0,
            (1, 0),
        )
        .expect("accumulate failed");
    })
}

fn bench_finish(client: &GpuClient, backend: &str, channels: u32, channel_name: &str) -> BenchResult {
    let geometry = NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
    };
    let pixels = (WIDTH * HEIGHT) as usize;
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let input = client.upload(&frame).expect("upload input");
    let accum = client
        .upload(&vec![0.25f32; pixels * channels as usize])
        .expect("upload accum");
    let weight_sum = client.upload(&vec![1.0f32; pixels]).expect("upload wsum");
    let max_weight = client.upload(&vec![0.8f32; pixels]).expect("upload wmax");
    let sums = AccumBuffers {
        accum,
        weight_sum,
        max_weight,
    };
    let output = client
        .alloc(u64::from(WIDTH * HEIGHT * channels) * WORD_BYTES)
        .expect("alloc output");
    let name = format!("finish_1080p_{channel_name}");

    run_bench(&name, backend, client, WARMUP_KERNEL, ITERS_KERNEL, || {
        run_finish(client, geometry, &input, &output, &sums, 0, 0, 1.0).expect("finish failed");
    })
}

fn bench_bilateral(client: &GpuClient, backend: &str, channels: u32, channel_name: &str) -> BenchResult {
    let geometry = NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels,
    };
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channels);
    let input = client.upload(&frame).expect("upload input");
    let output = client
        .alloc(u64::from(WIDTH * HEIGHT * channels) * WORD_BYTES)
        .expect("alloc output");
    let name = format!("bilateral_1080p_{channel_name}");

    run_bench(&name, backend, client, WARMUP_KERNEL, ITERS_KERNEL, || {
        run_bilateral(
            client,
            geometry,
            &input,
            &output,
            0,
            BILATERAL_SIGMA_S,
            BILATERAL_SIGMA_R,
        )
        .expect("bilateral failed");
    })
}

fn denoise_params(channels: ChannelMode, temporal_radius: u32, prefilter: PrefilterMode) -> NlmParams {
    NlmParams {
        temporal_radius,
        search_radius: 2,
        patch_radius: 4,
        strength: 1.2,
        self_weight: 1.0,
        channels,
        prefilter,
        ..NlmParams::default()
    }
}

fn bench_denoise_spatial(
    client: &GpuClient,
    backend: &str,
    channels: ChannelMode,
    channel_name: &str,
    prefilter: PrefilterMode,
    tag: &str,
) -> BenchResult {
    let channel_count = channels.count();
    let params = denoise_params(channels, 0, prefilter);
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channel_count);
    let name = format!("denoise_spatial{tag}_1080p_{channel_name}");

    let mut denoiser = GpuNlmDenoiser::new(client, params, WIDTH, HEIGHT).expect("denoiser init");
    client.sync().expect("sync");

    run_bench(&name, backend, client, WARMUP_PIPELINE, ITERS_PIPELINE, || {
        denoiser.push_frame(&frame);
        let result = denoiser.denoise().unwrap().unwrap();
        black_box(&result);
    })
}

fn bench_denoise_temporal(
    client: &GpuClient,
    backend: &str,
    channels: ChannelMode,
    channel_name: &str,
    prefilter: PrefilterMode,
    tag: &str,
) -> BenchResult {
    let channel_count = channels.count();
    let params = denoise_params(channels, 1, prefilter);
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channel_count);
    let total_frames = 1 + 2 * params.temporal_radius as usize;
    let name = format!("denoise_temporal{tag}_1080p_{channel_name}");

    let mut denoiser = GpuNlmDenoiser::new(client, params, WIDTH, HEIGHT).expect("denoiser init");
    for _ in 0..total_frames - 1 {
        denoiser.push_frame(&frame);
    }

    client.sync().expect("sync");

    run_bench(&name, backend, client, WARMUP_PIPELINE, ITERS_PIPELINE, || {
        denoiser.push_frame(&frame);
        let result = denoiser.denoise().unwrap().unwrap();
        black_box(&result);
    })
}

fn run_all_benches(backend: &str, client: &GpuClient) {
    println!("--- {backend} ---");
    println!();

    let channel_modes = [
        (1u32, "luma", ChannelMode::Luma),
        (2, "chroma", ChannelMode::Chroma),
    ];

    for &(channels, channel_name, _) in &channel_modes {
        let result = bench_accumulate(client, backend, channels, channel_name);
        result.print();
    }

    println!();

    for &(channels, channel_name, _) in &channel_modes {
        let result = bench_finish(client, backend, channels, channel_name);
        result.print();
    }

    println!();

    for &(channels, channel_name, _) in &channel_modes {
        let result = bench_bilateral(client, backend, channels, channel_name);
        result.print();
    }

    println!();

    for &(_, channel_name, mode) in &channel_modes {
        for &(prefilter, tag) in DENOISE_VARIANTS {
            let result = bench_denoise_spatial(client, backend, mode, channel_name, prefilter, tag);
            result.print();
        }
    }

    println!();

    for &(_, channel_name, mode) in &channel_modes {
        for &(prefilter, tag) in DENOISE_VARIANTS {
            let eager = bench_denoise_temporal(client, backend, mode, channel_name, prefilter, tag);
            eager.print();
        }
    }

    println!();
}

#[derive(clap::Parser, Debug)]
#[command(about = "NLMeans benchmarks", long_about = None)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() {
    let cli = Cli::parse();

    println!("NLMeans Benchmarks - 1920x1080");
    println!("  kernel:   warmup={WARMUP_KERNEL}, timed={ITERS_KERNEL}");
    println!("  pipeline: warmup={WARMUP_PIPELINE}, timed={ITERS_PIPELINE}");

    let client = GpuClient::open(cli.device).expect("opening GPU device");
    let backend = format!("{:?}", client.api());
    println!("  device:   {}", client.properties().name);
    println!();

    run_all_benches(&backend, &client);
}
