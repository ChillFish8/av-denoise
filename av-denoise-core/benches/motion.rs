use std::hint::black_box;
use std::time::{Duration, Instant};

use av_denoise_core::bench_api::flow_run::BenchFlowRun;
use av_denoise_core::bench_api::io::GpuClient;
use av_denoise_core::bench_api::motion::BenchPairModelProducer;
use av_denoise_core::bench_api::motion_pass_run::BenchPassRun;
use av_denoise_core::bench_api::{ChannelMode, Device, HostIo, NlmDenoiser, NlmParams};
use av_denoise_core::{HqParams, PrefilterMode, SampleFormat};
use clap::Parser;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const PINNED_SIGMA: f32 = 4.0 / 255.0;

const WARMUP_PIPELINE: usize = 2;
const ITERS_PIPELINE: usize = 200;

const TEMPORAL_RADIUS: u32 = 1;
const PRODUCER_RING_DEPTH: u32 = 8;
const PRODUCER_PAN: usize = 6;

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
            "[{:<7}] {:<58} {:>4} iters  {:>9.2} fps  {:>7.2} ms/frame  \
             (min: {:>6.2}, max: {:>6.2})",
            self.backend, self.name, self.iterations, self.fps, self.mean_ms, self.min_ms, self.max_ms,
        );
    }
}

fn run_pipeline_bench(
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

fn temporal_params(radius: u32, channels: ChannelMode, compensates: bool) -> NlmParams {
    let hq = compensates.then(|| HqParams::with_sigma(PINNED_SIGMA));

    NlmParams {
        temporal_radius: radius,
        search_radius: 2,
        patch_radius: 4,
        strength: 1.2,
        self_weight: 1.0,
        channels,
        prefilter: PrefilterMode::None,
        hq,
    }
}

fn bench_eager(
    client: &GpuClient,
    backend: &str,
    radius: u32,
    channels: ChannelMode,
    channel_name: &str,
    compensates: bool,
    tag: &str,
) -> BenchResult {
    let channel_count = channels.count();
    let params = temporal_params(radius, channels, compensates);
    let frame = make_synthetic_frame(WIDTH, HEIGHT, channel_count);
    let total_frames = 1 + 2 * params.temporal_radius as usize;
    let name = format!("denoise_temporal{tag}_1080p_{channel_name}");

    let mut denoiser = NlmDenoiser::new(client, params, WIDTH, HEIGHT).expect("denoiser init");
    for _ in 0..total_frames - 1 {
        denoiser.push_frame(&frame);
    }

    client.sync().expect("sync");

    run_pipeline_bench(&name, backend, client, WARMUP_PIPELINE, ITERS_PIPELINE, || {
        denoiser.push_frame(&frame);
        let result = denoiser.denoise().unwrap().unwrap();
        black_box(&result);
    })
}

fn panned(frame: &[f32]) -> Vec<f32> {
    let width = WIDTH as usize;
    let mut moved = Vec::with_capacity(frame.len());
    for row in frame.chunks(width) {
        for x in 0..width {
            let source = x.saturating_sub(PRODUCER_PAN);
            moved.push(row[source]);
        }
    }

    moved
}

fn bench_pair_model_producer(client: &GpuClient, backend: &str) -> BenchResult {
    let mut producer =
        BenchPairModelProducer::new(client, WIDTH, HEIGHT, SampleFormat::F32, PRODUCER_RING_DEPTH)
            .expect("producer init");

    let still = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let moved = panned(&still);
    let buffers = [
        client.upload(&still).expect("upload still"),
        client.upload(&moved).expect("upload moved"),
    ];
    let mut frame = 0u32;

    run_pipeline_bench(
        "pair_model_producer_1080p",
        backend,
        client,
        WARMUP_PIPELINE,
        ITERS_PIPELINE,
        || {
            let plane = &buffers[frame as usize % buffers.len()];
            producer.push(client, plane, frame).unwrap();
            frame += 1;
        },
    )
}

fn run_pipelines(backend: &str, client: &GpuClient) {
    println!();
    println!("--- {backend}: temporal pipeline (with vs without MC) ---");

    let cases: &[(bool, &str)] = &[(false, "_no_mc"), (true, "_mc")];
    let channel_modes = [("luma", ChannelMode::Luma), ("chroma", ChannelMode::Chroma)];

    for &(channel_name, mode) in &channel_modes {
        for &(compensates, tag) in cases {
            let eager = bench_eager(
                client,
                backend,
                TEMPORAL_RADIUS,
                mode,
                channel_name,
                compensates,
                tag,
            );
            eager.print();
        }
    }

    println!();
}

fn run_mc_radius_comparison(backend: &str, client: &GpuClient) {
    println!();
    println!("--- {backend}: MC radius comparison (r2/r4) ---");

    for &radius in &[2u32, 4u32] {
        let tag = format!("_mc_r{radius}");
        let eager = bench_eager(client, backend, radius, ChannelMode::Luma, "luma", true, &tag);
        eager.print();
    }

    println!();
}

fn run_producer(backend: &str, client: &GpuClient) {
    println!();
    println!("--- {backend}: pair model producer ---");

    let result = bench_pair_model_producer(client, backend);
    result.print();
}

fn bench_pass_run(client: &GpuClient, backend: &str) -> BenchResult {
    let still = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let moved = panned(&still);
    let frames = [still.as_slice(), moved.as_slice()];
    let cube_threads = client.properties().max_workgroup_size[0].min(256);
    let mut fixture =
        BenchPassRun::new(client, WIDTH, HEIGHT, &frames, cube_threads).expect("the motion pass builds");

    run_pipeline_bench(
        "pass_run/1080p/radius2",
        backend,
        client,
        WARMUP_PIPELINE,
        ITERS_PIPELINE,
        || {
            fixture.launch(client).unwrap();
        },
    )
}

fn run_pass(backend: &str, client: &GpuClient) {
    println!();
    println!("--- {backend}: shared motion pass ---");

    let result = bench_pass_run(client, backend);
    result.print();
}

fn bench_flow_run(
    client: &GpuClient,
    backend: &str,
    label: &str,
    width: u32,
    height: u32,
    radius: u32,
) -> BenchResult {
    let still = make_synthetic_frame(width, height, 1);
    let mut moved = Vec::with_capacity(still.len());
    for row in still.chunks(width as usize) {
        for x in 0..width as usize {
            moved.push(row[x.saturating_sub(PRODUCER_PAN)]);
        }
    }
    let frames = [still.as_slice(), moved.as_slice()];
    let mut fixture =
        BenchFlowRun::new(client, width, height, radius, &frames, true).expect("flow pass builds");
    let name = format!("flow_run/{label}/r{radius}");

    run_pipeline_bench(&name, backend, client, WARMUP_PIPELINE, ITERS_PIPELINE, || {
        fixture.step(client).unwrap();
    })
}

fn run_flow(backend: &str, client: &GpuClient) {
    println!();
    println!("--- {backend}: FlowPass (1080p & 4K across R = 2, 4, 8) ---");

    for &(label, width, height) in &[("1080p", WIDTH, HEIGHT), ("4k", 3840, 2160)] {
        for &radius in &[2u32, 4, 8] {
            let result = bench_flow_run(client, backend, label, width, height, radius);
            result.print();
        }
    }
}

fn run_all(backend: &str, client: &GpuClient) {
    run_producer(backend, client);
    run_pass(backend, client);
    run_flow(backend, client);
    run_pipelines(backend, client);
    run_mc_radius_comparison(backend, client);
}

#[derive(clap::Parser, Debug)]
#[command(about = "Motion-compensation pipeline benches", long_about = None)]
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

    println!("Motion-Compensation Benchmarks - 1920x1080");
    println!("  pipeline: warmup={WARMUP_PIPELINE}, timed={ITERS_PIPELINE}");

    let client = GpuClient::open(cli.device).expect("opening GPU device");
    let backend = format!("{:?}", client.api());
    println!("  device:   {}", client.properties().name);
    run_all(&backend, &client);
}
