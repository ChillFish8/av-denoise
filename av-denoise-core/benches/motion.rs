use std::hint::black_box;
use std::time::{Duration, Instant};

use av_denoise_core::bench_api::flow_run::BenchFlowRun;
use av_denoise_core::bench_api::io::GpuClient;
use av_denoise_core::bench_api::{ChannelMode, Device, HostIo, NlmDenoiser, NlmParams};
use av_denoise_core::tune::KernelSelector;
use av_denoise_core::{HqParams, PrefilterMode};
use clap::Parser;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const PINNED_SIGMA: f32 = 4.0 / 255.0;

const WARMUP_PIPELINE: usize = 2;
const ITERS_PIPELINE: usize = 200;

const TEMPORAL_RADIUS: u32 = 1;
const FLOW_PAN: usize = 6;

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

fn make_textured_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        let row_f = row as f32;
        let sin_y1 = (row_f * 0.07).sin();
        let cos_y2 = (row_f * 0.15 + 0.4).cos();
        let sin_y3 = (row_f * 0.27 - 0.8).sin();
        let checker_y = (row / 16) & 1;

        for col in 0..width {
            let col_f = col as f32;
            let waves = 0.18 * (col_f * 0.09).sin() * sin_y1
                + 0.14 * (col_f * 0.17 + row_f * 0.13).cos()
                + 0.12 * (col_f * 0.29 - 0.3).sin() * cos_y2
                + 0.08 * (col_f * 0.23 - row_f * 0.19).cos() * sin_y3;
            let checker = if ((col / 16) & 1) ^ checker_y == 0 {
                0.12
            } else {
                -0.12
            };
            let seed = row * width + col;
            let hash = seed
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(340573321));
            let noise = (hash as f32 / u32::MAX as f32 - 0.5) * 0.016;
            let sample = (0.5 + waves + checker + noise).clamp(0.0, 1.0);
            data.push(sample);
        }
    }

    data
}

fn shift_horizontal(still: &[f32], width: u32, shift: usize) -> Vec<f32> {
    let mut moved = Vec::with_capacity(still.len());
    for row in still.chunks(width as usize) {
        for col in 0..width as usize {
            moved.push(row[col.saturating_sub(shift)]);
        }
    }

    moved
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

#[expect(
    clippy::too_many_arguments,
    reason = "benchmark case parameters for FlowPass fixture construction"
)]
fn bench_flow_run(
    client: &GpuClient,
    backend: &str,
    label: &str,
    width: u32,
    height: u32,
    radius: u32,
    frames: &[&[f32]],
    selector: KernelSelector,
) -> BenchResult {
    let mut fixture = BenchFlowRun::new_with_selector(client, width, height, radius, frames, true, selector)
        .expect("flow pass builds");
    let name = format!("flow_run/{label}/r{radius}");

    run_pipeline_bench(&name, backend, client, WARMUP_PIPELINE, ITERS_PIPELINE, || {
        fixture.step(client).unwrap();
    })
}

fn selector_for_flow(
    client: &GpuClient,
    width: u32,
    height: u32,
    radius: u32,
    frames: &[&[f32]],
    tune: bool,
    deterministic: bool,
) -> KernelSelector {
    if tune {
        BenchFlowRun::tune_flow_selector(client, width, height, radius, frames, true, deterministic)
            .expect("flow tuning failed")
    } else {
        KernelSelector::baseline(client)
    }
}

fn run_flow(backend: &str, client: &GpuClient, tune: bool, deterministic: bool) {
    println!();
    println!("--- {backend}: FlowPass (1080p & 4K across R = 2, 4, 8 + textured R = 2) ---");

    for &(label, width, height) in &[("1080p", WIDTH, HEIGHT), ("4k", 3840, 2160)] {
        let still = make_synthetic_frame(width, height, 1);
        let moved = shift_horizontal(&still, width, FLOW_PAN);
        let frames = [still.as_slice(), moved.as_slice()];
        let selector = selector_for_flow(client, width, height, 2, &frames, tune, deterministic);

        for &radius in &[2u32, 4, 8] {
            let result = bench_flow_run(
                client,
                backend,
                label,
                width,
                height,
                radius,
                &frames,
                selector.clone(),
            );
            result.print();
        }
    }

    for &(label, width, height) in &[("1080p_textured", WIDTH, HEIGHT), ("4k_textured", 3840, 2160)] {
        let still = make_textured_frame(width, height);
        let moved = shift_horizontal(&still, width, FLOW_PAN);
        let frames = [still.as_slice(), moved.as_slice()];
        let selector = selector_for_flow(client, width, height, 2, &frames, tune, deterministic);
        let result = bench_flow_run(client, backend, label, width, height, 2, &frames, selector);
        result.print();
    }
}

fn run_all(backend: &str, client: &GpuClient, tune: bool, deterministic: bool) {
    run_flow(backend, client, tune, deterministic);
    run_pipelines(backend, client);
    run_mc_radius_comparison(backend, client);
}

#[derive(clap::Parser, Debug)]
#[command(about = "Motion-compensation pipeline benches", long_about = None)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// Autotune FlowPass kernels before benchmarking.
    #[arg(long)]
    tune: bool,

    /// Restrict autotuning to bit-exact candidates only.
    #[arg(long)]
    deterministic: bool,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() {
    let cli = Cli::parse();

    println!("Motion-Compensation Benchmarks - 1920x1080");
    println!("  pipeline: warmup={WARMUP_PIPELINE}, timed={ITERS_PIPELINE}");
    println!(
        "  tuning:   tune={}, deterministic={}",
        cli.tune, cli.deterministic
    );

    let client = GpuClient::open(cli.device).expect("opening GPU device");
    let backend = format!("{:?}", client.api());
    println!("  device:   {}", client.properties().name);
    run_all(&backend, &client, cli.tune, cli.deterministic);
}
