#[expect(
    dead_code,
    reason = "the shared kernel module is included by several bench binaries, each of which uses \
              only part of it"
)]
#[path = "kernels/mod.rs"]
mod kernels;

use std::hint::black_box;
use std::time::{Duration, Instant};

use av_denoise_core::bench_api::motion::PairModelProducer;
use av_denoise_core::bench_api::motion_pass::{
    PassFineKind,
    PassRunFixture,
    PassSearchLevel,
    PassStatsKind,
    pass_level_count,
};
use av_denoise_core::bench_api::{
    ChannelMode,
    Device,
    HostIo,
    NlmDenoiser,
    NlmParams,
    start_read,
    wait_read,
};
use av_denoise_core::{DevicePlane, HqParams, PrefilterMode, SampleFormat, testing};
use clap::Parser;
use cubecl::prelude::*;
use kernels::mc_block_match_coarse::BlockMatchCoarseBench;
use kernels::mc_block_match_fine::BlockMatchFineBench;
use kernels::mc_downscale::DownscaleBench;
use kernels::mc_warp::WarpBench;
use kernels::pass_search::{
    PassDownsampleBench,
    PassFineBench,
    PassGuideBench,
    PassSearchBench,
    PassStatsBench,
};
use kernels::{BENCH_NEIGHBOURS, CHANNELS, make_synthetic_frame, print_header, run};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// The sigma the motion-compensated rows pin, so they denoise without a noise look-ahead.
const PINNED_SIGMA: f32 = 4.0 / 255.0;

const WARMUP_PIPELINE: usize = 2;
const ITERS_PIPELINE: usize = 200;

const TEMPORAL_RADIUS: u32 = 1;

/// The producer bench's model ring depth.
const PRODUCER_RING_DEPTH: u32 = 8;

/// The pan between the producer bench's two frames, in pixels.
const PRODUCER_PAN: usize = 6;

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
    client: &Client,
    warmup: usize,
    iterations: usize,
    mut step: impl FnMut(),
) -> BenchResult {
    for _ in 0..warmup {
        step();
        let sync = client.sync();
        futures::executor::block_on(sync).unwrap();
    }

    let mut times = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        step();
        let sync = client.sync();
        futures::executor::block_on(sync).unwrap();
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

/// Fast params, or HQ with a pinned sigma when `compensates`, which follows motion.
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

/// The eager temporal pipeline cost.
///
/// Each frame is pushed, denoised and waited on inline before the next push, so the per-frame
/// number is the full critical-path cost.
fn bench_eager(
    client: &Client,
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

    let mut denoiser = NlmDenoiser::new(client, params, WIDTH, HEIGHT);
    for _ in 0..total_frames - 1 {
        denoiser.push_frame(&frame);
    }

    let sync = client.sync();
    futures::executor::block_on(sync).unwrap();

    run_pipeline_bench(&name, backend, client, WARMUP_PIPELINE, ITERS_PIPELINE, || {
        denoiser.push_frame(&frame);
        let result = denoiser.denoise().unwrap().unwrap();
        black_box(&result);
    })
}

/// The pipelined temporal pipeline cost.
///
/// Frame N+1's kernels are submitted before frame N's readback completes, so GPU and host work
/// overlap.
fn bench_pipelined(
    client: &Client,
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
    let name = format!("denoise_temporal_pipelined{tag}_1080p_{channel_name}");

    let mut denoiser = NlmDenoiser::new(client, params, WIDTH, HEIGHT);
    for _ in 0..total_frames - 1 {
        denoiser.push_frame(&frame);
    }

    let sync = client.sync();
    futures::executor::block_on(sync).unwrap();

    denoiser.push_frame(&frame);
    let first = denoiser.denoise_submit_gpu().unwrap().unwrap();
    let first_read = start_read(client, first.handle);
    let mut in_flight = Some(first_read);

    let result = run_pipeline_bench(&name, backend, client, WARMUP_PIPELINE, ITERS_PIPELINE, || {
        denoiser.push_frame(&frame);
        let next = denoiser.denoise_submit_gpu().unwrap().unwrap();
        let next_read = start_read(client, next.handle);

        let previous = in_flight.take().unwrap();
        let output = wait_read(previous);
        black_box(&output);
        in_flight = Some(next_read);
    });

    if let Some(read) = in_flight.take() {
        let _ = wait_read(read);
    }

    result
}

/// `frame` moved right by [PRODUCER_PAN] pixels, repeating the left edge.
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

/// The camera model fit's cost per frame, the pyramid build, both matches and both fits.
///
/// Two frames a pan apart are pushed in turn, so every push fits a moving pair with a prior.
fn bench_pair_model_producer(client: &Client, backend: &str) -> BenchResult {
    let mut producer = PairModelProducer::new(client, WIDTH, HEIGHT, SampleFormat::F32, PRODUCER_RING_DEPTH);

    let still = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let moved = panned(&still);
    let still_bytes = f32::as_bytes(&still);
    let moved_bytes = f32::as_bytes(&moved);
    let handles = [
        client.create_from_slice(still_bytes),
        client.create_from_slice(moved_bytes),
    ];
    let mut frame = 0u32;

    run_pipeline_bench(
        "pair_model_producer_1080p",
        backend,
        client,
        WARMUP_PIPELINE,
        ITERS_PIPELINE,
        || {
            let handle = &handles[frame as usize % handles.len()];
            let plane = DevicePlane::new(handle, WIDTH, HEIGHT);
            producer.push(&plane, frame).unwrap();
            frame += 1;
        },
    )
}

fn run_kernels(backend: &str, client: &Client) {
    println!();
    println!("--- {backend}: MC kernels ---");
    print_header();

    run(DownscaleBench {
        client: client.clone(),
    });

    for &neighbours in BENCH_NEIGHBOURS {
        for model_candidate in [false, true] {
            run(BlockMatchCoarseBench {
                client: client.clone(),
                neighbours,
                model_candidate,
            });
            for write_sad in [false, true] {
                run(BlockMatchFineBench {
                    client: client.clone(),
                    neighbours,
                    model_candidate,
                    write_sad,
                });
            }
        }
    }

    for &(channels, channel_name) in CHANNELS {
        run(WarpBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    run(PassDownsampleBench {
        client: client.clone(),
    });
    run(PassSearchBench {
        client: client.clone(),
        level: PassSearchLevel::Coarse,
    });

    for level_index in 0..pass_level_count() {
        run(PassGuideBench {
            client: client.clone(),
            level_index,
        });
        run(PassSearchBench {
            client: client.clone(),
            level: PassSearchLevel::Level(level_index),
        });
    }

    for kind in [PassStatsKind::Quick, PassStatsKind::Level3] {
        run(PassStatsBench {
            client: client.clone(),
            kind,
        });
    }

    for kind in [PassFineKind::Recalculate, PassFineKind::Subpixel] {
        run(PassFineBench {
            client: client.clone(),
            kind,
        });
    }
}

/// Prints each channel mode's four temporal-pipeline rows side by side.
///
/// The rows cover fast nlmeans without motion compensation and pinned HQ with it, eager and
/// pipelined, so the cost delta is visible at a glance.
fn run_pipelines(backend: &str, client: &Client) {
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

            let pipelined = bench_pipelined(
                client,
                backend,
                TEMPORAL_RADIUS,
                mode,
                channel_name,
                compensates,
                tag,
            );
            pipelined.print();
        }
    }

    println!();
}

/// Motion-compensated throughput at radii 2 and 4, luma only.
///
/// The cost delta lives entirely in the motion compensation path rather than per-channel weighting,
/// so extra channels would add bench time without adding signal. Eager and pipelined rows for each
/// radius print side by side.
fn run_mc_radius_comparison(backend: &str, client: &Client) {
    println!();
    println!("--- {backend}: MC radius comparison (r2/r4) ---");

    let compensates = true;
    for &radius in &[2u32, 4u32] {
        let tag = format!("_mc_r{radius}");

        let eager = bench_eager(
            client,
            backend,
            radius,
            ChannelMode::Luma,
            "luma",
            compensates,
            &tag,
        );
        eager.print();

        let pipelined = bench_pipelined(
            client,
            backend,
            radius,
            ChannelMode::Luma,
            "luma",
            compensates,
            &tag,
        );
        pipelined.print();
    }

    println!();
}

/// The per-frame cost of fitting the frame pair camera models.
fn run_producer(backend: &str, client: &Client) {
    println!();
    println!("--- {backend}: pair model producer ---");

    let result = bench_pair_model_producer(client, backend);
    result.print();
}

/// The shared motion pass per centre frame at radius 2, two frames a pan apart in turn.
///
/// Each centre blurs one new frame, measures one new adjacent pair, runs every lag and flags cuts.
fn bench_pass_run(client: &Client, backend: &str) -> BenchResult {
    let still = make_synthetic_frame(WIDTH, HEIGHT, 1);
    let moved = panned(&still);
    let frames = [still.as_slice(), moved.as_slice()];
    let built = PassRunFixture::new(client, WIDTH, HEIGHT, &frames);
    let mut fixture = built.expect("the motion pass builds");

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

fn run_pass(backend: &str, client: &Client) {
    println!();
    println!("--- {backend}: shared motion pass ---");

    let result = bench_pass_run(client, backend);
    result.print();
}

fn run_all(backend: &str, client: &Client) {
    run_kernels(backend, client);
    run_producer(backend, client);
    run_pass(backend, client);
    run_pipelines(backend, client);
    run_mc_radius_comparison(backend, client);
}

#[derive(clap::Parser, Debug)]
#[command(about = "Motion-compensation benches: per-kernel + end-to-end pipeline", long_about = None)]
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

    let accelerator = testing::test_accelerator();
    let device = testing::device_on(accelerator, cli.device);
    println!("  device:   {device:?}");
    let client = device.client();
    run_all(accelerator, &client);
}
