mod collab;
mod copy;
mod grain;
mod io;
mod motion;
mod motion_cut;
mod motion_fine;
mod motion_fit;
mod motion_match;
mod motion_pass;
mod motion_producer;
mod motion_search;
mod motion_stats;
mod nlmeans_bilateral;
mod nlmeans_chain;
mod nlmeans_memory;
mod nlmeans_pixel;
mod nlmeans_separable;
mod nlmeans_window;
mod noise;

use std::time::Duration;

use av_denoise_core::bench_api::Device;
use av_denoise_core::bench_api::gpu_io::{GpuApi, GpuClient, GpuError, OpenOptions};
use av_denoise_core::testing;
use clap::Parser;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use crate::kernels::compilation_cache::install_bench_compilation_cache;

/// Timed windows per side and row.
const SAMPLES: usize = 500;

/// Untimed windows per side before a row is sampled.
const WARMUPS: usize = 10;

/// Back-to-back dispatches in one profile window, one row each.
const DISPATCHES: [u32; 3] = [1, 2, 8];

const NAME_WIDTH: usize = 40;
const TIME_WIDTH: usize = 12;
const RATIO_WIDTH: usize = 8;
const GAP: &str = "  ";

/// The column titles after the kernel name, all but the last two [TIME_WIDTH] wide.
const COLUMNS: [&str; 6] = [
    "cubecl",
    "cubecl iqr",
    "rust-gpu",
    "rust-gpu iqr",
    "ratio",
    "iqr %",
];

/// The 25th, 50th and 75th percentiles of a set of timings.
struct Quartiles {
    low: Duration,
    median: Duration,
    high: Duration,
}

impl Quartiles {
    fn of(mut durations: Vec<Duration>) -> Quartiles {
        durations.sort_unstable();

        let last = durations.len().saturating_sub(1);
        let at = |percent: usize| durations.get(last * percent / 100).copied().unwrap_or_default();
        Quartiles {
            low: at(25),
            median: at(50),
            high: at(75),
        }
    }

    fn spread(&self) -> Duration {
        self.high - self.low
    }

    /// The spread as a share of the median, in percent.
    fn spread_percent(&self) -> f64 {
        let spread = self.spread().as_secs_f64();
        spread / self.median.as_secs_f64() * 100.0
    }
}

/// Compares `bench` on CubeCL with `launch` on rust-gpu at every count in [DISPATCHES].
///
/// Each count prints one row. The two sides take turns window by window, and the side that goes
/// first flips every sample.
pub fn compare<B>(
    name: &str,
    cubecl: &Client,
    bench: &B,
    gpu: &GpuClient,
    launch: impl Fn(&GpuClient) -> Result<(), GpuError>,
) where
    B: Benchmark + Sync,
    B::Input: Send,
{
    let input = bench.prepare();

    for dispatches in DISPATCHES {
        let row = format!("{name} x{dispatches}");
        let mut cubecl_window = || time_cubecl(cubecl, bench, &input, dispatches);
        let mut rust_gpu_window = || time_rust_gpu(gpu, dispatches, &launch);

        let sampled = sample_alternating(&mut cubecl_window, &mut rust_gpu_window);
        match sampled {
            Ok((cubecl_times, rust_gpu_times)) => print_row(&row, cubecl_times, rust_gpu_times),
            Err(error) => println!("{GAP}{row:<NAME_WIDTH$}{GAP}error: {error}"),
        }
    }
}

/// Prints a row that could not be timed because its setup failed.
pub fn print_setup_error(name: &str, error: GpuError) {
    println!("{GAP}{name:<NAME_WIDTH$}{GAP}rust-gpu setup error: {error}");
}

/// Compares `bench` with `launch`, or prints why `launch` could not be set up.
pub fn compare_or_report<B>(
    cubecl: &Client,
    bench: &B,
    gpu: &GpuClient,
    launch: Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError>,
) where
    B: Benchmark + Sync,
    B::Input: Send,
{
    let name = bench.name();

    match launch {
        Ok(launch) => compare(&name, cubecl, bench, gpu, launch),
        Err(error) => print_setup_error(&name, error),
    }
}

/// Runs both windows [WARMUPS] times, then [SAMPLES] times each, flipping which goes first.
fn sample_alternating(
    cubecl: &mut impl FnMut() -> Result<Duration, String>,
    rust_gpu: &mut impl FnMut() -> Result<Duration, String>,
) -> Result<(Vec<Duration>, Vec<Duration>), String> {
    for _ in 0..WARMUPS {
        cubecl()?;
        rust_gpu()?;
    }

    let mut cubecl_times = Vec::with_capacity(SAMPLES);
    let mut rust_gpu_times = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        let (cubecl_time, rust_gpu_time) = if sample % 2 == 0 {
            let cubecl_time = cubecl()?;
            let rust_gpu_time = rust_gpu()?;
            (cubecl_time, rust_gpu_time)
        } else {
            let rust_gpu_time = rust_gpu()?;
            let cubecl_time = cubecl()?;
            (cubecl_time, rust_gpu_time)
        };

        cubecl_times.push(cubecl_time);
        rust_gpu_times.push(rust_gpu_time);
    }

    Ok((cubecl_times, rust_gpu_times))
}

/// Times `dispatches` runs of `launch` in one rust-gpu profile window.
fn time_rust_gpu(
    client: &GpuClient,
    dispatches: u32,
    launch: &impl Fn(&GpuClient) -> Result<(), GpuError>,
) -> Result<Duration, String> {
    let launch_all = |client: &GpuClient| -> Result<(), GpuError> {
        for _ in 0..dispatches {
            launch(client)?;
        }

        Ok(())
    };

    let profiled = client.profile(launch_all);
    let ((), elapsed) = profiled.map_err(|error| error.to_string())?;
    Ok(elapsed)
}

/// Times `dispatches` runs of `bench` in one CubeCL profile window.
fn time_cubecl<B>(client: &Client, bench: &B, input: &B::Input, dispatches: u32) -> Result<Duration, String>
where
    B: Benchmark + Sync,
    B::Input: Send,
{
    bench.sync();

    let inputs: Vec<B::Input> = (0..dispatches).map(|_| input.clone()).collect();
    let name = bench.name();
    let execute_all = || -> Result<(), String> {
        for input in inputs {
            bench.execute(input)?;
        }

        Ok(())
    };

    let profiled = client.profile(execute_all, &name);
    let (executed, profile) = profiled.map_err(|error| format!("profile failed: {error:?}"))?;
    executed?;

    let resolving = profile.resolve();
    let ticks = cubecl::future::block_on(resolving);
    let ticks = ticks.ok_or_else(|| "the profile carried no measurement".to_string())?;
    Ok(ticks.duration())
}

fn print_header() {
    let [cubecl, cubecl_spread, rust_gpu, rust_gpu_spread, ratio, noise] = COLUMNS;
    println!(
        "{GAP}{:<NAME_WIDTH$}{GAP}{cubecl:>TIME_WIDTH$}{GAP}{cubecl_spread:>TIME_WIDTH$}\
         {GAP}{rust_gpu:>TIME_WIDTH$}{GAP}{rust_gpu_spread:>TIME_WIDTH$}\
         {GAP}{ratio:>RATIO_WIDTH$}{GAP}{noise:>RATIO_WIDTH$}",
        "kernel"
    );

    let time_columns = COLUMNS.len() - 2;
    let columns_width = time_columns * TIME_WIDTH + 2 * RATIO_WIDTH;
    let rule_width = NAME_WIDTH + COLUMNS.len() * GAP.len() + columns_width;
    let rule = "-".repeat(rule_width);
    println!("{GAP}{rule}");
}

fn format_micros(duration: Duration) -> String {
    let micros = duration.as_secs_f64() * 1_000_000.0;
    format!("{micros:.2} µs")
}

/// Prints one row of medians and quartile spreads.
///
/// The ratio is the rust-gpu median over the CubeCL median. The last column is the larger side's
/// spread as a share of its median, so a ratio inside it is noise.
fn print_row(name: &str, cubecl_times: Vec<Duration>, rust_gpu_times: Vec<Duration>) {
    let cubecl = Quartiles::of(cubecl_times);
    let rust_gpu = Quartiles::of(rust_gpu_times);

    let ratio = rust_gpu.median.as_secs_f64() / cubecl.median.as_secs_f64();
    let cubecl_noise = cubecl.spread_percent();
    let rust_gpu_noise = rust_gpu.spread_percent();
    let noise = cubecl_noise.max(rust_gpu_noise);

    let cubecl_median = format_micros(cubecl.median);
    let cubecl_spread = cubecl.spread();
    let cubecl_spread = format_micros(cubecl_spread);
    let rust_gpu_median = format_micros(rust_gpu.median);
    let rust_gpu_spread = rust_gpu.spread();
    let rust_gpu_spread = format_micros(rust_gpu_spread);
    println!(
        "{GAP}{name:<NAME_WIDTH$}{GAP}{cubecl_median:>TIME_WIDTH$}{GAP}{cubecl_spread:>TIME_WIDTH$}\
         {GAP}{rust_gpu_median:>TIME_WIDTH$}{GAP}{rust_gpu_spread:>TIME_WIDTH$}{GAP}{ratio:>RATIO_WIDTH$.3}\
         {GAP}{noise:>RATIO_WIDTH$.1}"
    );
}

/// The rust-gpu API matching CubeCL's `accelerator`, or `None` when rust-gpu has no such backend.
fn rust_gpu_api(accelerator: &str) -> Option<GpuApi> {
    match accelerator {
        #[cfg(feature = "vulkan")]
        "vulkan" => Some(GpuApi::Vulkan),
        #[cfg(feature = "metal")]
        "metal" => Some(GpuApi::Metal),
        _ => None,
    }
}

#[derive(Parser, Debug)]
#[command(about = "CubeCL against rust-gpu, kernel by kernel")]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

pub fn run() {
    let cli = Cli::parse();

    println!("CubeCL against rust-gpu, device timestamps, {SAMPLES} alternating samples after {WARMUPS}");

    install_bench_compilation_cache();

    let accelerator = testing::test_accelerator();
    let Some(api) = rust_gpu_api(accelerator) else {
        println!("  rust-gpu has no {accelerator} backend, so there is nothing to compare against");
        return;
    };

    let device = testing::device_on(accelerator, cli.device);
    println!("  device:   {device:?}");

    let cubecl = device.client();
    let options = OpenOptions {
        api: Some(api),
        ..OpenOptions::default()
    };
    let opened = GpuClient::open_with(cli.device, options);
    let gpu = opened.unwrap_or_else(|error| panic!("opening {:?}: {error}", cli.device));
    println!("  rust-gpu: {}", gpu.properties().name);

    println!();
    print_header();

    io::run_all(&cubecl, &gpu);
    noise::run_all(&cubecl, &gpu);
    motion::run_all(&cubecl, &gpu);
    motion_match::run_all(&cubecl, &gpu);
    motion_pass::run_all(&cubecl, &gpu);
    motion_stats::run_all(&cubecl, &gpu);
    motion_search::run_all(&cubecl, &gpu);
    motion_fine::run_all(&cubecl, &gpu);
    motion_cut::run_all(&cubecl, &gpu);
    copy::run_all(&cubecl, &gpu);
    motion_fit::run_all(&cubecl, &gpu);
    collab::run_all(&cubecl, &gpu);
    motion_producer::run_all(&cubecl, &gpu);
    grain::run_all(&cubecl, &gpu);
    nlmeans_pixel::run_all(&cubecl, &gpu);
    nlmeans_window::run_all(&cubecl, &gpu);
    nlmeans_memory::run_all(&cubecl, &gpu);
    nlmeans_separable::run_all(&cubecl, &gpu);
    nlmeans_bilateral::run_all(&cubecl, &gpu);
    nlmeans_chain::run_all(&cubecl, &gpu);
}
