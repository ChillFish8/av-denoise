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

use std::cell::RefCell;
use std::time::Duration;

use av_denoise_core::bench_api::io::{GpuApi, GpuClient, GpuError, OpenOptions};
use av_denoise_core::bench_api::{DerivedValues, Device, NlmParams};
use av_denoise_core::testing;
use clap::Parser;

pub const WIDTH: u32 = 1920;
pub const HEIGHT: u32 = 1080;
pub const PATCH_RADIUS: u32 = 4;
pub const SEPARABLE_PATCH_RADIUS: u32 = 9;
pub const SEARCH_RADIUS: u32 = 2;
pub const Q_X: i32 = 1;
pub const Q_Y: i32 = 0;
pub const BILATERAL_SIGMA_R: f32 = 0.02;
pub const PAN: usize = 5;

/// The logical channel count and row label of each channel mode.
pub const CHANNELS: &[(u32, &str)] = &[(1, "luma"), (2, "chroma")];

/// Timed windows per row.
const SAMPLES: usize = 500;

/// Untimed windows before a row is sampled.
const WARMUPS: usize = 10;

/// Back-to-back dispatches in one profile window, one row each.
const DISPATCHES: [u32; 3] = [1, 2, 8];

/// The spread of the stats bench's grain, 8 code values in 8 bits.
const GRAIN_SPREAD: f32 = 8.0 / 255.0;

const NAME_WIDTH: usize = 44;
const TIME_WIDTH: usize = 12;
const RATIO_WIDTH: usize = 8;
const GAP: &str = "  ";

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

pub fn make_synthetic_frame(width: u32, height: u32, channels: u32) -> Vec<f32> {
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

/// The Welsch coefficient for the bench parameters.
pub fn h2_inv_norm() -> f32 {
    let params = NlmParams {
        patch_radius: PATCH_RADIUS,
        ..NlmParams::default()
    };

    params.h2_inv_norm()
}

/// The derived words holding the bench strength and a zero noise offset.
pub fn window_noise_words() -> Vec<f32> {
    let values = DerivedValues {
        h2_inv_norm: h2_inv_norm(),
        ..DerivedValues::default()
    };
    let words = values.to_words();

    words.to_vec()
}

/// A textured 1080p plane moved right by `shift` pixels, with uniform grain from `seed`.
pub fn grained_plane(shift: usize, seed: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let source_x = x as f32 - shift as f32;
            let coarse = (source_x * 0.05).sin() * (y as f32 * 0.03).cos();
            let fine = (source_x * 0.31).cos() * (y as f32 * 0.23).sin();
            let base = 0.5 + 0.2 * coarse + 0.05 * fine;
            let index = y * WIDTH + x;
            let seed_mix = seed.wrapping_mul(0x9E37_79B9);
            let keyed = index ^ seed_mix;
            let mixed = keyed.wrapping_mul(2_654_435_761);
            let unit = mixed as f32 / u32::MAX as f32 - 0.5;
            data.push(base + unit * GRAIN_SPREAD);
        }
    }

    data
}

thread_local! {
    static ROW_FILTER: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn set_row_filter(filter: Option<String>) {
    ROW_FILTER.with(|cell| {
        *cell.borrow_mut() = filter;
    });
}

fn row_matches(name: &str) -> bool {
    ROW_FILTER.with(|cell| {
        let filter = cell.borrow();
        let Some(needle) = filter.as_deref() else {
            return true;
        };

        let lower = name.to_ascii_lowercase();
        lower.contains(needle)
    })
}

/// Times `launch` on `gpu` at every count in [DISPATCHES].
pub fn measure(name: &str, gpu: &GpuClient, launch: impl Fn(&GpuClient) -> Result<(), GpuError>) {
    if !row_matches(name) {
        return;
    }

    for dispatches in DISPATCHES {
        let row = format!("{name} x{dispatches}");
        let sampled = sample_windows(gpu, dispatches, &launch);
        match sampled {
            Ok(times) => print_row(&row, times),
            Err(error) => println!("{GAP}{row:<NAME_WIDTH$}{GAP}error: {error}"),
        }
    }
}

/// Prints a row that could not be timed because its setup failed.
pub fn print_setup_error(name: &str, error: GpuError) {
    println!("{GAP}{name:<NAME_WIDTH$}{GAP}rust-gpu setup error: {error}");
}

/// Times `launch`, or prints why `launch` could not be set up.
pub fn measure_or_report(
    name: &str,
    gpu: &GpuClient,
    launch: Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError>,
) {
    if !row_matches(name) {
        return;
    }

    match launch {
        Ok(launch) => measure(name, gpu, launch),
        Err(error) => print_setup_error(name, error),
    }
}

fn sample_windows(
    client: &GpuClient,
    dispatches: u32,
    launch: &impl Fn(&GpuClient) -> Result<(), GpuError>,
) -> Result<Vec<Duration>, String> {
    for _ in 0..WARMUPS {
        time_gpu(client, dispatches, launch)?;
    }

    let mut times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let elapsed = time_gpu(client, dispatches, launch)?;
        times.push(elapsed);
    }

    Ok(times)
}

/// Times `dispatches` runs of `launch` in one GPU profile window.
fn time_gpu(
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

fn print_header() {
    println!(
        "{GAP}{:<NAME_WIDTH$}{GAP}{:>TIME_WIDTH$}{GAP}{:>TIME_WIDTH$}{GAP}{:>RATIO_WIDTH$}",
        "kernel", "median", "iqr", "iqr %"
    );

    let rule_width = NAME_WIDTH + 3 * GAP.len() + 2 * TIME_WIDTH + RATIO_WIDTH;
    let rule = "-".repeat(rule_width);
    println!("{GAP}{rule}");
}

fn format_micros(duration: Duration) -> String {
    let micros = duration.as_secs_f64() * 1_000_000.0;
    format!("{micros:.2} µs")
}

fn print_row(name: &str, times: Vec<Duration>) {
    let quartiles = Quartiles::of(times);
    let noise = quartiles.spread_percent();
    let median = format_micros(quartiles.median);
    let spread = quartiles.spread();
    let spread = format_micros(spread);
    println!(
        "{GAP}{name:<NAME_WIDTH$}{GAP}{median:>TIME_WIDTH$}{GAP}{spread:>TIME_WIDTH$}{GAP}{noise:>RATIO_WIDTH$.1}"
    );
}

fn gpu_api(accelerator: &str) -> Option<GpuApi> {
    match accelerator {
        #[cfg(feature = "vulkan")]
        "vulkan" => Some(GpuApi::Vulkan),
        #[cfg(feature = "metal")]
        "metal" => Some(GpuApi::Metal),
        _ => None,
    }
}

#[derive(Parser, Debug)]
#[command(about = "GPU kernel microbenchmarks")]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// Case-insensitive substring filter for suite or row names.
    #[arg(long)]
    filter: Option<String>,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

type SuiteFn = fn(&GpuClient);

const SUITES: &[(&str, SuiteFn)] = &[
    ("io", io::run_all),
    ("noise", noise::run_all),
    ("motion", motion::run_all),
    ("motion_match", motion_match::run_all),
    ("motion_pass", motion_pass::run_all),
    ("motion_stats", motion_stats::run_all),
    ("motion_search", motion_search::run_all),
    ("motion_fine", motion_fine::run_all),
    ("motion_cut", motion_cut::run_all),
    ("copy", copy::run_all),
    ("motion_fit", motion_fit::run_all),
    ("collab", collab::run_all),
    ("motion_producer", motion_producer::run_all),
    ("grain", grain::run_all),
    ("nlmeans_pixel", nlmeans_pixel::run_all),
    ("nlmeans_window", nlmeans_window::run_all),
    ("nlmeans_memory", nlmeans_memory::run_all),
    ("nlmeans_separable", nlmeans_separable::run_all),
    ("nlmeans_bilateral", nlmeans_bilateral::run_all),
    ("nlmeans_chain", nlmeans_chain::run_all),
];

fn run_suites(gpu: &GpuClient, filter: Option<&str>) {
    let Some(pattern) = filter else {
        for &(_, run_suite) in SUITES {
            run_suite(gpu);
        }
        return;
    };

    let needle = pattern.to_ascii_lowercase();
    let any_suite = SUITES.iter().any(|&(name, _)| name.contains(&needle));
    if any_suite {
        for &(name, run_suite) in SUITES {
            if name.contains(&needle) {
                run_suite(gpu);
            }
        }
        return;
    }

    set_row_filter(Some(needle));
    for &(_, run_suite) in SUITES {
        run_suite(gpu);
    }
    set_row_filter(None);
}

pub fn run() {
    let cli = Cli::parse();

    println!("GPU kernels, device timestamps, {SAMPLES} samples after {WARMUPS} warmups");

    let accelerator = testing::test_accelerator();
    let Some(api) = gpu_api(accelerator) else {
        println!("  no {accelerator} backend");
        return;
    };

    let options = OpenOptions {
        api: Some(api),
        ..OpenOptions::default()
    };
    let opened = GpuClient::open_with(cli.device, options);
    let gpu = opened.unwrap_or_else(|error| panic!("opening {:?}: {error}", cli.device));
    println!("  device: {}", gpu.properties().name);

    println!();
    print_header();

    let filter = cli.filter.as_deref();
    run_suites(&gpu, filter);
}
