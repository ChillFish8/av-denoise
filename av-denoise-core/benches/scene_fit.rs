//! Times the scene grain model fit on a full synthetic window
//!
//! The window holds the most cells a fit sees, every frame of a scene window at its per-frame cap.
//! Cells carry a luma curve, a saturation term, log noise, and texture leak and fast motion on a
//! share of cells.
//!
//! ```text
//! cargo bench -p av-denoise-core --bench scene_fit -- --iterations 20
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use av_denoise_core::bench_api::scene_fit::{
    CellSample,
    FRAME_SAMPLE_CELLS,
    NOISE_WINDOW_LEN,
    SceneFitScratch,
    fit_scene,
    fit_scene_reused,
};
use clap::Parser;

/// The 10-bit TV clip limits in 8-bit codes.
const LIMITS: (f32, f32) = (16.95, 233.31);

/// Fits run before timing starts.
const WARMUP: usize = 3;

/// The share of cells that carry texture leak, one in this many.
const LEAK_EVERY: u64 = 3;

#[derive(clap::Parser, Debug)]
#[command(about = "Times the scene grain model fit", long_about = None)]
struct Cli {
    /// Timed fits.
    #[arg(long, default_value_t = 20)]
    iterations: usize,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

/// A value strictly between 0 and 1 from a hash of `index` and `stream`.
fn hashed_unit(index: u64, stream: u64) -> f64 {
    let mut mixed = index
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(stream.wrapping_mul(0xD1B5_4A32_D192_ED03));
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^= mixed >> 31;

    let bits = mixed >> 11;
    (bits as f64 + 0.5) / (1u64 << 53) as f64
}

/// One synthetic cell, numbered `index`.
fn synthetic_sample(index: u64) -> CellSample {
    let luma = 22.0 + 206.0 * hashed_unit(index, 0);
    let blue = 96.0 * hashed_unit(index, 1) - 48.0;
    let red = 96.0 * hashed_unit(index, 2) - 48.0;
    let saturation = (blue.hypot(red) / 112.0).min(1.0);
    let hue = red.atan2(blue);

    let radius_unit = hashed_unit(index, 3);
    let angle_unit = hashed_unit(index, 4);
    let radius = (-2.0 * radius_unit.ln()).sqrt();
    let angle = std::f64::consts::TAU * angle_unit;
    let wobble = 0.1 * radius * angle.cos();

    let luma_curve = 0.4 * (std::f64::consts::PI * luma / 255.0).sin();
    let grain = (2.3 + luma_curve + 0.8 * saturation + wobble).exp();

    let leaks = index.is_multiple_of(LEAK_EVERY);
    let gradient = if leaks { 64.0 * hashed_unit(index, 5) } else { 0.0 };
    let level = grain + 0.5 * gradient;
    let speed = hashed_unit(index, 6);
    let motion = if leaks { 4.0 + 8.0 * speed } else { 2.0 * speed };

    CellSample {
        level: level as f32,
        spatial_mid: level as f32,
        spatial_fine: level as f32,
        motion: motion as f32,
        conf_mean: 1.0,
        luma: luma as f32,
        luma_min: (luma - 2.0) as f32,
        luma_max: (luma + 2.0) as f32,
        looks: 5.0,
        saturation: saturation as f32,
        hue_cos: (saturation * hue.cos()) as f32,
        hue_sin: (saturation * hue.sin()) as f32,
    }
}

fn main() {
    let cli = Cli::parse();

    let cells = FRAME_SAMPLE_CELLS * NOISE_WINDOW_LEN as usize;
    let samples: Vec<CellSample> = (0..cells as u64).map(synthetic_sample).collect();

    for _ in 0..WARMUP {
        let fit = fit_scene(&samples, LIMITS);
        black_box(fit);
    }

    let iterations = cli.iterations.max(1);
    let mut times: Vec<Duration> = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let fit = fit_scene(&samples, LIMITS);
        let elapsed = start.elapsed();

        black_box(fit);
        times.push(elapsed);
    }

    times.sort_unstable();
    let median = times[times.len() / 2];
    let fastest = times[0];
    let slowest = times[times.len() - 1];

    println!(
        "scene_fit/{cells}_cells  {} iters  median {median:.2?}  min {fastest:.2?}  max {slowest:.2?}",
        iterations
    );

    let mut scratch = SceneFitScratch::new();
    for _ in 0..WARMUP {
        let fitted = fit_scene_reused(&samples, LIMITS, &mut scratch);
        black_box(fitted);
    }

    let mut reused_times: Vec<Duration> = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let fitted = fit_scene_reused(&samples, LIMITS, &mut scratch);
        let elapsed = start.elapsed();

        black_box(fitted);
        reused_times.push(elapsed);
    }

    reused_times.sort_unstable();
    let reused_median = reused_times[reused_times.len() / 2];
    let reused_fastest = reused_times[0];
    let reused_slowest = reused_times[reused_times.len() - 1];

    println!(
        "scene_fit/{cells}_cells/reused  {} iters  median {reused_median:.2?}  min {reused_fastest:.2?}  max {reused_slowest:.2?}",
        iterations
    );
}
