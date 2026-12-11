use std::cmp::Ordering;
use std::time::{Duration, Instant};

use av_denoise_core::bench_api::collab::geometry::{cell_map_len, ref_count, refs_along};
use av_denoise_core::bench_api::collab::{
    cross_frame_accum_scale,
    dct_noise_profile,
    grid_frames,
    kaiser_window,
    weight_scale,
};
use av_denoise_core::bench_api::gpu_io::{GpuClient, WORD_BYTES};
use av_denoise_core::bench_api::grain_autocov::decaying_grain_table;
use av_denoise_core::bench_api::nlmeans_gpu::{AccumBuffers, NlmGeometry, WindowRadii};
use av_denoise_core::bench_api::tune_sites::{
    CollabShape,
    CollabValues,
    GpuCollabInputs,
    GpuCollabOutputs,
    GpuCollabSite,
    GpuWindowPass,
    GpuWindowSite,
};
use av_denoise_core::bench_api::tune_timing::{calibrate, gpu_sampler, rewarm, sync};
use av_denoise_core::bench_api::{DERIVED_H2_INV_NORM, DerivedValues, Device, NOISE_CHANNELS, NlmParams};
use av_denoise_core::tune::{
    DeviceIdentity,
    DeviceLimits,
    DeviceProfile,
    GpuVariantSite,
    HYSTERESIS,
    Legality,
    MIN_CANDIDATE_TIME,
    MIN_SAMPLES,
    Sampler,
    Samples,
    SiteCandidate,
    median,
};
use clap::Parser;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const HEAT: Duration = Duration::from_secs(1);
const BATCH_TARGET: Duration = Duration::from_millis(150);
const BATCHES: usize = 7;
const PROBE_LAUNCHES: u32 = 8;
const PROBE_RUNS: usize = 3;

#[derive(clap::Parser, Debug)]
#[command(
    about = "Ranks tuner candidates with the tuner's device timing and with wall-clock batches",
    long_about = None
)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,

    /// Times the whole comparison this many times.
    #[arg(long, default_value_t = 3)]
    repeats: usize,
}

struct Row {
    name: &'static str,
    tuner_ns: f64,
    wall_ns: f64,
}

fn synthetic_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let base = 0.5 + 0.2 * (x as f32 * 0.05).sin() * (y as f32 * 0.03).cos();
            let seed = y * width + x;
            let hash = seed
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(340573321));
            let noise = (hash as f32 / u32::MAX as f32 - 0.5) * 0.1;
            let sample = (base + noise).clamp(0.0, 1.0);
            data.push(sample);
        }
    }

    data
}

fn main() {
    let cli = Cli::parse();

    let client = GpuClient::open(cli.device).expect("opening GPU device");
    println!("device: {}", client.properties().name);
    run_repeats(&client, cli.repeats);
}

fn run_repeats(client: &GpuClient, repeats: usize) {
    let limits = DeviceLimits::from_gpu_client(client);
    let mut disagreements = 0;

    for repeat in 1..=repeats {
        println!();
        println!("=== repeat {repeat} ===");

        let window = window_site(client);
        disagreements += compare_site(&window, &limits, "nlm_window pair luma 1080p");

        let collab = collab_site(client);
        disagreements += compare_site(&collab, &limits, "collab_fused luma 1080p");
    }

    println!();
    println!("site comparisons that disagree: {disagreements}");
}

fn window_site(client: &GpuClient) -> GpuWindowSite {
    let frame = synthetic_frame(WIDTH, HEIGHT);
    let input = client.upload(&frame).expect("upload frame");
    let geometry = NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
    };
    let outputs = AccumBuffers::alloc(client, geometry).expect("alloc outputs");
    let params = NlmParams {
        patch_radius: 4,
        ..NlmParams::default()
    };
    let derived = DerivedValues {
        h2_inv_norm: params.h2_inv_norm(),
        ..DerivedValues::default()
    };
    let noise = client.upload(&derived.to_words()).expect("upload noise");
    let pass = GpuWindowPass::Pair {
        frame_fwd: 0,
        frame_bwd: 0,
        confidence: None,
    };
    let radii = WindowRadii {
        patch_radius: 4,
        search_radius: 2,
    };

    GpuWindowSite::new(
        client.clone(),
        pass,
        input,
        None,
        outputs,
        0,
        noise,
        DERIVED_H2_INV_NORM,
        geometry,
        radii,
    )
    .expect("build GpuWindowSite")
}

fn collab_site(client: &GpuClient) -> GpuCollabSite {
    let radius = 2u32;
    let spatial_radius = 9u32;
    let n_frames = 2 * radius + 1;
    let blk_step = 4u32;
    let blksize = 8u32;
    let blocks_x = WIDTH.div_ceil(blk_step);
    let blocks_y = HEIGHT.div_ceil(blk_step);
    let align = client.properties().storage_offset_alignment;
    let blocks = u64::from(blocks_x * blocks_y);
    let pad = |bytes: u64| bytes.next_multiple_of(align.max(WORD_BYTES));
    let mv_stride = (pad(blocks * 2 * WORD_BYTES) / WORD_BYTES) as u32;
    let conf_stride = (pad(blocks * WORD_BYTES) / WORD_BYTES) as u32;
    let neighbours = 2 * radius;

    let frame = synthetic_frame(WIDTH, HEIGHT);
    let ring_data = frame.repeat(n_frames as usize);
    let profile_host = dct_noise_profile(0.0);
    let mut sigma = [0.0f32; NOISE_CHANNELS as usize];
    sigma[0] = 0.02;
    let derived = DerivedValues {
        sigma,
        weight_scale: weight_scale(0.02, &profile_host),
        ..DerivedValues::default()
    };

    let inputs = GpuCollabInputs {
        ring: client.upload_read_only(&ring_data).expect("upload ring"),
        search_ring: None,
        mv_field: client
            .upload_read_only(&vec![0i32; (neighbours * mv_stride) as usize])
            .expect("upload mv"),
        confidence: client
            .upload_read_only(&vec![1.0f32; (neighbours * conf_stride) as usize])
            .expect("upload conf"),
        neighbour_slots: client.upload_read_only(&[0u32, 1, 3, 4]).expect("upload slots"),
        noise: client
            .upload_read_only(&derived.to_words())
            .expect("upload noise"),
        colour_gains: None,
        colour_means: None,
        noise_map: Some(
            client
                .upload_read_only(&vec![f32::NAN; cell_map_len(WIDTH, HEIGHT)])
                .expect("upload map"),
        ),
        dct_profile: client.upload_read_only(&profile_host).expect("upload profile"),
        kaiser: client
            .upload_read_only(&kaiser_window(2.0))
            .expect("upload kaiser"),
        grain_autocov: Some(
            client
                .upload_read_only(&decaying_grain_table(0.02))
                .expect("upload grain"),
        ),
    };

    let values = CollabValues {
        centre_slot: radius,
        c_min: 0.05,
        lambda_ht: 4.158,
        accum_scale: cross_frame_accum_scale(spatial_radius, radius),
        pool_ratio: 0.0,
        colour_scale: 0.0,
        colour_on: false,
    };

    let shape = CollabShape {
        f16_search: false,
        radius,
        grid_frames: grid_frames(radius),
        mv_stride,
        conf_stride,
        blk_step,
        blksize,
        blocks_x,
        blocks_y,
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
        spatial_radius,
        refs_x: refs_along(WIDTH),
        refs_y: refs_along(HEIGHT),
        pooled: false,
        grain_matching: true,
        uniform_walk_only: false,
    };

    let pixels = (WIDTH * HEIGHT) as usize;
    let ring_len = pixels * n_frames as usize;
    let refs = ref_count(WIDTH, HEIGHT);
    let outputs = GpuCollabOutputs {
        accum: client.alloc(ring_len as u64 * WORD_BYTES).expect("alloc accum"),
        wsum: client.alloc(ring_len as u64 * WORD_BYTES).expect("alloc wsum"),
        group_weight: client.alloc(refs as u64 * WORD_BYTES).expect("alloc gw"),
        accum_len: ring_len,
        wsum_len: ring_len,
        refs,
    };

    GpuCollabSite::new(client.clone(), inputs, values, shape, outputs).expect("build GpuCollabSite")
}

fn compare_site<S: GpuVariantSite>(site: &S, limits: &DeviceLimits, label: &str) -> usize {
    let profile = DeviceProfile {
        identity: DeviceIdentity::from_gpu_client(site.client()),
        limits: *limits,
    };
    let legality = Legality::for_device(&profile);
    let allowed: Vec<S::Candidate> = S::Candidate::ALL
        .iter()
        .copied()
        .filter(|candidate| site.fits(*candidate, limits, &legality))
        .collect();
    let outputs = site.scratch_outputs().expect("scratch outputs");

    let tuner_ns = rank_with_tuner(site, &allowed, &outputs);
    let wall_ns = rank_with_wall_clock(site, &allowed, &outputs);

    let rows: Vec<Row> = allowed
        .iter()
        .enumerate()
        .map(|(index, candidate)| Row {
            name: candidate.name(),
            tuner_ns: tuner_ns[index],
            wall_ns: wall_ns[index],
        })
        .collect();

    print_table(label, &rows)
}

fn rank_with_tuner<S: GpuVariantSite>(site: &S, allowed: &[S::Candidate], outputs: &S::Outputs) -> Vec<f64> {
    rewarm(site, outputs).expect("re-warm failed");
    let launches = calibrate(site, outputs).expect("calibration failed");
    println!("  tuner sample: {launches} launches");

    let mut sampler = gpu_sampler(site, allowed, outputs, launches);
    let mut samples: Vec<Samples> = vec![Samples::default(); allowed.len()];

    loop {
        let settled = samples
            .iter()
            .all(|taken| taken.count() >= MIN_SAMPLES && taken.spent() >= MIN_CANDIDATE_TIME);
        if settled {
            break;
        }

        for (index, taken) in samples.iter_mut().enumerate() {
            let timing = sampler.sample(index).expect("tuner sample failed");
            taken.push(timing);
        }
    }

    samples
        .iter()
        .map(|taken| taken.median().as_nanos() as f64)
        .collect()
}

fn rank_with_wall_clock<S: GpuVariantSite>(
    site: &S,
    allowed: &[S::Candidate],
    outputs: &S::Outputs,
) -> Vec<f64> {
    let client = site.client();
    let baseline = site.baseline();
    let heat_started = Instant::now();

    while heat_started.elapsed() < HEAT {
        for _ in 0..PROBE_LAUNCHES {
            site.launch(baseline, outputs).expect("launch failed");
        }

        sync(client).expect("sync failed");
    }

    let batch_sizes: Vec<u32> = allowed
        .iter()
        .map(|&candidate| calibrate_batch_launches(site, candidate, outputs))
        .collect();
    println!("  wall batch launches: {batch_sizes:?}");

    let mut samples: Vec<Vec<Duration>> = vec![Vec::new(); allowed.len()];

    for _ in 0..BATCHES {
        for (index, &candidate) in allowed.iter().enumerate() {
            let launches = batch_sizes[index];

            sync(client).expect("sync failed");
            let started = Instant::now();

            for _ in 0..launches {
                site.launch(candidate, outputs).expect("launch failed");
            }

            sync(client).expect("sync failed");

            let elapsed = started.elapsed();
            samples[index].push(elapsed / launches);
        }
    }

    samples
        .iter()
        .map(|taken| median(taken).as_nanos() as f64)
        .collect()
}

fn calibrate_batch_launches<S: GpuVariantSite>(
    site: &S,
    candidate: S::Candidate,
    outputs: &S::Outputs,
) -> u32 {
    let client = site.client();
    let mut probes = Vec::with_capacity(PROBE_RUNS);

    for _ in 0..PROBE_RUNS {
        sync(client).expect("sync failed");
        let started = Instant::now();

        for _ in 0..PROBE_LAUNCHES {
            site.launch(candidate, outputs).expect("launch failed");
        }

        sync(client).expect("sync failed");

        probes.push(started.elapsed());
    }

    let probe = median(&probes);
    let per_launch = probe.as_secs_f64() / f64::from(PROBE_LAUNCHES);
    let needed = BATCH_TARGET.as_secs_f64() / per_launch.max(1e-9);
    let launches = needed.ceil() as u32;

    launches.max(1)
}

fn print_table(label: &str, rows: &[Row]) -> usize {
    let tuner_best = fastest(rows, |row| row.tuner_ns);
    let wall_best = fastest(rows, |row| row.wall_ns);

    println!();
    println!("{label}");
    println!(
        "  {:<12} {:>12} {:>12} {:>8} {:>7} {:>7}",
        "candidate", "A tuner ns", "B wall ns", "A/B", "rank A", "rank B"
    );

    for (index, row) in rows.iter().enumerate() {
        let ratio = row.tuner_ns / row.wall_ns;
        let rank_a = rank_of(rows, index, |row| row.tuner_ns);
        let rank_b = rank_of(rows, index, |row| row.wall_ns);

        println!(
            "  {:<12} {:>12.0} {:>12.0} {:>8.3} {:>7} {:>7}",
            row.name, row.tuner_ns, row.wall_ns, ratio, rank_a, rank_b
        );
    }

    if tuner_best == wall_best {
        println!("  winner: {} (both methods)", rows[tuner_best].name);
        return 0;
    }

    let gap_a = rows[wall_best].tuner_ns / rows[tuner_best].tuner_ns - 1.0;
    let gap_b = rows[tuner_best].wall_ns / rows[wall_best].wall_ns - 1.0;
    let within = gap_a < HYSTERESIS && gap_b < HYSTERESIS;
    let verdict = if within { "within hysteresis" } else { "DISAGREE" };

    println!(
        "  winner A {}, winner B {}, gap under A {:.2}%, gap under B {:.2}% -> {}",
        rows[tuner_best].name,
        rows[wall_best].name,
        gap_a * 100.0,
        gap_b * 100.0,
        verdict,
    );

    usize::from(!within)
}

fn fastest(rows: &[Row], key: impl Fn(&Row) -> f64) -> usize {
    (0..rows.len())
        .min_by(|&left, &right| {
            let left_key = key(&rows[left]);
            let right_key = key(&rows[right]);

            left_key.partial_cmp(&right_key).unwrap_or(Ordering::Equal)
        })
        .expect("a site has at least one candidate")
}

fn rank_of(rows: &[Row], index: usize, key: impl Fn(&Row) -> f64) -> usize {
    let own = key(&rows[index]);
    let faster = rows.iter().filter(|row| key(row) < own).count();

    faster + 1
}
