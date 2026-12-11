use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::gpu::pass::guide::GpuLevelGuide;
use crate::motion::gpu::pass::stats::{
    GpuLevel3Inputs,
    GpuQuickInputs,
    GpuStatsScratch,
    STATS_VARIANTS,
    run_level3_stats,
    run_quick_noise,
    stats_variant,
};
use crate::motion::pass::params::{LEVEL3, PassParams};
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::pass::tests::reference::{Affine, Plane, VectorField};
use crate::motion::pass::tests::stats::{
    CAMERA_INDEX,
    SENTINEL,
    StatsRun,
    camera_models,
    check_area_grows_with_grain_clumping,
    check_quick_noise_reads_white_grain_near_its_variance,
    check_stats_match_host_reference,
    check_stats_match_host_reference_on_grain_free_regions,
    jittered_field,
};
use crate::motion::tests::gpu::hashed_values;
use crate::testing::test_gpu_client;

/// The workgroup sizes the scope and finish run on.
const STATS_THREADS: [u32; 2] = [256, 1024];

/// The workgroup size of the scope and finish the twins run on.
const TWIN_THREADS: u32 = 1024;

/// The camera the cases read, a slight zoom with a sub-pixel pan.
const PARITY_CAMERA: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];

/// The pan the cases' level-3 vectors jitter around.
const PARITY_PAN: [i32; 2] = [3, -2];

/// The guides, camera models and level-3 vectors one case measures.
struct ParityInputs {
    /// The centre guide.
    centre: Vec<f32>,
    /// The neighbour guide.
    neighbour: Vec<f32>,
    /// [JUNK_CAMERA](crate::motion::pass::tests::levels::JUNK_CAMERA) then [PARITY_CAMERA].
    models: Vec<f32>,
    /// Two `i32` words per block of the level-3 grid.
    vectors: Vec<i32>,
}

fn parity_inputs(width: u32, height: u32) -> ParityInputs {
    let pixels = (width * height) as usize;
    let field = jittered_field(width, height, PARITY_PAN, 61);
    let vectors = field.vectors.iter().flatten().copied().collect();

    ParityInputs {
        centre: hashed_values(pixels, 0x51a),
        neighbour: hashed_values(pixels, 0x7e3),
        models: camera_models(&PARITY_CAMERA),
        vectors,
    }
}

#[test]
fn parity_covers_every_stats_entry() {
    let mut covered = Vec::new();
    for threads in STATS_THREADS {
        let variant = stats_variant(threads).expect("every parity thread count has entries");
        covered.push(variant.scope.name);
        covered.push(variant.quick_finish.name);
        covered.push(variant.level3_finish.name);
    }

    let mut every_entry = Vec::new();
    for variant in &STATS_VARIANTS {
        every_entry.push(variant.scope.name);
        every_entry.push(variant.quick_finish.name);
        every_entry.push(variant.level3_finish.name);
    }

    covered.sort_unstable();
    every_entry.sort_unstable();
    assert_eq!(covered, every_entry);
}

#[test]
fn a_thread_count_without_entries_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();

    let built = GpuStatsScratch::new(&gpu, 64, 64, 512);

    assert!(
        matches!(built, Err(GpuError::MissingVariant { .. })),
        "no stats entry runs on 512 threads"
    );
}

#[test]
fn a_scratch_for_another_frame_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let inputs = parity_inputs(64, 48);
    let centre = gpu.upload_read_only(&inputs.centre).unwrap();
    let neighbour = gpu.upload_read_only(&inputs.neighbour).unwrap();
    let camera = gpu.upload_read_only(&inputs.models).unwrap();
    let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
    let stats = gpu.alloc(stats_bytes).unwrap();
    let scratch = GpuStatsScratch::new(&gpu, 32, 48, TWIN_THREADS).unwrap();

    let quick_inputs = GpuQuickInputs {
        centre: &centre,
        neighbour: &neighbour,
        camera: &camera,
        camera_index: CAMERA_INDEX,
        width: 64,
        height: 48,
        quantile: PassParams::default().guide_quantile,
    };
    let queued = run_quick_noise(&gpu, &quick_inputs, &scratch, stats.whole());

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "a 32x48 scratch cannot measure a 64x48 frame, got {queued:?}"
    );
}

#[test]
fn a_stats_range_shorter_than_a_pair_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let inputs = parity_inputs(64, 48);
    let vectors = gpu.upload_read_only(&inputs.vectors).unwrap();
    let centre = gpu.upload_read_only(&inputs.centre).unwrap();
    let neighbour = gpu.upload_read_only(&inputs.neighbour).unwrap();
    let short_bytes = (PAIR_STATS_WORDS - 1) * WORD_BYTES;
    let stats = gpu.alloc(short_bytes).unwrap();
    let scratch = GpuStatsScratch::new(&gpu, 64, 48, TWIN_THREADS).unwrap();

    let level3_inputs = GpuLevel3Inputs {
        vectors: &vectors,
        centre: &centre,
        neighbour: &neighbour,
        width: 64,
        height: 48,
    };
    let queued = run_level3_stats(&gpu, &level3_inputs, &scratch, stats.whole());

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "a range of four words cannot hold a pair's stats, got {queued:?}"
    );
}

/// The blur 1.0 guide of `frame` on rust-gpu, as a buffer and read back.
fn rust_gpu_guide(client: &GpuClient, frame: &Plane) -> (GpuBuffer, Plane) {
    let (width, height) = (frame.width, frame.height);
    let builder = GpuLevelGuide::new(client, &LEVEL3).expect("build the guide");
    let plane = client.upload_read_only(&frame.samples).expect("upload the frame");
    let plane_bytes = u64::from(width * height) * WORD_BYTES;
    let scratch = client.alloc(plane_bytes).expect("allocate the guide scratch");
    let guide = client.alloc(plane_bytes).expect("allocate the guide");

    let queued = builder.run(client, &plane, width, height, &scratch, &guide);
    queued.expect("the guide queues");
    let samples = client.read(&guide).expect("read the guide");

    (guide, Plane::new(width, height, samples))
}

/// Runs the quick estimate then the level-3 measurement on one stats buffer, on rust-gpu.
fn stats_on_rust_gpu(centre: &Plane, neighbour: &Plane, camera: &Affine, field: &VectorField) -> StatsRun {
    let client = test_gpu_client();
    let (width, height) = (centre.width, centre.height);
    let (centre_guide, centre_samples) = rust_gpu_guide(&client, centre);
    let (neighbour_guide, neighbour_samples) = rust_gpu_guide(&client, neighbour);

    let models = camera_models(camera);
    let camera_buffer = client.upload_read_only(&models).expect("upload the camera");
    let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
    let vectors = client.upload_read_only(&words).expect("upload the vectors");
    let sentinels = vec![SENTINEL; PAIR_STATS_WORDS as usize];
    let stats = client.upload(&sentinels).expect("upload the stats");
    let scratch = GpuStatsScratch::new(&client, width, height, TWIN_THREADS).expect("build the scratch");

    let quick = GpuQuickInputs {
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        camera: &camera_buffer,
        camera_index: CAMERA_INDEX,
        width,
        height,
        quantile: PassParams::default().guide_quantile,
    };
    let queued = run_quick_noise(&client, &quick, &scratch, stats.whole());
    queued.expect("the quick estimate queues");
    let quick_words = client.read(&stats).expect("read the quick stats");

    let level3 = GpuLevel3Inputs {
        vectors: &vectors,
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        width,
        height,
    };
    let queued = run_level3_stats(&client, &level3, &scratch, stats.whole());
    queued.expect("the level-3 measurement queues");
    let level3_words = client.read(&stats).expect("read the level-3 stats");

    StatsRun {
        quick_words,
        level3_words,
        centre: centre_samples,
        neighbour: neighbour_samples,
    }
}

#[test]
fn quick_noise_reads_white_grain_near_its_variance_on_rust_gpu() {
    check_quick_noise_reads_white_grain_near_its_variance(stats_on_rust_gpu);
}

#[test]
fn area_grows_with_grain_clumping_on_rust_gpu() {
    check_area_grows_with_grain_clumping(stats_on_rust_gpu);
}

#[test]
fn stats_match_host_reference_on_rust_gpu() {
    check_stats_match_host_reference(stats_on_rust_gpu);
}

#[test]
fn stats_match_host_reference_on_grain_free_regions_on_rust_gpu() {
    check_stats_match_host_reference_on_grain_free_regions(stats_on_rust_gpu);
}
