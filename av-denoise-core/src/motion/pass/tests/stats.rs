use super::fixtures::{GRAIN_SIGMA, add, fbm_frames, grain, grain_stats};
use super::levels_checks::JUNK_CAMERA;
use super::reference::{
    Affine,
    IDENTITY,
    Plane,
    VectorField,
    host_level3_stats,
    host_quick_noise,
    translation,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::LevelGuide;
use crate::motion::pass::params::{LEVEL3, LEVELS, PassParams};
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::pass::stats::{
    Level3Inputs,
    QuickInputs,
    ResidualLaunch,
    STATS_VARIANTS,
    StatsFinish,
    StatsScratch,
    VectorSource,
    queue_finish,
    queue_quick_search,
    queue_scope,
    run_level3_stats,
    run_quick_noise,
    run_quick_noise_if_unpooled,
    stats_variant,
};
use crate::motion::tests::hashed_values;
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::hashed_unit;

/// A value no stats word holds, so a word the kernels must not write shows.
pub(super) const SENTINEL: f32 = -7.25;

/// The model index of the camera a stats run reads, after [JUNK_CAMERA].
pub(super) const CAMERA_INDEX: u32 = 1;

/// Runs the quick estimate then the level-3 measurement of a frame pair on the GPU.
///
/// The camera sits at [CAMERA_INDEX] of the uploaded models and the field holds the level-3
/// vectors.
pub(super) type StatsRunner = fn(&Plane, &Plane, &Affine, &VectorField) -> StatsRun;

/// The stats words after each GPU measurement, and the blur 1.0 guides they read.
pub(super) struct StatsRun {
    /// The stats words after the quick estimate.
    pub quick_words: Vec<f32>,
    /// The stats words after the level-3 measurement.
    pub level3_words: Vec<f32>,
    /// The centre frame's blur 1.0 guide.
    pub centre: Plane,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: Plane,
}

/// The camera models a stats run uploads, [JUNK_CAMERA] then `camera`.
pub(super) fn camera_models(camera: &Affine) -> Vec<f32> {
    let mut models = JUNK_CAMERA.to_vec();
    models.extend_from_slice(camera);

    models
}

/// The same vector on every block of the level-3 grid.
pub(super) fn uniform_field(width: u32, height: u32, vector: [i32; 2]) -> VectorField {
    let level = &LEVELS[LEVELS.len() - 1];
    let grid = PassGrid::for_level(width, height, level);
    let vectors = vec![vector; grid.blocks() as usize];

    VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    }
}

/// The level-3 grid's vectors, each `vector` moved by up to 2 px per axis.
pub(super) fn jittered_field(width: u32, height: u32, vector: [i32; 2], seed: u32) -> VectorField {
    let mut field = uniform_field(width, height, vector);
    for (index, entry) in field.vectors.iter_mut().enumerate() {
        let draw_x = hashed_unit(2 * index as u32, seed);
        let draw_y = hashed_unit(2 * index as u32 + 1, seed);
        let jitter_x = (draw_x * 5.0).floor() as i32 - 2;
        let jitter_y = (draw_y * 5.0).floor() as i32 - 2;
        entry[0] += jitter_x;
        entry[1] += jitter_y;
    }

    field
}

/// A panned fbm pair with fresh grain of `clump` on each frame, and the centre grain's stats.
fn panned_pair(width: u32, height: u32, pan: [i32; 2], clump: f32) -> (Plane, Plane, (f32, f32)) {
    let plates = fbm_frames(width, height, &[(0, 0), (pan[0], pan[1])]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, clump, 51);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, clump, 52);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let truth = grain_stats(&centre_grain);

    (centre, neighbour, truth)
}

fn assert_close(size: &str, label: &str, gpu: f32, host: f32) {
    let scale = host.abs().max(1e-12);
    let relative = (gpu - host).abs() / scale;
    assert!(relative <= 1e-3, "{size} {label}: gpu {gpu} host {host}");
}

pub(super) fn check_quick_noise_reads_white_grain_near_its_variance(run: StatsRunner) {
    let (width, height) = (256, 192);
    let pan = [3, 1];
    let (centre, neighbour, (truth_v, _)) = panned_pair(width, height, pan, 0.0);
    let camera = translation(pan[0] as f32, pan[1] as f32);
    let field = uniform_field(width, height, pan);

    let stats = run(&centre, &neighbour, &camera, &field);

    let quick_v = stats.quick_words[0];
    let ratio = quick_v / truth_v;
    assert!(
        (0.85..=1.15).contains(&ratio),
        "quick v {quick_v} against blurred grain variance {truth_v} (ratio {ratio})"
    );
}

/// The blur 1.0 guide correlates white grain, so it reads an area near 60 rather than 1.
pub(super) fn check_area_grows_with_grain_clumping(run: StatsRunner) {
    let (width, height) = (256, 192);
    let pan = [3, 1];
    let camera = translation(pan[0] as f32, pan[1] as f32);
    let field = uniform_field(width, height, pan);

    let (white_centre, white_neighbour, _) = panned_pair(width, height, pan, 0.0);
    let white = run(&white_centre, &white_neighbour, &camera, &field);
    let (clumped_centre, clumped_neighbour, _) = panned_pair(width, height, pan, 2.0);
    let clumped = run(&clumped_centre, &clumped_neighbour, &camera, &field);

    let white_quick = white.quick_words[1];
    let white_level3 = white.level3_words[3];
    assert!(
        (15.0..=80.0).contains(&white_quick),
        "white quick area {white_quick}"
    );
    assert!(
        (15.0..=80.0).contains(&white_level3),
        "white level-3 area {white_level3}"
    );

    let clumped_quick = clumped.quick_words[1];
    let clumped_level3 = clumped.level3_words[3];
    assert!(
        clumped_quick >= 3.0 * white_quick,
        "clumped quick area {clumped_quick} against white {white_quick}"
    );
    assert!(
        clumped_level3 >= 3.0 * white_level3,
        "clumped level-3 area {clumped_level3} against white {white_level3}"
    );
}

pub(super) fn check_stats_match_host_reference(run: StatsRunner) {
    let camera: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];
    let quantile = PassParams::default().guide_quantile;

    // On 9x9 and 12x10 no block stays inside after the camera's motion, so every block counts.
    for (width, height) in [(9, 9), (12, 10), (37, 23), (200, 136)] {
        let (centre, neighbour, _) = panned_pair(width, height, [3, -2], 0.0);
        let field = jittered_field(width, height, [3, -2], 61);

        let stats = run(&centre, &neighbour, &camera, &field);

        let (quick_v, quick_area) = host_quick_noise(&stats.centre, &stats.neighbour, &camera, quantile);
        let (v, area) = host_level3_stats(&stats.centre, &stats.neighbour, &field);
        let quick = &stats.quick_words;
        let level3 = &stats.level3_words;
        let size = format!("{width}x{height}");

        assert_close(&size, "quick v", quick[0], quick_v);
        assert_close(&size, "quick area", quick[1], quick_area);
        assert_eq!(&quick[2..], &[SENTINEL; 3], "{size} quick wrote past its words");

        assert_eq!(
            &level3[..2],
            &quick[..2],
            "{size} level-3 changed the quick words"
        );
        assert_close(&size, "level-3 v", level3[2], v);
        assert_close(&size, "level-3 area", level3[3], area);
        assert_eq!(level3[4], SENTINEL, "{size} level-3 wrote the cut word");
    }
}

/// Grain only right of `split`, so the pair is identical to its left.
fn grain_right_of(plate: &Plane, split: u32, seed: u32) -> Plane {
    let width = plate.width;
    let height = plate.height;
    let full_grain = grain(width, height, GRAIN_SIGMA, 0.0, seed);
    let samples = full_grain
        .samples
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let column = index as u32 % width;
            if column >= split { *value } else { 0.0 }
        })
        .collect();
    let partial_grain = Plane::new(width, height, samples);

    add(plate, &partial_grain)
}

pub(super) fn check_stats_match_host_reference_on_grain_free_regions(run: StatsRunner) {
    let (width, height) = (200, 136);
    let plates = fbm_frames(width, height, &[(0, 0)]);
    let quantile = PassParams::default().guide_quantile;
    let field = uniform_field(width, height, [0, 0]);

    for split in [120, 60] {
        let centre = grain_right_of(&plates[0], split, 71);
        let neighbour = grain_right_of(&plates[0], split, 72);

        let stats = run(&centre, &neighbour, &IDENTITY, &field);

        let (quick_v, quick_area) = host_quick_noise(&stats.centre, &stats.neighbour, &IDENTITY, quantile);
        let (v, area) = host_level3_stats(&stats.centre, &stats.neighbour, &field);
        let label = format!("split {split}");
        let quick = &stats.quick_words;
        let level3 = &stats.level3_words;

        assert_close(&label, "quick v", quick[0], quick_v);
        assert_close(&label, "quick area", quick[1], quick_area);
        assert_close(&label, "level-3 v", level3[2], v);
        assert_close(&label, "level-3 area", level3[3], area);
        assert!(
            quick[1].is_finite() && level3[3].is_finite(),
            "{label} area is not finite"
        );
    }
}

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
    /// [JUNK_CAMERA](crate::motion::pass::tests::levels_checks::JUNK_CAMERA) then [PARITY_CAMERA].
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

    let built = StatsScratch::new(&gpu, 64, 64, 512);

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
    let scratch = StatsScratch::new(&gpu, 32, 48, TWIN_THREADS).unwrap();

    let quick_inputs = QuickInputs {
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
    let scratch = StatsScratch::new(&gpu, 64, 48, TWIN_THREADS).unwrap();

    let level3_inputs = Level3Inputs {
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
    let builder = LevelGuide::new(client, &LEVEL3).expect("build the guide");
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
    let scratch = StatsScratch::new(&client, width, height, TWIN_THREADS).expect("build the scratch");

    let quick = QuickInputs {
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

    let level3 = Level3Inputs {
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

#[test]
fn quick_noise_skips_on_gpu_when_pooled_flag_is_set() {
    let client = test_gpu_client();
    let (width, height) = (64, 48);
    let (centre, neighbour, _) = panned_pair(width, height, [2, -1], 0.0);
    let (centre_guide, centre_samples) = rust_gpu_guide(&client, &centre);
    let (neighbour_guide, neighbour_samples) = rust_gpu_guide(&client, &neighbour);
    let camera: Affine = translation(2.0, -1.0);
    let models = camera_models(&camera);
    let camera_buffer = client.upload_read_only(&models).unwrap();
    let scratch = StatsScratch::new(&client, width, height, TWIN_THREADS).unwrap();
    let sentinels = vec![SENTINEL; PAIR_STATS_WORDS as usize];
    let quantile = PassParams::default().guide_quantile;

    let quick = QuickInputs {
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        camera: &camera_buffer,
        camera_index: CAMERA_INDEX,
        width,
        height,
        quantile,
    };

    let pooled_yes = client.upload_read_only(&[1.0_f32, 2.0, 1.0]).unwrap();
    let stats_skipped = client.upload(&sentinels).unwrap();
    run_quick_noise_if_unpooled(&client, &quick, &scratch, &pooled_yes, stats_skipped.whole()).unwrap();
    let skipped_words: Vec<f32> = client.read(&stats_skipped).unwrap();
    assert_eq!(skipped_words, sentinels);

    let pooled_no = client.upload_read_only(&[1.0_f32, 2.0, 0.0]).unwrap();
    let stats_run = client.upload(&sentinels).unwrap();
    run_quick_noise_if_unpooled(&client, &quick, &scratch, &pooled_no, stats_run.whole()).unwrap();
    let run_words: Vec<f32> = client.read(&stats_run).unwrap();
    let (host_v, host_area) = host_quick_noise(&centre_samples, &neighbour_samples, &camera, quantile);
    assert_close("unpooled", "quick v", run_words[0], host_v);
    assert_close("unpooled", "quick area", run_words[1], host_area);
    assert_eq!(&run_words[2..], &[SENTINEL; 3]);
}

/// Runs quick and level-3 stats with `cube_threads` threads and returns both word vectors.
fn run_stats_with_threads(
    client: &GpuClient,
    centre: &Plane,
    neighbour: &Plane,
    camera: &Affine,
    field: &VectorField,
    cube_threads: u32,
) -> (Vec<f32>, Vec<f32>) {
    let (width, height) = (centre.width, centre.height);
    let (centre_guide, _) = rust_gpu_guide(client, centre);
    let (neighbour_guide, _) = rust_gpu_guide(client, neighbour);
    let models = camera_models(camera);
    let camera_buffer = client.upload_read_only(&models).unwrap();
    let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
    let vectors = client.upload_read_only(&words).unwrap();
    let sentinels = vec![SENTINEL; PAIR_STATS_WORDS as usize];
    let stats = client.upload(&sentinels).unwrap();
    let scratch = StatsScratch::new(client, width, height, cube_threads).unwrap();

    let quick = QuickInputs {
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        camera: &camera_buffer,
        camera_index: CAMERA_INDEX,
        width,
        height,
        quantile: PassParams::default().guide_quantile,
    };
    run_quick_noise(client, &quick, &scratch, stats.whole()).unwrap();
    let quick_words: Vec<f32> = client.read(&stats).unwrap();

    let level3 = Level3Inputs {
        vectors: &vectors,
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        width,
        height,
    };
    run_level3_stats(client, &level3, &scratch, stats.whole()).unwrap();
    let level3_words: Vec<f32> = client.read(&stats).unwrap();

    (quick_words, level3_words)
}

#[test]
fn stats_256_and_1024_variants_match_bit_for_bit_across_edge_cases() {
    let client = test_gpu_client();
    let camera: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];

    for (width, height) in [(9, 9), (16, 16), (200, 136)] {
        let (centre, neighbour, _) = panned_pair(width, height, [3, -2], 0.0);
        let field = jittered_field(width, height, [3, -2], 61);
        let (q256, l256) = run_stats_with_threads(&client, &centre, &neighbour, &camera, &field, 256);
        let (q1024, l1024) = run_stats_with_threads(&client, &centre, &neighbour, &camera, &field, 1024);

        let q256_bits: Vec<u32> = q256.iter().map(|value| value.to_bits()).collect();
        let q1024_bits: Vec<u32> = q1024.iter().map(|value| value.to_bits()).collect();
        let l256_bits: Vec<u32> = l256.iter().map(|value| value.to_bits()).collect();
        let l1024_bits: Vec<u32> = l1024.iter().map(|value| value.to_bits()).collect();

        assert_eq!(q256_bits, q1024_bits, "{width}x{height} quick mismatch");
        assert_eq!(l256_bits, l1024_bits, "{width}x{height} level3 mismatch");
    }

    let (width, height) = (200, 136);
    let plates = fbm_frames(width, height, &[(0, 0)]);
    let centre = grain_right_of(&plates[0], 120, 71);
    let neighbour = grain_right_of(&plates[0], 120, 72);
    let field = uniform_field(width, height, [0, 0]);
    let (q256, l256) = run_stats_with_threads(&client, &centre, &neighbour, &IDENTITY, &field, 256);
    let (q1024, l1024) = run_stats_with_threads(&client, &centre, &neighbour, &IDENTITY, &field, 1024);

    let q256_bits: Vec<u32> = q256.iter().map(|value| value.to_bits()).collect();
    let q1024_bits: Vec<u32> = q1024.iter().map(|value| value.to_bits()).collect();
    let l256_bits: Vec<u32> = l256.iter().map(|value| value.to_bits()).collect();
    let l1024_bits: Vec<u32> = l1024.iter().map(|value| value.to_bits()).collect();
    assert_eq!(q256_bits, q1024_bits, "tied-energy quick mismatch");
    assert_eq!(l256_bits, l1024_bits, "tied-energy level3 mismatch");
}

#[test]
fn repeated_finish_reads_hist_without_mutating_it() {
    let client = test_gpu_client();
    let (width, height) = (64, 48);
    let (centre, neighbour, _) = panned_pair(width, height, [2, -1], 0.0);
    let (centre_guide, _) = rust_gpu_guide(&client, &centre);
    let (neighbour_guide, _) = rust_gpu_guide(&client, &neighbour);
    let camera: Affine = translation(2.0, -1.0);
    let models = camera_models(&camera);
    let camera_buffer = client.upload_read_only(&models).unwrap();
    let field = jittered_field(width, height, [2, -1], 61);
    let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
    let vectors = client.upload_read_only(&words).unwrap();
    let scratch = StatsScratch::new(&client, width, height, TWIN_THREADS).unwrap();
    let quantile = PassParams::default().guide_quantile;
    let sentinels = vec![SENTINEL; PAIR_STATS_WORDS as usize];

    let quick_inputs = QuickInputs {
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        camera: &camera_buffer,
        camera_index: CAMERA_INDEX,
        width,
        height,
        quantile,
    };
    let never_pooled = &scratch.never_pooled;
    queue_quick_search(&client, &quick_inputs, &scratch, never_pooled).unwrap();
    let area_residuals = ResidualLaunch {
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        source: VectorSource::Camera {
            camera: &camera_buffer,
            index: CAMERA_INDEX,
        },
        width,
        height,
    };
    area_residuals.queue(&client, &scratch, never_pooled).unwrap();
    let quick_finish = StatsFinish::quick(width, height, quantile);
    queue_scope(&client, &scratch, &quick_finish, never_pooled).unwrap();

    let first_quick = client.upload(&sentinels).unwrap();
    let second_quick = client.upload(&sentinels).unwrap();
    queue_finish(
        &client,
        &scratch,
        &quick_finish,
        never_pooled,
        first_quick.whole(),
    )
    .unwrap();
    queue_finish(
        &client,
        &scratch,
        &quick_finish,
        never_pooled,
        second_quick.whole(),
    )
    .unwrap();
    let quick_a: Vec<f32> = client.read(&first_quick).unwrap();
    let quick_b: Vec<f32> = client.read(&second_quick).unwrap();
    assert_eq!(quick_a, quick_b);

    let level3_residuals = ResidualLaunch {
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        source: VectorSource::Vectors(&vectors),
        width,
        height,
    };
    level3_residuals.queue(&client, &scratch, never_pooled).unwrap();
    let level3_finish = StatsFinish::level3(width, height);
    queue_scope(&client, &scratch, &level3_finish, never_pooled).unwrap();

    let first_level3 = client.upload(&sentinels).unwrap();
    let second_level3 = client.upload(&sentinels).unwrap();
    queue_finish(
        &client,
        &scratch,
        &level3_finish,
        never_pooled,
        first_level3.whole(),
    )
    .unwrap();
    queue_finish(
        &client,
        &scratch,
        &level3_finish,
        never_pooled,
        second_level3.whole(),
    )
    .unwrap();
    let level3_a: Vec<f32> = client.read(&first_level3).unwrap();
    let level3_b: Vec<f32> = client.read(&second_level3).unwrap();
    assert_eq!(level3_a, level3_b);
}
