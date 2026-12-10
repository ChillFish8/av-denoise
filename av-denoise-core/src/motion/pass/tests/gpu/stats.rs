use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu::parity::{assert_field_parity, assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::AFFINE_WORDS;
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
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::kernels::{
    SEARCH_UNITS,
    pass_quick_search,
    pass_residual_stats,
    pass_stats_finish,
    pass_stats_scope,
};
use crate::motion::pass::params::{LEVEL3, LevelSpec, PassParams};
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::pass::stats::{AREA_LEVEL, QUICK_LEVEL};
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
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, hashed_values};
use crate::testing::test_gpu_client;
use crate::tune::gpu::bind;
use crate::tune::tests::fixtures::upload;

/// The workgroup sizes the scope and finish run on.
const STATS_THREADS: [u32; 2] = [256, 1024];

/// The workgroup size of the scope and finish the twins run on.
const TWIN_THREADS: u32 = 1024;

/// A frame where no block stays inside after the camera's motion, so the scope rewrites every gate.
const NOTHING_INSIDE: (u32, u32) = (9, 9);

/// The camera the parity cases read, a slight zoom with a sub-pixel pan.
const PARITY_CAMERA: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];

/// The pan the parity cases' level-3 vectors jitter around.
const PARITY_PAN: [i32; 2] = [3, -2];

/// The frame shapes every parity test runs, [MOTION_PARITY_SIZES] then [NOTHING_INSIDE].
fn parity_sizes() -> Vec<(u32, u32)> {
    let mut sizes = MOTION_PARITY_SIZES.to_vec();
    sizes.push(NOTHING_INSIDE);

    sizes
}

/// The guides, camera models and level-3 vectors one parity case measures.
struct ParityInputs {
    /// The guides' width in pixels.
    width: u32,
    /// The guides' height in pixels.
    height: u32,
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
        width,
        height,
        centre: hashed_values(pixels, 0x51a),
        neighbour: hashed_values(pixels, 0x7e3),
        models: camera_models(&PARITY_CAMERA),
        vectors,
    }
}

/// The per-block arrays and stats words after one grain measurement.
struct MeasureOutputs {
    /// The per-block energies.
    energies: Vec<f32>,
    /// The per-block lag-1 autocorrelations.
    rhos: Vec<f32>,
    /// The per-block gates, after the scope.
    gates: Vec<f32>,
    /// The pair stats words.
    stats: Vec<f32>,
}

/// Every buffer the quick estimate and the level-3 measurement leave behind, in that order.
struct StatsOutputs {
    /// Each quick block's grain variance.
    block_values: Vec<f32>,
    /// The quick estimate's area measurement.
    quick: MeasureOutputs,
    /// The level-3 measurement.
    level3: MeasureOutputs,
}

/// The block counts of one parity case's three grids.
struct GridBlocks {
    /// Blocks of the quick search grid.
    quick: usize,
    /// Blocks of the area grid.
    area: usize,
    /// Blocks of the level-3 grid.
    level3: usize,
}

impl GridBlocks {
    fn of(width: u32, height: u32) -> GridBlocks {
        let quick = PassGrid::for_level(width, height, &QUICK_LEVEL);
        let area = PassGrid::for_level(width, height, &AREA_LEVEL);
        let level3 = PassGrid::for_level(width, height, &LEVEL3);

        GridBlocks {
            quick: quick.blocks() as usize,
            area: area.blocks() as usize,
            level3: level3.blocks() as usize,
        }
    }

    fn residual(&self) -> usize {
        self.area.max(self.level3)
    }
}

/// The CubeCL buffers of one parity chain.
struct CubeclStats {
    /// The centre guide.
    centre: Handle,
    /// The neighbour guide.
    neighbour: Handle,
    /// The camera models.
    camera: Handle,
    /// The level-3 vectors.
    vectors: Handle,
    /// One word bound in place of a vector source the kernel does not read.
    unused: Handle,
    /// Each quick block's grain variance.
    block_values: Handle,
    /// Each block's residual energy.
    energies: Handle,
    /// Each block's residual lag-1 autocorrelation.
    rhos: Handle,
    /// Each block's gate.
    gates: Handle,
    /// The pair stats words.
    stats: Handle,
}

/// Launches `pass_residual_stats` over `level`'s grid, reading the camera when `from_camera`.
fn cubecl_residuals(client: &Client, buffers: &CubeclStats, inputs: &ParityInputs, level: &LevelSpec) {
    let (width, height) = (inputs.width, inputs.height);
    let grid = PassGrid::for_level(width, height, level);
    let from_camera = level.block == AREA_LEVEL.block;
    let guide_len = (width * height) as usize;
    let blocks = grid.blocks() as usize;
    let vector_len = if from_camera { 1 } else { 2 * blocks };
    let vectors = if from_camera {
        &buffers.unused
    } else {
        &buffers.vectors
    };
    let camera = if from_camera {
        &buffers.camera
    } else {
        &buffers.unused
    };
    let camera_len = if from_camera { inputs.models.len() } else { 1 };
    let units = level.block * level.block;

    unsafe {
        pass_residual_stats::launch_unchecked(
            client,
            CubeCount::new_2d(grid.blocks_x, grid.blocks_y),
            CubeDim::new_1d(units),
            bind(&buffers.centre, guide_len),
            bind(&buffers.neighbour, guide_len),
            bind(camera, camera_len),
            bind(vectors, vector_len),
            bind(&buffers.energies, blocks),
            bind(&buffers.rhos, blocks),
            bind(&buffers.gates, blocks),
            width,
            height,
            CAMERA_INDEX,
            level.block,
            level.step,
            from_camera,
        );
    }
}

/// Launches the scope then the finish on one cube of `units` units.
fn cubecl_finish(client: &Client, buffers: &CubeclStats, counts: (u32, u32), units: u32, quick: bool) {
    let (value_count, residual_count) = counts;
    let residual_len = residual_count as usize;
    let quantile = PassParams::default().guide_quantile;

    unsafe {
        pass_stats_scope::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(units),
            bind(&buffers.energies, residual_len),
            bind(&buffers.gates, residual_len),
            residual_count,
            units,
        );
        pass_stats_finish::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(units),
            bind(&buffers.block_values, value_count as usize),
            value_count,
            bind(&buffers.energies, residual_len),
            bind(&buffers.rhos, residual_len),
            bind(&buffers.gates, residual_len),
            residual_count,
            quantile,
            bind(&buffers.stats, PAIR_STATS_WORDS as usize),
            units,
            quick,
        );
    }
}

fn read_measure(client: &Client, buffers: &CubeclStats, blocks: usize) -> MeasureOutputs {
    let energies = read_cubecl(client, buffers.energies.clone());
    let rhos = read_cubecl(client, buffers.rhos.clone());
    let gates = read_cubecl(client, buffers.gates.clone());

    MeasureOutputs {
        energies: energies[..blocks].to_vec(),
        rhos: rhos[..blocks].to_vec(),
        gates: gates[..blocks].to_vec(),
        stats: read_cubecl(client, buffers.stats.clone()),
    }
}

/// The quick estimate then the level-3 measurement on CubeCL, the scope and finish on `units` units.
fn cubecl_stats(client: &Client, inputs: &ParityInputs, units: u32) -> StatsOutputs {
    let (width, height) = (inputs.width, inputs.height);
    let blocks = GridBlocks::of(width, height);
    let word = size_of::<f32>();
    let sentinels = vec![SENTINEL; PAIR_STATS_WORDS as usize];
    let vector_bytes = i32::as_bytes(&inputs.vectors);
    let buffers = CubeclStats {
        centre: upload(client, &inputs.centre),
        neighbour: upload(client, &inputs.neighbour),
        camera: upload(client, &inputs.models),
        vectors: client.create_from_slice(vector_bytes),
        unused: client.empty(word),
        block_values: client.empty(blocks.quick * word),
        energies: client.empty(blocks.residual() * word),
        rhos: client.empty(blocks.residual() * word),
        gates: client.empty(blocks.residual() * word),
        stats: upload(client, &sentinels),
    };

    let quick_grid = PassGrid::for_level(width, height, &QUICK_LEVEL);
    let guide_len = (width * height) as usize;
    let camera_len = ((CAMERA_INDEX + 1) * AFFINE_WORDS) as usize;

    unsafe {
        pass_quick_search::launch_unchecked(
            client,
            CubeCount::new_2d(quick_grid.blocks_x, quick_grid.blocks_y),
            CubeDim::new_1d(SEARCH_UNITS),
            bind(&buffers.centre, guide_len),
            bind(&buffers.neighbour, guide_len),
            bind(&buffers.camera, camera_len),
            bind(&buffers.block_values, blocks.quick),
            width,
            height,
            CAMERA_INDEX,
            QUICK_LEVEL.block,
            QUICK_LEVEL.radius,
        );
    }

    cubecl_residuals(client, &buffers, inputs, &AREA_LEVEL);
    let quick_counts = (blocks.quick as u32, blocks.area as u32);
    cubecl_finish(client, &buffers, quick_counts, units, true);
    let block_values = read_cubecl(client, buffers.block_values.clone());
    let quick = read_measure(client, &buffers, blocks.area);

    cubecl_residuals(client, &buffers, inputs, &LEVEL3);
    let level3_counts = (1, blocks.level3 as u32);
    cubecl_finish(client, &buffers, level3_counts, units, false);
    let level3 = read_measure(client, &buffers, blocks.level3);

    StatsOutputs {
        block_values: block_values[..blocks.quick].to_vec(),
        quick,
        level3,
    }
}

fn read_scratch(
    client: &GpuClient,
    scratch: &GpuStatsScratch,
    stats: &GpuBuffer,
    blocks: usize,
) -> MeasureOutputs {
    let energies: Vec<f32> = client.read(&scratch.energies).expect("read the energies");
    let rhos: Vec<f32> = client.read(&scratch.rhos).expect("read the rhos");
    let gates: Vec<f32> = client.read(&scratch.gates).expect("read the gates");

    MeasureOutputs {
        energies: energies[..blocks].to_vec(),
        rhos: rhos[..blocks].to_vec(),
        gates: gates[..blocks].to_vec(),
        stats: client.read(stats).expect("read the stats"),
    }
}

/// The quick estimate then the level-3 measurement on rust-gpu, the scope and finish on `threads`
/// threads.
fn rust_gpu_stats(client: &GpuClient, inputs: &ParityInputs, threads: u32) -> StatsOutputs {
    let (width, height) = (inputs.width, inputs.height);
    let blocks = GridBlocks::of(width, height);
    let sentinels = vec![SENTINEL; PAIR_STATS_WORDS as usize];
    let centre = client.upload_read_only(&inputs.centre).unwrap();
    let neighbour = client.upload_read_only(&inputs.neighbour).unwrap();
    let camera = client.upload_read_only(&inputs.models).unwrap();
    let vectors = client.upload_read_only(&inputs.vectors).unwrap();
    let stats = client.upload(&sentinels).unwrap();
    let scratch = GpuStatsScratch::new(client, width, height, threads).expect("build the scratch");

    let quick_inputs = GpuQuickInputs {
        centre: &centre,
        neighbour: &neighbour,
        camera: &camera,
        camera_index: CAMERA_INDEX,
        width,
        height,
        quantile: PassParams::default().guide_quantile,
    };
    let queued = run_quick_noise(client, &quick_inputs, &scratch, stats.whole());
    queued.expect("the quick estimate queues");
    let block_values: Vec<f32> = client.read(&scratch.block_values).expect("read the values");
    let quick = read_scratch(client, &scratch, &stats, blocks.area);

    let level3_inputs = GpuLevel3Inputs {
        vectors: &vectors,
        centre: &centre,
        neighbour: &neighbour,
        width,
        height,
    };
    let queued = run_level3_stats(client, &level3_inputs, &scratch, stats.whole());
    queued.expect("the level-3 measurement queues");
    let level3 = read_scratch(client, &scratch, &stats, blocks.level3);

    StatsOutputs {
        block_values: block_values[..blocks.quick].to_vec(),
        quick,
        level3,
    }
}

fn assert_measures_match(client: &GpuClient, label: &str, expected: &MeasureOutputs, got: &MeasureOutputs) {
    let api = client.api();
    let energies_label = format!("{label} energies");
    let rhos_label = format!("{label} rhos");
    let gates_label = format!("{label} gates");
    assert_sum_parity(api, &energies_label, &expected.energies, &got.energies);
    assert_sum_parity(api, &rhos_label, &expected.rhos, &got.rhos);
    assert_sum_parity(api, &gates_label, &expected.gates, &got.gates);
}

#[test]
fn quick_search_and_residuals_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in parity_sizes() {
        let inputs = parity_inputs(width, height);

        let expected = cubecl_stats(&cubecl, &inputs, TWIN_THREADS);
        let got = rust_gpu_stats(&gpu, &inputs, TWIN_THREADS);

        let api = gpu.api();
        let values_label = format!("{width}x{height} quick block values");
        assert_sum_parity(api, &values_label, &expected.block_values, &got.block_values);

        let area_label = format!("{width}x{height} area");
        assert_measures_match(&gpu, &area_label, &expected.quick, &got.quick);

        let level3_label = format!("{width}x{height} level 3");
        assert_measures_match(&gpu, &level3_label, &expected.level3, &got.level3);
    }
}

#[test]
fn stats_entries_match_at_256_and_1024_units() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in parity_sizes() {
        let inputs = parity_inputs(width, height);

        for threads in STATS_THREADS {
            let expected = cubecl_stats(&cubecl, &inputs, threads);
            let got = rust_gpu_stats(&gpu, &inputs, threads);

            let api = gpu.api();
            let label = format!("{width}x{height} on {threads} units");
            let fields = PAIR_STATS_WORDS as u32;
            let (quick, level3) = (&expected.quick, &expected.level3);

            let quick_label = format!("{label} quick stats");
            assert_field_parity(api, &quick_label, &quick.stats, &got.quick.stats, fields);

            let level3_label = format!("{label} level-3 stats");
            assert_field_parity(api, &level3_label, &level3.stats, &got.level3.stats, fields);

            let quick_gates_label = format!("{label} quick scoped gates");
            assert_sum_parity(api, &quick_gates_label, &quick.gates, &got.quick.gates);

            let level3_gates_label = format!("{label} level-3 scoped gates");
            assert_sum_parity(api, &level3_gates_label, &level3.gates, &got.level3.gates);
        }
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
