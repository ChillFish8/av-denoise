#![cfg(any(feature = "vulkan", feature = "metal"))]

use cubecl::prelude::*;

use super::cases::{
    FRAME_HIST_LEN,
    LEFT_LUMA,
    MEASURED_SLOTS,
    MeasureOutput,
    MeasureRunner,
    PLAIN,
    ReduceCase,
    ReduceRunner,
    SIGMA,
    SaveCase,
    SaveRunner,
    SavedVectors,
    Scene,
    Shape,
    flat_scene,
    lowered,
    moving_scene,
    on_channel,
    scene_with,
    static_scene,
    two_level_chroma_scene,
    with_luma_means,
};
use super::mirror::{MirrorFrame, mirror_measure};
use crate::nl4d::grain::consts::{
    AUTOCOV_LEN,
    GROUPED_AUTOCOV_LEN,
    HIST_LEN,
    PARTIAL_LEN,
    REDUCE_THREADS,
    STD_BUCKETS,
    STRENGTH_GROUPS,
};
use crate::nl4d::grain::fit::{bucket_edges, bucket_of, hist_median};
use crate::nl4d::kernels::{grain_measure, grain_reduce_partials, grain_save_vectors};
use crate::noise::TEMPORAL_NOISE_BLOCK;

const THREADS: u32 = 16;
/// A frame with partial cells at the right and bottom, and 16-pixel motion blocks.
const RAGGED: Shape = Shape {
    width: 100,
    height: 70,
    step: 16,
};
/// A ragged frame of nine whole cell rows and a partial one.
const RAGGED_CHROMA: Shape = Shape {
    width: 100,
    height: 8 * 9 + 4,
    step: 16,
};
/// A flat level below the luma band.
const DARK_LEVEL: f32 = 10.0 / 255.0;
/// The colour block luma of a ragged grid's last block row, alone in brightness bin 14.
const BOTTOM_LUMA: f32 = 232.0;
const FLICKER: f32 = 2.0 / 255.0;
/// The lane of lag `(0, 3)` in a record.
const LAG_RIGHT_3: usize = 3;

fn make_client() -> Client {
    crate::tests::compilation_cache::install_test_compilation_cache();
    crate::testing::test_client()
}

pub(crate) fn save_on_cubecl(case: &SaveCase) -> SavedVectors {
    let client = make_client();
    let blocks = case.blocks;
    let saved_mv_zeros = vec![0i32; case.saved_mv_len()];
    let saved_conf_zeros = vec![0.0f32; case.saved_conf_len()];

    let mv_bytes = i32::as_bytes(&case.mv);
    let conf_bytes = f32::as_bytes(&case.conf);
    let saved_mv_zero_bytes = i32::as_bytes(&saved_mv_zeros);
    let saved_conf_zero_bytes = f32::as_bytes(&saved_conf_zeros);
    let mv = client.create_from_slice(mv_bytes);
    let conf = client.create_from_slice(conf_bytes);
    let saved_mv = client.create_from_slice(saved_mv_zero_bytes);
    let saved_conf = client.create_from_slice(saved_conf_zero_bytes);

    let grid = CubeCount::new_1d(1);
    let dim = CubeDim::new_1d(THREADS);

    unsafe {
        grain_save_vectors::launch_unchecked(
            &client,
            grid,
            dim,
            BufferArg::from_raw_parts(mv, case.mv.len()),
            BufferArg::from_raw_parts(conf, case.conf.len()),
            BufferArg::from_raw_parts(saved_mv.clone(), case.saved_mv_len()),
            BufferArg::from_raw_parts(saved_conf.clone(), case.saved_conf_len()),
            case.neighbour * blocks * 2,
            case.neighbour * blocks,
            case.entry,
            blocks,
            THREADS,
        );
    }

    let saved_mv_bytes = client.read_one(saved_mv).expect("readback");
    let saved_conf_bytes = client.read_one(saved_conf).expect("readback");
    let saved_mv = i32::from_bytes(&saved_mv_bytes).to_vec();
    let saved_conf = f32::from_bytes(&saved_conf_bytes).to_vec();

    SavedVectors { saved_mv, saved_conf }
}

#[test]
fn save_vectors_copies_one_neighbour_into_its_entry() {
    check_save_vectors_copies_one_neighbour_into_its_entry(save_on_cubecl);
}

pub(crate) fn check_save_vectors_copies_one_neighbour_into_its_entry(run: SaveRunner) {
    let case = SaveCase::counting(37);
    let blocks = case.blocks;
    let neighbour = case.neighbour;
    let entry = case.entry;

    let SavedVectors { saved_mv, saved_conf } = run(&case);

    let mv_start = (neighbour * blocks * 2) as usize;
    let mv_end = mv_start + (blocks * 2) as usize;
    let saved_start = (entry * blocks * 2) as usize;
    let saved_end = saved_start + (blocks * 2) as usize;
    assert_eq!(&saved_mv[saved_start..saved_end], &case.mv[mv_start..mv_end]);
    assert!(saved_mv[..saved_start].iter().all(|&value| value == 0));
    assert!(saved_mv[saved_end..].iter().all(|&value| value == 0));

    let conf_start = (neighbour * blocks) as usize;
    let saved_conf_start = (entry * blocks) as usize;
    let saved_conf_end = saved_conf_start + blocks as usize;
    let expected = &case.conf[conf_start..conf_start + blocks as usize];
    assert_eq!(&saved_conf[saved_conf_start..saved_conf_end], expected);
}

/// The median of a histogram's counts over every luma bin.
fn merged_median(hist: &[u32]) -> f64 {
    let mut merged = vec![0u32; STD_BUCKETS];
    for (index, &count) in hist.iter().enumerate() {
        merged[index % STD_BUCKETS] += count;
    }

    let edges = bucket_edges();
    hist_median(&merged, &edges).expect("accepted blocks")
}

fn source_median(hist: &[u32]) -> f64 {
    merged_median(&hist[..HIST_LEN])
}

fn source_total(hist: &[u32]) -> u32 {
    hist[..HIST_LEN].iter().sum()
}

fn frame_total(hist: &[u32]) -> u32 {
    hist[HIST_LEN..].iter().sum()
}

/// The one-frame count of each luma bin.
fn frame_bin_totals(hist: &[u32]) -> Vec<u32> {
    let (bins, _) = hist[HIST_LEN..].as_chunks::<STD_BUCKETS>();

    bins.iter().map(|bin| bin.iter().sum()).collect()
}

/// Measures `scene` on CubeCL into the last of [MEASURED_SLOTS] histogram slots.
pub(crate) fn measure_on_cubecl(scene: &Scene, has_source: bool) -> MeasureOutput {
    let client = make_client();
    let shape = scene.shape;
    let samples = shape.pixels() * scene.channels as usize;
    let blocks = shape.blocks();
    let cells = shape.cells();
    let ring = scene.ring();
    let saved_mv = scene.saved_mv();

    let placeholder = vec![0.0f32];
    let held_means = scene.luma_means.as_ref();
    let luma_means = held_means.unwrap_or(&placeholder);
    let has_luma_means = held_means.is_some();
    let edges = bucket_edges();
    let hist_zeros = vec![0i32; MEASURED_SLOTS * FRAME_HIST_LEN];

    let ring_bytes = f32::as_bytes(&ring);
    let out_t_bytes = f32::as_bytes(&scene.out_t);
    let saved_mv_bytes = i32::as_bytes(&saved_mv);
    let saved_conf_bytes = f32::as_bytes(&scene.source_conf);
    let edges_bytes = f32::as_bytes(&edges);
    let means_bytes = f32::as_bytes(luma_means);
    let hist_zero_bytes = i32::as_bytes(&hist_zeros);
    let input = client.create_from_slice(ring_bytes);
    let out_t = client.create_from_slice(out_t_bytes);
    let saved_mv = client.create_from_slice(saved_mv_bytes);
    let saved_conf = client.create_from_slice(saved_conf_bytes);
    let edges_buf = client.create_from_slice(edges_bytes);
    let means = client.create_from_slice(means_bytes);
    let hist = client.create_from_slice(hist_zero_bytes);
    let partials = client.empty(cells.max(1) * PARTIAL_LEN * size_of::<f32>());

    let grid = CubeCount::new_2d(shape.width / 8, shape.height / 8);
    let dim = CubeDim::new_2d(8, 8);
    let blocks_x = shape.blocks_x();
    let blocks_y = shape.blocks_y();

    unsafe {
        grain_measure::launch_unchecked(
            &client,
            grid,
            dim,
            scene.channels as usize,
            BufferArg::from_raw_parts(input, 2 * samples),
            BufferArg::from_raw_parts(out_t, samples),
            BufferArg::from_raw_parts(saved_mv, 2 * blocks),
            BufferArg::from_raw_parts(saved_conf, blocks),
            BufferArg::from_raw_parts(edges_buf, edges.len()),
            BufferArg::from_raw_parts(means, luma_means.len()),
            BufferArg::from_raw_parts(hist.clone(), MEASURED_SLOTS * FRAME_HIST_LEN),
            BufferArg::from_raw_parts(partials.clone(), cells * PARTIAL_LEN),
            0u32,
            1u32,
            0u32,
            has_source as u32,
            has_luma_means as u32,
            FRAME_HIST_LEN as u32,
            shape.width,
            shape.height,
            scene.channels,
            blocks_x,
            blocks_y,
            shape.step,
            scene.channel,
            scene.luma_band,
            scene.means_blocks_x,
        );
    }

    let hist_bytes = client.read_one(hist).expect("readback");
    let partial_bytes = client.read_one(partials).expect("readback");
    let hist = i32::from_bytes(&hist_bytes).to_vec();
    let mut partials = f32::from_bytes(&partial_bytes).to_vec();
    partials.truncate(cells * PARTIAL_LEN);

    MeasureOutput { hist, partials }
}

/// The measured frame's histograms and every strength group's record summed from the partials.
///
/// The frame slot before the measured one must stay empty.
pub(crate) fn summarise(output: MeasureOutput) -> (Vec<u32>, Vec<f64>) {
    let (earlier_slot, measured_slot) = output.hist.split_at(FRAME_HIST_LEN);
    let hist: Vec<u32> = measured_slot[..FRAME_HIST_LEN]
        .iter()
        .map(|&count| count as u32)
        .collect();

    assert!(earlier_slot.iter().all(|&count| count == 0));

    let mut autocov = vec![0.0f64; GROUPED_AUTOCOV_LEN];
    let (cell_partials, _) = output.partials.as_chunks::<PARTIAL_LEN>();
    for partial in cell_partials {
        let group = partial[AUTOCOV_LEN] as usize;
        for lane in 0..AUTOCOV_LEN {
            autocov[group * AUTOCOV_LEN + lane] += partial[lane] as f64;
        }
    }

    (hist, autocov)
}

fn run_measure(scene: &Scene, has_source: bool) -> (Vec<u32>, Vec<f64>) {
    let output = measure_on_cubecl(scene, has_source);

    summarise(output)
}

/// The mirror's view of `scene`.
pub(super) fn mirror_frame(scene: &Scene, has_source: bool) -> MirrorFrame<'_> {
    let shape = scene.shape;

    MirrorFrame {
        width: shape.width,
        height: shape.height,
        channels: scene.channels,
        channel: scene.channel,
        luma_band: scene.luma_band,
        source_t: &scene.source_t,
        source_next: &scene.source_next,
        out_t: &scene.out_t,
        source_mv: &scene.source_mv,
        source_conf: &scene.source_conf,
        luma_means: scene.luma_means.as_deref(),
        means_blocks_x: scene.means_blocks_x,
        blocks_x: shape.blocks_x(),
        blocks_y: shape.blocks_y(),
        step: shape.step,
        has_source,
    }
}

fn mirror_of(scene: &Scene, has_source: bool) -> (Vec<u32>, Vec<f64>) {
    let edges = bucket_edges();
    let frame = mirror_frame(scene, has_source);
    let record = mirror_measure(&frame, &edges);

    (record.hist, record.autocov)
}

fn assert_autocov_close(gpu: &[f64], host: &[f64]) {
    for lane in 0..GROUPED_AUTOCOV_LEN {
        let tolerance = 1e-4 * host[lane].abs().max(1e-6);
        let difference = (gpu[lane] - host[lane]).abs();
        assert!(
            difference <= tolerance,
            "lane {lane}: {} vs {}",
            gpu[lane],
            host[lane]
        );
    }
}

fn assert_matches_mirror(run: MeasureRunner, scene: &Scene) -> Vec<u32> {
    let (gpu_hist, gpu_autocov) = run(scene, true);
    let (host_hist, host_autocov) = mirror_of(scene, true);

    let pixels = pixels_of(&gpu_autocov);

    assert_eq!(gpu_hist, host_hist);
    assert_autocov_close(&gpu_autocov, &host_autocov);
    assert!(pixels > 0.0);

    gpu_hist
}

/// The pixel count summed over every strength group.
fn pixels_of(autocov: &[f64]) -> f64 {
    let (records, _) = autocov.as_chunks::<AUTOCOV_LEN>();
    records.iter().map(|record| record[AUTOCOV_LEN - 1]).sum()
}

/// `R(0, 3) / R(0, 0)` with both lags summed over every strength group.
fn lag_3_ratio(autocov: &[f64]) -> f64 {
    let mut zero_lag = 0.0;
    let mut lag_3 = 0.0;
    let (records, _) = autocov.as_chunks::<AUTOCOV_LEN>();
    for record in records {
        zero_lag += record[0];
        lag_3 += record[LAG_RIGHT_3];
    }

    assert!(zero_lag > 0.0);

    lag_3 / zero_lag
}

/// Brightens every pixel of source frame `t + 1` by [FLICKER].
fn with_flicker(mut scene: Scene) -> Scene {
    for sample in &mut scene.source_next {
        *sample += FLICKER;
    }

    scene
}

/// Sets every pixel of source frame `t` in the given row of cells to `value`.
fn fill_cell_row(scene: &mut Scene, cell_y: u32, value: f32) {
    let width = scene.shape.width as usize;
    let start = cell_y as usize * 8 * width;

    for sample in &mut scene.source_t[start..start + 8 * width] {
        *sample = value;
    }
}

#[test]
fn measure_matches_the_mirror_on_flat_grain() {
    check_measure_matches_the_mirror_on_flat_grain(run_measure);
}

pub(crate) fn check_measure_matches_the_mirror_on_flat_grain(run: MeasureRunner) {
    let scene = flat_scene((0, 0), &[]);
    let hist = assert_matches_mirror(run, &scene);
    let source = source_total(&hist);

    assert!(source > 0);
}

#[test]
fn frame_hist_matches_the_mirror_on_flat_grain() {
    check_frame_hist_matches_the_mirror_on_flat_grain(run_measure);
}

pub(crate) fn check_frame_hist_matches_the_mirror_on_flat_grain(run: MeasureRunner) {
    let scene = moving_scene(PLAIN);
    let hist = assert_matches_mirror(run, &scene);
    let source = source_total(&hist);
    let frame = frame_total(&hist);

    assert!(source > 0);
    assert!(frame > 0);
}

#[test]
fn measure_matches_the_mirror_on_a_ragged_frame() {
    check_measure_matches_the_mirror_on_a_ragged_frame(run_measure);
}

pub(crate) fn check_measure_matches_the_mirror_on_a_ragged_frame(run: MeasureRunner) {
    let scene = moving_scene(RAGGED);
    let hist = assert_matches_mirror(run, &scene);
    let source = source_total(&hist);
    let frame = frame_total(&hist);

    assert!(source > 0);
    assert!(frame > 0);
}

#[test]
fn static_grain_fills_the_frame_hist_in_one_frame() {
    check_static_grain_fills_the_frame_hist_in_one_frame(run_measure);
}

pub(crate) fn check_static_grain_fills_the_frame_hist_in_one_frame(run: MeasureRunner) {
    let scene = static_scene();
    let edges = bucket_edges();
    let (gpu_hist, _) = run(&scene, true);
    let (host_hist, _) = mirror_of(&scene, true);
    let source = source_total(&gpu_hist);
    let frame_median = merged_median(&gpu_hist[HIST_LEN..]);
    let median_bucket = bucket_of(frame_median as f32, &edges);
    let sigma_bucket = bucket_of(SIGMA, &edges);

    assert_eq!(gpu_hist, host_hist);
    assert!(source <= 1, "{source} source cells");
    assert!(
        median_bucket.abs_diff(sigma_bucket) <= 1,
        "median {frame_median} vs sigma {SIGMA}"
    );
}

#[test]
fn a_one_frame_cell_needs_no_motion_confidence() {
    check_a_one_frame_cell_needs_no_motion_confidence(run_measure);
}

pub(crate) fn check_a_one_frame_cell_needs_no_motion_confidence(run: MeasureRunner) {
    let mut scene = flat_scene((0, 0), &[]);
    scene.source_conf.fill(0.0);
    let (gpu_hist, _) = run(&scene, true);
    let (host_hist, _) = mirror_of(&scene, true);
    let source = source_total(&gpu_hist);
    let frame = frame_total(&gpu_hist);

    assert_eq!(gpu_hist, host_hist);
    assert_eq!(source, 0);
    assert_eq!(frame as usize, PLAIN.cells());
}

/// A flat scene whose source frame `t` takes `pattern(x, y)` at every pixel.
fn patterned_scene(pattern: impl Fn(u32, u32) -> f32) -> Scene {
    let mut scene = flat_scene((0, 0), &[]);
    let width = PLAIN.width;

    for y in 0..PLAIN.height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            scene.source_t[index] = pattern(x, y);
        }
    }

    scene
}

/// Moves a patterned scene onto channel 1, binned by a colour grid of [LEFT_LUMA] blocks.
fn chroma_of(scene: Scene) -> Scene {
    let chroma = on_channel(scene, 1, false);
    with_luma_means(chroma, true, |_, _| LEFT_LUMA)
}

/// The geometric middle of std bucket `bucket`, clear of both its edges.
fn bucket_middle(bucket: usize) -> f32 {
    let edges = bucket_edges();
    let product = edges[bucket] * edges[bucket + 1];
    product.sqrt()
}

/// Checks every one-frame cell of the frame landed in std bucket `bucket`.
fn assert_frame_cells_in_bucket(hist: &[u32], bucket: usize) {
    let (bins, _) = hist[HIST_LEN..].as_chunks::<STD_BUCKETS>();
    let in_bucket: u32 = bins.iter().map(|bin| bin[bucket]).sum();
    let frame = frame_total(hist);

    assert_eq!(frame as usize, PLAIN.cells());
    assert_eq!(in_bucket, frame, "{bins:?}");
}

#[test]
fn one_frame_hist_counts_a_constant_cell_in_bucket_0() {
    check_one_frame_hist_counts_a_constant_cell_in_bucket_0(run_measure);
}

pub(crate) fn check_one_frame_hist_counts_a_constant_cell_in_bucket_0(run: MeasureRunner) {
    let luma = patterned_scene(|_, _| 0.5);
    let constant = patterned_scene(|_, _| 0.5);
    let chroma = chroma_of(constant);

    let luma_hist = assert_matches_mirror(run, &luma);
    let chroma_hist = assert_matches_mirror(run, &chroma);

    assert_frame_cells_in_bucket(&luma_hist, 0);
    assert_frame_cells_in_bucket(&chroma_hist, 0);
}

#[test]
fn one_frame_hist_bins_the_high_pass_of_a_checkerboard() {
    check_one_frame_hist_bins_the_high_pass_of_a_checkerboard(run_measure);
}

pub(crate) fn check_one_frame_hist_bins_the_high_pass_of_a_checkerboard(run: MeasureRunner) {
    let bucket = 40;
    let amplitude = bucket_middle(bucket) / std::f32::consts::SQRT_2;
    let checkerboard = |x: u32, y: u32| {
        let sign = if (x + y).is_multiple_of(2) { 1.0 } else { -1.0 };
        0.5 + sign * amplitude
    };
    let luma = patterned_scene(checkerboard);
    let pattern = patterned_scene(checkerboard);
    let chroma = chroma_of(pattern);

    let luma_hist = assert_matches_mirror(run, &luma);
    let chroma_hist = assert_matches_mirror(run, &chroma);

    assert_frame_cells_in_bucket(&luma_hist, bucket);
    assert_frame_cells_in_bucket(&chroma_hist, bucket);
}

#[test]
fn one_frame_hist_bins_a_ramp_by_its_slope() {
    check_one_frame_hist_bins_a_ramp_by_its_slope(run_measure);
}

pub(crate) fn check_one_frame_hist_bins_a_ramp_by_its_slope(run: MeasureRunner) {
    let bucket = 40;
    let slope = 2.0 * bucket_middle(bucket);
    let ramp = |x: u32, _| 0.5 + slope * ((x % 8) as f32 - 3.5);
    let scene = patterned_scene(ramp);
    let hist = assert_matches_mirror(run, &scene);

    assert_frame_cells_in_bucket(&hist, bucket);
}

#[test]
fn chroma_frame_hist_bins_by_the_luma_means() {
    check_chroma_frame_hist_bins_by_the_luma_means(run_measure);
}

pub(crate) fn check_chroma_frame_hist_bins_by_the_luma_means(run: MeasureRunner) {
    let scene = two_level_chroma_scene(true);
    let (gpu_hist, _) = run(&scene, true);
    let (host_hist, _) = mirror_of(&scene, true);
    let bins = frame_bin_totals(&gpu_hist);
    let elsewhere: u32 = bins
        .iter()
        .enumerate()
        .filter(|&(bin, _)| bin != 2 && bin != 12)
        .map(|(_, &count)| count)
        .sum();

    assert_eq!(gpu_hist, host_hist);
    assert!(bins[2] > 0);
    assert!(bins[12] > 0);
    assert_eq!(elsewhere, 0);
}

#[test]
fn chroma_frame_hist_is_empty_without_luma_means() {
    check_chroma_frame_hist_is_empty_without_luma_means(run_measure);
}

pub(crate) fn check_chroma_frame_hist_is_empty_without_luma_means(run: MeasureRunner) {
    let held = two_level_chroma_scene(true);
    let missing = two_level_chroma_scene(false);
    let (held_hist, held_autocov) = run(&held, true);
    let (missing_hist, missing_autocov) = run(&missing, true);
    let (host_hist, _) = mirror_of(&missing, true);
    let held_frame = frame_total(&held_hist);
    let missing_frame = frame_total(&missing_hist);

    assert_eq!(missing_hist, host_hist);
    assert_eq!(missing_frame, 0);
    assert!(held_frame > 0);
    assert_eq!(missing_hist[..HIST_LEN], held_hist[..HIST_LEN]);
    assert_autocov_close(&missing_autocov, &held_autocov);
}

#[test]
fn chroma_frame_hist_matches_the_mirror_on_a_ragged_frame() {
    check_chroma_frame_hist_matches_the_mirror_on_a_ragged_frame(run_measure);
}

pub(crate) fn check_chroma_frame_hist_matches_the_mirror_on_a_ragged_frame(run: MeasureRunner) {
    let moving = moving_scene(RAGGED_CHROMA);
    let chroma = on_channel(moving, 1, false);
    let bottom_row = RAGGED_CHROMA.height.div_ceil(TEMPORAL_NOISE_BLOCK) - 1;
    let scene = with_luma_means(chroma, true, |block_x, block_y| {
        if block_y == bottom_row {
            return BOTTOM_LUMA;
        }

        24.0 + 20.0 * block_x as f32
    });
    let hist = assert_matches_mirror(run, &scene);
    let bins = frame_bin_totals(&hist);
    let source = source_total(&hist);

    assert_eq!(scene.means_blocks_x, 7);
    assert_eq!(bottom_row, 4);
    assert!(source > 0);
    assert!(bins[14] > 0, "{bins:?}");
}

#[test]
fn chroma_measure_matches_the_mirror_on_flat_grain() {
    check_chroma_measure_matches_the_mirror_on_flat_grain(run_measure);
}

pub(crate) fn check_chroma_measure_matches_the_mirror_on_flat_grain(run: MeasureRunner) {
    let flat = flat_scene((0, 0), &[]);
    let scene = on_channel(flat, 1, false);
    let hist = assert_matches_mirror(run, &scene);
    let source = source_total(&hist);

    assert!(source > 0);
}

#[test]
fn chroma_measure_ignores_the_luma_band() {
    check_chroma_measure_ignores_the_luma_band(run_measure);
}

pub(crate) fn check_chroma_measure_ignores_the_luma_band(run: MeasureRunner) {
    let flat = flat_scene((0, 0), &[]);
    let dark = lowered(flat, DARK_LEVEL);
    let unbanded = on_channel(dark, 1, false);
    let flat_again = flat_scene((0, 0), &[]);
    let dark_again = lowered(flat_again, DARK_LEVEL);
    let banded = on_channel(dark_again, 1, true);

    let unbanded_hist = assert_matches_mirror(run, &unbanded);
    let (banded_hist, banded_autocov) = run(&banded, true);
    let (host_hist, _) = mirror_of(&banded, true);
    let unbanded_source = source_total(&unbanded_hist);
    let banded_source = source_total(&banded_hist);

    assert!(unbanded_source > 0);
    assert_eq!(banded_hist, host_hist);
    assert_eq!(banded_source, 0);
    assert!(banded_autocov.iter().all(|&sum| sum == 0.0));
}

#[test]
fn luma_measure_reads_channel_zero_of_two() {
    check_luma_measure_reads_channel_zero_of_two(run_measure);
}

pub(crate) fn check_luma_measure_reads_channel_zero_of_two(run: MeasureRunner) {
    let single = moving_scene(PLAIN);
    let moving = moving_scene(PLAIN);
    let paired = on_channel(moving, 0, true);

    let (single_hist, single_autocov) = run(&single, true);
    let paired_hist = assert_matches_mirror(run, &paired);
    let (_, paired_autocov) = run(&paired, true);
    let source = source_total(&paired_hist);
    let frame = frame_total(&paired_hist);

    assert_eq!(paired_hist, single_hist);
    assert_autocov_close(&paired_autocov, &single_autocov);
    assert!(source > 0);
    assert!(frame > 0);
}

#[test]
fn flicker_leaves_the_record_unchanged() {
    check_flicker_leaves_the_record_unchanged(run_measure);
}

pub(crate) fn check_flicker_leaves_the_record_unchanged(run: MeasureRunner) {
    let steady = flat_scene((0, 0), &[]);
    let unflickered = flat_scene((0, 0), &[]);
    let flickered = with_flicker(unflickered);
    let (steady_hist, steady_autocov) = run(&steady, true);
    let (flicker_hist, flicker_autocov) = run(&flickered, true);
    let (host_hist, host_autocov) = mirror_of(&flickered, true);
    let steady_ratio = lag_3_ratio(&steady_autocov);
    let flicker_ratio = lag_3_ratio(&flicker_autocov);
    let steady_source = source_total(&steady_hist);

    assert_eq!(flicker_hist, host_hist);
    assert_autocov_close(&flicker_autocov, &host_autocov);
    assert!(steady_source > 0);
    assert_eq!(flicker_hist, steady_hist);
    assert!(
        (flicker_ratio - steady_ratio).abs() < 0.02,
        "{flicker_ratio} vs {steady_ratio}"
    );
    assert!(flicker_ratio < 0.1, "{flicker_ratio}");
}

#[test]
fn followed_motion_measures_the_same_grain_as_a_still_pair() {
    check_followed_motion_measures_the_same_grain_as_a_still_pair(run_measure);
}

pub(crate) fn check_followed_motion_measures_the_same_grain_as_a_still_pair(run: MeasureRunner) {
    let still = scene_with(PLAIN, (0, 0), true, &[]);
    let moved = scene_with(PLAIN, (3, -2), true, &[]);
    let mut ignored = scene_with(PLAIN, (3, -2), true, &[]);
    ignored.source_mv.fill((0, 0));

    let (still_hist, _) = run(&still, true);
    let (moved_hist, _) = run(&moved, true);
    let (ignored_hist, _) = run(&ignored, true);
    let still_median = source_median(&still_hist);
    let moved_median = source_median(&moved_hist);
    let ignored_median = source_median(&ignored_hist);

    assert!(
        (moved_median / still_median - 1.0).abs() < 0.05,
        "{moved_median} vs {still_median}"
    );
    assert!(
        ignored_median > 1.2 * still_median,
        "{ignored_median} vs {still_median}"
    );
}

#[test]
fn a_textured_cell_is_rejected() {
    check_a_textured_cell_is_rejected(run_measure);
}

pub(crate) fn check_a_textured_cell_is_rejected(run: MeasureRunner) {
    let plain = flat_scene((0, 0), &[]);
    let textured = flat_scene((0, 0), &[(3, 3)]);
    let (plain_hist, _) = run(&plain, true);
    let (textured_hist, _) = run(&textured, true);
    let plain_source = source_total(&plain_hist);
    let textured_source = source_total(&textured_hist);

    assert_eq!(textured_source + 1, plain_source);
}

#[test]
fn a_cell_without_grain_is_rejected() {
    check_a_cell_without_grain_is_rejected(run_measure);
}

pub(crate) fn check_a_cell_without_grain_is_rejected(run: MeasureRunner) {
    let plain = flat_scene((0, 0), &[]);
    let mut empty = flat_scene((0, 0), &[]);
    let width = PLAIN.width;

    for y in 24..32 {
        for x in 24..32 {
            let index = (y * width + x) as usize;
            empty.source_next[index] = empty.source_t[index];
        }
    }

    let (plain_hist, _) = run(&plain, true);
    let (empty_hist, _) = run(&empty, true);
    let plain_source = source_total(&plain_hist);
    let empty_source = source_total(&empty_hist);

    assert_eq!(empty_source + 1, plain_source);
}

#[test]
fn a_low_confidence_cell_is_rejected() {
    check_a_low_confidence_cell_is_rejected(run_measure);
}

pub(crate) fn check_a_low_confidence_cell_is_rejected(run: MeasureRunner) {
    let mut scene = flat_scene((0, 0), &[]);
    let (before, _) = run(&scene, true);
    let block = PLAIN.block_at(3, 3);
    scene.source_conf[block] = 0.5;
    let (after, _) = run(&scene, true);
    let source_before = source_total(&before);
    let source_after = source_total(&after);

    assert_eq!(source_after + 1, source_before);
}

#[test]
fn missing_pairs_give_zero_counts() {
    check_missing_pairs_give_zero_counts(run_measure);
}

pub(crate) fn check_missing_pairs_give_zero_counts(run: MeasureRunner) {
    let scene = flat_scene((0, 0), &[]);
    let (hist, autocov) = run(&scene, false);

    assert!(hist.iter().all(|&count| count == 0));
    assert!(autocov.iter().all(|&sum| sum == 0.0));
}

#[test]
fn clipped_blocks_are_rejected() {
    check_clipped_blocks_are_rejected(run_measure);
}

pub(crate) fn check_clipped_blocks_are_rejected(run: MeasureRunner) {
    let plain = flat_scene((0, 0), &[]);
    let mut clipped = flat_scene((0, 0), &[]);
    fill_cell_row(&mut clipped, 0, 0.0);
    fill_cell_row(&mut clipped, 2, 1.0);

    let (plain_hist, _) = run(&plain, true);
    let (gpu_hist, _) = run(&clipped, true);
    let (host_hist, _) = mirror_of(&clipped, true);
    let interior_per_row = PLAIN.cells_x() - 2;
    let plain_source = source_total(&plain_hist);
    let clipped_source = source_total(&gpu_hist);

    assert_eq!(gpu_hist, host_hist);
    assert_eq!(clipped_source + 2 * interior_per_row, plain_source);
}

#[test]
fn ten_bit_and_eight_bit_give_the_same_record() {
    check_ten_bit_and_eight_bit_give_the_same_record(run_measure);
}

pub(crate) fn check_ten_bit_and_eight_bit_give_the_same_record(run: MeasureRunner) {
    let mut eight = flat_scene((0, 0), &[]);
    let mut ten = flat_scene((0, 0), &[]);
    let quantise_eight = |value: f32| (value * 255.0).round() / 255.0;
    let quantise_ten = |value: f32| (value * 1023.0).round() / 1023.0;

    for value in eight.source_t.iter_mut().chain(eight.source_next.iter_mut()) {
        *value = quantise_eight(*value);
    }

    for value in ten.source_t.iter_mut().chain(ten.source_next.iter_mut()) {
        *value = quantise_ten(*value);
    }

    let (eight_hist, eight_autocov) = run(&eight, true);
    let (ten_hist, ten_autocov) = run(&ten, true);
    let eight_source = source_total(&eight_hist);
    let ten_source = source_total(&ten_hist);

    assert!(eight_source > 0);
    assert_eq!(eight_source, ten_source);
    assert_within_one_bucket(&eight_hist[..HIST_LEN], &ten_hist[..HIST_LEN]);
    assert_groups_close(&eight_autocov, &ten_autocov, 0.05);
}

/// Checks every luma bin holds the same blocks, each moved by at most one std bucket.
fn assert_within_one_bucket(first: &[u32], second: &[u32]) {
    let (first_bins, _) = first.as_chunks::<STD_BUCKETS>();
    let (second_bins, _) = second.as_chunks::<STD_BUCKETS>();

    for (bin, (first_row, second_row)) in first_bins.iter().zip(second_bins).enumerate() {
        let first_cumulative = cumulative(first_row);
        let second_cumulative = cumulative(second_row);
        let first_total = first_cumulative[STD_BUCKETS - 1];
        let second_total = second_cumulative[STD_BUCKETS - 1];
        assert_eq!(first_total, second_total, "bin {bin}");

        for (bucket, &first_count) in first_cumulative.iter().enumerate() {
            let below = bucket.saturating_sub(1);
            let above = (bucket + 1).min(STD_BUCKETS - 1);
            let second_low = second_cumulative[below];
            let second_high = second_cumulative[above];
            assert!(
                (second_low..=second_high).contains(&first_count),
                "bin {bin} bucket {bucket}: {first_count} outside {second_low}..={second_high}"
            );
        }
    }
}

fn cumulative(row: &[u32]) -> Vec<u32> {
    row.iter()
        .scan(0u32, |total, &count| {
            *total += count;
            Some(*total)
        })
        .collect()
}

/// Checks the records hold the same pixels, with each group's per-pixel lags within `tolerance`.
///
/// Quantisation can move a block into a neighbouring std bucket, and so into the next group, so
/// each group is compared per pixel and the pixel total over every group.
fn assert_groups_close(first: &[f64], second: &[f64], tolerance: f64) {
    let first_totals = summed_record(first);
    let second_totals = summed_record(second);
    let (first_records, _) = first.as_chunks::<AUTOCOV_LEN>();
    let (second_records, _) = second.as_chunks::<AUTOCOV_LEN>();
    let pixels_lane = AUTOCOV_LEN - 1;

    assert!(first_totals[0] > 0.0);
    assert_eq!(first_totals[pixels_lane], second_totals[pixels_lane]);

    let groups = first_records.iter().zip(second_records).enumerate();
    for (group, (first_record, second_record)) in groups {
        let first_pixels = first_record[pixels_lane];
        let second_pixels = second_record[pixels_lane];
        if first_pixels == 0.0 || second_pixels == 0.0 {
            assert_eq!(first_pixels, second_pixels, "group {group}");
            continue;
        }

        let variance = first_record[0] / first_pixels;
        for lane in 0..pixels_lane {
            let first_lag = first_record[lane] / first_pixels;
            let second_lag = second_record[lane] / second_pixels;
            let difference = (first_lag - second_lag).abs();
            assert!(
                difference <= tolerance * variance,
                "group {group} lane {lane}: {first_lag} vs {second_lag}"
            );
        }
    }
}

/// Every strength group's record added into one.
fn summed_record(autocov: &[f64]) -> Vec<f64> {
    let mut summed = vec![0.0f64; AUTOCOV_LEN];
    let (records, _) = autocov.as_chunks::<AUTOCOV_LEN>();
    for record in records {
        for (total, &value) in summed.iter_mut().zip(record) {
            *total += value;
        }
    }

    summed
}

pub(crate) fn reduce_on_cubecl(case: &ReduceCase) -> Vec<f32> {
    let client = make_client();
    let partials_bytes = f32::as_bytes(&case.partials);
    let start_bytes = f32::as_bytes(&case.chunk_start);
    let partials = client.create_from_slice(partials_bytes);
    let chunk = client.create_from_slice(start_bytes);

    let grid = CubeCount::new_1d(AUTOCOV_LEN as u32);
    let dim = CubeDim::new_1d(REDUCE_THREADS);

    unsafe {
        grain_reduce_partials::launch_unchecked(
            &client,
            grid,
            dim,
            BufferArg::from_raw_parts(partials, case.partials.len()),
            BufferArg::from_raw_parts(chunk.clone(), case.chunk_start.len()),
            case.record_offset,
            case.cells,
        );
    }

    let bytes = client.read_one(chunk).expect("readback");
    f32::from_bytes(&bytes).to_vec()
}

#[test]
fn reduce_adds_every_cell_into_its_group() {
    check_reduce_adds_every_cell_into_its_group(reduce_on_cubecl);
}

pub(crate) fn check_reduce_adds_every_cell_into_its_group(run: ReduceRunner) {
    let groups_used = 13;
    let case = ReduceCase::spread(1000, groups_used);

    let chunk_values = run(&case);

    let (earlier_start, start) = case.chunk_start.split_at(GROUPED_AUTOCOV_LEN);
    let mut expected: Vec<f64> = start.iter().map(|&value| value as f64).collect();
    let (cell_partials, _) = case.partials.as_chunks::<PARTIAL_LEN>();
    for partial in cell_partials {
        let group = partial[AUTOCOV_LEN] as usize;
        for lane in 0..AUTOCOV_LEN {
            expected[group * AUTOCOV_LEN + lane] += partial[lane] as f64;
        }
    }

    let (earlier_slot, reduced) = chunk_values.split_at(GROUPED_AUTOCOV_LEN);

    assert_eq!(earlier_slot, earlier_start);
    for index in 0..GROUPED_AUTOCOV_LEN {
        let difference = (reduced[index] as f64 - expected[index]).abs();
        assert!(
            difference < 1e-2,
            "index {index}: {} vs {}",
            reduced[index],
            expected[index]
        );
    }

    let unused = (STRENGTH_GROUPS - groups_used) * AUTOCOV_LEN;
    let grew = reduced[unused..]
        .iter()
        .zip(&start[unused..])
        .all(|(&sum, &first)| sum > first);
    assert_eq!(&reduced[..unused], &start[..unused]);
    assert!(grew);
}
