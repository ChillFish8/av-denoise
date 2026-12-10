use super::{GRAIN_PARITY_SIZES, sizes_with_four_k};
use crate::gpu::parity::{assert_field_parity, assert_same_bits};
use crate::gpu::shader_index::GRAIN_SAVE_VECTORS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};
use crate::nl4d::gpu::grain::{
    GpuGrainFrame,
    GpuPassFields,
    GpuSavedVectors,
    GpuTableBuffers,
    GpuTablePlan,
    run_grain_measure_plan,
    run_grain_reduce_partials,
    run_grain_save_vectors,
};
use crate::nl4d::grain::GrainGeometry;
use crate::nl4d::grain::consts::{AUTOCOV_LEN, CELL, GROUPED_AUTOCOV_LEN, PARTIAL_LEN};
use crate::nl4d::grain::fit::bucket_edges;
use crate::nl4d::grain::tests::cases::{
    FRAME_HIST_LEN,
    MEASURED_SLOTS,
    MeasureOutput,
    ReduceCase,
    SaveCase,
    SavedVectors,
    Scene,
    Shape,
    flat_scene,
    moving_scene,
    on_channel,
    with_luma_means,
};
use crate::nl4d::grain::tests::kernels::{
    check_a_cell_without_grain_is_rejected,
    check_a_low_confidence_cell_is_rejected,
    check_a_one_frame_cell_needs_no_motion_confidence,
    check_a_textured_cell_is_rejected,
    check_chroma_frame_hist_bins_by_the_luma_means,
    check_chroma_frame_hist_is_empty_without_luma_means,
    check_chroma_frame_hist_matches_the_mirror_on_a_ragged_frame,
    check_chroma_measure_ignores_the_luma_band,
    check_chroma_measure_matches_the_mirror_on_flat_grain,
    check_clipped_blocks_are_rejected,
    check_flicker_leaves_the_record_unchanged,
    check_followed_motion_measures_the_same_grain_as_a_still_pair,
    check_frame_hist_matches_the_mirror_on_flat_grain,
    check_luma_measure_reads_channel_zero_of_two,
    check_measure_matches_the_mirror_on_a_ragged_frame,
    check_measure_matches_the_mirror_on_flat_grain,
    check_missing_pairs_give_zero_counts,
    check_one_frame_hist_bins_a_ramp_by_its_slope,
    check_one_frame_hist_bins_the_high_pass_of_a_checkerboard,
    check_one_frame_hist_counts_a_constant_cell_in_bucket_0,
    check_reduce_adds_every_cell_into_its_group,
    check_save_vectors_copies_one_neighbour_into_its_entry,
    check_static_grain_fills_the_frame_hist_in_one_frame,
    check_ten_bit_and_eight_bit_give_the_same_record,
    measure_on_cubecl,
    mirror_frame,
    reduce_on_cubecl,
    save_on_cubecl,
    summarise,
};
use crate::nl4d::grain::tests::mirror::{CellAt, NearEdge, mirror_counted_cells, mirror_near_edges};
use crate::testing::test_gpu_client;

/// The motion step of every parity scene.
const PARITY_STEP: u32 = 8;

/// Threads in one [GRAIN_SAVE_VECTORS] workgroup.
const SAVE_THREADS: u32 = GRAIN_SAVE_VECTORS.workgroup[0];

/// How close to a bucket edge, relative to the edge, a cell's std may sit and still land on
/// either side of it.
const EDGE_RELATIVE: f32 = 1.0e-6;

fn upload_read_only<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client
        .upload_read_only(values)
        .expect("upload a read-only buffer")
}

fn upload<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client.upload(values).expect("upload a buffer")
}

fn save_on_rust_gpu(case: &SaveCase) -> SavedVectors {
    let client = test_gpu_client();
    let geometry = GrainGeometry {
        width: CELL,
        height: CELL,
        channels: 1,
        blocks_x: case.blocks,
        blocks_y: 1,
        step: CELL,
        ring_frames: case.entries,
    };
    let mv_field = upload_read_only(&client, &case.mv);
    let confidence = upload_read_only(&client, &case.conf);
    let saved_mv_zeros = vec![0i32; case.saved_mv_len()];
    let saved_conf_zeros = vec![0.0f32; case.saved_conf_len()];
    let saved_mv = upload(&client, &saved_mv_zeros);
    let saved_conf = upload(&client, &saved_conf_zeros);
    let fields = GpuPassFields {
        mv_field: &mv_field,
        confidence: &confidence,
        mv_stride: case.blocks * 2,
        conf_stride: case.blocks,
        neighbours: case.neighbours,
    };
    let saved = GpuSavedVectors {
        saved_mv: &saved_mv,
        saved_conf: &saved_conf,
    };

    let queued = run_grain_save_vectors(&client, &geometry, &fields, &saved, case.entry, case.neighbour);
    queued.expect("the save queues");

    let saved_mv = client.read(&saved_mv).expect("read the saved vectors");
    let saved_conf = client.read(&saved_conf).expect("read the saved confidence");

    SavedVectors { saved_mv, saved_conf }
}

/// A measure and the chunk its partials add into.
struct MeasurePlanOutput {
    /// The histograms and every cell's partial.
    measure: MeasureOutput,
    /// The chunk after the partials' add.
    chunk: Vec<f32>,
}

/// Measures `scene` on rust-gpu into the last of [MEASURED_SLOTS] slots.
fn measure_plan_on_rust_gpu(scene: &Scene, has_source: bool) -> MeasurePlanOutput {
    let client = test_gpu_client();
    let shape = scene.shape;
    let geometry = GrainGeometry {
        width: shape.width,
        height: shape.height,
        channels: scene.channels,
        blocks_x: shape.blocks_x(),
        blocks_y: shape.blocks_y(),
        step: shape.step,
        ring_frames: 2,
    };
    let ring = scene.ring();

    // The scene saves vectors for slot 0 only. Slot 1's entry stays zeroed.
    let mut saved_mv_values = scene.saved_mv();
    let mut saved_conf_values = scene.source_conf.clone();
    saved_mv_values.resize(2 * saved_mv_values.len(), 0);
    saved_conf_values.resize(2 * saved_conf_values.len(), 0.0);

    let edges_values = bucket_edges();
    let hist_zeros = vec![0i32; MEASURED_SLOTS * FRAME_HIST_LEN];
    let cells = shape.cells();
    let partials_fill = vec![f32::NAN; cells.max(1) * PARTIAL_LEN];
    let autocov_zeros = vec![0.0f32; MEASURED_SLOTS * GROUPED_AUTOCOV_LEN];

    let input = upload_read_only(&client, &ring);
    let output = upload_read_only(&client, &scene.out_t);
    let saved_mv = upload_read_only(&client, &saved_mv_values);
    let saved_conf = upload_read_only(&client, &saved_conf_values);
    let edges = upload_read_only(&client, &edges_values);
    let held_means = scene.luma_means.as_ref();
    let luma_means = held_means.map(|means| upload_read_only(&client, means));
    let hist = upload(&client, &hist_zeros);
    let partials = upload(&client, &partials_fill);
    let autocov = upload(&client, &autocov_zeros);

    let frame = GpuGrainFrame {
        input: &input,
        output: &output,
        frame_slot: 0,
        next_or_own_slot: 1,
        has_source,
        luma_means: luma_means.as_ref(),
    };
    let plan = GpuTablePlan {
        channel: scene.channel,
        luma_band: scene.luma_band,
        means_blocks_x: scene.means_blocks_x,
    };
    let buffers = GpuTableBuffers {
        saved: GpuSavedVectors {
            saved_mv: &saved_mv,
            saved_conf: &saved_conf,
        },
        edges: &edges,
        partials: &partials,
        hist: &hist,
        autocov: &autocov,
    };

    let frame_plane = MEASURED_SLOTS as u32 - 1;
    let queued = run_grain_measure_plan(&client, &geometry, &frame, &plan, &buffers, frame_plane);
    queued.expect("the measure queues");

    let hist = client.read(&hist).expect("read the histograms");
    let mut partials: Vec<f32> = client.read(&partials).expect("read the partials");
    partials.truncate(cells * PARTIAL_LEN);
    let chunk = client.read(&autocov).expect("read the chunk");

    let measure = MeasureOutput { hist, partials };
    MeasurePlanOutput { measure, chunk }
}

fn measure_on_rust_gpu(scene: &Scene, has_source: bool) -> MeasureOutput {
    let output = measure_plan_on_rust_gpu(scene, has_source);

    output.measure
}

fn run_measure_on_rust_gpu(scene: &Scene, has_source: bool) -> (Vec<u32>, Vec<f64>) {
    let output = measure_on_rust_gpu(scene, has_source);

    summarise(output)
}

fn reduce_on_rust_gpu(case: &ReduceCase) -> Vec<f32> {
    let client = test_gpu_client();
    let partials = upload_read_only(&client, &case.partials);
    let chunk = upload(&client, &case.chunk_start);

    let partials_range = partials.whole();
    let chunk_range = chunk.whole();
    let queued = run_grain_reduce_partials(
        &client,
        partials_range,
        chunk_range,
        case.record_offset,
        case.cells,
    );
    queued.expect("the reduce queues");

    client.read(&chunk).expect("read the chunk")
}

#[test]
fn save_vectors_copies_one_neighbour_into_its_entry_on_rust_gpu() {
    check_save_vectors_copies_one_neighbour_into_its_entry(save_on_rust_gpu);
}

#[test]
fn measure_matches_the_mirror_on_flat_grain_on_rust_gpu() {
    check_measure_matches_the_mirror_on_flat_grain(run_measure_on_rust_gpu);
}

#[test]
fn frame_hist_matches_the_mirror_on_flat_grain_on_rust_gpu() {
    check_frame_hist_matches_the_mirror_on_flat_grain(run_measure_on_rust_gpu);
}

#[test]
fn measure_matches_the_mirror_on_a_ragged_frame_on_rust_gpu() {
    check_measure_matches_the_mirror_on_a_ragged_frame(run_measure_on_rust_gpu);
}

#[test]
fn static_grain_fills_the_frame_hist_in_one_frame_on_rust_gpu() {
    check_static_grain_fills_the_frame_hist_in_one_frame(run_measure_on_rust_gpu);
}

#[test]
fn a_one_frame_cell_needs_no_motion_confidence_on_rust_gpu() {
    check_a_one_frame_cell_needs_no_motion_confidence(run_measure_on_rust_gpu);
}

#[test]
fn one_frame_hist_counts_a_constant_cell_in_bucket_0_on_rust_gpu() {
    check_one_frame_hist_counts_a_constant_cell_in_bucket_0(run_measure_on_rust_gpu);
}

#[test]
fn one_frame_hist_bins_the_high_pass_of_a_checkerboard_on_rust_gpu() {
    check_one_frame_hist_bins_the_high_pass_of_a_checkerboard(run_measure_on_rust_gpu);
}

#[test]
fn one_frame_hist_bins_a_ramp_by_its_slope_on_rust_gpu() {
    check_one_frame_hist_bins_a_ramp_by_its_slope(run_measure_on_rust_gpu);
}

#[test]
fn chroma_frame_hist_bins_by_the_luma_means_on_rust_gpu() {
    check_chroma_frame_hist_bins_by_the_luma_means(run_measure_on_rust_gpu);
}

#[test]
fn chroma_frame_hist_is_empty_without_luma_means_on_rust_gpu() {
    check_chroma_frame_hist_is_empty_without_luma_means(run_measure_on_rust_gpu);
}

#[test]
fn chroma_frame_hist_matches_the_mirror_on_a_ragged_frame_on_rust_gpu() {
    check_chroma_frame_hist_matches_the_mirror_on_a_ragged_frame(run_measure_on_rust_gpu);
}

#[test]
fn chroma_measure_matches_the_mirror_on_flat_grain_on_rust_gpu() {
    check_chroma_measure_matches_the_mirror_on_flat_grain(run_measure_on_rust_gpu);
}

#[test]
fn chroma_measure_ignores_the_luma_band_on_rust_gpu() {
    check_chroma_measure_ignores_the_luma_band(run_measure_on_rust_gpu);
}

#[test]
fn luma_measure_reads_channel_zero_of_two_on_rust_gpu() {
    check_luma_measure_reads_channel_zero_of_two(run_measure_on_rust_gpu);
}

#[test]
fn flicker_leaves_the_record_unchanged_on_rust_gpu() {
    check_flicker_leaves_the_record_unchanged(run_measure_on_rust_gpu);
}

#[test]
fn followed_motion_measures_the_same_grain_as_a_still_pair_on_rust_gpu() {
    check_followed_motion_measures_the_same_grain_as_a_still_pair(run_measure_on_rust_gpu);
}

#[test]
fn a_textured_cell_is_rejected_on_rust_gpu() {
    check_a_textured_cell_is_rejected(run_measure_on_rust_gpu);
}

#[test]
fn a_cell_without_grain_is_rejected_on_rust_gpu() {
    check_a_cell_without_grain_is_rejected(run_measure_on_rust_gpu);
}

#[test]
fn a_low_confidence_cell_is_rejected_on_rust_gpu() {
    check_a_low_confidence_cell_is_rejected(run_measure_on_rust_gpu);
}

#[test]
fn missing_pairs_give_zero_counts_on_rust_gpu() {
    check_missing_pairs_give_zero_counts(run_measure_on_rust_gpu);
}

#[test]
fn clipped_blocks_are_rejected_on_rust_gpu() {
    check_clipped_blocks_are_rejected(run_measure_on_rust_gpu);
}

#[test]
fn ten_bit_and_eight_bit_give_the_same_record_on_rust_gpu() {
    check_ten_bit_and_eight_bit_give_the_same_record(run_measure_on_rust_gpu);
}

#[test]
fn reduce_adds_every_cell_into_its_group_on_rust_gpu() {
    check_reduce_adds_every_cell_into_its_group(reduce_on_rust_gpu);
}

/// The motion blocks of a `width` by `height` frame at [PARITY_STEP].
fn parity_blocks(width: u32, height: u32) -> u32 {
    let blocks_x = width.div_ceil(PARITY_STEP);
    let blocks_y = height.div_ceil(PARITY_STEP);

    blocks_x * blocks_y
}

/// Copies `case` with one group of [SAVE_THREADS], so each thread strides over several blocks.
fn save_in_one_group_on_rust_gpu(case: &SaveCase) -> SavedVectors {
    let client = test_gpu_client();
    let mv_field = upload_read_only(&client, &case.mv);
    let confidence = upload_read_only(&client, &case.conf);
    let saved_mv_zeros = vec![0i32; case.saved_mv_len()];
    let saved_conf_zeros = vec![0.0f32; case.saved_conf_len()];
    let saved_mv = upload(&client, &saved_mv_zeros);
    let saved_conf = upload(&client, &saved_conf_zeros);

    let spec = [case.blocks, SAVE_THREADS];
    let push = [
        case.neighbour * case.blocks * 2,
        case.neighbour * case.blocks,
        case.entry,
    ];
    let bindings = [
        mv_field.whole(),
        confidence.whole(),
        saved_mv.whole(),
        saved_conf.whole(),
    ];
    let launch = Launch {
        kernel: &GRAIN_SAVE_VECTORS,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };
    let queued = client.dispatch(&launch);
    queued.expect("the save queues");

    let saved_mv = client.read(&saved_mv).expect("read the saved vectors");
    let saved_conf = client.read(&saved_conf).expect("read the saved confidence");

    SavedVectors { saved_mv, saved_conf }
}

#[test]
fn save_vectors_strides_past_one_group() {
    let blocks = 2 * SAVE_THREADS + 88;
    let case = SaveCase::counting(blocks);

    let expected = save_on_cubecl(&case);
    let got = save_in_one_group_on_rust_gpu(&case);

    assert_eq!(expected.saved_mv, got.saved_mv);
    assert_same_bits("strided save", &expected.saved_conf, &got.saved_conf);
}

/// A save of [SaveCase::counting] fields with the given strides between neighbours.
fn save_with_strides(mv_stride: u32, conf_stride: u32) -> Result<(), GpuError> {
    let client = test_gpu_client();
    let case = SaveCase::counting(16);
    let geometry = GrainGeometry {
        width: CELL,
        height: CELL,
        channels: 1,
        blocks_x: case.blocks,
        blocks_y: 1,
        step: CELL,
        ring_frames: case.entries,
    };
    let mv_field = upload_read_only(&client, &case.mv);
    let confidence = upload_read_only(&client, &case.conf);
    let saved_mv_zeros = vec![0i32; case.saved_mv_len()];
    let saved_conf_zeros = vec![0.0f32; case.saved_conf_len()];
    let saved_mv = upload(&client, &saved_mv_zeros);
    let saved_conf = upload(&client, &saved_conf_zeros);
    let fields = GpuPassFields {
        mv_field: &mv_field,
        confidence: &confidence,
        mv_stride,
        conf_stride,
        neighbours: case.neighbours,
    };
    let saved = GpuSavedVectors {
        saved_mv: &saved_mv,
        saved_conf: &saved_conf,
    };

    run_grain_save_vectors(&client, &geometry, &fields, &saved, case.entry, case.neighbour)
}

fn assert_mismatch(result: Result<(), GpuError>, expected_what: &str) {
    match result {
        Err(GpuError::LaunchMismatch { what, .. }) => assert_eq!(what, expected_what),
        other => panic!("expected a {expected_what} mismatch, got {other:?}"),
    }
}

#[test]
fn save_vectors_refuses_a_short_motion_field_stride() {
    let result = save_with_strides(31, 16);

    assert_mismatch(result, "motion field stride");
}

#[test]
fn save_vectors_refuses_a_short_confidence_stride() {
    let result = save_with_strides(32, 15);

    assert_mismatch(result, "confidence stride");
}

/// Measures a plain flat scene after `adjust` changes its geometry or plan.
fn measure_adjusted(adjust: impl Fn(&mut GrainGeometry, &mut GpuTablePlan)) -> Result<(), GpuError> {
    let client = test_gpu_client();
    let flat = flat_scene((0, 0), &[]);
    let scene = with_luma_means(flat, true, |_, _| 128.0);
    let shape = scene.shape;
    let mut geometry = GrainGeometry {
        width: shape.width,
        height: shape.height,
        channels: scene.channels,
        blocks_x: shape.blocks_x(),
        blocks_y: shape.blocks_y(),
        step: shape.step,
        ring_frames: 2,
    };
    let mut plan = GpuTablePlan {
        channel: scene.channel,
        luma_band: scene.luma_band,
        means_blocks_x: scene.means_blocks_x,
    };
    adjust(&mut geometry, &mut plan);

    let blocks = shape.blocks();
    let ring_values = scene.ring();
    let means_values = scene.luma_means.unwrap_or_default();
    let saved_mv_zeros = vec![0i32; 4 * blocks];
    let saved_conf_zeros = vec![0.0f32; 2 * blocks];
    let edges_values = bucket_edges();
    let hist_zeros = vec![0i32; MEASURED_SLOTS * FRAME_HIST_LEN];
    let partials_zeros = vec![0.0f32; shape.cells() * PARTIAL_LEN];
    let autocov_zeros = vec![0.0f32; MEASURED_SLOTS * GROUPED_AUTOCOV_LEN];

    let ring = upload_read_only(&client, &ring_values);
    let output = upload_read_only(&client, &scene.out_t);
    let luma_means = upload_read_only(&client, &means_values);
    let saved_mv = upload_read_only(&client, &saved_mv_zeros);
    let saved_conf = upload_read_only(&client, &saved_conf_zeros);
    let edges = upload_read_only(&client, &edges_values);
    let hist = upload(&client, &hist_zeros);
    let partials = upload(&client, &partials_zeros);
    let autocov = upload(&client, &autocov_zeros);

    let frame = GpuGrainFrame {
        input: &ring,
        output: &output,
        frame_slot: 0,
        next_or_own_slot: 1,
        has_source: true,
        luma_means: Some(&luma_means),
    };
    let buffers = GpuTableBuffers {
        saved: GpuSavedVectors {
            saved_mv: &saved_mv,
            saved_conf: &saved_conf,
        },
        edges: &edges,
        partials: &partials,
        hist: &hist,
        autocov: &autocov,
    };

    run_grain_measure_plan(&client, &geometry, &frame, &plan, &buffers, 1)
}

#[test]
fn measure_refuses_a_zero_motion_step() {
    let result = measure_adjusted(|geometry, _| geometry.step = 0);

    assert_mismatch(result, "motion step");
}

#[test]
fn measure_refuses_an_empty_motion_row() {
    let result = measure_adjusted(|geometry, _| geometry.blocks_x = 0);

    assert_mismatch(result, "motion blocks in a row");
}

#[test]
fn measure_refuses_an_empty_motion_column() {
    let result = measure_adjusted(|geometry, _| geometry.blocks_y = 0);

    assert_mismatch(result, "motion blocks in a column");
}

#[test]
fn measure_refuses_a_means_grid_narrower_than_the_frame() {
    let result = measure_adjusted(|_, plan| plan.means_blocks_x -= 1);

    assert_mismatch(result, "luma means blocks");
}

#[test]
fn measure_refuses_means_too_short_for_their_grid() {
    let result = measure_adjusted(|_, plan| plan.means_blocks_x += 1);

    assert_mismatch(result, "luma means bytes");
}

#[test]
fn save_vectors_matches_cubecl() {
    for (width, height) in GRAIN_PARITY_SIZES {
        let blocks = parity_blocks(width, height);
        let case = SaveCase::counting(blocks);

        let expected = save_on_cubecl(&case);
        let got = save_on_rust_gpu(&case);

        let label = format!("{width}x{height}");
        assert_eq!(expected.saved_mv, got.saved_mv, "{label} saved vectors");
        assert_same_bits(&label, &expected.saved_conf, &got.saved_conf);
    }
}

/// A moving grain scene of `width` by `height`, on channel 1 of two with a held colour grid when
/// `chroma`.
fn parity_scene(width: u32, height: u32, chroma: bool) -> Scene {
    let shape = Shape {
        width,
        height,
        step: PARITY_STEP,
    };
    let luma = moving_scene(shape);
    if !chroma {
        return luma;
    }

    let two_channel = on_channel(luma, 1, false);
    with_luma_means(two_channel, true, |block_x, block_y| {
        let level = (block_x * 7 + block_y * 13) % 240;
        level as f32 + 8.0
    })
}

/// The measured frame's mirror cells near a bucket edge, and how many cells it counts.
struct EdgeAllowance {
    /// Every counted cell's std within a near-tie of a bucket edge.
    near_edges: Vec<NearEdge>,
    /// The cells counted in either histogram.
    counted: usize,
}

/// Compares the measured frame's histograms exactly, except a count moved across a bucket edge
/// that a counted cell's std sits on.
///
/// At most 1% of the counted cells, or one, may move. A move across a strength-group boundary
/// fails, since the cell's partial then lands in another group.
fn assert_hist_parity(label: &str, expected: &[i32], got: &[i32], allowance: &EdgeAllowance) {
    let (expected_earlier, expected_frame) = expected.split_at(FRAME_HIST_LEN);
    let (got_earlier, got_frame) = got.split_at(FRAME_HIST_LEN);
    assert_eq!(expected_earlier, got_earlier, "{label}: the earlier slot");

    let mut gaps: Vec<i64> = got_frame
        .iter()
        .zip(expected_frame)
        .map(|(&got_count, &expected_count)| i64::from(got_count) - i64::from(expected_count))
        .collect();
    let mut moved_cells: Vec<CellAt> = Vec::new();
    for near_edge in &allowance.near_edges {
        let lower = near_edge.lower;
        let upper = near_edge.upper;
        let moved_down = (gaps[lower] > 0) & (gaps[upper] < 0);
        let moved_up = (gaps[lower] < 0) & (gaps[upper] > 0);
        if !(moved_down | moved_up) {
            continue;
        }

        let cell = near_edge.cell;
        assert!(
            !near_edge.group_boundary,
            "{label}: cell ({}, {}) moved across a strength-group boundary",
            cell.cell_x, cell.cell_y,
        );

        let step = if moved_down { 1 } else { -1 };
        gaps[lower] -= step;
        gaps[upper] += step;
        moved_cells.push(cell);
    }

    println!("{label}: cells {moved_cells:?} moved across a bucket edge");

    let cap = (allowance.counted / 100).max(1);
    let moved = moved_cells.len();
    assert!(
        moved <= cap,
        "{label}: {moved} cells moved, over the cap of {cap}"
    );

    let differing: Vec<usize> = gaps
        .iter()
        .enumerate()
        .filter(|(_, gap)| **gap != 0)
        .map(|(slot, _)| slot)
        .collect();
    assert!(differing.is_empty(), "{label}: slots {differing:?} differ");
}

fn check_measure_matches_cubecl(chroma: bool) {
    let gpu = test_gpu_client();
    let api = gpu.api();
    let edges = bucket_edges();

    for (width, height) in sizes_with_four_k() {
        let scene = parity_scene(width, height, chroma);

        let expected = measure_on_cubecl(&scene, true);
        let got = measure_plan_on_rust_gpu(&scene, true);

        let frame = mirror_frame(&scene, true);
        let near_edges = mirror_near_edges(&frame, &edges, EDGE_RELATIVE);
        let counted = mirror_counted_cells(&frame);
        let allowance = EdgeAllowance { near_edges, counted };
        let label = format!("{width}x{height} chroma {chroma}");
        assert_hist_parity(&label, &expected.hist, &got.measure.hist, &allowance);
        assert_field_parity(
            api,
            &label,
            &expected.partials,
            &got.measure.partials,
            PARTIAL_LEN as u32,
        );

        let reduce_case = ReduceCase {
            partials: expected.partials,
            chunk_start: vec![0.0; got.chunk.len()],
            record_offset: GROUPED_AUTOCOV_LEN as u32,
            cells: scene.shape.cells() as u32,
        };
        let expected_chunk = reduce_on_cubecl(&reduce_case);
        let chunk_label = format!("{label} chunk");
        assert_field_parity(api, &chunk_label, &expected_chunk, &got.chunk, AUTOCOV_LEN as u32);
    }
}

#[test]
fn measure_matches_cubecl() {
    check_measure_matches_cubecl(false);
}

#[test]
fn chroma_measure_matches_cubecl() {
    check_measure_matches_cubecl(true);
}

#[test]
fn reduce_partials_matches_cubecl() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in sizes_with_four_k() {
        let cells = ((width / CELL) * (height / CELL)) as usize;
        let case = ReduceCase::scattered(cells, 16);

        let expected = reduce_on_cubecl(&case);
        let got = reduce_on_rust_gpu(&case);

        let label = format!("{width}x{height}");
        assert_field_parity(api, &label, &expected, &got, AUTOCOV_LEN as u32);
    }
}
