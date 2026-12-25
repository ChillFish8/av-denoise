use super::cases::{
    MEASURED_SLOTS,
    MeasureOutput,
    PLAIN,
    ReduceCase,
    SaveCase,
    SavedVectors as HostSavedVectors,
    Scene,
    Shape,
    flat_scene,
    scene_with,
    subpixel_shaded_scene,
};
use super::kernel_checks::{
    check_a_cell_without_grain_is_rejected,
    check_a_low_confidence_cell_is_rejected,
    check_a_textured_cell_is_rejected,
    check_chroma_measure_ignores_the_luma_band,
    check_chroma_measure_matches_the_mirror_on_flat_grain,
    check_clipped_blocks_are_rejected,
    check_flicker_leaves_the_record_unchanged,
    check_followed_motion_measures_the_same_grain_as_a_still_pair,
    check_luma_measure_reads_channel_zero_of_two,
    check_measure_matches_the_mirror_on_a_ragged_frame,
    check_measure_matches_the_mirror_on_flat_grain,
    check_missing_pairs_give_zero_counts,
    check_reduce_adds_every_cell_into_its_group,
    check_save_vectors_copies_one_neighbour_into_its_entry,
    check_ten_bit_and_eight_bit_give_the_same_record,
    mirror_of,
    rms_std,
    summarise,
    summed_record,
};
use super::synthetic::{ar_field, gaussian_field, left_weights};
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::grain::GrainGeometry;
use crate::grain::consts::{AUTOCOV_LEN, CELL, GROUPED_AUTOCOV_LEN, LAGS, PARTIAL_LEN};
use crate::grain::fit::{bucket_edges, undo_mean_removal};
use crate::grain::kernels::{
    GrainFrame,
    PassFields,
    SavedVectors,
    TableBuffers,
    TablePlan,
    run_grain_measure_plan,
    run_grain_reduce_partials,
    run_grain_save_vectors,
};
use crate::testing::test_gpu_client;

fn upload_read_only<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client
        .upload_read_only(values)
        .expect("upload a read-only buffer")
}

fn upload<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client.upload(values).expect("upload a buffer")
}

fn save_on_rust_gpu(case: &SaveCase) -> HostSavedVectors {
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
    let saved_mv_zeros = vec![0.0_f32; case.saved_mv_len()];
    let saved_conf_zeros = vec![0.0f32; case.saved_conf_len()];
    let saved_mv = upload(&client, &saved_mv_zeros);
    let saved_conf = upload(&client, &saved_conf_zeros);
    let fields = PassFields {
        mv_field: &mv_field,
        confidence: &confidence,
        mv_stride: case.blocks * 2,
        conf_stride: case.blocks,
        neighbours: case.neighbours,
    };
    let saved = SavedVectors {
        saved_mv: &saved_mv,
        saved_conf: &saved_conf,
    };

    let queued = run_grain_save_vectors(&client, &geometry, &fields, &saved, case.entry, case.neighbour);
    queued.expect("the save queues");

    let saved_mv = client.read(&saved_mv).expect("read the saved vectors");
    let saved_conf = client.read(&saved_conf).expect("read the saved confidence");

    HostSavedVectors { saved_mv, saved_conf }
}

/// A measure and the chunk its partials add into.
struct MeasurePlanOutput {
    /// Every cell's partial.
    measure: MeasureOutput,
    /// The chunk after the partials' add.
    #[expect(dead_code, reason = "kept for measure plan output")]
    chunk: Vec<f32>,
}

/// Measures `scene` on rust-gpu into the last of [MEASURED_SLOTS] slots.
fn measure_plan_on_rust_gpu(scene: &Scene, has_source: bool) -> MeasurePlanOutput {
    measure_plan_on_rust_gpu_with_hint(scene, has_source, 0.0)
}

/// Measures `scene` on rust-gpu with an explicit `sigma_hint`.
fn measure_plan_on_rust_gpu_with_hint(scene: &Scene, has_source: bool, sigma_hint: f32) -> MeasurePlanOutput {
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
    saved_mv_values.resize(2 * saved_mv_values.len(), 0.0_f32);
    saved_conf_values.resize(2 * saved_conf_values.len(), 0.0);

    let edges_values = bucket_edges();
    let cells = shape.cells();
    let partials_fill = vec![f32::NAN; cells.max(1) * PARTIAL_LEN];
    let autocov_zeros = vec![0.0f32; MEASURED_SLOTS * GROUPED_AUTOCOV_LEN];

    let input = upload_read_only(&client, &ring);
    let output = upload_read_only(&client, &scene.out_t);
    let saved_mv = upload_read_only(&client, &saved_mv_values);
    let saved_conf = upload_read_only(&client, &saved_conf_values);
    let edges = upload_read_only(&client, &edges_values);
    let partials = upload(&client, &partials_fill);
    let autocov = upload(&client, &autocov_zeros);

    let frame = GrainFrame {
        input: &input,
        output: &output,
        frame_slot: 0,
        next_or_own_slot: 1,
        has_source,
    };
    let plan = TablePlan {
        channel: scene.channel,
        luma_band: scene.luma_band,
        sigma_hint,
    };
    let buffers = TableBuffers {
        saved: SavedVectors {
            saved_mv: &saved_mv,
            saved_conf: &saved_conf,
        },
        edges: &edges,
        partials: &partials,
        autocov: &autocov,
    };

    let frame_plane = MEASURED_SLOTS as u32 - 1;
    let queued = run_grain_measure_plan(&client, &geometry, &frame, &plan, &buffers, frame_plane);
    queued.expect("the measure queues");

    let mut partials: Vec<f32> = client.read(&partials).expect("read the partials");
    partials.truncate(cells * PARTIAL_LEN);
    let chunk = client.read(&autocov).expect("read the chunk");

    let measure = MeasureOutput { partials };
    MeasurePlanOutput { measure, chunk }
}

fn measure_on_rust_gpu(scene: &Scene, has_source: bool) -> MeasureOutput {
    let output = measure_plan_on_rust_gpu(scene, has_source);

    output.measure
}

fn run_measure_on_rust_gpu(scene: &Scene, has_source: bool) -> Vec<f64> {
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
fn measure_matches_the_mirror_on_a_ragged_frame_on_rust_gpu() {
    check_measure_matches_the_mirror_on_a_ragged_frame(run_measure_on_rust_gpu);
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
    let saved_mv_zeros = vec![0.0_f32; case.saved_mv_len()];
    let saved_conf_zeros = vec![0.0f32; case.saved_conf_len()];
    let saved_mv = upload(&client, &saved_mv_zeros);
    let saved_conf = upload(&client, &saved_conf_zeros);
    let fields = PassFields {
        mv_field: &mv_field,
        confidence: &confidence,
        mv_stride,
        conf_stride,
        neighbours: case.neighbours,
    };
    let saved = SavedVectors {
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
fn measure_adjusted(adjust: impl Fn(&mut GrainGeometry, &mut TablePlan)) -> Result<(), GpuError> {
    let client = test_gpu_client();
    let scene = flat_scene((0, 0), &[]);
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
    let mut plan = TablePlan {
        channel: scene.channel,
        luma_band: scene.luma_band,
        sigma_hint: 0.0,
    };
    adjust(&mut geometry, &mut plan);

    let blocks = shape.blocks();
    let ring_values = scene.ring();
    let saved_mv_zeros = vec![0.0_f32; 4 * blocks];
    let saved_conf_zeros = vec![0.0f32; 2 * blocks];
    let edges_values = bucket_edges();
    let partials_zeros = vec![0.0f32; shape.cells() * PARTIAL_LEN];
    let autocov_zeros = vec![0.0f32; MEASURED_SLOTS * GROUPED_AUTOCOV_LEN];

    let ring = upload_read_only(&client, &ring_values);
    let output = upload_read_only(&client, &scene.out_t);
    let saved_mv = upload_read_only(&client, &saved_mv_zeros);
    let saved_conf = upload_read_only(&client, &saved_conf_zeros);
    let edges = upload_read_only(&client, &edges_values);
    let partials = upload(&client, &partials_zeros);
    let autocov = upload(&client, &autocov_zeros);

    let frame = GrainFrame {
        input: &ring,
        output: &output,
        frame_slot: 0,
        next_or_own_slot: 1,
        has_source: true,
    };
    let buffers = TableBuffers {
        saved: SavedVectors {
            saved_mv: &saved_mv,
            saved_conf: &saved_conf,
        },
        edges: &edges,
        partials: &partials,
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

fn lag_correlation(autocov: &[f64], dy: i32, dx: i32) -> f64 {
    let lane = LAGS
        .iter()
        .position(|&lag| lag == (dy, dx))
        .expect("requested lag exists in LAGS");
    let totals = summed_record(autocov);
    let unbiased = undo_mean_removal(&totals);
    assert!(unbiased[0] > 0.0, "expected positive zero-lag autocovariance");

    unbiased[lane] / unbiased[0]
}

fn cell_partial(output: &MeasureOutput, shape: Shape, cell_x: u32, cell_y: u32) -> &[f32] {
    let index = (cell_y * shape.cells_x() + cell_x) as usize;
    &output.partials[index * PARTIAL_LEN..(index + 1) * PARTIAL_LEN]
}

#[test]
fn subpixel_pan_white_noise_preserves_uncorrelated_lags_on_rust_gpu() {
    let shape = Shape {
        width: 192,
        height: 128,
        step: 8,
    };
    let shift = (1.5_f32, -0.5_f32);
    let base_fn =
        |x: f32, _y: f32| 0.5_f32 + (2.2_f32 / 255.0_f32) * (2.0 * std::f32::consts::PI * x / 16.0).sin();

    // Part 1: white-noise RMS and lag invariance at sigma = 2.0 / 255.0.
    let sigma = 2.0_f32 / 255.0_f32;
    let grain_t: Vec<f32> = gaussian_field(shape.width as usize, shape.height as usize, 101)
        .into_iter()
        .map(|s| sigma * s as f32)
        .collect();
    let grain_next: Vec<f32> = gaussian_field(shape.width as usize, shape.height as usize, 102)
        .into_iter()
        .map(|s| sigma * s as f32)
        .collect();
    let scene = subpixel_shaded_scene(shape, shift, base_fn, &grain_t, &grain_next);
    let gpu = run_measure_on_rust_gpu(&scene, true);
    let host = mirror_of(&scene, true);

    let (gpu_records, _) = gpu.as_chunks::<AUTOCOV_LEN>();
    let (host_records, _) = host.as_chunks::<AUTOCOV_LEN>();
    for (group, (gpu_rec, host_rec)) in gpu_records.iter().zip(host_records).enumerate() {
        let scale = host_rec[0].abs().max(1e-6);
        for lane in 0..AUTOCOV_LEN {
            let tol = if lane == AUTOCOV_LEN - 1 {
                1e-4 * host_rec[lane].abs().max(1.0)
            } else {
                1e-4 * scale
            };
            let diff = (gpu_rec[lane] - host_rec[lane]).abs();
            assert!(
                diff <= tol,
                "group {group} lane {lane}: {} vs {} (diff {diff} > tol {tol})",
                gpu_rec[lane],
                host_rec[lane]
            );
        }
    }
    let std = rms_std(&gpu);
    assert!(
        (std / sigma as f64 - 1.0).abs() < 0.05,
        "sub-pixel pan RMS {std} vs sigma {sigma}"
    );
    for (dy, dx) in [(0, 1), (1, 0), (0, 2), (2, 0)] {
        let corr = lag_correlation(&gpu, dy, dx);
        assert!(
            corr.abs() < 0.05,
            "sub-pixel pan white noise lag ({dy}, {dx}) correlation {corr}"
        );
    }

    // Part 2: whole-pixel rounding leak contrast at sigma = 0.4 / 255.0.
    let fine_sigma = 0.4_f32 / 255.0_f32;
    let fine_t: Vec<f32> = gaussian_field(shape.width as usize, shape.height as usize, 201)
        .into_iter()
        .map(|s| fine_sigma * s as f32)
        .collect();
    let fine_next: Vec<f32> = gaussian_field(shape.width as usize, shape.height as usize, 202)
        .into_iter()
        .map(|s| fine_sigma * s as f32)
        .collect();
    let subpixel_scene = subpixel_shaded_scene(shape, shift, base_fn, &fine_t, &fine_next);
    let mut whole_scene = subpixel_shaded_scene(shape, shift, base_fn, &fine_t, &fine_next);
    whole_scene.source_mv.fill((2.0_f32, 0.0_f32));

    let subpixel_r01 = lag_correlation(&run_measure_on_rust_gpu(&subpixel_scene, true), 0, 1);
    let whole_r01 = lag_correlation(&run_measure_on_rust_gpu(&whole_scene, true), 0, 1);
    assert!(
        subpixel_r01.abs() < 0.05,
        "sub-pixel MC lag (0, 1) correlation {subpixel_r01} should stay below 0.05"
    );
    assert!(
        whole_r01 > 0.15,
        "whole-pixel MC lag (0, 1) correlation {whole_r01} should leak above 0.15"
    );
}

#[test]
fn subpixel_pan_ar_grain_matches_still_pair_on_rust_gpu() {
    let shape = Shape {
        width: 192,
        height: 128,
        step: 8,
    };
    let sigma = 2.0_f32 / 255.0_f32;
    let weights = left_weights();
    let base_fn =
        |x: f32, _y: f32| 0.5_f32 + (2.2_f32 / 255.0_f32) * (2.0 * std::f32::consts::PI * x / 16.0).sin();
    let grain_t: Vec<f32> = ar_field(&weights, shape.width as usize, shape.height as usize, 301)
        .into_iter()
        .map(|s| sigma * s as f32)
        .collect();
    let grain_next: Vec<f32> = ar_field(&weights, shape.width as usize, shape.height as usize, 302)
        .into_iter()
        .map(|s| sigma * s as f32)
        .collect();

    let still = subpixel_shaded_scene(shape, (0.0, 0.0), base_fn, &grain_t, &grain_next);
    let panned = subpixel_shaded_scene(shape, (0.5, 0.5), base_fn, &grain_t, &grain_next);
    let still_autocov = run_measure_on_rust_gpu(&still, true);
    let panned_autocov = run_measure_on_rust_gpu(&panned, true);

    for (dy, dx) in [(0, 1), (1, 0), (0, 2), (2, 0)] {
        let still_corr = lag_correlation(&still_autocov, dy, dx);
        let panned_corr = lag_correlation(&panned_autocov, dy, dx);
        assert!(
            (panned_corr - still_corr).abs() < 0.03,
            "lag ({dy}, {dx}): panned {panned_corr} vs still {still_corr}"
        );
    }
}

#[test]
fn shift_footprint_edge_and_clipping_reject_cell_on_rust_gpu() {
    let shape = Shape {
        width: 128,
        height: 96,
        step: 8,
    };
    let cell = (4_u32, 3_u32);
    let origin_x = (cell.0 * CELL) as i32;
    let origin_y = (cell.1 * CELL) as i32;

    // Baseline cell (4, 3) is accepted.
    let base_scene = scene_with(shape, (0, 0), false, &[]);
    let base_output = measure_on_rust_gpu(&base_scene, true);
    assert_eq!(
        cell_partial(&base_output, shape, cell.0, cell.1)[AUTOCOV_LEN - 1],
        64.0
    );

    // Sharp step in out_t inside 20x11 halo and outer SHIFT_MARGIN=2 ring rejects cell (4, 3).
    for (dx, dy) in [(-3, 0), (10, 0), (0, 9), (-7, 0), (15, 0), (0, -1), (0, 12)] {
        let mut scene = scene_with(shape, (0, 0), false, &[]);
        let px = (origin_x + dx) as usize;
        let py = (origin_y + dy) as usize;
        scene.out_t[py * shape.width as usize + px] += 0.2;
        let output = measure_on_rust_gpu(&scene, true);
        assert_eq!(
            cell_partial(&output, shape, cell.0, cell.1)[AUTOCOV_LEN - 1],
            0.0,
            "out_t step at ({dx}, {dy}) should reject cell"
        );
    }

    // Clipped pixel in slot_t inside outer SHIFT_MARGIN=2 ring rejects cell (4, 3).
    for clip_val in [0.0_f32, 1.0_f32] {
        let mut scene = scene_with(shape, (0, 0), false, &[]);
        let px = (origin_x - 7) as usize;
        let py = (origin_y - 1) as usize;
        scene.source_t[py * shape.width as usize + px] = clip_val;
        let output = measure_on_rust_gpu(&scene, true);
        assert_eq!(
            cell_partial(&output, shape, cell.0, cell.1)[AUTOCOV_LEN - 1],
            0.0,
            "slot_t clip {clip_val} at (-7, -1) should reject cell"
        );
    }

    // Clipped pixel in slot_next inside 20x11 halo (0.0 MV) and outer ring (0.5 MV) rejects cell.
    for clip_val in [0.0_f32, 1.0_f32] {
        let mut halo_scene = scene_with(shape, (0, 0), false, &[]);
        let px = (origin_x - 3) as usize;
        let py = origin_y as usize;
        halo_scene.source_next[py * shape.width as usize + px] = clip_val;
        let halo_out = measure_on_rust_gpu(&halo_scene, true);
        assert_eq!(
            cell_partial(&halo_out, shape, cell.0, cell.1)[AUTOCOV_LEN - 1],
            0.0,
            "slot_next clip {clip_val} at (-3, 0) with (0, 0) MV should reject cell"
        );

        let mut margin_scene = scene_with(shape, (0, 0), false, &[]);
        margin_scene.source_mv.fill((0.5_f32, 0.0_f32));
        let mx = (origin_x - 7) as usize;
        let my = (origin_y - 1) as usize;
        margin_scene.source_next[my * shape.width as usize + mx] = clip_val;
        let margin_out = measure_on_rust_gpu(&margin_scene, true);
        assert_eq!(
            cell_partial(&margin_out, shape, cell.0, cell.1)[AUTOCOV_LEN - 1],
            0.0,
            "slot_next clip {clip_val} at (-7, -1) with (0.5, 0) MV should reject cell"
        );
    }
}

#[test]
fn single_centre_cell_mv_ignores_corrupt_neighbour_blocks_on_rust_gpu() {
    let shape = Shape {
        width: 128,
        height: 96,
        step: 8,
    };
    let cell = (4_u32, 3_u32);
    let mut uniform = scene_with(shape, (0, 0), false, &[]);
    uniform.source_mv.fill((0.5_f32, 0.0_f32));

    let mut corrupt = scene_with(shape, (0, 0), false, &[]);
    corrupt.source_mv.fill((10.0_f32, 10.0_f32));
    corrupt.source_mv[shape.block_at(cell.0, cell.1)] = (0.5_f32, 0.0_f32);

    let uniform_out = measure_on_rust_gpu(&uniform, true);
    let corrupt_out = measure_on_rust_gpu(&corrupt, true);

    assert_eq!(
        cell_partial(&corrupt_out, shape, cell.0, cell.1),
        cell_partial(&uniform_out, shape, cell.0, cell.1),
    );
}

#[test]
fn non_finite_motion_vector_rejects_cell_without_nan_on_rust_gpu() {
    let plain = flat_scene((0, 0), &[]);
    let mut broken = flat_scene((0, 0), &[]);
    broken.source_mv[PLAIN.block_at(3, 3)] = (f32::NAN, 0.0);
    broken.source_mv[PLAIN.block_at(4, 3)] = (f32::INFINITY, 0.0);

    let plain_out = measure_on_rust_gpu(&plain, true);
    let broken_out = measure_on_rust_gpu(&broken, true);

    assert!(
        broken_out.partials.iter().all(|v| v.is_finite()),
        "partials must contain no NaN or Inf values"
    );
    assert!(cell_partial(&broken_out, PLAIN, 3, 3).iter().all(|&v| v == 0.0));
    assert!(cell_partial(&broken_out, PLAIN, 4, 3).iter().all(|&v| v == 0.0));
    assert_eq!(
        cell_partial(&broken_out, PLAIN, 2, 2),
        cell_partial(&plain_out, PLAIN, 2, 2),
    );
}

fn measure_with_sigma_hint(scene: &Scene, has_source: bool, sigma_hint: f32) -> MeasureOutput {
    let output = measure_plan_on_rust_gpu_with_hint(scene, has_source, sigma_hint);

    output.measure
}

#[test]
fn grain_measure_accepts_linear_ramp_and_residual_grain_with_sigma_hint() {
    use super::mirror::{MirrorFrame, mirror_measure};
    use super::synthetic::gaussian_field;

    let shape = Shape {
        width: 128,
        height: 96,
        step: 8,
    };
    let pixels = (shape.width * shape.height) as usize;
    let sigma = 12.0 / 255.0_f32;
    let g_t = gaussian_field(shape.width as usize, shape.height as usize, 710);
    let g_next = gaussian_field(shape.width as usize, shape.height as usize, 711);
    let g_res = gaussian_field(shape.width as usize, shape.height as usize, 712);

    let mut source_t = vec![0.0_f32; pixels];
    let mut source_next = vec![0.0_f32; pixels];
    let mut out_t = vec![0.0_f32; pixels];
    for y in 0..shape.height {
        for x in 0..shape.width {
            let idx = (y * shape.width + x) as usize;
            let ramp = 0.25 + (0.44 / 255.0) * x as f32;
            source_t[idx] = (ramp + sigma * g_t[idx] as f32).clamp(0.05, 0.95);
            source_next[idx] = (ramp + sigma * g_next[idx] as f32).clamp(0.05, 0.95);
            out_t[idx] = (ramp + 0.4 * sigma * g_res[idx] as f32).clamp(0.05, 0.95);
        }
    }

    let blocks = shape.blocks();
    let scene = Scene {
        shape,
        channels: 1,
        channel: 0,
        luma_band: true,
        source_t,
        source_next,
        out_t,
        source_mv: vec![(0.0, 0.0); blocks],
        source_conf: vec![1.0; blocks],
    };

    let gpu = summarise(measure_with_sigma_hint(&scene, true, sigma));
    let edges = bucket_edges();
    let mirror = mirror_measure(
        &MirrorFrame {
            width: shape.width,
            height: shape.height,
            channels: 1,
            channel: 0,
            luma_band: true,
            source_t: &scene.source_t,
            source_next: &scene.source_next,
            out_t: &scene.out_t,
            source_mv: &scene.source_mv,
            source_conf: &scene.source_conf,
            blocks_x: shape.blocks_x(),
            blocks_y: shape.blocks_y(),
            step: shape.step,
            has_source: true,
            sigma_hint: sigma,
        },
        &edges,
    );

    let gpu_pixels: f64 = (0..16).map(|g| gpu[g * AUTOCOV_LEN + AUTOCOV_LEN - 1]).sum();
    let host_pixels: f64 = (0..16)
        .map(|g| mirror.autocov[g * AUTOCOV_LEN + AUTOCOV_LEN - 1])
        .sum();
    assert!(
        gpu_pixels > 0.0,
        "linear ramp with 0.4*sigma denoised residual should accept cells"
    );
    assert_eq!(gpu_pixels, host_pixels, "GPU and host accepted pixels must match");

    // 16/255 cel step edge down the middle of `edge_cell` must reject cells straddling it.
    let mut step_scene = scene;
    let step_x = shape.width / 2 + CELL / 2;
    for y in 0..shape.height {
        for x in 0..shape.width {
            let idx = (y * shape.width + x) as usize;
            let base = if x < step_x { 0.45 } else { 0.45 + 16.0 / 255.0 };
            step_scene.out_t[idx] = base;
            step_scene.source_t[idx] = base + sigma * g_t[idx] as f32;
            step_scene.source_next[idx] = base + sigma * g_next[idx] as f32;
        }
    }
    let step_out = measure_with_sigma_hint(&step_scene, true, sigma);
    let edge_cell = shape.width / (2 * CELL);
    assert_eq!(
        cell_partial(&step_out, shape, edge_cell, 4)[AUTOCOV_LEN - 1],
        0.0,
        "16/255 cel step edge must reject cell"
    );
}

#[test]
fn grain_measure_rejects_thin_ink_line_in_halo_with_sigma_hint() {
    use super::synthetic::gaussian_field;

    let shape = Shape {
        width: 128,
        height: 96,
        step: 8,
    };
    let pixels = (shape.width * shape.height) as usize;
    let sigma = 20.0 / 255.0_f32;
    let g_t = gaussian_field(shape.width as usize, shape.height as usize, 720);
    let g_next = gaussian_field(shape.width as usize, shape.height as usize, 721);
    let cell = (6_u32, 5_u32);
    let origin_x = (cell.0 * CELL) as i32;
    let origin_y = (cell.1 * CELL) as i32;

    // Test both a vertical 1-px ink line in the outer horizontal halo and a horizontal 1-px ink
    // line in the outer vertical halo of `25x15`.
    for &(vertical, offset) in &[(true, -8_i32), (true, 15_i32), (false, -2_i32), (false, 12_i32)] {
        let mut out_t = vec![0.5_f32; pixels];
        let mut source_t = vec![0.0_f32; pixels];
        let mut source_next = vec![0.0_f32; pixels];
        for y in 0..shape.height {
            for x in 0..shape.width {
                let idx = (y * shape.width + x) as usize;
                let on_line = if vertical {
                    x as i32 == origin_x + offset
                } else {
                    y as i32 == origin_y + offset
                };
                if on_line {
                    out_t[idx] = 0.5 - 45.0 / 255.0;
                }
                source_t[idx] = (out_t[idx] + sigma * g_t[idx] as f32).clamp(0.05, 0.95);
                source_next[idx] = (out_t[idx] + sigma * g_next[idx] as f32).clamp(0.05, 0.95);
            }
        }
        let blocks = shape.blocks();
        let scene = Scene {
            shape,
            channels: 1,
            channel: 0,
            luma_band: true,
            source_t,
            source_next,
            out_t,
            source_mv: vec![(0.0, 0.0); blocks],
            source_conf: vec![1.0; blocks],
        };
        let out = measure_with_sigma_hint(&scene, true, sigma);
        assert_eq!(
            cell_partial(&out, shape, cell.0, cell.1)[AUTOCOV_LEN - 1],
            0.0,
            "1-px dark ink line (vertical={vertical}, offset={offset}) must be rejected"
        );
    }
}

#[test]
fn grain_measure_fractional_mv_on_linear_ramp_has_zero_ringing() {
    use super::mirror::{MirrorFrame, mirror_measure};
    use super::synthetic::gaussian_field;

    let shape = Shape {
        width: 128,
        height: 96,
        step: 8,
    };
    let pixels = (shape.width * shape.height) as usize;
    let sigma = 8.0 / 255.0_f32;
    let slope_x = 0.44 / 255.0_f32;
    let mv_x = 1.5_f32;
    let mv_y = -0.5_f32;
    let g_t = gaussian_field(shape.width as usize, shape.height as usize, 730);
    let g_next = gaussian_field(shape.width as usize, shape.height as usize, 731);

    let mut source_t = vec![0.0_f32; pixels];
    let mut source_next = vec![0.0_f32; pixels];
    let mut out_t = vec![0.0_f32; pixels];
    for y in 0..shape.height {
        for x in 0..shape.width {
            let idx = (y * shape.width + x) as usize;
            let ramp_t = 0.25 + slope_x * x as f32;
            // Frame t+1 has the ramp shifted so sampling at (x + mv_x, y + mv_y) recovers ramp_t.
            let ramp_next = 0.25 + slope_x * (x as f32 - mv_x);
            out_t[idx] = ramp_t;
            source_t[idx] = (ramp_t + sigma * g_t[idx] as f32).clamp(0.05, 0.95);
            source_next[idx] = (ramp_next + sigma * g_next[idx] as f32).clamp(0.05, 0.95);
        }
    }

    let blocks = shape.blocks();
    let scene = Scene {
        shape,
        channels: 1,
        channel: 0,
        luma_band: true,
        source_t,
        source_next,
        out_t,
        source_mv: vec![(mv_x, mv_y); blocks],
        source_conf: vec![1.0; blocks],
    };

    let gpu = summarise(measure_with_sigma_hint(&scene, true, sigma));
    let edges = bucket_edges();
    let mirror = mirror_measure(
        &MirrorFrame {
            width: shape.width,
            height: shape.height,
            channels: 1,
            channel: 0,
            luma_band: true,
            source_t: &scene.source_t,
            source_next: &scene.source_next,
            out_t: &scene.out_t,
            source_mv: &scene.source_mv,
            source_conf: &scene.source_conf,
            blocks_x: shape.blocks_x(),
            blocks_y: shape.blocks_y(),
            step: shape.step,
            has_source: true,
            sigma_hint: sigma,
        },
        &edges,
    );

    let mut r0 = 0.0_f64;
    let mut r1 = 0.0_f64;
    let mut total_px = 0.0_f64;
    let mut host_px = 0.0_f64;
    for g in 0..16 {
        r0 += gpu[g * AUTOCOV_LEN];
        r1 += gpu[g * AUTOCOV_LEN + 1];
        total_px += gpu[g * AUTOCOV_LEN + AUTOCOV_LEN - 1];
        host_px += mirror.autocov[g * AUTOCOV_LEN + AUTOCOV_LEN - 1];
    }
    assert!(total_px > 0.0, "moving linear ramp must accept cells");
    assert_eq!(total_px, host_px, "GPU and host accepted pixels must match");
    let lag1_corr = (r1 / r0).abs();
    assert!(
        lag1_corr < 0.05,
        "moving linear ramp under fractional MV should have |lag1_corr| < 0.05, got {lag1_corr:.4}"
    );
}
