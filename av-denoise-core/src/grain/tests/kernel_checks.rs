#![cfg(any(feature = "vulkan", feature = "metal"))]

use super::cases::{
    MeasureOutput,
    MeasureRunner,
    PLAIN,
    ReduceCase,
    ReduceRunner,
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
};
use super::mirror::{MirrorFrame, mirror_measure};
use crate::grain::consts::{AUTOCOV_LEN, CELL, GROUPED_AUTOCOV_LEN, PARTIAL_LEN, STRENGTH_GROUPS};
use crate::grain::fit::bucket_edges;

/// A frame with partial cells at the right and bottom, and 16-pixel motion blocks.
const RAGGED: Shape = Shape {
    width: 100,
    height: 70,
    step: 16,
};
/// A flat level below the luma band.
const DARK_LEVEL: f32 = 10.0 / 255.0;
const FLICKER: f32 = 2.0 / 255.0;
/// The lane of lag `(0, 3)` in a record.
const LAG_RIGHT_3: usize = 3;
const CELL_PIXELS: f64 = (CELL * CELL) as f64;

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
    assert!(saved_mv[..saved_start].iter().all(|&value| value == 0.0));
    assert!(saved_mv[saved_end..].iter().all(|&value| value == 0.0));

    let conf_start = (neighbour * blocks) as usize;
    let saved_conf_start = (entry * blocks) as usize;
    let saved_conf_end = saved_conf_start + blocks as usize;
    let expected = &case.conf[conf_start..conf_start + blocks as usize];
    assert_eq!(&saved_conf[saved_conf_start..saved_conf_end], expected);
}

/// Every strength group's record summed from the partials.
pub(crate) fn summarise(output: MeasureOutput) -> Vec<f64> {
    let mut autocov = vec![0.0f64; GROUPED_AUTOCOV_LEN];
    let (cell_partials, _) = output.partials.as_chunks::<PARTIAL_LEN>();
    for partial in cell_partials {
        let group = partial[AUTOCOV_LEN] as usize;
        for lane in 0..AUTOCOV_LEN {
            autocov[group * AUTOCOV_LEN + lane] += partial[lane] as f64;
        }
    }

    autocov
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
        blocks_x: shape.blocks_x(),
        blocks_y: shape.blocks_y(),
        step: shape.step,
        has_source,
        sigma_hint: 0.0,
    }
}

pub(super) fn mirror_of(scene: &Scene, has_source: bool) -> Vec<f64> {
    let edges = bucket_edges();
    let frame = mirror_frame(scene, has_source);
    let record = mirror_measure(&frame, &edges);

    record.autocov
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

fn assert_matches_mirror(run: MeasureRunner, scene: &Scene) -> Vec<f64> {
    let gpu_autocov = run(scene, true);
    let host_autocov = mirror_of(scene, true);
    let pixels = pixels_of(&gpu_autocov);

    assert_autocov_close(&gpu_autocov, &host_autocov);
    assert!(pixels > 0.0);

    gpu_autocov
}

/// The pixel count summed over every strength group.
fn pixels_of(autocov: &[f64]) -> f64 {
    let (records, _) = autocov.as_chunks::<AUTOCOV_LEN>();
    records.iter().map(|record| record[AUTOCOV_LEN - 1]).sum()
}

/// The RMS grain std over every accepted pixel.
pub(super) fn rms_std(autocov: &[f64]) -> f64 {
    let totals = summed_record(autocov);
    let pixels = totals[AUTOCOV_LEN - 1];
    assert!(pixels > 0.0);

    (totals[0] / pixels).sqrt()
}

/// `R(0, 3) / R(0, 0)` with both lags summed over every strength group.
fn lag_3_ratio(autocov: &[f64]) -> f64 {
    let totals = summed_record(autocov);
    assert!(totals[0] > 0.0);

    totals[LAG_RIGHT_3] / totals[0]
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

pub(crate) fn check_measure_matches_the_mirror_on_flat_grain(run: MeasureRunner) {
    let scene = flat_scene((0, 0), &[]);
    let autocov = assert_matches_mirror(run, &scene);

    assert!(pixels_of(&autocov) > 0.0);
}

pub(crate) fn check_measure_matches_the_mirror_on_a_ragged_frame(run: MeasureRunner) {
    let scene = moving_scene(RAGGED);
    let autocov = assert_matches_mirror(run, &scene);

    assert!(pixels_of(&autocov) > 0.0);
}

pub(crate) fn check_chroma_measure_matches_the_mirror_on_flat_grain(run: MeasureRunner) {
    let flat = flat_scene((0, 0), &[]);
    let scene = on_channel(flat, 1, false);
    let autocov = assert_matches_mirror(run, &scene);

    assert!(pixels_of(&autocov) > 0.0);
}

pub(crate) fn check_chroma_measure_ignores_the_luma_band(run: MeasureRunner) {
    let flat = flat_scene((0, 0), &[]);
    let dark = lowered(flat, DARK_LEVEL);
    let unbanded = on_channel(dark, 1, false);
    let flat_again = flat_scene((0, 0), &[]);
    let dark_again = lowered(flat_again, DARK_LEVEL);
    let banded = on_channel(dark_again, 1, true);

    let unbanded_autocov = assert_matches_mirror(run, &unbanded);
    let banded_autocov = run(&banded, true);

    assert!(pixels_of(&unbanded_autocov) > 0.0);
    assert!(banded_autocov.iter().all(|&sum| sum == 0.0));
}

pub(crate) fn check_luma_measure_reads_channel_zero_of_two(run: MeasureRunner) {
    let single = moving_scene(PLAIN);
    let moving = moving_scene(PLAIN);
    let paired = on_channel(moving, 0, true);

    let single_autocov = run(&single, true);
    let paired_autocov = assert_matches_mirror(run, &paired);

    assert_autocov_close(&paired_autocov, &single_autocov);
}

pub(crate) fn check_flicker_leaves_the_record_unchanged(run: MeasureRunner) {
    let steady = flat_scene((0, 0), &[]);
    let unflickered = flat_scene((0, 0), &[]);
    let flickered = with_flicker(unflickered);
    let steady_autocov = run(&steady, true);
    let flicker_autocov = run(&flickered, true);
    let host_autocov = mirror_of(&flickered, true);
    let steady_ratio = lag_3_ratio(&steady_autocov);
    let flicker_ratio = lag_3_ratio(&flicker_autocov);

    assert_autocov_close(&flicker_autocov, &host_autocov);
    assert_eq!(pixels_of(&flicker_autocov), pixels_of(&steady_autocov));
    assert!(
        (flicker_ratio - steady_ratio).abs() < 0.02,
        "{flicker_ratio} vs {steady_ratio}"
    );
    assert!(flicker_ratio < 0.1, "{flicker_ratio}");
}

pub(crate) fn check_followed_motion_measures_the_same_grain_as_a_still_pair(run: MeasureRunner) {
    let still = scene_with(PLAIN, (0, 0), true, &[]);
    let moved = scene_with(PLAIN, (10, -2), true, &[]);
    let mut ignored = scene_with(PLAIN, (10, -2), true, &[]);
    ignored.source_mv.fill((0.0, 0.0));

    let still_autocov = run(&still, true);
    let moved_autocov = run(&moved, true);
    let ignored_autocov = run(&ignored, true);
    let still_std = rms_std(&still_autocov);
    let moved_std = rms_std(&moved_autocov);
    let ignored_std = rms_std(&ignored_autocov);

    assert!(
        (moved_std / still_std - 1.0).abs() < 0.05,
        "{moved_std} vs {still_std}"
    );
    assert!(ignored_std > 1.2 * still_std, "{ignored_std} vs {still_std}");
}

pub(crate) fn check_a_textured_cell_is_rejected(run: MeasureRunner) {
    let plain = flat_scene((0, 0), &[]);
    let textured = flat_scene((0, 0), &[(3, 3)]);
    let plain_pixels = pixels_of(&run(&plain, true));
    let textured_pixels = pixels_of(&run(&textured, true));

    // A single textured cell at (3, 3) overlaps the 25x15 shift footprint of 12 interior cells:
    // cx in {1, 2, 3, 4} and cy in {2, 3, 4}.
    assert_eq!(textured_pixels + 12.0 * CELL_PIXELS, plain_pixels);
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

    let plain_pixels = pixels_of(&run(&plain, true));
    let empty_pixels = pixels_of(&run(&empty, true));

    assert_eq!(empty_pixels + CELL_PIXELS, plain_pixels);
}

pub(crate) fn check_a_low_confidence_cell_is_rejected(run: MeasureRunner) {
    let mut scene = flat_scene((0, 0), &[]);
    let before = pixels_of(&run(&scene, true));
    let block = PLAIN.block_at(3, 3);

    scene.source_conf[block] = 0.55;
    let accepted = pixels_of(&run(&scene, true));
    assert_eq!(accepted, before, "conf_fb = 0.55 must be accepted (>= 0.5)");

    scene.source_conf[block] = 0.45;
    let after = pixels_of(&run(&scene, true));
    assert_eq!(
        after + CELL_PIXELS,
        before,
        "conf_fb = 0.45 must be rejected (< 0.5)"
    );
}

pub(crate) fn check_missing_pairs_give_zero_counts(run: MeasureRunner) {
    let scene = flat_scene((0, 0), &[]);
    let autocov = run(&scene, false);

    assert!(autocov.iter().all(|&sum| sum == 0.0));
}

pub(crate) fn check_clipped_blocks_are_rejected(run: MeasureRunner) {
    let plain = flat_scene((0, 0), &[]);
    let mut clipped = flat_scene((0, 0), &[]);
    fill_cell_row(&mut clipped, 0, 0.0);
    fill_cell_row(&mut clipped, 2, 1.0);

    let plain_pixels = pixels_of(&run(&plain, true));
    let gpu_autocov = run(&clipped, true);
    let host_autocov = mirror_of(&clipped, true);
    let interior_per_row = (PLAIN.cells_x() - 2) as f64;
    let clipped_pixels = pixels_of(&gpu_autocov);

    assert_autocov_close(&gpu_autocov, &host_autocov);
    // Clipping rows 0 and 2 rejects rows 0, 1, 2, and 3 because row 1 overlaps rows 0 and 2,
    // and row 3's 2-px top shift margin overlaps row 2.
    assert_eq!(
        clipped_pixels + 4.0 * interior_per_row * CELL_PIXELS,
        plain_pixels
    );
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

    let eight_autocov = run(&eight, true);
    let ten_autocov = run(&ten, true);

    assert_groups_close(&eight_autocov, &ten_autocov, 0.05);
}

/// Checks the records hold the same pixels, with each group's per-pixel lags within `tolerance`.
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
pub(super) fn summed_record(autocov: &[f64]) -> Vec<f64> {
    let mut summed = vec![0.0f64; AUTOCOV_LEN];
    let (records, _) = autocov.as_chunks::<AUTOCOV_LEN>();
    for record in records {
        for (total, &value) in summed.iter_mut().zip(record) {
            *total += value;
        }
    }

    summed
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
