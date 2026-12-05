use std::collections::BTreeSet;

use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, GRADIENT, LEVEL, LUMA};
use crate::noise::scene::window::{CellHistory, CutHistory, FRAME_SAMPLE_CELLS, cell_sample, window_samples};

const RADIUS: u32 = 8;

/// A history store long enough that no test frame is overwritten.
const CAPACITY: usize = 32;

/// Readings of a `columns` by `rows` grid, each cell's luma the frame and gradient its index.
fn frame_readings(columns: u32, rows: u32, frame: u64) -> Vec<f32> {
    let cells = (columns * rows) as usize;
    let mut readings = vec![0.0; cells * FIELDS as usize];

    let (cell_readings, _) = readings.as_chunks_mut::<{ FIELDS as usize }>();
    for (cell, reading) in cell_readings.iter_mut().enumerate() {
        reading[LEVEL as usize] = 1.0;
        reading[LUMA as usize] = frame as f32;
        reading[GRADIENT as usize] = cell as f32;
        reading[CB as usize] = 128.0;
        reading[CR as usize] = 128.0;
    }

    readings
}

/// A 4 by 4 cell history of `frames`, with every pair between them recorded and `cut_before` cut.
fn histories(frames: std::ops::RangeInclusive<u64>, cut_before: Option<u64>) -> (CellHistory, CutHistory) {
    let mut cells = CellHistory::new(4, 4, CAPACITY);
    let mut cuts = CutHistory::new(CAPACITY);
    let first = *frames.start();

    for frame in frames {
        let readings = frame_readings(4, 4, frame);
        cells.record(frame, readings);

        if frame > first {
            let cut = cut_before == Some(frame);
            cuts.record(frame, cut);
        }
    }

    (cells, cuts)
}

fn window_frames(centre: u64, cells: &CellHistory, cuts: &CutHistory) -> BTreeSet<u64> {
    let samples = window_samples(centre, cells, cuts, RADIUS);

    samples.iter().map(|sample| sample.luma as u64).collect()
}

#[test]
fn window_reaches_the_radius_inside_a_scene() {
    let (cells, cuts) = histories(0..=30, None);

    let frames = window_frames(12, &cells, &cuts);
    let expected: BTreeSet<u64> = (4..=20).collect();
    assert_eq!(frames, expected);
}

#[test]
fn window_stops_at_a_cut() {
    let (cells, cuts) = histories(0..=16, Some(6));

    let frames = window_frames(8, &cells, &cuts);
    let expected: BTreeSet<u64> = (6..=16).collect();
    assert_eq!(frames, expected);

    let before = window_frames(4, &cells, &cuts);
    let expected_before: BTreeSet<u64> = (0..=5).collect();
    assert_eq!(before, expected_before);
}

#[test]
fn window_stops_at_a_stream_boundary() {
    let (cells, cuts) = histories(3..=12, None);

    let frames = window_frames(4, &cells, &cuts);
    let expected: BTreeSet<u64> = (3..=12).collect();
    assert_eq!(frames, expected);
}

#[test]
fn window_stops_before_a_frame_with_no_readings() {
    let (cells, mut cuts) = histories(3..=12, None);
    cuts.record(13, false);

    let frames = window_frames(8, &cells, &cuts);
    let expected: BTreeSet<u64> = (3..=12).collect();
    assert_eq!(frames, expected);
}

#[test]
fn window_stops_at_a_pair_with_no_flag() {
    let mut cells = CellHistory::new(4, 4, CAPACITY);
    let mut cuts = CutHistory::new(CAPACITY);
    for frame in 0..=16 {
        let readings = frame_readings(4, 4, frame);
        cells.record(frame, readings);

        let flagged = frame > 0 && frame != 6 && frame != 11;
        if flagged {
            cuts.record(frame, false);
        }
    }

    let frames = window_frames(8, &cells, &cuts);
    let expected: BTreeSet<u64> = (6..=10).collect();
    assert_eq!(frames, expected);
}

#[test]
fn missing_centre_gives_an_empty_window() {
    let (cells, cuts) = histories(3..=12, None);

    let samples = window_samples(20, &cells, &cuts, RADIUS);
    assert!(samples.is_empty());
}

#[test]
fn history_forgets_overwritten_frames() {
    let (cells, _) = histories(0..=40, None);

    assert!(cells.readings(8).is_none());
    assert!(cells.readings(40).is_some());
}

#[test]
fn subsample_keeps_the_same_cells_every_frame() {
    let (columns, rows) = (240, 135);
    let mut cells = CellHistory::new(columns, rows, CAPACITY);
    let mut cuts = CutHistory::new(CAPACITY);
    for frame in 0..2 {
        let readings = frame_readings(columns, rows, frame);
        cells.record(frame, readings);
    }

    cuts.record(1, false);

    let samples = window_samples(0, &cells, &cuts, 1);
    let (first, second) = samples.split_at(samples.len() / 2);
    let per_frame = first.len();
    assert!(per_frame <= FRAME_SAMPLE_CELLS, "{per_frame} cells per frame");
    assert!(
        per_frame > FRAME_SAMPLE_CELLS * 3 / 4,
        "{per_frame} cells per frame"
    );

    let first_cells: Vec<f32> = first.iter().map(|sample| sample.gradient).collect();
    let second_cells: Vec<f32> = second.iter().map(|sample| sample.gradient).collect();
    assert_eq!(first_cells, second_cells);
}

#[test]
fn small_grids_keep_every_cell() {
    let (cells, cuts) = histories(0..=0, None);

    let samples = window_samples(0, &cells, &cuts, RADIUS);
    assert_eq!(samples.len(), 16);
}

#[test]
fn samples_read_saturation_and_hue() {
    let mut reading = vec![0.0; FIELDS as usize];
    reading[CB as usize] = 128.0 + 56.0;
    reading[CR as usize] = 128.0;

    let sample = cell_sample(&reading);
    assert!((sample.saturation - 0.5).abs() < 1.0e-6);
    assert!((sample.hue_cos - 0.5).abs() < 1.0e-6);
    assert!(sample.hue_sin.abs() < 1.0e-6);

    reading[CB as usize] = 128.0;
    reading[CR as usize] = 128.0 + 224.0;

    let saturated = cell_sample(&reading);
    assert_eq!(saturated.saturation, 1.0);
    assert!((saturated.hue_sin - 1.0).abs() < 1.0e-6);
}
