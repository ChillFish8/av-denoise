#![cfg(any(feature = "vulkan", feature = "metal"))]

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::cases::{
    PersistCase,
    PersistOutput,
    PersistRunner,
    Plane,
    ProjectCase,
    ProjectFrame,
    ProjectRunner,
};
use super::synthetic::gaussian_field;
use crate::nl4d::grain::chunk::GrainChunk;
use crate::nl4d::grain::consts::{
    CELL,
    CHROMA_RECORD_LEN,
    CHUNK_FRAMES,
    CLIP_HIGH,
    CLIP_LOW,
    FLAT_RANGE,
    FRAME_RECORD_LEN,
    HISTORY_ENTRY_LEN,
    HISTORY_FRAMES,
    LAG_RECORD_LEN,
    LUMA_HIGH,
    LUMA_LOW,
    PATTERNS,
    PERSIST_BLOCK_CELLS,
    PERSIST_THREADS,
    PERSISTENCE_LAGS,
    PROJECTIONS,
    REDUCE_THREADS,
};
use crate::nl4d::grain::persistence::{pattern_words, persistence_partials_len};
use crate::nl4d::grain::report::{FrameGrain, frame_rows};
use crate::nl4d::grain::segment::SceneGrain;
use crate::nl4d::grain::{GrainExport, GrainGeometry, GrainParts, MeasuredPlanes};
use crate::nl4d::kernels::{grain_persist, grain_persist_reduce, grain_project};

const SIZE: u32 = 128;
const PIXELS: usize = (SIZE * SIZE) as usize;
const CELLS_X: u32 = SIZE / CELL;
const CELLS: usize = (CELLS_X * CELLS_X) as usize;
const CELL_PIXELS: usize = (CELL * CELL) as usize;
const FLAT: f32 = 0.5;
const GRAIN_CODES: f64 = 3.0;
pub(crate) const GRAIN: f32 = (GRAIN_CODES / 255.0) as f32;
/// The step a denoised edge adds to the right half of a cell.
const EDGE_STEP: f32 = 10.0 / 255.0;
/// Frames in a scene, long enough that every lag of [MID_ROW] has both sides.
const SCENE_FRAMES: u32 = 20;
const MID_ROW: usize = 9;
/// How far the shifted grain moves each frame, in pixels.
const GRAIN_SHIFT: u32 = 3;
/// Frames a refreshed grain field is held for.
const HOLD_FRAMES: u32 = 3;
const TOLERANCE: f64 = 1e-4;
/// The size of a typical projection, the floor under the projection tolerance.
const PROJECTION_SCALE: f64 = 0.1;
const MOTION_STEP: u32 = 8;
const LUMA_PASS: GrainParts = GrainParts {
    planes: MeasuredPlanes::Luma,
    noise: false,
};
const SQUARE: Plane = Plane {
    width: SIZE,
    height: SIZE,
};
/// A frame of 2304 cells, so the persist kernel covers several blocks and a partial last one.
const WIDE: Plane = Plane {
    width: 512,
    height: 288,
};
const WEAK_GRAIN_CODES: f64 = 1.0;
/// How far a ramp rises across one cell's width, in codes.
const RAMP_CODES: f32 = 4.0;
/// A denoised luma under the luma gate and a source luma under it but above the clip gate.
const DARK_LUMA: f32 = 10.0 / 255.0;
const DARK_SOURCE: f32 = 12.0 / 255.0;
/// A denoised luma over the luma gate.
const BRIGHT_LUMA: f32 = 245.0 / 255.0;

fn make_client() -> Client {
    crate::tests::compilation_cache::install_test_compilation_cache();
    crate::testing::test_client()
}

fn pattern_sign(projection: usize, x: u32, y: u32) -> f64 {
    let bit = (PATTERNS[projection] >> (y * CELL + x)) & 1;
    if bit == 1 { 1.0 } else { -1.0 }
}

/// Runs the project kernel's maths on the host, one history entry per cell.
fn mirror_project(width: u32, height: u32, source: &[f32], denoised: &[f32]) -> Vec<f32> {
    let cells_x = width / CELL;
    let cells_y = height / CELL;
    let mut history = Vec::with_capacity((cells_x * cells_y) as usize * HISTORY_ENTRY_LEN);

    for cell_y in 0..cells_y {
        for cell_x in 0..cells_x {
            let mut projections = [0.0f64; PROJECTIONS];
            let mut clean_sum = 0.0f64;
            let mut clean_low = f32::INFINITY;
            let mut clean_high = f32::NEG_INFINITY;
            let mut source_low = f32::INFINITY;
            let mut source_high = f32::NEG_INFINITY;

            for local_y in 0..CELL {
                for local_x in 0..CELL {
                    let x = cell_x * CELL + local_x;
                    let y = cell_y * CELL + local_y;
                    let index = (y * width + x) as usize;
                    let luma = source[index];
                    let clean = denoised[index];

                    for (projection, sum) in projections.iter_mut().enumerate() {
                        let sign = pattern_sign(projection, local_x, local_y);
                        *sum += sign * luma as f64;
                    }

                    clean_sum += clean as f64;
                    clean_low = clean_low.min(clean);
                    clean_high = clean_high.max(clean);
                    source_low = source_low.min(luma);
                    source_high = source_high.max(luma);
                }
            }

            let mean = (clean_sum / CELL_PIXELS as f64) as f32;
            let flat = clean_high - clean_low < FLAT_RANGE
                && mean > LUMA_LOW
                && mean < LUMA_HIGH
                && source_low >= CLIP_LOW
                && source_high <= CLIP_HIGH;

            for sum in projections {
                history.push(sum as f32);
            }

            let flag = if flat { 1.0 } else { 0.0 };
            history.push(flag);
        }
    }

    history
}

/// Runs the persist kernel's maths on the host for one pair of history slots.
fn mirror_persist(now: &[f32], earlier: &[f32]) -> [f64; LAG_RECORD_LEN] {
    let auto_scale = 1.0 / (2 * PROJECTIONS * CELL_PIXELS) as f64;
    let cross_scale = 1.0 / (PROJECTIONS * CELL_PIXELS) as f64;
    let mut sums = [0.0f64; LAG_RECORD_LEN];

    let (now_entries, _) = now.as_chunks::<HISTORY_ENTRY_LEN>();
    let (earlier_entries, _) = earlier.as_chunks::<HISTORY_ENTRY_LEN>();
    for (now_entry, earlier_entry) in now_entries.iter().zip(earlier_entries) {
        let both_flat = now_entry[PROJECTIONS] > 0.5 && earlier_entry[PROJECTIONS] > 0.5;
        if !both_flat {
            continue;
        }

        let mut squares = 0.0f64;
        let mut products = 0.0f64;
        for (&now_value, &earlier_value) in now_entry.iter().zip(earlier_entry).take(PROJECTIONS) {
            let now_value = now_value as f64;
            let earlier_value = earlier_value as f64;
            squares += now_value * now_value + earlier_value * earlier_value;
            products += now_value * earlier_value;
        }

        sums[0] += 1.0;
        sums[1] += squares * auto_scale;
        sums[2] += products * cross_scale;
    }

    sums
}

fn unit_grain(seed: u64) -> Vec<f32> {
    unit_grain_on(SQUARE, seed)
}

/// Unit Gaussian samples over one frame.
pub(crate) fn unit_grain_on(plane: Plane, seed: u64) -> Vec<f32> {
    let field = gaussian_field(plane.width as usize, plane.height as usize, seed);
    field.iter().map(|&sample| sample as f32).collect()
}

/// A flat frame the size of the first grain field, with each field added at its std.
pub(crate) fn frame_of(layers: &[(&[f32], f32)]) -> Vec<f32> {
    let pixels = layers[0].0.len();
    let mut frame = vec![FLAT; pixels];
    for &(field, sigma) in layers {
        for (value, &sample) in frame.iter_mut().zip(field) {
            *value += sigma * sample;
        }
    }

    frame
}

fn fresh_frames(count: u32) -> Vec<Vec<f32>> {
    (0..count)
        .map(|index| {
            let grain = unit_grain(1000 + index as u64);
            frame_of(&[(&grain, GRAIN)])
        })
        .collect()
}

fn static_frames(count: u32) -> Vec<Vec<f32>> {
    let grain = unit_grain(7);
    let frame = frame_of(&[(&grain, GRAIN)]);

    vec![frame; count as usize]
}

fn held_frames(count: u32) -> Vec<Vec<f32>> {
    (0..count)
        .map(|index| {
            let grain = unit_grain(2000 + (index / HOLD_FRAMES) as u64);
            frame_of(&[(&grain, GRAIN)])
        })
        .collect()
}

fn half_fixed_frames(count: u32) -> Vec<Vec<f32>> {
    half_fixed_frames_on(SQUARE, count)
}

/// A fixed field and a fresh field of equal variance, `GRAIN` std in all.
fn half_fixed_frames_on(plane: Plane, count: u32) -> Vec<Vec<f32>> {
    let half_sigma = GRAIN * std::f32::consts::FRAC_1_SQRT_2;
    let fixed = unit_grain_on(plane, 11);

    (0..count)
        .map(|index| {
            let fresh = unit_grain_on(plane, 3000 + index as u64);
            frame_of(&[(&fixed, half_sigma), (&fresh, half_sigma)])
        })
        .collect()
}

/// One grain field moving right by [GRAIN_SHIFT] pixels each frame.
fn shifted_frames(count: u32) -> Vec<Vec<f32>> {
    let field_width = SIZE + GRAIN_SHIFT * count;
    let field = gaussian_field(field_width as usize, SIZE as usize, 13);

    (0..count)
        .map(|index| {
            let offset = index * GRAIN_SHIFT;
            let mut frame = Vec::with_capacity(PIXELS);
            for y in 0..SIZE {
                let start = (y * field_width + offset) as usize;
                let row = &field[start..start + SIZE as usize];
                let values = row.iter().map(|&sample| FLAT + GRAIN * sample as f32);
                frame.extend(values);
            }

            frame
        })
        .collect()
}

/// A horizontal ramp around [FLAT] rising [RAMP_CODES] across each cell's width.
fn ramp() -> Vec<f32> {
    let slope = RAMP_CODES / ((CELL - 1) as f32 * 255.0);
    let centre = (SIZE / 2) as f32;
    let mut values = Vec::with_capacity(PIXELS);
    for _ in 0..SIZE {
        for x in 0..SIZE {
            let value = FLAT + (x as f32 - centre) * slope;
            values.push(value);
        }
    }

    values
}

/// Fresh weak grain each frame over the same ramp.
fn ramp_frames(count: u32) -> Vec<Vec<f32>> {
    let base = ramp();
    let sigma = (WEAK_GRAIN_CODES / 255.0) as f32;

    (0..count)
        .map(|index| {
            let grain = unit_grain(4000 + index as u64);
            let values = base.iter().zip(&grain);
            values.map(|(&value, &sample)| value + sigma * sample).collect()
        })
        .collect()
}

fn flat_output() -> Vec<f32> {
    vec![FLAT; PIXELS]
}

/// Fills every pixel of each listed cell with `value`.
fn with_cells_filled(frame: &[f32], cells: &[(u32, u32)], value: f32) -> Vec<f32> {
    let mut changed = frame.to_vec();
    for &(cell_x, cell_y) in cells {
        for y in cell_y * CELL..(cell_y + 1) * CELL {
            for x in cell_x * CELL..(cell_x + 1) * CELL {
                changed[(y * SIZE + x) as usize] = value;
            }
        }
    }

    changed
}

fn edged_output(cells: &[(u32, u32)]) -> Vec<f32> {
    edged_output_on(SQUARE, cells)
}

/// A flat output with a step across the right half of each listed cell.
pub(crate) fn edged_output_on(plane: Plane, cells: &[(u32, u32)]) -> Vec<f32> {
    let mut output = vec![FLAT; plane.pixels()];
    for &(cell_x, cell_y) in cells {
        for y in cell_y * CELL..(cell_y + 1) * CELL {
            for x in cell_x * CELL + CELL / 2..(cell_x + 1) * CELL {
                output[(y * plane.width + x) as usize] += EDGE_STEP;
            }
        }
    }

    output
}

/// Sets the first pixel of each listed cell to `value`.
fn with_pixels_set(frame: &[f32], cells: &[(u32, u32)], value: f32) -> Vec<f32> {
    let mut changed = frame.to_vec();
    for &(cell_x, cell_y) in cells {
        let index = (cell_y * CELL * SIZE + cell_x * CELL) as usize;
        changed[index] = value;
    }

    changed
}

fn quantised(frames: &[Vec<f32>], max_code: f32) -> Vec<Vec<f32>> {
    frames
        .iter()
        .map(|frame| {
            frame
                .iter()
                .map(|&value| (value * max_code).round() / max_code)
                .collect()
        })
        .collect()
}

fn geometry() -> GrainGeometry {
    GrainGeometry {
        width: SIZE,
        height: SIZE,
        channels: 1,
        blocks_x: SIZE / MOTION_STEP,
        blocks_y: SIZE / MOTION_STEP,
        step: MOTION_STEP,
        ring_frames: 1,
    }
}

fn upload(client: &Client, values: &[f32]) -> Handle {
    let bytes = f32::as_bytes(values);
    client.create_from_slice(bytes)
}

fn measure_frame(client: &Client, export: &mut GrainExport, source: &[f32], denoised: &[f32]) {
    let input = upload(client, source);
    let output = upload(client, denoised);
    let outputs = [output.clone(), output];

    export.measure(client, &input, &outputs, 0, None, 0, 0);
}

/// Measures one stream, each frame against its own denoised output.
fn measure_stream(client: &Client, export: &mut GrainExport, frames: &[Vec<f32>], outputs: &[Vec<f32>]) {
    for (source, denoised) in frames.iter().zip(outputs) {
        measure_frame(client, export, source, denoised);
    }
}

/// Measures one stream against flat outputs and drains its chunks.
fn chunks_of(frames: &[Vec<f32>]) -> Vec<GrainChunk> {
    let flat = flat_output();
    let outputs = vec![flat; frames.len()];

    chunks_with_outputs(frames, &outputs)
}

fn chunks_with_outputs(frames: &[Vec<f32>], outputs: &[Vec<f32>]) -> Vec<GrainChunk> {
    let client = make_client();
    let geometry = geometry();
    let mut export = GrainExport::new(&client, geometry, LUMA_PASS);

    measure_stream(&client, &mut export, frames, outputs);

    export.drain(&client).expect("drain")
}

fn rows_of(frames: &[Vec<f32>]) -> Vec<FrameGrain> {
    let chunks = chunks_of(frames);

    rows_from(chunks)
}

fn rows_from(chunks: Vec<GrainChunk>) -> Vec<FrameGrain> {
    let scene = SceneGrain {
        first_frame: 0,
        chunks,
        chroma_chunks: Vec::new(),
    };

    frame_rows(&[scene])
}

fn all_records(chunks: &[GrainChunk]) -> Vec<f64> {
    chunks
        .iter()
        .flat_map(|chunk| chunk.frame_records.iter().copied())
        .collect()
}

/// The `[cells, auto, cross]` sums of one frame's record at a lag from 1.
fn lag_sums(records: &[f64], frame: usize, lag: usize) -> [f64; LAG_RECORD_LEN] {
    let start = frame * FRAME_RECORD_LEN + (lag - 1) * LAG_RECORD_LEN;
    let sums = &records[start..start + LAG_RECORD_LEN];

    [sums[0], sums[1], sums[2]]
}

/// Each frame's lag 1 cell count.
fn lag_one_cells(records: &[f64]) -> Vec<f64> {
    let (frame_records, _) = records.as_chunks::<FRAME_RECORD_LEN>();

    frame_records.iter().map(|record| record[0]).collect()
}

fn persistence_of(row: &FrameGrain) -> [f64; PERSISTENCE_LAGS] {
    row.persistence
        .map(|reading| reading.expect("every lag should have a reading"))
}

/// The mean persistence of each lag over every row that reads it.
fn mean_persistence(rows: &[FrameGrain]) -> [f64; PERSISTENCE_LAGS] {
    let mut means = [0.0; PERSISTENCE_LAGS];
    for (lag_index, mean) in means.iter_mut().enumerate() {
        let readings: Vec<f64> = rows.iter().filter_map(|row| row.persistence[lag_index]).collect();
        assert!(!readings.is_empty());

        let total: f64 = readings.iter().sum();
        *mean = total / readings.len() as f64;
    }

    means
}

fn assert_close(actual: f64, expected: f64, scale: f64) {
    let limit = TOLERANCE * expected.abs().max(scale);
    assert!(
        (actual - expected).abs() <= limit,
        "{actual} is not within {limit} of {expected}"
    );
}

/// Projects every frame of `case` on CubeCL.
pub(crate) fn project_on_cubecl(case: &ProjectCase) -> Vec<f32> {
    let client = make_client();
    let plane = case.plane;
    let zeros = vec![0.0f32; plane.history_len()];
    let history = upload(&client, &zeros);
    let words = pattern_words();
    let patterns_bytes = u32::as_bytes(&words);
    let patterns = client.create_from_slice(patterns_bytes);
    let samples = plane.pixels() * case.channels as usize;

    for frame in &case.frames {
        let input = upload(&client, &frame.source);
        let output = upload(&client, &frame.denoised);

        unsafe {
            grain_project::launch_unchecked(
                &client,
                CubeCount::new_2d(plane.cells_x(), plane.height / CELL),
                CubeDim::new_2d(CELL, CELL),
                case.channels as usize,
                BufferArg::from_raw_parts(input, samples),
                BufferArg::from_raw_parts(output, samples),
                BufferArg::from_raw_parts(patterns.clone(), words.len()),
                BufferArg::from_raw_parts(history.clone(), plane.history_len()),
                0u32,
                frame.slot,
                plane.width,
                plane.height,
                case.channels,
                case.channel,
                case.luma_band,
            );
        }
    }

    read_floats(&client, history)
}

/// Sums every lag of `case` on CubeCL and adds them into its record.
pub(crate) fn persist_on_cubecl(case: &PersistCase) -> PersistOutput {
    let client = make_client();
    let plane = case.plane;
    let history = upload(&client, &case.history);
    let zeros = vec![0.0f32; case.record_len];
    let record = upload(&client, &zeros);
    let cells = plane.cells() as u32;
    let blocks = cells.div_ceil(PERSIST_BLOCK_CELLS);
    let lags = case.lags;
    let partials_len = persistence_partials_len(plane.width, plane.height, lags as usize) as usize;
    let partials = client.empty(partials_len * size_of::<f32>());

    unsafe {
        grain_persist::launch_unchecked(
            &client,
            CubeCount::new_2d(blocks, lags),
            CubeDim::new_1d(PERSIST_THREADS),
            BufferArg::from_raw_parts(history, plane.history_len()),
            BufferArg::from_raw_parts(partials.clone(), partials_len),
            case.now_slot,
            cells,
            blocks,
        );

        grain_persist_reduce::launch_unchecked(
            &client,
            CubeCount::new_1d(lags),
            CubeDim::new_1d(REDUCE_THREADS),
            BufferArg::from_raw_parts(partials.clone(), partials_len),
            BufferArg::from_raw_parts(record.clone(), case.record_len),
            case.record_offset,
            blocks,
        );
    }

    let partials = read_floats(&client, partials);
    let record = read_floats(&client, record);

    PersistOutput { partials, record }
}

fn read_floats(client: &Client, handle: Handle) -> Vec<f32> {
    let bytes = client.read_one(handle).expect("readback");
    f32::from_bytes(&bytes).to_vec()
}

fn slot_values(history: &[f32], slot: u32) -> &[f32] {
    let slot_len = CELLS * HISTORY_ENTRY_LEN;
    let start = slot as usize * slot_len;

    &history[start..start + slot_len]
}

#[test]
fn every_pattern_is_balanced_ramp_free_and_distinct() {
    let full = u64::MAX;
    for (index, &pattern) in PATTERNS.iter().enumerate() {
        let mut x_moment = 0.0;
        let mut y_moment = 0.0;
        for y in 0..CELL {
            for x in 0..CELL {
                let sign = pattern_sign(index, x, y);
                x_moment += sign * x as f64;
                y_moment += sign * y as f64;
            }
        }

        assert_eq!(pattern.count_ones(), 32, "pattern {index}");
        assert_eq!(x_moment, 0.0, "pattern {index}");
        assert_eq!(y_moment, 0.0, "pattern {index}");

        for &other in &PATTERNS[index + 1..] {
            assert_ne!(pattern, other);
            assert_ne!(pattern, other ^ full);
        }
    }
}

#[test]
fn every_pattern_ignores_curved_shading() {
    for index in 0..PATTERNS.len() {
        let mut x_curve = 0.0;
        let mut y_curve = 0.0;
        for y in 0..CELL {
            for x in 0..CELL {
                let sign = pattern_sign(index, x, y);
                x_curve += sign * (x * x) as f64;
                y_curve += sign * (y * y) as f64;
            }
        }

        assert_eq!(x_curve, 0.0, "pattern {index}");
        assert_eq!(y_curve, 0.0, "pattern {index}");
    }
}

#[test]
fn projections_and_flags_match_the_mirror() {
    check_projections_and_flags_match_the_mirror(project_on_cubecl);
}

pub(crate) fn check_projections_and_flags_match_the_mirror(project: ProjectRunner) {
    let grain = unit_grain(21);
    let frame = frame_of(&[(&grain, GRAIN)]);
    let high_cells = [(2, 3), (9, 9)];
    let low_cells = [(4, 4)];
    let edged_cells = [(0, 0), (5, 7), (15, 15)];
    let clipped_frame = with_pixels_set(&frame, &high_cells, 1.0);
    let source = with_pixels_set(&clipped_frame, &low_cells, 0.0);
    let denoised = edged_output(&edged_cells);
    let left_out = high_cells.len() + low_cells.len() + edged_cells.len();
    let slot = 4;
    let case = ProjectCase::luma(SQUARE, &source, &denoised, slot);

    let gpu_history = project(&case);

    let gpu_slot = slot_values(&gpu_history, slot);
    let expected = mirror_project(SIZE, SIZE, &source, &denoised);
    let (expected_entries, _) = expected.as_chunks::<HISTORY_ENTRY_LEN>();
    let flagged = expected_entries
        .iter()
        .filter(|entry| entry[PROJECTIONS] == 1.0)
        .count();

    assert_eq!(flagged, CELLS - left_out);
    for (&actual, &wanted) in gpu_slot.iter().zip(&expected) {
        assert_close(actual as f64, wanted as f64, PROJECTION_SCALE);
    }
}

#[test]
fn the_luma_gate_reads_the_denoised_output() {
    check_the_luma_gate_reads_the_denoised_output(project_on_cubecl);
}

pub(crate) fn check_the_luma_gate_reads_the_denoised_output(project: ProjectRunner) {
    let dark_cells = [(1, 1), (8, 3)];
    let bright_cells = [(5, 12)];
    let dark_source_cell = (10, 10);
    let grain = unit_grain(23);
    let frame = frame_of(&[(&grain, GRAIN)]);
    let source = with_cells_filled(&frame, &[dark_source_cell], DARK_SOURCE);
    let flat = flat_output();
    let dark_output = with_cells_filled(&flat, &dark_cells, DARK_LUMA);
    let denoised = with_cells_filled(&dark_output, &bright_cells, BRIGHT_LUMA);
    let slot = 0;
    let case = ProjectCase::luma(SQUARE, &source, &denoised, slot);

    let gpu_history = project(&case);

    let gpu_slot = slot_values(&gpu_history, slot);
    let (gpu_entries, _) = gpu_slot.as_chunks::<HISTORY_ENTRY_LEN>();
    let expected = mirror_project(SIZE, SIZE, &source, &denoised);
    let (expected_entries, _) = expected.as_chunks::<HISTORY_ENTRY_LEN>();
    let flag_at =
        |(cell_x, cell_y): (u32, u32)| gpu_entries[(cell_y * CELLS_X + cell_x) as usize][PROJECTIONS];
    let flagged = gpu_entries
        .iter()
        .filter(|entry| entry[PROJECTIONS] == 1.0)
        .count();
    let left_out = dark_cells.len() + bright_cells.len();

    assert_eq!(flagged, CELLS - left_out);
    assert!(dark_cells.iter().all(|&cell| flag_at(cell) == 0.0));
    assert!(bright_cells.iter().all(|&cell| flag_at(cell) == 0.0));
    assert_eq!(flag_at(dark_source_cell), 1.0);
    for (gpu_entry, expected_entry) in gpu_entries.iter().zip(expected_entries) {
        assert_eq!(gpu_entry[PROJECTIONS], expected_entry[PROJECTIONS]);
    }
}

#[test]
fn sums_match_the_mirror_at_every_lag() {
    check_sums_match_the_mirror_at_every_lag(project_on_cubecl, persist_on_cubecl);
}

pub(crate) fn check_sums_match_the_mirror_at_every_lag(project: ProjectRunner, persist: PersistRunner) {
    let frames = half_fixed_frames_on(WIDE, HISTORY_FRAMES);
    let first_slot = 5;
    let mut expected_slots = Vec::with_capacity(frames.len());
    let mut projected = Vec::with_capacity(frames.len());

    for (index, frame) in frames.iter().enumerate() {
        let edged_cells = [(index as u32, 2), (3, index as u32)];
        let denoised = edged_output_on(WIDE, &edged_cells);
        let slot = (first_slot + index as u32) % HISTORY_FRAMES;
        let expected = mirror_project(WIDE.width, WIDE.height, frame, &denoised);
        expected_slots.push(expected);

        projected.push(ProjectFrame {
            source: frame.clone(),
            denoised,
            slot,
        });
    }

    let project_case = ProjectCase {
        plane: WIDE,
        channels: 1,
        channel: 0,
        luma_band: true,
        frames: projected,
    };
    let history = project(&project_case);

    // The sums land in the third of three frame records.
    let record_frame = 2;
    let now_slot = (first_slot + HISTORY_FRAMES - 1) % HISTORY_FRAMES;
    let record_offset = (record_frame * FRAME_RECORD_LEN) as u32;
    let persist_case = PersistCase {
        plane: WIDE,
        history,
        now_slot,
        lags: PERSISTENCE_LAGS as u32,
        record_offset,
        record_len: (record_frame + 1) * FRAME_RECORD_LEN,
    };

    let output = persist(&persist_case);

    let records: Vec<f64> = output.record.iter().map(|&value| value as f64).collect();
    let newest = expected_slots.last().expect("nine frames");

    for lag in 1..=PERSISTENCE_LAGS {
        let earlier = &expected_slots[expected_slots.len() - 1 - lag];
        let wanted = mirror_persist(newest, earlier);
        let [cells, auto_sum, cross_sum] = lag_sums(&records, record_frame, lag);

        assert!(wanted[0] > 0.0);
        assert_eq!(cells, wanted[0], "lag {lag}");
        assert_close(auto_sum, wanted[1], wanted[1]);
        assert_close(cross_sum, wanted[2], wanted[1]);
    }

    let earlier_records = &records[..record_offset as usize];
    let untouched = earlier_records.iter().all(|&value| value == 0.0);
    assert!(untouched);
}

#[test]
fn fresh_grain_on_every_frame_reads_as_moving() {
    let frames = fresh_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let row = &rows[MID_ROW];
    let persistence = persistence_of(row);
    let strength = row.strength.expect("a strength reading");
    assert!(persistence.iter().all(|&share| share < 0.05), "{persistence:?}");
    assert!((strength / GRAIN_CODES - 1.0).abs() < 0.05, "strength {strength}");
}

#[test]
fn the_same_grain_on_every_frame_reads_as_static() {
    let frames = static_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let persistence = persistence_of(&rows[MID_ROW]);
    assert!(persistence.iter().all(|&share| share > 0.95), "{persistence:?}");
}

#[test]
fn grain_refreshed_every_three_frames_reads_as_slow() {
    let frames = held_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let means = mean_persistence(&rows);
    assert!((0.57..0.77).contains(&means[0]), "{means:?}");
    assert!((0.23..0.43).contains(&means[1]), "{means:?}");
    assert!(means[2..].iter().all(|&share| share < 0.05), "{means:?}");
}

#[test]
fn half_fixed_half_fresh_variance_reads_near_one_half() {
    let frames = half_fixed_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let persistence = persistence_of(&rows[MID_ROW]);
    let near_half = persistence.iter().all(|&share| (0.4..=0.6).contains(&share));
    assert!(near_half, "{persistence:?}");
}

#[test]
fn the_same_grain_shifted_by_three_pixels_reads_as_moving() {
    let frames = shifted_frames(SCENE_FRAMES);

    let rows = rows_of(&frames);

    let persistence = persistence_of(&rows[MID_ROW]);
    assert!(persistence[0] < 0.1, "{persistence:?}");
}

#[test]
fn a_static_ramp_under_grain_does_not_read_as_persistent() {
    let frames = ramp_frames(SCENE_FRAMES);
    let ramp_output = ramp();
    let outputs = vec![ramp_output; frames.len()];

    let chunks = chunks_with_outputs(&frames, &outputs);

    let rows = rows_from(chunks);
    let row = &rows[MID_ROW];
    let persistence = persistence_of(row);
    let strength = row.strength.expect("a strength reading");
    assert_eq!(row.cells as usize, 2 * CELLS);
    assert!(persistence[0] < 0.05, "{persistence:?}");
    assert!(
        (strength / WEAK_GRAIN_CODES - 1.0).abs() < 0.1,
        "strength {strength}"
    );
}

#[test]
fn a_cell_with_an_edge_in_either_denoised_frame_is_left_out() {
    let frames = static_frames(8);
    let first_edges = [(1, 1), (6, 2), (10, 12)];
    let second_edges = [(3, 3), (14, 0)];
    let flat = flat_output();
    let mut outputs = vec![flat; frames.len()];
    outputs[4] = edged_output(&first_edges);
    outputs[5] = edged_output(&second_edges);

    let chunks = chunks_with_outputs(&frames, &outputs);

    let records = all_records(&chunks);
    let lag_one_cells = lag_one_cells(&records);
    let all_cells = CELLS as f64;
    let first_count = first_edges.len() as f64;
    let second_count = second_edges.len() as f64;
    assert_eq!(lag_one_cells[3], all_cells);
    assert_eq!(lag_one_cells[4], all_cells - first_count);
    assert_eq!(lag_one_cells[5], all_cells - first_count - second_count);
    assert_eq!(lag_one_cells[6], all_cells - second_count);
    assert_eq!(lag_one_cells[7], all_cells);
}

#[test]
fn clipped_source_pixels_leave_the_cell_out() {
    let mut frames = static_frames(6);
    let high_cells = [(2, 2), (7, 11)];
    let low_cells = [(12, 4)];
    let high_frame = with_pixels_set(&frames[3], &high_cells, 1.0);
    frames[3] = with_pixels_set(&high_frame, &low_cells, 0.0);

    let chunks = chunks_of(&frames);

    let records = all_records(&chunks);
    let lag_one_cells = lag_one_cells(&records);
    let all_cells = CELLS as f64;
    let clipped = (high_cells.len() + low_cells.len()) as f64;
    assert_eq!(lag_one_cells[2], all_cells);
    assert_eq!(lag_one_cells[3], all_cells - clipped);
    assert_eq!(lag_one_cells[4], all_cells - clipped);
    assert_eq!(lag_one_cells[5], all_cells);
}

#[test]
fn eight_and_ten_bit_inputs_give_the_same_sums() {
    let frames = half_fixed_frames(10);
    let eight_bit = quantised(&frames, 255.0);
    let ten_bit = quantised(&frames, 1023.0);

    let eight_chunks = chunks_of(&eight_bit);
    let ten_chunks = chunks_of(&ten_bit);

    let eight_records = all_records(&eight_chunks);
    let ten_records = all_records(&ten_chunks);
    let last_frame = frames.len() - 1;
    for lag in 1..=PERSISTENCE_LAGS {
        let [eight_cells, eight_auto, eight_cross] = lag_sums(&eight_records, last_frame, lag);
        let [ten_cells, ten_auto, ten_cross] = lag_sums(&ten_records, last_frame, lag);

        assert_eq!(eight_cells, ten_cells);
        assert!((eight_auto / ten_auto - 1.0).abs() < 0.02, "lag {lag}");
        assert!((eight_cross - ten_cross).abs() < 0.02 * ten_auto, "lag {lag}");
    }
}

#[test]
fn the_first_frame_of_a_stream_records_nothing() {
    let frames = static_frames(3);

    let chunks = chunks_of(&frames);

    let first_record = &chunks[0].frame_records[..FRAME_RECORD_LEN];
    assert!(first_record.iter().all(|&value| value == 0.0));
}

#[test]
fn each_lag_starts_once_the_stream_is_long_enough() {
    let frames = static_frames(PERSISTENCE_LAGS as u32 + 2);

    let chunks = chunks_of(&frames);

    let records = all_records(&chunks);
    for lag in 1..=PERSISTENCE_LAGS {
        for frame in 0..lag {
            let sums = lag_sums(&records, frame, lag);
            assert_eq!(sums, [0.0; LAG_RECORD_LEN], "lag {lag}");
        }

        let [cells, auto_sum, cross_sum] = lag_sums(&records, lag, lag);
        assert_eq!(cells, CELLS as f64, "lag {lag}");
        assert!(auto_sum > 0.0);
        assert!((cross_sum / auto_sum - 1.0).abs() < 1e-3);
    }
}

#[test]
fn a_new_stream_never_compares_with_the_old_one() {
    let client = make_client();
    let geometry = geometry();
    let mut export = GrainExport::new(&client, geometry, LUMA_PASS);
    let first_stream = static_frames(5);
    let second_stream = static_frames(3);
    let flat = flat_output();
    let outputs = vec![flat; first_stream.len()];

    measure_stream(&client, &mut export, &first_stream, &outputs);
    export.reset_stream();
    measure_stream(&client, &mut export, &second_stream, &outputs);

    let chunks = export.drain(&client).expect("drain");
    assert_eq!(chunks.len(), 2);

    let second_records = &chunks[1].frame_records;
    let first_record = &second_records[..FRAME_RECORD_LEN];
    let [lag_two_cells, _, _] = lag_sums(second_records, 2, 2);
    let lag_three = lag_sums(second_records, 2, 3);
    assert!(first_record.iter().all(|&value| value == 0.0));
    assert_eq!(lag_two_cells, CELLS as f64);
    assert_eq!(lag_three, [0.0; LAG_RECORD_LEN]);
}

#[test]
fn records_land_at_each_frames_offset_across_a_chunk_boundary() {
    let frames = static_frames(CHUNK_FRAMES + 2);

    let chunks = chunks_of(&frames);

    let lengths: Vec<usize> = chunks.iter().map(|chunk| chunk.frame_records.len()).collect();
    let chunk_records_len = CHUNK_FRAMES as usize * FRAME_RECORD_LEN;
    assert_eq!(lengths, vec![chunk_records_len, 2 * FRAME_RECORD_LEN]);

    let records = all_records(&chunks);
    for frame in 0..frames.len() {
        for lag in 1..=PERSISTENCE_LAGS {
            let [cells, _, _] = lag_sums(&records, frame, lag);
            let wanted = if lag <= frame { CELLS as f64 } else { 0.0 };
            assert_eq!(cells, wanted, "frame {frame} lag {lag}");
        }
    }
}

const CHROMA_PASS: GrainParts = GrainParts {
    planes: MeasuredPlanes::Chroma,
    noise: false,
};
const CB_GRAIN_CODES: f64 = 2.0;
const CR_GRAIN_CODES: f64 = 4.0;
/// The share either way a chroma strength may sit from its grain.
const CHROMA_STRENGTH_TOLERANCE: f64 = 0.05;
/// A Cb level under the luma gate and above the clip gate.
const SATURATED_CB: f32 = 18.0 / 255.0;

fn two_channel_geometry() -> GrainGeometry {
    GrainGeometry {
        channels: 2,
        ..geometry()
    }
}

/// Two planes interleaved per pixel, `first` in channel 0.
fn interleaved(first: &[f32], second: &[f32]) -> Vec<f32> {
    let pairs = first.iter().zip(second);

    pairs.flat_map(|(&first, &second)| [first, second]).collect()
}

/// Fresh grain on both chroma planes every frame, Cb at `cb_level`.
fn chroma_frames(count: u32, cb_level: f32) -> Vec<Vec<f32>> {
    let cb_sigma = (CB_GRAIN_CODES / 255.0) as f32;
    let cr_sigma = (CR_GRAIN_CODES / 255.0) as f32;

    (0..count)
        .map(|index| {
            let cb_grain = unit_grain(5000 + index as u64);
            let cr_grain = unit_grain(6000 + index as u64);
            let cb_plane: Vec<f32> = cb_grain
                .iter()
                .map(|&sample| cb_level + cb_sigma * sample)
                .collect();
            let cr_plane = frame_of(&[(&cr_grain, cr_sigma)]);
            interleaved(&cb_plane, &cr_plane)
        })
        .collect()
}

/// A flat two-channel output, Cb at `cb_level` and Cr at [FLAT].
fn chroma_output(cb_level: f32) -> Vec<f32> {
    let cb_plane = vec![cb_level; PIXELS];
    let cr_plane = flat_output();

    interleaved(&cb_plane, &cr_plane)
}

fn export_chunks(
    geometry: GrainGeometry,
    parts: GrainParts,
    frames: &[Vec<f32>],
    output: &[f32],
) -> Vec<GrainChunk> {
    let client = make_client();
    let mut export = GrainExport::new(&client, geometry, parts);
    let outputs = vec![output.to_vec(); frames.len()];

    measure_stream(&client, &mut export, frames, &outputs);

    export.drain(&client).expect("drain")
}

fn chroma_chunks_of(frames: &[Vec<f32>], cb_level: f32) -> Vec<GrainChunk> {
    let geometry = two_channel_geometry();
    let output = chroma_output(cb_level);

    export_chunks(geometry, CHROMA_PASS, frames, &output)
}

/// Rows over chroma chunks, with empty luma records for the same frames.
fn chroma_rows(chroma_chunks: Vec<GrainChunk>) -> Vec<FrameGrain> {
    let mut luma_chunk = GrainChunk::empty();
    luma_chunk.frames = chroma_chunks.iter().map(|chunk| chunk.frames).sum();
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![luma_chunk],
        chroma_chunks,
    };

    frame_rows(&[scene])
}

fn assert_strength_near(reading: Option<f64>, expected: f64) {
    let strength = reading.expect("the plane should have a strength");
    let limit = CHROMA_STRENGTH_TOLERANCE * expected;
    assert!(
        (strength - expected).abs() <= limit,
        "{strength} is not within {limit} of {expected}"
    );
}

#[test]
fn chroma_planes_are_measured_separately() {
    let frames = chroma_frames(SCENE_FRAMES, FLAT);
    let chunks = chroma_chunks_of(&frames, FLAT);

    let rows = chroma_rows(chunks);

    assert_strength_near(rows[MID_ROW].strength_cb, CB_GRAIN_CODES);
    assert_strength_near(rows[MID_ROW].strength_cr, CR_GRAIN_CODES);
}

#[test]
fn a_chroma_export_measures_only_the_first_lag() {
    let frames = chroma_frames(CHUNK_FRAMES + 2, FLAT);

    let chunks = chroma_chunks_of(&frames, FLAT);

    assert_eq!(chunks.len(), 2);
    for chunk in &chunks {
        let expected_len = chunk.frames as usize * CHROMA_RECORD_LEN;
        assert_eq!(chunk.frame_records.len(), expected_len);
    }
}

/// Sets the Cr sample of the first pixel of `cell` in an interleaved chroma frame to `value`.
fn with_cr_pixel_set(frame: &[f32], cell: (u32, u32), value: f32) -> Vec<f32> {
    let (cell_x, cell_y) = cell;
    let pixel = (cell_y * CELL * SIZE + cell_x * CELL) as usize;
    let mut changed = frame.to_vec();
    changed[2 * pixel + 1] = value;

    changed
}

#[test]
fn chroma_gates_reject_cells_on_their_own_channel_only() {
    let edged_cell = (1, 1);
    let clipped_cell = (5, 5);
    let frames = chroma_frames(3, FLAT);
    let clipped_frames: Vec<Vec<f32>> = frames
        .iter()
        .map(|frame| with_cr_pixel_set(frame, clipped_cell, CLIP_HIGH + EDGE_STEP))
        .collect();
    let cb_output = edged_output(&[edged_cell]);
    let cr_output = flat_output();
    let output = interleaved(&cb_output, &cr_output);
    let geometry = two_channel_geometry();

    let chunks = export_chunks(geometry, CHROMA_PASS, &clipped_frames, &output);

    let records = all_records(&chunks);
    let (frame_records, _) = records.as_chunks::<CHROMA_RECORD_LEN>();
    let kept_cells = (CELLS - 1) as f64;
    for record in &frame_records[1..] {
        let cb_cells = record[0];
        let cr_cells = record[LAG_RECORD_LEN];
        assert_eq!(cb_cells, kept_cells);
        assert_eq!(cr_cells, kept_cells);
    }
}

#[test]
fn saturated_chroma_still_counts() {
    let frames = chroma_frames(3, SATURATED_CB);

    let chunks = chroma_chunks_of(&frames, SATURATED_CB);

    let records = all_records(&chunks);
    let (frame_records, _) = records.as_chunks::<CHROMA_RECORD_LEN>();
    for record in &frame_records[1..] {
        let cb_cells = record[0];
        let cr_cells = record[LAG_RECORD_LEN];
        assert_eq!(cb_cells, CELLS as f64);
        assert_eq!(cr_cells, CELLS as f64);
    }
}

#[test]
fn the_luma_measurement_is_unchanged_by_the_channel_argument() {
    let luma_frames = half_fixed_frames(SCENE_FRAMES);
    let other_frames = fresh_frames(SCENE_FRAMES);
    let paired_frames: Vec<Vec<f32>> = luma_frames
        .iter()
        .zip(&other_frames)
        .map(|(luma, other)| interleaved(luma, other))
        .collect();
    let edged = edged_output(&[(1, 1), (4, 6)]);
    let luma_output = with_cells_filled(&edged, &[(2, 3)], DARK_LUMA);
    let other_output = flat_output();
    let paired_output = interleaved(&luma_output, &other_output);
    let luma_geometry = geometry();
    let paired_geometry = two_channel_geometry();

    let luma_chunks = export_chunks(luma_geometry, LUMA_PASS, &luma_frames, &luma_output);
    let paired_chunks = export_chunks(paired_geometry, LUMA_PASS, &paired_frames, &paired_output);

    let luma_records = all_records(&luma_chunks);
    let paired_records = all_records(&paired_chunks);
    assert_eq!(luma_records.len(), SCENE_FRAMES as usize * FRAME_RECORD_LEN);
    assert_eq!(luma_records, paired_records);
}
