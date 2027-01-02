#![cfg(any(feature = "vulkan", feature = "metal"))]

mod chroma;
mod luma;

pub(super) use self::luma::{
    check_projections_and_flags_match_the_mirror,
    check_sums_match_the_mirror_at_every_lag,
    check_the_luma_gate_reads_the_denoised_output,
};
use super::cases::{PersistCase, PersistRunner, Plane, ProjectCase, ProjectFrame, ProjectRunner};
use super::synthetic::gaussian_field;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{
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
    PERSISTENCE_LAGS,
    PROJECTIONS,
};
use crate::grain::export::GrainExport;
use crate::grain::report::{FrameGrain, frame_rows};
use crate::grain::segment::SceneGrain;
use crate::grain::{GrainGeometry, MeasuredPlanes};
use crate::testing::test_gpu_client;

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
const LUMA_PASS: MeasuredPlanes = MeasuredPlanes::Luma;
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

fn make_client() -> GpuClient {
    test_gpu_client()
}

fn pattern_sign(projection: usize, x: u32, y: u32) -> f64 {
    let bit = (PATTERNS[projection] >> (y * CELL + x)) & 1;
    if bit == 1 { 1.0 } else { -1.0 }
}

/// Runs the project kernel's maths on the host, one history entry per cell.
fn mirror_project(width: u32, height: u32, source: &[f32], denoised: &[f32], sigma_hint: f32) -> Vec<f32> {
    const MAX_CLEAN_SLOPE: f32 = 1.0 / 255.0;
    const PLANE_COORD_SS_8: f32 = 336.0;
    const SPATIAL_CLEAN_STD_MULT: f32 = 1.35;
    const SPATIAL_SUM_STD_MULT: f32 = 1.55;
    const PERSIST_CLEAN_RANGE_MULT: f32 = 5.5;

    let cells_x = width / CELL;
    let cells_y = height / CELL;
    let mut history = Vec::with_capacity((cells_x * cells_y) as usize * HISTORY_ENTRY_LEN);

    for cell_y in 0..cells_y {
        for cell_x in 0..cells_x {
            let mut projections = [0.0f64; PROJECTIONS];
            let mut clean_sum = 0.0f32;
            let mut sum_u = 0.0f32;
            let mut sum_v = 0.0f32;
            let mut rem_sum = 0.0f32;
            let mut rem_sq_sum = 0.0f32;
            let mut source_low = f32::INFINITY;
            let mut source_high = f32::NEG_INFINITY;

            for local_y in 0..CELL {
                let coord_v = local_y as f32 - 3.5;
                for local_x in 0..CELL {
                    let coord_u = local_x as f32 - 3.5;
                    let x = cell_x * CELL + local_x;
                    let y = cell_y * CELL + local_y;
                    let index = (y * width + x) as usize;
                    let luma = source[index];
                    let clean = denoised[index];

                    for (projection, sum) in projections.iter_mut().enumerate() {
                        let sign = pattern_sign(projection, local_x, local_y);
                        *sum += sign * luma as f64;
                    }

                    clean_sum += clean;
                    sum_u += coord_u * clean;
                    sum_v += coord_v * clean;
                    let rem = luma - clean;
                    rem_sum += rem;
                    rem_sq_sum += rem * rem;
                    source_low = source_low.min(luma);
                    source_high = source_high.max(luma);
                }
            }

            let a_c = clean_sum / CELL_PIXELS as f32;
            let b_c = sum_u / PLANE_COORD_SS_8;
            let c_c = sum_v / PLANE_COORD_SS_8;
            let mut resid_lo = f32::INFINITY;
            let mut resid_hi = f32::NEG_INFINITY;
            let mut clean_sq_sum = 0.0f32;
            for local_y in 0..CELL {
                let coord_v = local_y as f32 - 3.5;
                for local_x in 0..CELL {
                    let coord_u = local_x as f32 - 3.5;
                    let x = cell_x * CELL + local_x;
                    let y = cell_y * CELL + local_y;
                    let clean = denoised[(y * width + x) as usize];
                    let resid = clean - (a_c + b_c * coord_u + c_c * coord_v);
                    resid_lo = resid_lo.min(resid);
                    resid_hi = resid_hi.max(resid);
                    clean_sq_sum += resid * resid;
                }
            }

            let resid_range = resid_hi - resid_lo;
            let clean_std = (clean_sq_sum / 61.0).max(0.0).sqrt();
            let rem_std = ((rem_sq_sum - rem_sum * rem_sum / 64.0) / 63.0).max(0.0).sqrt();
            let slope_ok = b_c.abs() <= MAX_CLEAN_SLOPE && c_c.abs() <= MAX_CLEAN_SLOPE;
            let noise_ok = sigma_hint > 0.0
                && clean_std <= SPATIAL_CLEAN_STD_MULT * sigma_hint
                && (clean_std + rem_std) <= SPATIAL_SUM_STD_MULT * sigma_hint
                && resid_range < FLAT_RANGE.max(PERSIST_CLEAN_RANGE_MULT * sigma_hint);
            let narrow = slope_ok && (resid_range < FLAT_RANGE || noise_ok);
            let flat = narrow
                && a_c > LUMA_LOW
                && a_c < LUMA_HIGH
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

fn upload(client: &GpuClient, values: &[f32]) -> GpuBuffer {
    client.upload(values).expect("upload")
}

fn measure_frame(
    client: &GpuClient,
    export: &mut GrainExport,
    source: &[f32],
    denoised: &[f32],
    stream_frame: u32,
) {
    let input = upload(client, source);
    let output = upload(client, denoised);
    let outputs = [output.clone(), output];

    export
        .measure(client, &input, &outputs, 0, None, 0, stream_frame)
        .expect("measure");
}

/// Measures one stream, each frame against its own denoised output.
fn measure_stream(client: &GpuClient, export: &mut GrainExport, frames: &[Vec<f32>], outputs: &[Vec<f32>]) {
    for (index, (source, denoised)) in frames.iter().zip(outputs).enumerate() {
        measure_frame(client, export, source, denoised, index as u32);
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
    let mut export = GrainExport::new(&client, geometry, LUMA_PASS, true).expect("export");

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

fn slot_values(history: &[f32], slot: u32) -> &[f32] {
    let slot_len = CELLS * HISTORY_ENTRY_LEN;
    let start = slot as usize * slot_len;

    &history[start..start + slot_len]
}
