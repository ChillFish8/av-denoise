#![cfg(any(feature = "vulkan", feature = "metal"))]

use super::mirror::{StillStream, mirror_still_chunks};
use super::synthetic::{ar_field, entry_count, gaussian_field, left_weights, table_text};
use crate::bench_api::HostIo;
use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::front::lookahead_frames;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::chunk::{GrainChunk, TableSums};
use crate::grain::consts::{
    AUTOCOV_LEN,
    CHROMA_PLANES,
    CHROMA_RECORD_LEN,
    CHUNK_FRAMES,
    FRAME_RECORD_LEN,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LAGS,
    LUMA_SIGMA_LEN,
    STRENGTH_GROUPS,
};
use crate::grain::export::{GrainExport, LastFields};
use crate::grain::fit::{bucket_edges, undo_mean_removal};
use crate::grain::segment::SceneGrain;
use crate::grain::{FitOptions, GrainGeometry, MeasuredPlanes};
use crate::motion::Subsampling;
use crate::motion::global::producer::PairModelProducer;
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::{ModelRing, SharedMotion};
use crate::nl4d::denoiser::buffer_sizes;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams, StabilizeStrength};
use crate::options::{ChannelMode, HqParams};
use crate::testing::signals::centre;
use crate::testing::test_gpu_client;

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const PAN_WIDTH: u32 = 192;
const PAN_HEIGHT: u32 = 128;
/// How far the panning content moves each frame, in whole pixels.
const PAN_STEP: (i32, i32) = (3, 2);
/// Side length of each flat tile in the panning content.
///
/// Wide enough for interior cells to fit a 25x15 shift footprint cleanly inside a single flat tile.
const PAN_TILE: i32 = 48;
const SIGMA: f32 = 3.0 / 255.0;
const FLICKER: f32 = 2.0 / 255.0;
/// The lane of lag `(0, 3)` in a record.
const LAG_RIGHT_3: usize = 3;
const SAVED_VECTORS: &str = "grain saved vectors";
const PERSISTENCE_HISTORY: &str = "grain persistence history";
const PERSISTENCE_PARTIALS: &str = "grain persistence partials";
/// The motion block size of a stream fed straight to a [GrainExport].
const DIRECT_STEP: u32 = 8;
/// Ring slots a stream fed straight to a [GrainExport] cycles through.
const DIRECT_RING_FRAMES: u32 = 3;
const LUMA_PASS: MeasuredPlanes = MeasuredPlanes::Luma;
const BANDED_SIZE: u32 = 128;
/// The height of each luma band, four cell rows.
const BAND_HEIGHT: u32 = 32;
const BAND_LEVELS: [f32; 4] = [0.3, 0.45, 0.6, 0.75];
/// The scale of the AR source grain.
const TEXTURE_GAIN: f64 = 2.0 / 255.0;
/// The std of the grain left in each denoised output.
const KEPT_GAIN: f32 = 0.4 / 255.0;
const TABLE_FRAMES: u32 = 50;
const FRAME_RATE: (u64, u64) = (24, 1);
/// Frames compared with the host mirror, one full chunk and a partial one.
const MIRRORED_FRAMES: u32 = 30;
/// How far a summed lag sum may sit from the mirror, relative to its group's zero lag.
const SUM_TOLERANCE: f64 = 1e-5;
const FLAT_LEVEL: f32 = 0.5;
const LONE_FRAMES: u32 = 10;
/// The only frame whose pair differs.
const LONE_FRAME: u32 = 3;
const CHROMA_PASS: MeasuredPlanes = MeasuredPlanes::Chroma;
/// The Cr grain std of a direct chroma stream, twice the Cb grain.
const CR_SIGMA: f32 = 2.0 * SIGMA;
const DIRECT_CHROMA_FRAMES: u32 = 3;
const GRID_WIDTH: u32 = 384;
const GRID_HEIGHT: u32 = 192;
const GRID_CHROMA_WIDTH: u32 = GRID_WIDTH / 2;
const GRID_CHROMA_HEIGHT: u32 = GRID_HEIGHT / 2;
/// How far the tiled content moves each frame, in chroma pixels.
const CHROMA_PAN: u32 = 4;
/// Side length of each flat chroma tile.
const CHROMA_TILE: u32 = 48;
const GRID_FRAMES: usize = 12 + lookahead_frames(2) as usize;
/// How far a panned lag may sit from the still one, relative to the still variance.
const GRID_TOLERANCE: f64 = 0.02;
const FOUR_TWO_ZERO: Subsampling = Subsampling {
    shift_x: 1,
    shift_y: 1,
};

fn make_client() -> GpuClient {
    test_gpu_client()
}

fn params(grain_data: bool) -> Nl4dParams {
    let hq = HqParams::with_sigma(6.0 / 255.0);

    Nl4dParams {
        channels: ChannelMode::Luma,
        hq,
        temporal_radius: 2,
        grain_data,
        ..Nl4dParams::default()
    }
}

/// Flat 0.5 frames with fresh grain at `sigma` each frame.
fn grain_frames(sigma: f32, count: u32) -> Vec<Vec<f32>> {
    (0..count)
        .map(|seed| {
            let field = gaussian_field(WIDTH as usize, HEIGHT as usize, seed as u64 + 100);
            field
                .iter()
                .map(|&sample| (0.5 + sigma * sample as f32).clamp(0.0, 1.0))
                .collect()
        })
        .collect()
}

/// Flat [PAN_TILE] tiles of 0.4 and 0.6 moving by [PAN_STEP] each frame, with fresh grain at `sigma`.
fn panning_frames(sigma: f32, count: u32) -> Vec<Vec<f32>> {
    (0..count)
        .map(|frame_index| {
            let offset_x = PAN_STEP.0 * frame_index as i32;
            let offset_y = PAN_STEP.1 * frame_index as i32;
            let field = gaussian_field(PAN_WIDTH as usize, PAN_HEIGHT as usize, frame_index as u64 + 200);
            let mut frame = Vec::with_capacity(field.len());

            for y in 0..PAN_HEIGHT as i32 {
                for x in 0..PAN_WIDTH as i32 {
                    let tile_x = (x - offset_x).div_euclid(PAN_TILE);
                    let tile_y = (y - offset_y).div_euclid(PAN_TILE);
                    let odd_tile = (tile_x + tile_y).rem_euclid(2) == 1;
                    let base = if odd_tile { 0.6 } else { 0.4 };
                    let sample = field[(y * PAN_WIDTH as i32 + x) as usize] as f32;
                    frame.push(base + sigma * sample);
                }
            }

            frame
        })
        .collect()
}

/// Denoises and flushes one stream, appending every output frame to `outputs`.
fn denoise_stream(denoiser: &mut Nl4dDenoiser, frames: &[Vec<f32>], outputs: &mut Vec<Vec<f32>>) {
    for frame in frames {
        denoiser.push_frame(frame);

        if let Some(output) = denoiser.denoise().expect("denoise") {
            outputs.push(output);
        }
    }

    denoiser
        .flush(|frame| {
            let output = frame.to_vec();
            outputs.push(output);
        })
        .expect("flush");
}

fn run(params: Nl4dParams, frames: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<GrainChunk>, bool) {
    run_sized(params, frames, WIDTH, HEIGHT)
}

fn run_sized(
    params: Nl4dParams,
    frames: &[Vec<f32>],
    width: u32,
    height: u32,
) -> (Vec<Vec<f32>>, Vec<GrainChunk>, bool) {
    let client = make_client();
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction");
    let has_export = denoiser.has_grain_data();
    let mut outputs = Vec::new();

    denoise_stream(&mut denoiser, frames, &mut outputs);

    let chunks = denoiser.drain_grain_chunks().expect("drain");

    (outputs, chunks, has_export)
}

/// The table statistics of every chunk, summed.
fn merged_table(chunks: &[GrainChunk]) -> TableSums {
    let empty = GrainChunk::empty();
    let mut merged = empty.summed_table();
    for chunk in chunks {
        let table = chunk.summed_table();
        merged.add(&table);
    }

    merged
}

/// Total accepted source pixels across every strength group.
fn total_pixels(table: &TableSums) -> f64 {
    table.pixels.iter().sum()
}

/// RMS source grain std over every accepted pixel.
fn rms_std(table: &TableSums) -> f64 {
    let pixels = total_pixels(table);
    assert!(pixels > 0.0, "expected accepted source pixels");

    let mut zero_lag = 0.0;
    for group in 0..STRENGTH_GROUPS {
        zero_lag += table.group_autocov(group)[0];
    }

    (zero_lag / pixels).sqrt()
}

/// `R(0, 3) / R(0, 0)` with both lags summed over every strength group.
fn lag_3_ratio(table: &TableSums) -> f64 {
    let mut zero_lag = 0.0;
    let mut lag_3 = 0.0;
    for group in 0..STRENGTH_GROUPS {
        let sums = table.group_autocov(group);
        zero_lag += sums[0];
        lag_3 += sums[LAG_RIGHT_3];
    }

    assert!(zero_lag > 0.0);

    lag_3 / zero_lag
}

fn frames_counted(chunks: &[GrainChunk]) -> u32 {
    chunks.iter().map(|chunk| chunk.frames).sum()
}

#[test]
fn grain_data_off_allocates_and_launches_nothing() {
    let frames = grain_frames(SIGMA, 9);
    let grain_off = params(false);
    let names = buffer_names(&grain_off);
    let (_, chunks, has_export) = run(grain_off, &frames);

    assert!(!has_export);
    assert!(chunks.is_empty());
    assert!(!names.iter().any(|name| name.starts_with("grain")));
}

#[test]
fn export_does_not_change_the_output() {
    let frames = grain_frames(SIGMA, 9);
    let export_off = params(false);
    let export_on = params(true);
    let (off, _, _) = run(export_off, &frames);
    let (on, _, _) = run(export_on, &frames);

    assert_eq!(off, on);
}

#[test]
fn export_measures_the_source_grain() {
    let frames = grain_frames(SIGMA, 9);
    let export_on = params(true);
    let (_, chunks, has_export) = run(export_on, &frames);
    let table = merged_table(&chunks);
    let std = rms_std(&table);
    let counted = frames_counted(&chunks);
    let any_pixels = table.pixels.iter().any(|&pixels| pixels > 0.0);

    assert!(has_export);
    assert_eq!(counted, 9);
    assert!(
        (std / SIGMA as f64 - 1.0).abs() < 0.1,
        "rms std {std} vs sigma {SIGMA}"
    );
    assert!(any_pixels);
}

#[test]
fn flicker_keeps_the_strength_and_a_short_texture() {
    let mut frames = grain_frames(SIGMA, 9);
    for frame in frames.iter_mut().skip(1).step_by(2) {
        for sample in frame.iter_mut() {
            *sample += FLICKER;
        }
    }

    let export_on = params(true);
    let (_, chunks, _) = run(export_on, &frames);
    let table = merged_table(&chunks);
    let std = rms_std(&table);
    let ratio = lag_3_ratio(&table);

    assert!(
        (std / SIGMA as f64 - 1.0).abs() < 0.1,
        "rms std {std} vs sigma {SIGMA}"
    );
    assert!(ratio < 0.1, "ratio {ratio}");
}

#[test]
fn panning_content_measures_the_source_grain() {
    let frames = panning_frames(SIGMA, 9);
    let export_on = params(true);
    let (outputs, chunks, _) = run_sized(export_on, &frames, PAN_WIDTH, PAN_HEIGHT);
    let table = merged_table(&chunks);
    let accepted = total_pixels(&table);
    let std = rms_std(&table);

    assert_eq!(outputs.len(), 9);
    assert!(accepted > 0.0);
    assert!(
        (std / SIGMA as f64 - 1.0).abs() < 0.1,
        "rms std {std} vs sigma {SIGMA}"
    );
}

#[test]
fn short_scene_measures_only_real_pairs() {
    let client = make_client();
    let export_on = params(true);
    let mut denoiser = Nl4dDenoiser::new(&client, export_on, WIDTH, HEIGHT).expect("construction");
    let frames = grain_frames(SIGMA, 3);
    let mut outputs = Vec::new();

    denoise_stream(&mut denoiser, &frames, &mut outputs);

    let chunks = denoiser.drain_grain_chunks().expect("drain");
    let counted = frames_counted(&chunks);

    assert_eq!(outputs.len(), 3);
    assert_eq!(counted, 3);
    assert_eq!(denoiser.grain_measured_with_entry(), 2);
}

/// [grain_frames] with each sample copied into both chroma channels.
fn chroma_grain_frames(count: u32) -> Vec<Vec<f32>> {
    let plane_frames = grain_frames(SIGMA, count);

    plane_frames
        .into_iter()
        .map(|frame| frame.iter().flat_map(|&sample| [sample, sample]).collect())
        .collect()
}

#[test]
fn a_chroma_denoiser_reports_chroma_persistence_and_both_planes_tables() {
    let mut chroma = params(true);
    chroma.channels = ChannelMode::Chroma;
    let names = buffer_names(&chroma);
    let frames = chroma_grain_frames(9);

    let (_, chunks, has_export) = run(chroma, &frames);

    assert!(has_export);
    assert!(!chunks.is_empty());
    for chunk in &chunks {
        let frame_count = chunk.frames as usize;
        let records_len = frame_count * CHROMA_RECORD_LEN;
        let tables_len = frame_count * CHROMA_PLANES * FRAME_TABLE_LEN;
        assert_eq!(chunk.frame_records.len(), records_len);
        assert_eq!(chunk.frame_tables.len(), tables_len);
    }

    assert!(names.contains(&SAVED_VECTORS));
    assert!(names.contains(&PERSISTENCE_HISTORY));
    assert!(names.contains(&PERSISTENCE_PARTIALS));
}

#[test]
fn chunks_close_when_full_and_at_each_stream_end() {
    let client = make_client();
    let export_on = params(true);
    let mut denoiser = Nl4dDenoiser::new(&client, export_on, WIDTH, HEIGHT).expect("construction");
    let long_stream = grain_frames(SIGMA, 30);
    let short_stream = grain_frames(SIGMA, 5);
    let mut outputs = Vec::new();

    denoise_stream(&mut denoiser, &long_stream, &mut outputs);
    denoise_stream(&mut denoiser, &short_stream, &mut outputs);

    let chunks = denoiser.drain_grain_chunks().expect("drain");
    let frames: Vec<u32> = chunks.iter().map(|chunk| chunk.frames).collect();
    let drained_again = denoiser.drain_grain_chunks().expect("drain");

    assert_eq!(frames, vec![CHUNK_FRAMES, 30 - CHUNK_FRAMES, 5]);
    assert!(drained_again.is_empty());
    for chunk in &chunks {
        let expected_len = chunk.frames as usize * FRAME_TABLE_LEN;
        assert_eq!(chunk.frame_tables.len(), expected_len);
    }
}

/// The names of the buffers a denoiser with `params` counts.
fn buffer_names(params: &Nl4dParams) -> Vec<&'static str> {
    let client = make_client();
    let sizes = buffer_sizes(&client, params, WIDTH, HEIGHT, false);

    sizes.into_iter().map(|(name, _)| name).collect()
}

fn has_table_readings(chunk: &GrainChunk) -> bool {
    let table = chunk.summed_table();
    let any_pixels = total_pixels(&table) > 0.0;
    let any_autocov = table.autocov.iter().any(|&sum| sum != 0.0);
    any_pixels && any_autocov
}

/// Whether every frame has a record, and frame 1 compared some cells with frame 0.
fn has_persistence_readings(chunk: &GrainChunk) -> bool {
    let full_length = chunk.frames as usize * FRAME_RECORD_LEN;
    if chunk.frames < 2 || chunk.frame_records.len() != full_length {
        return false;
    }

    let second_frame_cells = chunk.frame_records[FRAME_RECORD_LEN];
    second_frame_cells > 0.0
}

#[test]
fn grain_data_measures_the_table_and_persistence_on_luma() {
    let frames = grain_frames(SIGMA, 9);
    let grain_on = params(true);
    let names = buffer_names(&grain_on);

    let (_, chunks, _) = run(grain_on, &frames);

    let counted = frames_counted(&chunks);
    assert_eq!(counted, 9);
    assert!(chunks.iter().all(has_table_readings));
    assert!(chunks.iter().all(has_persistence_readings));
    assert!(names.contains(&SAVED_VECTORS));
    assert!(names.contains(&PERSISTENCE_HISTORY));
    assert!(names.contains(&PERSISTENCE_PARTIALS));
}

fn upload(client: &GpuClient, values: &[f32]) -> GpuBuffer {
    client.upload(values).expect("upload")
}

/// Zero vectors at full confidence for every block, as one neighbour.
fn still_fields(client: &GpuClient, blocks: u32) -> LastFields {
    let vectors = vec![0i32; 2 * blocks as usize];
    let subpixel_vectors = vec![0.0_f32; 2 * blocks as usize];
    let confidence = vec![1.0f32; blocks as usize];
    let mv_field = client.upload(&vectors).expect("upload vectors");
    let subpixel_mv = client.upload(&subpixel_vectors).expect("upload subpixel vectors");
    let confidence = client.upload(&confidence).expect("upload confidence");

    LastFields {
        centre_slot: 0,
        mv_field,
        subpixel_mv: Some(subpixel_mv),
        confidence,
        mv_stride: 2 * blocks,
        conf_stride: blocks,
        neighbours: 1,
    }
}

fn ring_slot(index: usize) -> u32 {
    (index % DIRECT_RING_FRAMES as usize) as u32
}

fn write_slot(ring: &mut [f32], slot: u32, frame: &[f32]) {
    let start = slot as usize * frame.len();
    ring[start..start + frame.len()].copy_from_slice(frame);
}

/// Feeds `stream` straight to a luma [GrainExport], as the denoiser does, and drains it.
fn export_stream(stream: &StillStream) -> Vec<GrainChunk> {
    let geometry = GrainGeometry {
        width: stream.width,
        height: stream.height,
        channels: 1,
        blocks_x: stream.blocks_x(),
        blocks_y: stream.blocks_y(),
        step: stream.step,
        ring_frames: DIRECT_RING_FRAMES,
    };

    export_frames(geometry, LUMA_PASS, &stream.sources, &stream.outputs)
}

/// Feeds `sources` and their denoised `outputs` straight to a [GrainExport] with still vectors,
/// as the denoiser does, and drains it.
fn export_frames(
    geometry: GrainGeometry,
    planes: MeasuredPlanes,
    sources: &[Vec<f32>],
    outputs: &[Vec<f32>],
) -> Vec<GrainChunk> {
    let client = make_client();
    let blocks = geometry.blocks_x * geometry.blocks_y;
    let fields = still_fields(&client, blocks);
    let frame_len = sources[0].len();
    let frame_count = sources.len();
    let mut ring = vec![0.0f32; frame_len * DIRECT_RING_FRAMES as usize];
    let mut export = GrainExport::new(&client, geometry, planes).expect("export");

    for index in 0..frame_count {
        let slot = ring_slot(index);
        let has_next = index + 1 < frame_count;
        let next_slot = has_next.then(|| ring_slot(index + 1));
        let next_neighbour = has_next.then_some(0u32);
        write_slot(&mut ring, slot, &sources[index]);
        if let Some(next) = next_slot {
            write_slot(&mut ring, next, &sources[index + 1]);
        }

        let input = upload(&client, &ring);
        let output_slot = index % 2;
        let previous = index.saturating_sub(1);
        let current_output = upload(&client, &outputs[index]);
        let previous_output = upload(&client, &outputs[previous]);
        let outputs = if output_slot == 0 {
            [current_output, previous_output]
        } else {
            [previous_output, current_output]
        };

        export
            .save_vectors(&client, &fields, slot, next_neighbour)
            .expect("save vectors");
        export
            .measure(&client, &input, &outputs, slot, next_slot, output_slot)
            .expect("measure");
    }

    export.drain(&client).expect("drain")
}

fn band_level(y: u32) -> f32 {
    BAND_LEVELS[(y / BAND_HEIGHT) as usize]
}

/// Four bands of luma under fresh AR grain each frame, with weak grain left in each output.
fn banded_stream(frame_count: u32) -> StillStream {
    let size = BANDED_SIZE as usize;
    let weights = left_weights();
    let mut sources = Vec::with_capacity(frame_count as usize);
    let mut outputs = Vec::with_capacity(frame_count as usize);

    for frame_index in 0..frame_count {
        let texture = ar_field(&weights, size, size, frame_index as u64 + 300);
        let kept = gaussian_field(size, size, frame_index as u64 + 400);
        let mut source = Vec::with_capacity(size * size);
        let mut output = Vec::with_capacity(size * size);

        for y in 0..BANDED_SIZE {
            let level = band_level(y);
            for x in 0..size {
                let index = y as usize * size + x;
                let source_grain = (TEXTURE_GAIN * texture[index]) as f32;
                let kept_grain = KEPT_GAIN * kept[index] as f32;
                source.push(level + source_grain);
                output.push(level + kept_grain);
            }
        }

        sources.push(source);
        outputs.push(output);
    }

    StillStream {
        width: BANDED_SIZE,
        height: BANDED_SIZE,
        step: DIRECT_STEP,
        sources,
        outputs,
    }
}

/// Asserts `actual` matches `expected` within [SUM_TOLERANCE] of `scale`.
fn assert_sum_close(actual: f64, expected: f64, scale: f64, label: &str) {
    let difference = (actual - expected).abs();
    let tolerance = SUM_TOLERANCE * scale.max(1.0);

    assert!(difference <= tolerance, "{label}: {actual} vs {expected}");
}

#[test]
fn frame_tables_sum_to_the_chunk_measurement() {
    let stream = banded_stream(MIRRORED_FRAMES);
    let edges = bucket_edges();
    let chunks = export_stream(&stream);
    let mirrored = mirror_still_chunks(&stream, &edges);

    assert_eq!(chunks.len(), mirrored.len());
    for (chunk, mirror) in chunks.iter().zip(&mirrored) {
        let summed = chunk.summed_table();
        let (records, _) = mirror.autocov.as_chunks::<AUTOCOV_LEN>();
        let frame_count = chunk.frames as usize;

        assert_eq!(chunk.frame_tables.len(), frame_count * FRAME_TABLE_LEN);
        assert!(total_pixels(&summed) > 0.0);

        for (group, record) in records.iter().enumerate() {
            let zero_lag = record[0];
            let sums = summed.group_autocov(group);
            for (lane, &sum) in sums.iter().enumerate() {
                assert_sum_close(sum, record[lane], zero_lag, "lag sum");
            }

            let pixels = summed.pixels[group];
            assert_sum_close(pixels, record[LAG_COUNT], record[LAG_COUNT], "pixels");
        }
    }
}

/// The same grain field on frames 0 to 3 and flat frames after.
///
/// Only frame 3's pair has grain.
fn grain_leaving_after_frame_3() -> StillStream {
    let size = BANDED_SIZE as usize;
    let field = gaussian_field(size, size, 500);
    let grained: Vec<f32> = field
        .iter()
        .map(|&sample| FLAT_LEVEL + SIGMA * sample as f32)
        .collect();
    let flat = vec![FLAT_LEVEL; size * size];
    let sources: Vec<Vec<f32>> = (0..LONE_FRAMES)
        .map(|index| {
            if index <= LONE_FRAME {
                grained.clone()
            } else {
                flat.clone()
            }
        })
        .collect();
    let outputs = vec![flat; LONE_FRAMES as usize];

    StillStream {
        width: BANDED_SIZE,
        height: BANDED_SIZE,
        step: DIRECT_STEP,
        sources,
        outputs,
    }
}

#[test]
fn each_frame_holds_only_its_own_statistics() {
    let stream = grain_leaving_after_frame_3();
    let chunks = export_stream(&stream);

    assert_eq!(chunks.len(), 1);

    let chunk = &chunks[0];
    let (frame_tables, _) = chunk.frame_tables.as_chunks::<FRAME_TABLE_LEN>();

    assert_eq!(frame_tables.len(), LONE_FRAMES as usize);
    for (index, frame_table) in frame_tables.iter().enumerate() {
        let has_source = frame_table.iter().any(|&value| value != 0.0);

        assert_eq!(has_source, index == LONE_FRAME as usize, "frame {index}");
    }

    let summed = chunk.summed_table();
    assert!(total_pixels(&summed) > 0.0);
}

#[test]
fn a_table_from_frame_tables_matches_the_chunk_table() {
    let stream = banded_stream(TABLE_FRAMES);
    let mut chunks = export_stream(&stream);
    let table = merged_table(&chunks);
    let sigma = rms_std(&table) as f32;
    for chunk in &mut chunks {
        chunk.frame_sigma = vec![sigma; chunk.frames as usize * LUMA_SIGMA_LEN];
    }

    let scene = SceneGrain {
        first_frame: 0,
        chunks,
        chroma_chunks: Vec::new(),
    };

    let options = FitOptions::default();
    let table = table_text(&[scene], FRAME_RATE, &options);

    assert_eq!(entry_count(&table), TABLE_FRAMES as usize);
    assert!(table.contains("\tsY 5  0 "), "got:\n{table}");
}

/// Flat chroma frames with fresh grain at [SIGMA] on Cb and [CR_SIGMA] on Cr, and flat outputs.
fn direct_chroma_frames(frame_count: u32) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let size = BANDED_SIZE as usize;
    let flat = vec![FLAT_LEVEL; 2 * size * size];
    let mut sources = Vec::with_capacity(frame_count as usize);

    for frame_index in 0..frame_count {
        let seed = 2 * frame_index as u64 + 600;
        let cb_grain = gaussian_field(size, size, seed);
        let cr_grain = gaussian_field(size, size, seed + 1);
        let mut source = Vec::with_capacity(2 * size * size);
        for (&cb_sample, &cr_sample) in cb_grain.iter().zip(&cr_grain) {
            source.push(FLAT_LEVEL + SIGMA * cb_sample as f32);
            source.push(FLAT_LEVEL + CR_SIGMA * cr_sample as f32);
        }

        sources.push(source);
    }

    let outputs = vec![flat; frame_count as usize];

    (sources, outputs)
}

#[test]
fn chroma_chunks_hold_both_planes_tables() {
    let (sources, outputs) = direct_chroma_frames(DIRECT_CHROMA_FRAMES);
    let geometry = GrainGeometry {
        width: BANDED_SIZE,
        height: BANDED_SIZE,
        channels: 2,
        blocks_x: BANDED_SIZE / DIRECT_STEP,
        blocks_y: BANDED_SIZE / DIRECT_STEP,
        step: DIRECT_STEP,
        ring_frames: DIRECT_RING_FRAMES,
    };

    let chunks = export_frames(geometry, CHROMA_PASS, &sources, &outputs);

    assert_eq!(chunks.len(), 1);

    let chunk = &chunks[0];
    let cb_table = chunk.summed_chroma_table(0);
    let cr_table = chunk.summed_chroma_table(1);
    let cb_std = rms_std(&cb_table);
    let cr_std = rms_std(&cr_table);
    let tables_len = DIRECT_CHROMA_FRAMES as usize * CHROMA_PLANES * FRAME_TABLE_LEN;

    assert_eq!(chunk.frame_tables.len(), tables_len);
    assert!(total_pixels(&cb_table) > 0.0);
    assert!(total_pixels(&cr_table) > 0.0);
    assert!(
        (cb_std / SIGMA as f64 - 1.0).abs() < 0.1,
        "Cb std {cb_std} vs sigma {SIGMA}"
    );
    assert!(
        (cr_std / CR_SIGMA as f64 - 1.0).abs() < 0.1,
        "Cr std {cr_std} vs sigma {CR_SIGMA}"
    );
}

/// The level at `(x, y)` of a checkerboard of flat `tile` by `tile` squares.
fn tile_level(x: u32, y: u32, tile: u32) -> f32 {
    let odd_tile = (x / tile + y / tile) % 2 == 1;
    if odd_tile { 0.6 } else { 0.4 }
}

/// One grained plane of flat tiles, the content moved left by `offset` pixels.
fn tiled_plane(width: u32, height: u32, tile: u32, offset: u32, seed: u64) -> Vec<f32> {
    let grain = gaussian_field(width as usize, height as usize, seed);
    let mut plane = Vec::with_capacity(grain.len());

    for y in 0..height {
        for x in 0..width {
            let level = tile_level(x + offset, y, tile);
            let sample = grain[(y * width + x) as usize] as f32;
            plane.push(level + SIGMA * sample);
        }
    }

    plane
}

/// A 4:2:0 clip of flat tiles moving left by `pan` chroma pixels a frame, with fresh grain each
/// frame.
///
/// Returns each frame's luma plane and its interleaved chroma planes. Every frame's grain is the
/// same whatever the pan.
fn tiled_pan(pan: u32) -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut frames = Vec::with_capacity(GRID_FRAMES);

    for frame_index in 0..GRID_FRAMES as u32 {
        let offset = pan * frame_index;
        let seed = 3 * frame_index as u64 + 700;
        let luma_tile = 2 * CHROMA_TILE;
        let luma = tiled_plane(GRID_WIDTH, GRID_HEIGHT, luma_tile, 2 * offset, seed);
        let cb_plane = tiled_plane(
            GRID_CHROMA_WIDTH,
            GRID_CHROMA_HEIGHT,
            CHROMA_TILE,
            offset,
            seed + 1,
        );
        let cr_plane = tiled_plane(
            GRID_CHROMA_WIDTH,
            GRID_CHROMA_HEIGHT,
            CHROMA_TILE,
            offset,
            seed + 2,
        );
        let chroma = cb_plane
            .iter()
            .zip(&cr_plane)
            .flat_map(|(&cb_sample, &cr_sample)| [cb_sample, cr_sample])
            .collect();

        frames.push((luma, chroma));
    }

    frames
}

/// Streams [tiled_pan] through a luma pass and a grain-measuring chroma pass that reads its motion,
/// and drains the chroma pass's chunks.
fn shared_motion_chunks(pan: u32) -> Vec<GrainChunk> {
    let client = make_client();
    let luma_params = Nl4dParams::default();
    let chroma_params = Nl4dParams {
        channels: ChannelMode::Chroma,
        grain_data: true,
        ..Nl4dParams::default()
    };

    let align = StorageAlign::from_gpu_client(&client);
    let radius = chroma_params.temporal_radius;
    let grid = fine_motion_ctx(GRID_CHROMA_WIDTH, GRID_CHROMA_HEIGHT, 0, align);
    let reading_slots = lookahead_frames(radius);
    let ring = LumaMotionRing::new(&client, &grid, radius, FOUR_TWO_ZERO, reading_slots, true)
        .expect("luma motion ring");
    let model_depth = 32;
    let mut producer =
        PairModelProducer::new(&client, GRID_WIDTH, GRID_HEIGHT, SampleFormat::F32, model_depth)
            .expect("model producer");
    let model_ring = ModelRing::from_buffer(producer.models().clone(), model_depth);
    let (luma_motion, chroma_motion) = SharedMotion::pair(model_ring, Some(ring));

    let mut luma = Nl4dDenoiser::new(&client, luma_params, GRID_WIDTH, GRID_HEIGHT).expect("luma pass");
    let mut chroma = Nl4dDenoiser::new(&client, chroma_params, GRID_CHROMA_WIDTH, GRID_CHROMA_HEIGHT)
        .expect("chroma pass");

    luma.set_shared_motion(luma_motion).expect("luma motion");
    chroma.set_shared_motion(chroma_motion).expect("chroma motion");

    let clip = tiled_pan(pan);
    for (frame_index, (luma_frame, chroma_frame)) in clip.iter().enumerate() {
        let luma_buf = upload(&client, luma_frame);
        producer
            .push(&client, &luma_buf, frame_index as u32)
            .expect("model push");
        luma.push_frame(luma_frame);
        luma.denoise().expect("luma denoise");

        let centred_chroma = centre(chroma_frame, 2);
        chroma.push_frame(&centred_chroma);
        chroma.denoise().expect("chroma denoise");
    }

    chroma.drain_grain_chunks().expect("drain")
}

/// Plane `plane`'s table statistics of every chunk, summed.
fn merged_chroma_table(chunks: &[GrainChunk], plane: usize) -> TableSums {
    let empty = GrainChunk::empty();
    let mut merged = empty.summed_table();
    for chunk in chunks {
        let table = chunk.summed_chroma_table(plane);
        merged.add(&table);
    }

    merged
}

/// Each lag sum over every strength group, per accepted pixel.
fn lags_per_pixel(table: &TableSums) -> Vec<f64> {
    let pixels: f64 = table.pixels.iter().sum();
    let mut lags = vec![0.0f64; LAG_COUNT];
    for group in 0..STRENGTH_GROUPS {
        let sums = table.group_autocov(group);
        for (total, &sum) in lags.iter_mut().zip(sums) {
            *total += sum;
        }
    }

    assert!(pixels > 0.0);

    lags.iter().map(|&sum| sum / pixels).collect()
}

#[test]
fn chroma_measure_reads_vectors_on_the_chroma_grid() {
    let still_chunks = shared_motion_chunks(0);
    let pan_chunks = shared_motion_chunks(CHROMA_PAN);
    let still_table = merged_chroma_table(&still_chunks, 0);
    let pan_table = merged_chroma_table(&pan_chunks, 0);
    let still_lags = lags_per_pixel(&still_table);
    let pan_lags = lags_per_pixel(&pan_table);
    let variance = still_lags[0];
    let still_pixels = total_pixels(&still_table);
    let pan_pixels = total_pixels(&pan_table);

    assert!(
        2.0 * pan_pixels > still_pixels,
        "pan {pan_pixels} vs still {still_pixels}"
    );
    for lane in 0..LAG_COUNT {
        let difference = (pan_lags[lane] - still_lags[lane]).abs();
        assert!(
            difference <= GRID_TOLERANCE * variance,
            "lane {lane}: pan {} vs still {}",
            pan_lags[lane],
            still_lags[lane]
        );
    }
}

fn unbiased_lag_correlation(table: &TableSums, dy: i32, dx: i32) -> f64 {
    let lane = LAGS
        .iter()
        .position(|&lag| lag == (dy, dx))
        .expect("requested lag exists in LAGS");
    let mut record = vec![0.0_f64; AUTOCOV_LEN];
    for group in 0..STRENGTH_GROUPS {
        let sums = table.group_autocov(group);
        for (dst, &val) in record[..LAG_COUNT].iter_mut().zip(sums) {
            *dst += val;
        }
        record[LAG_COUNT] += table.pixels[group];
    }

    assert!(record[LAG_COUNT] > 0.0, "expected accepted source pixels");
    let unbiased = undo_mean_removal(&record);
    assert!(unbiased[0] > 0.0, "expected positive zero-lag autocovariance");

    unbiased[lane] / unbiased[0]
}

fn shaded_tiled_plane(width: u32, height: u32, tile: f32, offset: f32, seed: u64) -> Vec<f32> {
    let grain = gaussian_field(width as usize, height as usize, seed);
    let mut plane = Vec::with_capacity(grain.len());

    for y in 0..height {
        for x in 0..width {
            let sx = x as f32 + offset;
            let sy = y as f32;
            let tx = (sx / tile).floor() as i32;
            let ty = (sy / tile).floor() as i32;
            let base = if (tx + ty).rem_euclid(2) == 1 {
                0.6_f32
            } else {
                0.4_f32
            };
            let shading = (1.8_f32 / 255.0_f32) * (2.0 * std::f32::consts::PI * sx / 16.0).sin();
            let sample = grain[(y * width + x) as usize] as f32;
            plane.push(base + shading + SIGMA * sample);
        }
    }

    plane
}

#[test]
fn subpixel_panning_420_luma_and_chroma_export_recovers_unbiased_lags() {
    let client = make_client();
    let luma_params = Nl4dParams {
        grain_data: true,
        ..Nl4dParams::default()
    };
    let chroma_params = Nl4dParams {
        channels: ChannelMode::Chroma,
        grain_data: true,
        ..Nl4dParams::default()
    };

    let align = StorageAlign::from_gpu_client(&client);
    let radius = chroma_params.temporal_radius;
    let grid = fine_motion_ctx(GRID_CHROMA_WIDTH, GRID_CHROMA_HEIGHT, 0, align);
    let reading_slots = lookahead_frames(radius);
    let ring = LumaMotionRing::new(&client, &grid, radius, FOUR_TWO_ZERO, reading_slots, true)
        .expect("luma motion ring");
    let model_depth = 32;
    let mut producer =
        PairModelProducer::new(&client, GRID_WIDTH, GRID_HEIGHT, SampleFormat::F32, model_depth)
            .expect("model producer");
    let model_ring = ModelRing::from_buffer(producer.models().clone(), model_depth);
    let (luma_motion, chroma_motion) = SharedMotion::pair(model_ring, Some(ring));

    let mut luma = Nl4dDenoiser::new(&client, luma_params, GRID_WIDTH, GRID_HEIGHT).expect("luma pass");
    let mut chroma = Nl4dDenoiser::new(&client, chroma_params, GRID_CHROMA_WIDTH, GRID_CHROMA_HEIGHT)
        .expect("chroma pass");

    luma.set_shared_motion(luma_motion).expect("luma motion");
    chroma.set_shared_motion(chroma_motion).expect("chroma motion");

    for frame_index in 0..GRID_FRAMES as u32 {
        let luma_offset = 3.0_f32 * frame_index as f32;
        let chroma_offset = 1.5_f32 * frame_index as f32;
        let seed = 3 * frame_index as u64 + 900;
        let luma_frame = shaded_tiled_plane(GRID_WIDTH, GRID_HEIGHT, 96.0, luma_offset, seed);
        let cb_plane = shaded_tiled_plane(
            GRID_CHROMA_WIDTH,
            GRID_CHROMA_HEIGHT,
            48.0,
            chroma_offset,
            seed + 1,
        );
        let cr_plane = shaded_tiled_plane(
            GRID_CHROMA_WIDTH,
            GRID_CHROMA_HEIGHT,
            48.0,
            chroma_offset,
            seed + 2,
        );
        let chroma_frame: Vec<f32> = cb_plane
            .iter()
            .zip(&cr_plane)
            .flat_map(|(&cb, &cr)| [cb, cr])
            .collect();

        let luma_buf = upload(&client, &luma_frame);
        producer
            .push(&client, &luma_buf, frame_index)
            .expect("model push");
        luma.push_frame(&luma_frame);
        luma.denoise().expect("luma denoise");

        let centred_chroma = centre(&chroma_frame, 2);
        chroma.push_frame(&centred_chroma);
        chroma.denoise().expect("chroma denoise");
    }

    let luma_chunks = luma.drain_grain_chunks().expect("luma drain");
    let chroma_chunks = chroma.drain_grain_chunks().expect("chroma drain");
    let luma_table = merged_table(&luma_chunks);
    let cb_table = merged_chroma_table(&chroma_chunks, 0);
    let cr_table = merged_chroma_table(&chroma_chunks, 1);

    assert!(total_pixels(&luma_table) > 0.0, "expected accepted luma pixels");
    assert!(total_pixels(&cb_table) > 0.0, "expected accepted Cb pixels");
    assert!(total_pixels(&cr_table) > 0.0, "expected accepted Cr pixels");

    for (label, table) in [("luma", &luma_table), ("Cb", &cb_table), ("Cr", &cr_table)] {
        for (dy, dx) in [(0, 1), (1, 0), (0, 2), (2, 0)] {
            let corr = unbiased_lag_correlation(table, dy, dx);
            assert!(
                corr.abs() < 0.08,
                "{label} sub-pixel pan lag ({dy}, {dx}) correlation {corr}"
            );
        }
    }
}

#[test]
fn buffer_sizes_deduplicates_subpixel_field_and_zero_radius_grain_data_is_safe() {
    let both = Nl4dParams {
        stabilize: Some(StabilizeStrength::Medium),
        grain_data: true,
        temporal_radius: 2,
        ..Nl4dParams::default()
    };
    let names = buffer_names(&both);
    let subpixel_count = names
        .iter()
        .filter(|&&name| name == "gathered subpixel motion field")
        .count();
    assert_eq!(
        subpixel_count, 1,
        "gathered subpixel motion field must be listed once when both stabilize and grain_data are enabled"
    );

    let zero_radius = Nl4dParams {
        temporal_radius: 0,
        grain_data: true,
        ..Nl4dParams::default()
    };
    let zero_names = buffer_names(&zero_radius);
    assert!(
        !zero_names.contains(&"gathered subpixel motion field"),
        "zero temporal_radius should not allocate gathered subpixel motion field"
    );

    // Direct GrainExport::save_vectors with subpixel_mv = None and next_neighbour = None must not panic.
    let client = make_client();
    let geometry = GrainGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
        blocks_x: WIDTH / DIRECT_STEP,
        blocks_y: HEIGHT / DIRECT_STEP,
        step: DIRECT_STEP,
        ring_frames: DIRECT_RING_FRAMES,
    };
    let blocks = geometry.blocks_x * geometry.blocks_y;
    let mut export = GrainExport::new(&client, geometry, LUMA_PASS).expect("export");
    let mut fields = still_fields(&client, blocks);
    fields.subpixel_mv = None;
    export
        .save_vectors(&client, &fields, 0, None)
        .expect("save_vectors with next_neighbour = None should not require subpixel_mv");

    // A single-frame stream has no next neighbour and drains cleanly with 0 accepted source pixels.
    let single_frame = grain_frames(SIGMA, 1);
    let (outputs, chunks, has_export) = run(params(true), &single_frame);
    let table = merged_table(&chunks);

    assert!(has_export);
    assert_eq!(outputs.len(), 1);
    assert_eq!(frames_counted(&chunks), 1);
    assert_eq!(total_pixels(&table), 0.0);
}
