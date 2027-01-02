#![cfg(any(feature = "vulkan", feature = "metal"))]

mod direct;
mod subpixel_pan;

use super::synthetic::gaussian_field;
use crate::bench_api::HostIo;
use crate::front::lookahead_frames;
use crate::gpu::GpuClient;
use crate::grain::MeasuredPlanes;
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
    STRENGTH_GROUPS,
};
use crate::grain::fit::undo_mean_removal;
use crate::motion::Subsampling;
use crate::nl4d::denoiser::{BufferSizeFlags, buffer_sizes};
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::options::{ChannelMode, HqParams};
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

/// Unbiased normalized autocorrelation at `(dy, dx)` after undoing block mean removal.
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
    let sizes = buffer_sizes(&client, params, WIDTH, HEIGHT, BufferSizeFlags::default());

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

#[test]
fn drain_indexed_tracks_first_stream_frame_across_chunks_and_discard() {
    let client = make_client();
    let export_on = params(true);
    let mut denoiser = Nl4dDenoiser::new(&client, export_on, WIDTH, HEIGHT).expect("construction");
    let frames = grain_frames(SIGMA, 30);
    let mut all_chunks = Vec::new();

    for (index, frame) in frames.iter().enumerate() {
        denoiser.push_frame(frame);
        let _ = denoiser.denoise().expect("denoise");

        if index == 25 {
            let mid = denoiser.drain_indexed_grain_chunks().expect("mid-stream drain");
            all_chunks.extend(mid);
        }
    }

    denoiser.flush(|_| {}).expect("flush");
    let tail = denoiser.drain_indexed_grain_chunks().expect("tail drain");
    all_chunks.extend(tail);

    assert!(
        all_chunks.len() >= 2,
        "expected chunks across the 24-frame boundary and mid-stream drain"
    );

    let mut next_frame = 0u32;
    for indexed in &all_chunks {
        assert_eq!(
            indexed.first_stream_frame, next_frame,
            "chunk should start immediately after the previous chunk"
        );
        assert!(indexed.chunk.frames > 0, "empty chunks must not be emitted");
        next_frame += indexed.chunk.frames;
    }

    assert_eq!(next_frame, 30, "all 30 frames must be covered contiguously");

    let extra_frames = grain_frames(SIGMA, 5);
    let mut outputs = Vec::new();
    denoise_stream(&mut denoiser, &extra_frames, &mut outputs);
    denoiser.discard_grain_chunks();

    let after_discard = denoiser
        .drain_indexed_grain_chunks()
        .expect("drain after discard");
    assert!(
        after_discard.is_empty(),
        "discard_grain_chunks must drop all pending GPU grain chunks"
    );
}

#[test]
fn grain_persistence_false_skips_persistence_buffers_and_matches_tables_bit_identically() {
    let frames = grain_frames(SIGMA, 12);

    let persist_on = params(true);
    let persist_off = Nl4dParams {
        grain_persistence: false,
        ..params(true)
    };

    let names_on = buffer_names(&persist_on);
    let names_off = buffer_names(&persist_off);
    assert!(names_on.contains(&PERSISTENCE_HISTORY));
    assert!(names_on.contains(&PERSISTENCE_PARTIALS));
    assert!(
        !names_off.contains(&PERSISTENCE_HISTORY),
        "grain_persistence=false must omit persistence history buffer"
    );
    assert!(
        !names_off.contains(&PERSISTENCE_PARTIALS),
        "grain_persistence=false must omit persistence partials buffer"
    );

    let (_, chunks_on, _) = run(persist_on, &frames);
    let (_, chunks_off, _) = run(persist_off, &frames);
    assert_eq!(chunks_on.len(), chunks_off.len());

    for (on, off) in chunks_on.iter().zip(&chunks_off) {
        assert_eq!(on.frames, off.frames);
        assert!(
            off.frame_records.is_empty(),
            "grain_persistence=false must emit empty frame_records"
        );
        assert_eq!(
            on.frame_tables.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            off.frame_tables.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "frame_tables must match bit-identically when persistence is skipped"
        );
        assert_eq!(
            on.frame_spatial_tables
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            off.frame_spatial_tables
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "frame_spatial_tables must match bit-identically when persistence is skipped"
        );
        assert_eq!(
            on.frame_removed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            off.frame_removed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "frame_removed must match bit-identically when persistence is skipped"
        );
        assert_eq!(
            on.frame_sigma.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            off.frame_sigma.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "frame_sigma must match bit-identically when persistence is skipped"
        );
        assert_eq!(
            on.frame_calm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            off.frame_calm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "frame_calm must match bit-identically when persistence is skipped"
        );
    }
}
