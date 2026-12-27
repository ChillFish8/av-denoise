use super::{
    BAND_HEIGHT,
    BAND_LEVELS,
    BANDED_SIZE,
    CHROMA_PAN,
    CHROMA_PASS,
    CHROMA_TILE,
    CR_SIGMA,
    DIRECT_CHROMA_FRAMES,
    DIRECT_RING_FRAMES,
    DIRECT_STEP,
    FLAT_LEVEL,
    FOUR_TWO_ZERO,
    FRAME_RATE,
    GRID_CHROMA_HEIGHT,
    GRID_CHROMA_WIDTH,
    GRID_FRAMES,
    GRID_HEIGHT,
    GRID_TOLERANCE,
    GRID_WIDTH,
    HEIGHT,
    KEPT_GAIN,
    LONE_FRAME,
    LONE_FRAMES,
    LUMA_PASS,
    MIRRORED_FRAMES,
    SIGMA,
    SUM_TOLERANCE,
    TABLE_FRAMES,
    TEXTURE_GAIN,
    WIDTH,
    buffer_names,
    frames_counted,
    grain_frames,
    make_client,
    merged_table,
    params,
    rms_std,
    run,
    total_pixels,
};
use crate::bench_api::HostIo;
use crate::engine::align::StorageAlign;
use crate::front::lookahead_frames;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::chunk::{GrainChunk, TableSums};
use crate::grain::consts::{
    AUTOCOV_LEN,
    CHROMA_PLANES,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LAGS,
    LUMA_SIGMA_LEN,
    STRENGTH_GROUPS,
};
use crate::grain::export::{GrainExport, LastFields};
use crate::grain::fit::{bucket_edges, undo_mean_removal};
use crate::grain::segment::SceneGrain;
use crate::grain::tests::mirror::{StillStream, mirror_still_chunks};
use crate::grain::tests::synthetic::{ar_field, entry_count, gaussian_field, left_weights, table_text};
use crate::grain::{FitOptions, GrainGeometry, MeasuredPlanes};
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::shared::SharedMotion;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams, StabilizeStrength};
use crate::options::ChannelMode;
use crate::testing::signals::centre;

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
            .measure(
                &client,
                &input,
                &outputs,
                slot,
                next_slot,
                output_slot,
                index as u32,
            )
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
    let (luma_motion, chroma_motion) = SharedMotion::pair(Some(ring));

    let mut luma = Nl4dDenoiser::new(&client, luma_params, GRID_WIDTH, GRID_HEIGHT).expect("luma pass");
    let mut chroma = Nl4dDenoiser::new(&client, chroma_params, GRID_CHROMA_WIDTH, GRID_CHROMA_HEIGHT)
        .expect("chroma pass");

    luma.set_shared_motion(luma_motion).expect("luma motion");
    chroma.set_shared_motion(chroma_motion).expect("chroma motion");

    let clip = tiled_pan(pan);
    for (luma_frame, chroma_frame) in &clip {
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
    let (luma_motion, chroma_motion) = SharedMotion::pair(Some(ring));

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
        stabilize: Some(StabilizeStrength::MEDIUM),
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

#[test]
fn single_frame_stream_still_populates_spatial_table_and_removed_grain() {
    let single_frame = grain_frames(SIGMA, 1);
    let (outputs, chunks, has_export) = run(params(true), &single_frame);
    let temporal = merged_table(&chunks);

    assert!(has_export);
    assert_eq!(outputs.len(), 1);
    assert_eq!(frames_counted(&chunks), 1);
    assert_eq!(
        total_pixels(&temporal),
        0.0,
        "single-frame stream has no next neighbour for temporal AR"
    );

    let spatial_pixels: f64 = chunks
        .iter()
        .map(|chunk| chunk.summed_spatial_table().pixels.iter().sum::<f64>())
        .sum();
    assert!(
        spatial_pixels > 0.0,
        "single-frame stream must populate spatial AR table, got {spatial_pixels}"
    );

    let removed_pixels: f64 = chunks
        .iter()
        .map(|chunk| chunk.summed_removed().count.iter().sum::<f64>())
        .sum();
    assert!(
        removed_pixels > 0.0,
        "single-frame stream must populate removed-grain bins, got {removed_pixels}"
    );

    let total_calm: usize = chunks.iter().map(|chunk| chunk.frame_calm.len()).sum();
    assert_eq!(total_calm, 1, "single-frame stream must record 1 calm weight");
}
