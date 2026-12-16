use super::device_align;
use crate::engine::align::StorageAlign;
use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::noise::FrameGeometry;
use crate::noise::colour::ColourGrid;
use crate::noise::colour_blocks::{ColourBlocks, ColourGainInputs};
use crate::noise::correlation::build_spatial_offset_lut;
use crate::noise::derived::{DERIVED_WORDS, DerivedValues};
use crate::noise::fold::{FoldSettings, NoiseSettings};
use crate::noise::grain_autocov::{
    GRAIN_AUTOCOV_WORDS,
    grain_lag_weights,
    launch_grain_autocov as gpu_launch_grain_autocov,
};
use crate::noise::history::WindowBounds;
use crate::noise::settings::{NoiseShape, ReadingSettings};
use crate::noise::spatial::{
    RESULTS_PER_SLOT,
    noise_partials_slot_stride_bytes,
    partials_len,
    run_noise_estimate,
};
use crate::noise::state::NoiseState;
use crate::noise::temporal::{
    MotionFieldShape,
    StatsSlots,
    run_temporal_noise_stats,
    temporal_stats_buf_bytes,
    temporal_stats_slot_len,
    temporal_stats_slot_stride_bytes,
};
use crate::noise::tests::fold_reference::{COEFFICIENTS, CONSUMER};
use crate::noise::tests::frames::{Plane, synthetic_frame};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::hashed_ring;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: u32 = 3;

fn luma_shape(client: &GpuClient, temporal: bool) -> NoiseShape {
    NoiseShape {
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
        frames: FRAMES,
        ring_radius: FRAMES / 2,
        temporal,
        scene_driven: false,
        align: StorageAlign::from_gpu_client(client),
    }
}

fn luma_state(client: &GpuClient) -> NoiseState {
    let shape = luma_shape(client, true);

    NoiseState::new(client, shape, NoiseSettings::default(), DerivedValues::default())
        .expect("gpu noise state")
}

fn luma_ring(client: &GpuClient) -> GpuBuffer {
    let frames = hashed_ring(WIDTH, HEIGHT, 1, FRAMES, 7);
    client.upload(&frames).expect("upload ring")
}

fn to_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn queued_stats_match_the_direct_launches() {
    let client = test_gpu_client();
    let ring = luma_ring(&client);
    let queued = luma_state(&client);
    let shape = luma_shape(&client, true);

    queued.queue_still_stats(&ring, 1, 0).expect("the stats queue");
    let (queued_partials, queued_row, queued_records) = queued.read_slot_stats(1);

    let frame = FrameGeometry {
        width: shape.width,
        height: shape.height,
    };
    let partials_stride = noise_partials_slot_stride_bytes(shape.width, shape.height, shape.align);
    let partials_buf = client
        .alloc(partials_stride * u64::from(shape.frames))
        .expect("alloc partials");
    let results_buf = client
        .alloc((shape.frames as usize * RESULTS_PER_SLOT * size_of::<f32>()) as u64)
        .expect("alloc results");
    let partials_words = partials_len(shape.width, shape.height);
    let partials_bytes = (partials_words * size_of::<f32>()) as u64;
    let partials_slot = partials_buf.range(partials_stride, partials_bytes);
    run_noise_estimate(
        &client,
        &ring,
        partials_slot,
        results_buf.whole(),
        frame,
        shape.channels,
        1,
    )
    .expect("direct estimate queues");

    let stats_bytes = temporal_stats_buf_bytes(
        shape.width,
        shape.height,
        shape.channels,
        shape.frames,
        shape.align,
    );
    let stats_buf = client.alloc(stats_bytes as u64).expect("alloc stats");
    let stats_stride =
        temporal_stats_slot_stride_bytes(shape.width, shape.height, shape.channels, shape.align);
    let slot_words = temporal_stats_slot_len(shape.width, shape.height, shape.channels);
    let stats_slot = stats_buf.range(stats_stride, (slot_words * size_of::<f32>()) as u64);
    let still_mv = client.upload(&[0_i32, 0_i32]).expect("upload still mv");
    let motion = MotionFieldShape {
        offset: 0,
        step: 1,
        blocks_x: 1,
        blocks_y: 1,
    };
    let slots = StatsSlots { new: 1, prev: 0 };
    run_temporal_noise_stats(
        &client,
        &ring,
        &still_mv,
        stats_slot,
        frame,
        shape.channels,
        motion,
        slots,
    )
    .expect("direct stats queue");

    let all_partials: Vec<f32> = client.read(&partials_buf).expect("read direct partials");
    let partials_start = partials_stride as usize / size_of::<f32>();
    let direct_partials = &all_partials[partials_start..partials_start + partials_words];
    let direct_results: Vec<f32> = client.read(&results_buf).expect("read direct results");
    let all_records: Vec<f32> = client.read(&stats_buf).expect("read direct records");
    let stats_start = stats_stride as usize / size_of::<f32>();
    let direct_records = &all_records[stats_start..stats_start + slot_words];
    let direct_row: [f32; RESULTS_PER_SLOT] = direct_results[RESULTS_PER_SLOT..2 * RESULTS_PER_SLOT]
        .try_into()
        .expect("row width");

    assert_eq!(to_bits(&queued_partials), to_bits(direct_partials));
    assert_eq!(to_bits(&queued_row), to_bits(&direct_row));
    assert_eq!(to_bits(&queued_records), to_bits(direct_records));
}

#[test]
fn a_slot_with_no_previous_frame_reads_a_zeroed_record() {
    let client = test_gpu_client();
    let ring = luma_ring(&client);
    let state = luma_state(&client);

    state.queue_still_stats(&ring, 2, 1).expect("the stats queue");
    let (_, _, measured_records) = state.read_slot_stats(2);
    let measured_any = measured_records.iter().any(|&value| value != 0.0);
    assert!(measured_any);

    state.queue_lone_stats(&ring, 2).expect("the stats queue");
    let (partials, _, zeroed_records) = state.read_slot_stats(2);

    let partials_any = partials.iter().any(|&value| value != 0.0);
    let records_zero = zeroed_records.iter().all(|&value| value == 0.0);
    assert!(partials_any);
    assert!(records_zero);
}

#[test]
fn a_state_without_temporal_stats_hands_out_no_records() {
    let client = test_gpu_client();
    let ring = luma_ring(&client);
    let shape = luma_shape(&client, false);
    let state = NoiseState::new(&client, shape, NoiseSettings::default(), DerivedValues::default())
        .expect("gpu noise state");

    state.queue_still_stats(&ring, 1, 0).expect("the estimate queues");

    let (_, _, records) = state.read_slot_stats(1);
    assert!(records.is_empty());
    assert!(state.stats().is_none());
}

#[test]
fn set_settings_replaces_every_setting() {
    let client = test_gpu_client();
    let mut state = luma_state(&client);

    let scaled_reading = ReadingSettings { frame_spectrum: true };
    let fold = FoldSettings {
        sigma_scale: 1.25,
        ..FoldSettings::default()
    };
    let scaled = NoiseSettings {
        reading: scaled_reading,
        fold,
    };
    state.set_settings(scaled).expect("set scaled settings");
    assert_eq!(state.settings(), scaled);

    let plain = NoiseSettings::default();
    state.set_settings(plain).expect("set plain settings");
    assert_eq!(state.settings(), plain);
}

#[test]
fn a_fixed_state_queues_nothing_and_snapshots_its_values() {
    let client = test_gpu_client();
    let ring = luma_ring(&client);
    let shape = luma_shape(&client, true);
    let fixed = DerivedValues {
        sigma: [0.02, 0.0],
        h2_inv_norm: 12.5,
        ..DerivedValues::default()
    };
    let state = NoiseState::fixed(&client, shape, fixed, None).expect("fixed state");

    state.queue_still_stats(&ring, 1, 0).expect("the stats queue");
    let launches = state.queue_reading(1).expect("the reading queues");
    state.record_reading(1, 0).expect("record reading");
    let bounds = WindowBounds::around(0, 0);
    state.queue_window_fold(bounds).expect("the fold queues");
    state.reset_stream();

    assert!(!state.is_measured());
    assert_eq!(launches, 0);
    assert_eq!(state.stream_frame_count(), 0);

    let snapshot = state.snapshot().expect("the snapshot reads back");
    assert_eq!(snapshot.derived, fixed);
    assert_eq!(snapshot.median, None);
}

#[test]
fn a_fixed_state_snapshots_the_values_it_was_last_given() {
    let client = test_gpu_client();
    let shape = luma_shape(&client, false);
    let unset = DerivedValues::default();
    let mut state = NoiseState::fixed(&client, shape, unset, None).expect("fixed state");
    let replaced = DerivedValues {
        input_noise_offset: 3.5,
        ..DerivedValues::default()
    };

    state.set_fixed(replaced).expect("set fixed");

    let snapshot = state.snapshot().expect("the snapshot reads back");
    assert_eq!(snapshot.derived, replaced);
}

const STREAM_WIDTH: u32 = 256;
const STREAM_HEIGHT: u32 = 192;
const STREAM_FRAMES: u32 = 5;
const STREAM_LEN: u32 = 12;
const CUT_FRAME: u32 = 6;
const OFFSET_RADIUS: u32 = 3;

fn stream_luma_shape(align: StorageAlign) -> NoiseShape {
    NoiseShape {
        width: STREAM_WIDTH,
        height: STREAM_HEIGHT,
        channels: 1,
        frames: STREAM_FRAMES,
        ring_radius: STREAM_FRAMES / 2,
        temporal: true,
        scene_driven: false,
        align,
    }
}

fn chroma_shape(align: StorageAlign) -> NoiseShape {
    NoiseShape {
        width: STREAM_WIDTH / 2,
        height: STREAM_HEIGHT / 2,
        channels: 2,
        frames: STREAM_FRAMES,
        ring_radius: STREAM_FRAMES / 2,
        temporal: true,
        scene_driven: false,
        align,
    }
}

fn test_geometry() -> Geometry {
    Geometry {
        width: STREAM_WIDTH,
        height: STREAM_HEIGHT,
        chroma: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: true,
    }
}

fn test_settings(frame_spectrum: bool) -> NoiseSettings {
    NoiseSettings {
        reading: ReadingSettings { frame_spectrum },
        fold: FoldSettings {
            sigma_scale: 1.0,
            consumer: CONSUMER,
            coefficients: COEFFICIENTS,
            offset_tables: Some(OFFSET_RADIUS),
            spectrum: frame_spectrum,
        },
    }
}

#[test]
fn gpu_noise_state_fixed_and_set_fixed() {
    let gpu = test_gpu_client();
    let gpu_shape = stream_luma_shape(device_align(&gpu));

    let initial = DerivedValues {
        sigma: [0.02, 0.0],
        noise_offset: 0.0004,
        input_noise_offset: 0.0005,
        ..DerivedValues::default()
    };
    let mut gpu_state =
        NoiseState::fixed(&gpu, gpu_shape, initial, Some(OFFSET_RADIUS)).expect("fixed gpu noise state");

    assert!(!gpu_state.is_measured());
    assert_eq!(gpu_state.stream_frame_count(), 0);
    assert!(gpu_state.reading_history().is_none());

    let gpu_snap = gpu_state.snapshot().expect("gpu snapshot");
    assert_eq!(gpu_snap.derived, initial);
    assert!(gpu_snap.median.is_none());

    let updated = DerivedValues {
        sigma: [0.05, 0.0],
        noise_offset: 0.0025,
        input_noise_offset: 0.003,
        ..DerivedValues::default()
    };
    gpu_state.set_fixed(updated).expect("set_fixed gpu");

    let gpu_snap = gpu_state.snapshot().expect("gpu snapshot after update");
    assert_eq!(gpu_snap.derived, updated);

    let gpu_spatial = gpu
        .read::<f32>(gpu_state.spatial_offsets().expect("gpu spatial"))
        .expect("read gpu spatial");
    let expected_spatial = build_spatial_offset_lut(OFFSET_RADIUS, 0.0, updated.noise_offset);
    assert_eq!(gpu_spatial, expected_spatial);

    let gpu_pilot = gpu
        .read::<f32>(gpu_state.pilot_offsets().expect("gpu pilot"))
        .expect("read gpu pilot");
    let expected_pilot = build_spatial_offset_lut(OFFSET_RADIUS, 0.0, updated.input_noise_offset);
    assert_eq!(gpu_pilot, expected_pilot);

    let mut new_settings = gpu_state.settings();
    new_settings.fold.offset_tables = Some(2);
    gpu_state.set_settings(new_settings).expect("set_settings");
    assert_eq!(gpu_state.settings().fold.offset_tables, Some(2));
}

#[test]
fn gpu_noise_state_luma_stream() {
    let gpu = test_gpu_client();

    let gpu_shape = stream_luma_shape(device_align(&gpu));
    let settings = test_settings(true);
    let initial = DerivedValues::default();

    let mut gpu_state = NoiseState::new(&gpu, gpu_shape, settings, initial).expect("gpu luma noise state");

    let geometry = test_geometry();
    let gpu_blocks = ColourBlocks::new(&gpu, geometry, STREAM_FRAMES as usize)
        .expect("gpu colour blocks")
        .expect("yuv420 allocates colour blocks");
    gpu_state
        .measure_colour(gpu_blocks.source(ColourGrid::Luma))
        .expect("measure gpu colour");

    let luma_plane = Plane::luma(STREAM_WIDTH, STREAM_HEIGHT);
    let cb_plane = Plane::luma(STREAM_WIDTH / 2, STREAM_HEIGHT / 2);
    let mut ring_host = vec![0.0_f32; luma_plane.frame_len() * STREAM_FRAMES as usize];

    let no_cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    let mut cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    cut_words[STATS_CUT as usize] = 1;

    let gpu_no_cut = gpu.upload_read_only(&no_cut_words).expect("upload no cut");
    let gpu_cut = gpu.upload_read_only(&cut_words).expect("upload cut");

    for frame in 0..STREAM_LEN {
        let slot = frame % STREAM_FRAMES;
        let seed = if frame < CUT_FRAME { 300 } else { 900 };
        let luma_data = synthetic_frame(luma_plane, seed, frame);
        let cb_data = synthetic_frame(cb_plane, seed + 200, frame);
        let cr_data = synthetic_frame(cb_plane, seed + 400, frame);

        let start = slot as usize * luma_plane.frame_len();
        let end = start + luma_plane.frame_len();
        ring_host[start..end].copy_from_slice(&luma_data);

        let gpu_ring = gpu.upload_read_only(&ring_host).expect("upload gpu ring");

        let gpu_y = gpu.upload_read_only(&luma_data).expect("upload gpu y");
        let gpu_cb = gpu.upload_read_only(&cb_data).expect("upload gpu cb");
        let gpu_cr = gpu.upload_read_only(&cr_data).expect("upload gpu cr");
        gpu_blocks
            .queue([&gpu_y, &gpu_cb, &gpu_cr], frame)
            .expect("queue gpu colour means");

        if frame == 0 {
            gpu_state
                .queue_lone_stats(&gpu_ring, slot)
                .expect("gpu lone stats");
        } else {
            let previous = (frame - 1) % STREAM_FRAMES;
            gpu_state
                .queue_still_stats(&gpu_ring, slot, previous)
                .expect("gpu still stats");

            let gpu_stats = if frame == CUT_FRAME { &gpu_cut } else { &gpu_no_cut };
            gpu_state
                .queue_cut_gate(slot, gpu_stats, STATS_CUT)
                .expect("gpu cut gate");
        }

        gpu_state.queue_reading(slot).expect("gpu reading");
        gpu_state
            .queue_colour_cells(slot, frame)
            .expect("gpu colour cells");
        gpu_state.record_reading(slot, frame).expect("gpu record reading");
    }

    assert_eq!(gpu_state.stream_frame_count(), STREAM_LEN);

    let bounds = WindowBounds::around(STREAM_LEN - 2, STREAM_LEN - 1);
    gpu_state.queue_window_fold(bounds).expect("gpu window fold");

    let gpu_snap = gpu_state.snapshot().expect("gpu snapshot");
    assert!(gpu_snap.median.is_some());
    assert!(gpu_snap.rho.is_some());
    assert!(gpu_snap.derived.sigma[0].is_finite() && gpu_snap.derived.sigma[0] > 0.0);

    let weights = grain_lag_weights();
    let gpu_weights = gpu.upload_read_only(&weights).expect("upload gpu weights");
    let gpu_table = gpu
        .alloc(u64::from(GRAIN_AUTOCOV_WORDS) * 4)
        .expect("alloc gpu autocov");
    gpu_launch_grain_autocov(
        &gpu,
        gpu_state.reading_history().expect("gpu history"),
        gpu_state.derived(),
        &gpu_weights,
        &gpu_table,
        STREAM_LEN - 2,
    )
    .expect("gpu grain autocov");

    let gpu_autocov = gpu.read::<f32>(&gpu_table).expect("read gpu autocov");
    assert_eq!(gpu_autocov.len(), GRAIN_AUTOCOV_WORDS as usize);
    assert!(gpu_autocov[0].is_finite() && gpu_autocov[0] > 0.0);

    gpu_state
        .queue_scene_fold(bounds, [0.035, 0.0])
        .expect("gpu scene fold");
    let gpu_scene_derived = gpu.read::<f32>(gpu_state.derived()).expect("gpu derived");
    assert_eq!(gpu_scene_derived.len(), DERIVED_WORDS as usize);
    assert!(gpu_scene_derived.iter().all(|value| value.is_finite()));

    gpu_state.reset_stream();
    assert_eq!(gpu_state.stream_frame_count(), 0);
}

#[test]
fn gpu_noise_state_chroma_colour_gains() {
    let gpu = test_gpu_client();

    let gpu_shape = chroma_shape(device_align(&gpu));
    let settings = test_settings(false);
    let initial = DerivedValues::default();

    let mut gpu_state = NoiseState::new(&gpu, gpu_shape, settings, initial).expect("gpu chroma noise state");

    let geometry = test_geometry();
    let gpu_blocks = ColourBlocks::new(&gpu, geometry, STREAM_FRAMES as usize)
        .expect("gpu colour blocks")
        .expect("yuv420 allocates colour blocks");
    gpu_state
        .measure_colour(gpu_blocks.source(ColourGrid::Chroma))
        .expect("measure gpu chroma colour");

    let luma_plane = Plane::luma(STREAM_WIDTH, STREAM_HEIGHT);
    let chroma_plane = Plane::chroma(STREAM_WIDTH / 2, STREAM_HEIGHT / 2);
    let single_chroma = Plane::luma(STREAM_WIDTH / 2, STREAM_HEIGHT / 2);
    let mut ring_host = vec![0.0_f32; chroma_plane.frame_len() * STREAM_FRAMES as usize];

    for frame in 0..5_u32 {
        let slot = frame % STREAM_FRAMES;
        let luma_data = synthetic_frame(luma_plane, 100, frame);
        let cb_data = synthetic_frame(single_chroma, 200, frame);
        let cr_data = synthetic_frame(single_chroma, 400, frame);

        let mut interleaved = Vec::with_capacity(chroma_plane.frame_len());
        for (&cb, &cr) in cb_data.iter().zip(&cr_data) {
            interleaved.push(cb);
            interleaved.push(cr);
        }

        let start = slot as usize * chroma_plane.frame_len();
        let end = start + chroma_plane.frame_len();
        ring_host[start..end].copy_from_slice(&interleaved);

        let gpu_ring = gpu.upload_read_only(&ring_host).expect("upload gpu chroma ring");

        let gpu_y = gpu.upload_read_only(&luma_data).expect("upload gpu y");
        let gpu_cb = gpu.upload_read_only(&cb_data).expect("upload gpu cb");
        let gpu_cr = gpu.upload_read_only(&cr_data).expect("upload gpu cr");
        gpu_blocks
            .queue([&gpu_y, &gpu_cb, &gpu_cr], frame)
            .expect("queue gpu colour means");

        if frame == 0 {
            gpu_state
                .queue_lone_stats(&gpu_ring, slot)
                .expect("gpu lone stats");
        } else {
            let previous = (frame - 1) % STREAM_FRAMES;
            gpu_state
                .queue_still_stats(&gpu_ring, slot, previous)
                .expect("gpu still stats");
        }

        gpu_state.queue_reading(slot).expect("gpu chroma reading");
        gpu_state
            .queue_colour_cells(slot, frame)
            .expect("gpu chroma colour cells");
        gpu_state
            .record_reading(slot, frame)
            .expect("gpu record chroma reading");
    }

    let bounds = WindowBounds::around(2, 4);
    gpu_state
        .queue_window_fold(bounds)
        .expect("gpu chroma window fold");

    let gpu_gains = gpu
        .read::<f32>(gpu_state.colour_gains().expect("gpu chroma gains"))
        .expect("read gpu chroma gains");
    assert!(gpu_gains.iter().all(|value| value.is_finite()));

    let gain_inputs = gpu_state
        .colour_gain_inputs(4)
        .expect("gain inputs")
        .expect("chroma has gain inputs");
    assert_eq!(gain_inputs.gains_len, gpu_gains.len());
    assert!(gain_inputs.gains.bytes() > 0);
    assert!(gain_inputs.means.bytes() > 0);
    assert!(gain_inputs.means_len > 0);
    assert!(gain_inputs.scale > 0.0);
    assert!(gpu_state.colour_cells().is_some());
    assert!(gpu_state.colour_fit().is_some());

    let unread = ColourGainInputs::unread(gpu.dummy_buffer());
    assert_eq!(unread.gains_len, 1);
    assert_eq!(unread.means_len, 1);
    assert_eq!(unread.scale, 0.0);

    gpu_blocks.clear();
    assert!(gpu_blocks.read(ColourGrid::Chroma, 4).is_none());
}

#[test]
fn gpu_noise_state_two_channel_scene_fold() {
    let gpu = test_gpu_client();
    let shape = chroma_shape(device_align(&gpu));
    let sigma_scale = 1.25_f32;
    let settings = NoiseSettings {
        reading: ReadingSettings {
            frame_spectrum: false,
        },
        fold: FoldSettings {
            sigma_scale,
            consumer: CONSUMER,
            coefficients: COEFFICIENTS,
            offset_tables: None,
            spectrum: false,
        },
    };
    let initial = DerivedValues::default();
    let gpu_state = NoiseState::new(&gpu, shape, settings, initial).expect("gpu chroma noise state");

    gpu_state.record_reading(0, 0).expect("record frame 0");
    let bounds = WindowBounds::around(0, 0);
    let sigmas = [0.015_f32, 0.045_f32];
    gpu_state
        .queue_scene_fold(bounds, sigmas)
        .expect("2-channel scene fold");

    let snapshot = gpu_state.snapshot().expect("snapshot");
    let derived = snapshot.derived;
    let expected_cb = sigmas[0] * sigma_scale;
    let expected_cr = sigmas[1] * sigma_scale;
    let expected_sum = expected_cb * expected_cb + expected_cr * expected_cr;
    let expected_weight = expected_cb * expected_cb * CONSUMER.weight_g_max * CONSUMER.weight_g_max;
    let expected_h2 = COEFFICIENTS
        .h2_per_inverse_variance
        .expect("test coefficients use auto h2")
        * 2.0
        / expected_sum;
    let expected_pilot_h2 = expected_h2 * COEFFICIENTS.pilot_h2_factor;
    let expected_input_offset = COEFFICIENTS.offset_per_variance * expected_sum;
    let expected_noise_offset = if COEFFICIENTS.main_offset {
        expected_input_offset
    } else {
        0.0
    };

    assert!((derived.sigma[0] - expected_cb).abs() <= 1e-6);
    assert!((derived.sigma[1] - expected_cr).abs() <= 1e-6);
    assert_eq!(derived.rho, 0.0);
    assert!((derived.weight_scale - expected_weight).abs() <= 1e-6);
    assert!((derived.h2_inv_norm - expected_h2).abs() <= 1e-4 * expected_h2);
    assert!((derived.pilot_h2_inv_norm - expected_pilot_h2).abs() <= 1e-4 * expected_pilot_h2);
    assert!((derived.input_noise_offset - expected_input_offset).abs() <= 1e-6);
    assert!((derived.noise_offset - expected_noise_offset).abs() <= 1e-6);
}
