use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::noise::derived::DerivedValues;
use crate::noise::fold::{FoldSettings, NoiseSettings};
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::spatial::run_noise_estimate;
use crate::noise::gpu::state::GpuNoiseState;
use crate::noise::gpu::temporal::{MotionFieldShape, StatsSlots, run_temporal_noise_stats};
use crate::noise::history::WindowBounds;
use crate::noise::spatial::{RESULTS_PER_SLOT, noise_partials_slot_stride_bytes, partials_len};
use crate::noise::state::{NoiseShape, ReadingSettings};
use crate::noise::temporal::{
    temporal_stats_buf_bytes,
    temporal_stats_slot_len,
    temporal_stats_slot_stride_bytes,
};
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
        align: StorageAlign::from_gpu_client(client),
    }
}

fn luma_state(client: &GpuClient) -> GpuNoiseState {
    let shape = luma_shape(client, true);

    GpuNoiseState::new(client, shape, NoiseSettings::default(), DerivedValues::default())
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
    let state = GpuNoiseState::new(&client, shape, NoiseSettings::default(), DerivedValues::default())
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
    let state = GpuNoiseState::fixed(&client, shape, fixed, None).expect("fixed state");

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
    let mut state = GpuNoiseState::fixed(&client, shape, unset, None).expect("fixed state");
    let replaced = DerivedValues {
        input_noise_offset: 3.5,
        ..DerivedValues::default()
    };

    state.set_fixed(replaced).expect("set fixed");

    let snapshot = state.snapshot().expect("the snapshot reads back");
    assert_eq!(snapshot.derived, replaced);
}
