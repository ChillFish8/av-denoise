use cubecl::prelude::*;

use super::{assert_same_bits, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::noise::gpu::history::{GpuReadingHistory, record_reading};
use crate::noise::kernels::noise_record;
use crate::noise::spatial::RESULTS_PER_SLOT;
use crate::noise::{NOISE_BLOCK_1D, READING_WORDS, history_capacity};
use crate::testing::test_gpu_client;
use crate::tune::gpu::bind;

/// Ring slots of the test readings.
const RING_FRAMES: u32 = 4;

/// The ring slots each parity case copies from, the first and the last.
const PARITY_SLOTS: [u32; 2] = [0, RING_FRAMES - 1];

const TEMPORAL_RADIUS: u32 = 2;

/// The value every history word holds before a record.
const UNWRITTEN: f32 = -1.0;

/// The words of a ring and of its history, laid out slot after slot.
struct RecordWords {
    /// The ring's reading records.
    readings: Vec<f32>,
    /// The ring's Immerkær results rows.
    results: Vec<f32>,
    /// The history's reading records.
    records: Vec<f32>,
    /// The history's Immerkær results rows.
    history_results: Vec<f32>,
}

impl RecordWords {
    /// Distinct ring words and an unwritten history.
    fn new() -> RecordWords {
        let capacity = history_capacity(TEMPORAL_RADIUS) as usize;
        let readings_len = RING_FRAMES as usize * READING_WORDS as usize;
        let results_len = RING_FRAMES as usize * RESULTS_PER_SLOT;

        RecordWords {
            readings: (0..readings_len).map(|index| 0.5 + index as f32).collect(),
            results: (0..results_len).map(|index| 1000.25 + index as f32).collect(),
            records: vec![UNWRITTEN; capacity * READING_WORDS as usize],
            history_results: vec![UNWRITTEN; capacity * RESULTS_PER_SLOT],
        }
    }
}

/// The history records and results after one record.
struct Recorded {
    /// The history's reading records.
    records: Vec<f32>,
    /// The history's Immerkær results rows.
    results: Vec<f32>,
}

/// The frames each parity case records into, the first slot, the last slot and a wrapped frame.
fn parity_frames() -> [u32; 3] {
    let capacity = history_capacity(TEMPORAL_RADIUS);
    [0, capacity - 1, capacity + 2]
}

fn cubecl_record(client: &Client, words: &RecordWords, slot: u32, frame: u32) -> Recorded {
    let capacity = history_capacity(TEMPORAL_RADIUS);
    let history_slot = frame % capacity;
    let readings_bytes = f32::as_bytes(&words.readings);
    let readings = client.create_from_slice(readings_bytes);
    let results_bytes = f32::as_bytes(&words.results);
    let results = client.create_from_slice(results_bytes);
    let records_bytes = f32::as_bytes(&words.records);
    let records = client.create_from_slice(records_bytes);
    let history_bytes = f32::as_bytes(&words.history_results);
    let history_results = client.create_from_slice(history_bytes);

    let readings_arg = bind(&readings, words.readings.len());
    let results_arg = bind(&results, words.results.len());
    let records_arg = bind(&records, words.records.len());
    let history_results_arg = bind(&history_results, words.history_results.len());
    unsafe {
        noise_record::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(NOISE_BLOCK_1D),
            readings_arg,
            results_arg,
            records_arg,
            history_results_arg,
            slot,
            history_slot,
        );
    }

    let records = read_cubecl(client, records);
    let results = read_cubecl(client, history_results);
    Recorded { records, results }
}

fn rust_gpu_record(client: &GpuClient, words: &RecordWords, slot: u32, frame: u32) -> Recorded {
    let readings = client.upload(&words.readings).expect("upload the readings");
    let results = client.upload(&words.results).expect("upload the results");
    let built =
        GpuReadingHistory::from_words(client, TEMPORAL_RADIUS, &words.records, &words.history_results);
    let history = built.expect("upload the history");

    let queued = record_reading(client, &readings, &results, &history, slot, frame);
    queued.expect("the record queues");

    let records = client.read(history.records()).expect("read the records");
    let results = client.read(history.results()).expect("read the results");
    Recorded { records, results }
}

#[test]
fn record_reading_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let words = RecordWords::new();

    for slot in PARITY_SLOTS {
        for frame in parity_frames() {
            let expected = cubecl_record(&cubecl, &words, slot, frame);
            let got = rust_gpu_record(&gpu, &words, slot, frame);

            let records_label = format!("slot {slot} frame {frame} records");
            let results_label = format!("slot {slot} frame {frame} results");
            assert_same_bits(&records_label, &expected.records, &got.records);
            assert_same_bits(&results_label, &expected.results, &got.results);
        }
    }
}

#[test]
fn record_reading_copies_only_the_frame_slot_on_rust_gpu() {
    let gpu = test_gpu_client();
    let words = RecordWords::new();
    let slot = RING_FRAMES - 1;
    let frame = history_capacity(TEMPORAL_RADIUS) - 1;

    let got = rust_gpu_record(&gpu, &words, slot, frame);

    let reading_words = READING_WORDS as usize;
    let record_start = frame as usize * reading_words;
    let reading_start = slot as usize * reading_words;
    let reading = &words.readings[reading_start..reading_start + reading_words];
    assert_eq!(&got.records[record_start..], reading);
    assert!(
        got.records[..record_start]
            .iter()
            .all(|&value| value == UNWRITTEN)
    );

    let row_start = frame as usize * RESULTS_PER_SLOT;
    let result_start = slot as usize * RESULTS_PER_SLOT;
    let row = &words.results[result_start..result_start + RESULTS_PER_SLOT];
    assert_eq!(&got.results[row_start..], row);
    assert!(got.results[..row_start].iter().all(|&value| value == UNWRITTEN));
}

#[test]
fn a_ring_slot_past_the_readings_is_refused() {
    let gpu = test_gpu_client();
    let words = RecordWords::new();
    let readings = gpu.upload(&words.readings).expect("upload the readings");
    let results = gpu.upload(&words.results).expect("upload the results");
    let history = GpuReadingHistory::new(&gpu, TEMPORAL_RADIUS).expect("upload the history");

    let refused = record_reading(&gpu, &readings, &results, &history, RING_FRAMES, 0);
    assert!(
        matches!(refused, Err(GpuError::BindingRange { .. })),
        "a slot past the readings gave {refused:?}"
    );
}
