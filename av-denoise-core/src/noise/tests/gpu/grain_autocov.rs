use cubecl::prelude::*;

use super::{assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::noise::gpu::grain_autocov::launch_grain_autocov;
use crate::noise::gpu::history::GpuReadingHistory;
use crate::noise::tests::grain_autocov::{
    BANDS,
    Bands,
    DECAYING_PINS,
    TEMPORAL_RADIUS,
    assert_relative,
    decaying_bands,
    derived_words,
    falling_bands,
    history_words,
    word,
};
use crate::noise::{
    GRAIN_AUTOCOV_WORDS,
    ReadingHistory,
    grain_lag_weights,
    history_capacity,
    launch_grain_autocov as cubecl_launch_grain_autocov,
};
use crate::testing::test_gpu_client;

/// The luma level every parity case reads.
const LEVEL: f32 = 0.01;

/// A history of falling, decaying, flat and zero bands, one set in the first slot and one in the
/// last.
fn parity_slots() -> [(u32, Bands); 4] {
    let last = history_capacity(TEMPORAL_RADIUS) - 1;

    [
        (0, falling_bands()),
        (3, decaying_bands()),
        (7, [1.0; BANDS]),
        (last, decaying_bands()),
    ]
}

/// The frames each parity case reads, every filled slot, an unfilled slot and a wrapped frame.
fn parity_frames() -> [u32; 6] {
    let capacity = history_capacity(TEMPORAL_RADIUS);
    [0, 3, 7, capacity - 1, 9, capacity + 3]
}

fn cubecl_table(client: &Client, slots: &[(u32, Bands)], level: f32, frame: u32) -> Vec<f32> {
    let (records, results) = history_words(slots);
    let history = ReadingHistory::from_words(client, TEMPORAL_RADIUS, &records, &results);
    let derived_values = derived_words(level);
    let derived_bytes = f32::as_bytes(&derived_values);
    let derived = client.create_from_slice(derived_bytes);
    let lag_weights = grain_lag_weights();
    let weights_bytes = f32::as_bytes(&lag_weights);
    let weights = client.create_from_slice(weights_bytes);
    let table_bytes = GRAIN_AUTOCOV_WORDS as usize * size_of::<f32>();
    let table = client.empty(table_bytes);

    cubecl_launch_grain_autocov(client, &history, &derived, &weights, &table, frame);

    read_cubecl(client, table)
}

fn rust_gpu_table(client: &GpuClient, slots: &[(u32, Bands)], level: f32, frame: u32) -> Vec<f32> {
    let (records, results) = history_words(slots);
    let built = GpuReadingHistory::from_words(client, TEMPORAL_RADIUS, &records, &results);
    let history = built.expect("upload the history");
    let derived_values = derived_words(level);
    let derived = client.upload(&derived_values).expect("upload the derived values");
    let lag_weights = grain_lag_weights();
    let weights = client.upload(&lag_weights).expect("upload the weights");
    let table_fill = [f32::NAN; GRAIN_AUTOCOV_WORDS as usize];
    let table = client.upload(&table_fill).expect("upload the table");

    let queued = launch_grain_autocov(client, &history, &derived, &weights, &table, frame);
    queued.expect("the table queues");

    client.read(&table).expect("read the table")
}

fn table_for(bands: Bands, level: f32) -> Vec<f32> {
    let gpu = test_gpu_client();
    let slots = [(0, bands)];

    rust_gpu_table(&gpu, &slots, level, 0)
}

#[test]
fn grain_autocov_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let slots = parity_slots();

    for frame in parity_frames() {
        let expected = cubecl_table(&cubecl, &slots, LEVEL, frame);
        let got = rust_gpu_table(&gpu, &slots, LEVEL, frame);

        let label = format!("frame {frame}");
        assert_sum_parity(api, &label, &expected, &got);
    }
}

#[test]
fn white_bands_give_level_squared_at_lag_zero_only_on_rust_gpu() {
    let table = table_for([1.0; BANDS], 0.02);

    assert_relative(table[0], 4.0e-4, 1.0e-5, "R(0, 0)");

    for (index, value) in table.iter().enumerate().skip(1) {
        assert!(value.abs() <= 1.0e-9, "word {index} is {value}");
    }
}

#[test]
fn decaying_bands_match_reference_on_rust_gpu() {
    let bands = decaying_bands();
    let table = table_for(bands, LEVEL);

    for ((dx, dy), expected) in DECAYING_PINS {
        let label = format!("R({dx}, {dy})");
        let value = table[word(dx, dy)];
        assert_relative(value, expected, 1.0e-4, &label);
    }
}

#[test]
fn zero_bands_give_zero_table_on_rust_gpu() {
    let table = table_for([0.0; BANDS], LEVEL);

    for (index, value) in table.iter().enumerate() {
        assert_eq!(*value, 0.0, "word {index}");
    }
}

#[test]
fn table_reads_the_frame_slot_on_rust_gpu() {
    let gpu = test_gpu_client();
    let capacity = history_capacity(TEMPORAL_RADIUS);
    let frame = 3;
    let other_frame = 5;
    let flat_bands = [1.0f32; BANDS];
    let falling = falling_bands();
    let slots = [(frame, falling), (other_frame, flat_bands)];

    let table = rust_gpu_table(&gpu, &slots, LEVEL, frame);
    let wrapped = rust_gpu_table(&gpu, &slots, LEVEL, frame + capacity);
    let other = rust_gpu_table(&gpu, &slots, LEVEL, other_frame);

    assert_eq!(
        table,
        wrapped,
        "frame {frame} and frame {} share a slot",
        frame + capacity
    );
    assert_ne!(
        table, other,
        "frames {frame} and {other_frame} read different slots"
    );
}

#[test]
fn a_short_derived_buffer_is_refused() {
    let gpu = test_gpu_client();
    let history = GpuReadingHistory::new(&gpu, TEMPORAL_RADIUS).expect("upload the history");
    let short_derived = [1.0_f32; 4];
    let derived = gpu.upload(&short_derived).expect("upload the derived values");
    let lag_weights = grain_lag_weights();
    let weights = gpu.upload(&lag_weights).expect("upload the weights");
    let table = gpu.upload(&lag_weights).expect("upload the table");

    let refused = launch_grain_autocov(&gpu, &history, &derived, &weights, &table, 0);
    assert!(
        matches!(refused, Err(GpuError::BindingRange { .. })),
        "a short derived buffer gave {refused:?}"
    );
}
