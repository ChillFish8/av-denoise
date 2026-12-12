use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::noise::grain_autocov::launch_grain_autocov;
use crate::noise::history::ReadingHistory;
use crate::noise::reading::{READING_BANDS, READING_WORDS, SPECTRUM_BANDS};
use crate::noise::spatial::RESULTS_PER_SLOT;
use crate::noise::{
    DERIVED_SIGMA,
    DERIVED_SIGMA_SCALE,
    DERIVED_WORDS,
    GRAIN_AUTOCOV_WORDS,
    GRAIN_LAGS,
    grain_lag_weights,
    history_capacity,
};
use crate::testing::test_gpu_client;

pub(super) const TEMPORAL_RADIUS: u32 = 2;
const SIGMA_SCALE: f32 = 2.0;
pub(super) const BANDS: usize = SPECTRUM_BANDS as usize;

pub(super) type Bands = [f32; BANDS];

pub(super) fn word(dx: u32, dy: u32) -> usize {
    (dy * GRAIN_LAGS + dx) as usize
}

/// The words of a derived buffer whose luma sigma over its sigma scale is `level`.
pub(super) fn derived_words(level: f32) -> Vec<f32> {
    let mut words = vec![0.0f32; DERIVED_WORDS as usize];
    words[DERIVED_SIGMA as usize] = level * SIGMA_SCALE;
    words[DERIVED_SIGMA_SCALE as usize] = SIGMA_SCALE;

    words
}

fn derived_buffer(client: &GpuClient, level: f32) -> GpuBuffer {
    let words = derived_words(level);
    client.upload(&words).expect("upload derived")
}

/// The history records and results where each `(slot, bands)` entry fills that slot's band words,
/// every other word at 0.
pub(super) fn history_words(slots: &[(u32, Bands)]) -> (Vec<f32>, Vec<f32>) {
    let capacity = history_capacity(TEMPORAL_RADIUS) as usize;
    let mut records = vec![0.0f32; capacity * READING_WORDS as usize];
    let results = vec![0.0f32; capacity * RESULTS_PER_SLOT];

    for (slot, bands) in slots {
        let start = *slot as usize * READING_WORDS as usize + READING_BANDS as usize;
        let end = start + BANDS;
        records[start..end].copy_from_slice(bands);
    }

    (records, results)
}

fn history_with(client: &GpuClient, slots: &[(u32, Bands)]) -> ReadingHistory {
    let (records, results) = history_words(slots);
    ReadingHistory::from_words(client, TEMPORAL_RADIUS, &records, &results).expect("history")
}

fn run_table(client: &GpuClient, history: &ReadingHistory, level: f32, frame: u32) -> Vec<f32> {
    let derived = derived_buffer(client, level);
    let lag_weights = grain_lag_weights();
    let weights = client.upload(&lag_weights).expect("upload lag weights");
    let table_bytes = (GRAIN_AUTOCOV_WORDS as usize * size_of::<f32>()) as u64;
    let table = client.alloc(table_bytes).expect("alloc table");

    launch_grain_autocov(client, history, &derived, &weights, &table, frame).expect("launch grain autocov");

    client.read(&table).expect("the table readback")
}

fn table_for(bands: Bands, level: f32) -> Vec<f32> {
    let client = test_gpu_client();
    let history = history_with(&client, &[(0, bands)]);

    run_table(&client, &history, level, 0)
}

pub(super) fn assert_relative(actual: f32, expected: f64, tolerance: f64, label: &str) {
    let actual = f64::from(actual);
    let error = (actual - expected).abs();
    let limit = tolerance * expected.abs();
    assert!(
        error <= limit,
        "{label} is {actual}, expected {expected} within relative {tolerance}"
    );
}

#[test]
fn lag_weights_match_dct_basis() {
    let weights = grain_lag_weights();

    for u in 0..GRAIN_LAGS as usize {
        let lag_zero = weights[u * 8];
        assert_eq!(lag_zero, 0.125, "a_{u}(0)");
    }

    let pinned = [
        (8 + 1, 0.097627799f32),
        (4 * 8 + 1, -0.017857143),
        (7 * 8 + 7, -0.009515058),
    ];
    for (index, expected) in pinned {
        let error = (weights[index] - expected).abs();
        assert!(
            error <= 1.0e-7,
            "weight {index} is {}, expected {expected}",
            weights[index]
        );
    }
}

#[test]
fn white_bands_give_level_squared_at_lag_zero_only() {
    let table = table_for([1.0; BANDS], 0.02);

    assert_relative(table[0], 4.0e-4, 1.0e-5, "R(0, 0)");

    for (index, value) in table.iter().enumerate().skip(1) {
        assert!(value.abs() <= 1.0e-9, "word {index} is {value}");
    }
}

/// Band rms that fall by a factor of `exp(0.15)` per band.
pub(super) fn decaying_bands() -> Bands {
    let mut bands = [0.0f32; BANDS];
    for (index, band) in bands.iter_mut().enumerate() {
        let k = (index + 1) as f32;
        *band = (-0.15 * k).exp();
    }

    bands
}

/// Band rms of `1 / k` for band `k`.
pub(super) fn falling_bands() -> Bands {
    let mut bands = [0.0f32; BANDS];
    for (index, band) in bands.iter_mut().enumerate() {
        *band = 1.0 / (index + 1) as f32;
    }

    bands
}

/// Reference table words of [decaying_bands] at level 0.01, keyed by `(dx, dy)`.
pub(super) const DECAYING_PINS: [((u32, u32), f64); 7] = [
    ((0, 0), 1.0e-4),
    ((1, 0), 4.310714742794654e-05),
    ((0, 1), 4.310714742794654e-05),
    ((1, 1), 1.7900658445519616e-05),
    ((2, 0), 1.4147026865442937e-05),
    ((3, 2), -5.310120240836412e-07),
    ((7, 7), -1.9592803890054608e-06),
];

#[test]
fn decaying_bands_match_reference() {
    let bands = decaying_bands();
    let table = table_for(bands, 0.01);

    for ((dx, dy), expected) in DECAYING_PINS {
        let label = format!("R({dx}, {dy})");
        let value = table[word(dx, dy)];
        assert_relative(value, expected, 1.0e-4, &label);
    }
}

#[test]
fn zero_bands_give_zero_table() {
    let table = table_for([0.0; BANDS], 0.01);

    for (index, value) in table.iter().enumerate() {
        assert_eq!(*value, 0.0, "word {index}");
    }
}

#[test]
fn table_reads_the_frame_slot() {
    let client = test_gpu_client();
    let capacity = history_capacity(TEMPORAL_RADIUS);
    let frame = 3;
    let other_frame = 5;
    let flat_bands = [1.0f32; BANDS];
    let falling = falling_bands();

    let slots = [(frame, falling), (other_frame, flat_bands)];
    let history = history_with(&client, &slots);

    let table = run_table(&client, &history, 0.01, frame);
    let wrapped = run_table(&client, &history, 0.01, frame + capacity);
    let other = run_table(&client, &history, 0.01, other_frame);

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

/// The luma level every case reads.
const LEVEL: f32 = 0.01;

fn rust_gpu_table(client: &GpuClient, slots: &[(u32, Bands)], level: f32, frame: u32) -> Vec<f32> {
    let (records, results) = history_words(slots);
    let built = ReadingHistory::from_words(client, TEMPORAL_RADIUS, &records, &results);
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

fn rust_gpu_table_for(bands: Bands, level: f32) -> Vec<f32> {
    let gpu = test_gpu_client();
    let slots = [(0, bands)];

    rust_gpu_table(&gpu, &slots, level, 0)
}

#[test]
fn white_bands_give_level_squared_at_lag_zero_only_on_rust_gpu() {
    let table = rust_gpu_table_for([1.0; BANDS], 0.02);

    assert_relative(table[0], 4.0e-4, 1.0e-5, "R(0, 0)");

    for (index, value) in table.iter().enumerate().skip(1) {
        assert!(value.abs() <= 1.0e-9, "word {index} is {value}");
    }
}

#[test]
fn decaying_bands_match_reference_on_rust_gpu() {
    let bands = decaying_bands();
    let table = rust_gpu_table_for(bands, LEVEL);

    for ((dx, dy), expected) in DECAYING_PINS {
        let label = format!("R({dx}, {dy})");
        let value = table[word(dx, dy)];
        assert_relative(value, expected, 1.0e-4, &label);
    }
}

#[test]
fn zero_bands_give_zero_table_on_rust_gpu() {
    let table = rust_gpu_table_for([0.0; BANDS], LEVEL);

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
    let history = ReadingHistory::new(&gpu, TEMPORAL_RADIUS).expect("upload the history");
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
