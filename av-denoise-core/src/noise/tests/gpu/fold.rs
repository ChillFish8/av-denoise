use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{cubecl_client, read_cubecl};
use crate::bench_api::noise_fold::HistoryWords;
use crate::gpu::parity::{FieldBound, assert_fma_field_parity, is_bit_exact};
use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError};
use crate::noise::correlation::build_spatial_offset_lut;
use crate::noise::derived::{
    DERIVED_H2_INV_NORM,
    DERIVED_INPUT_NOISE_OFFSET,
    DERIVED_NOISE_OFFSET,
    DERIVED_PILOT_H2_INV_NORM,
    DERIVED_WORDS,
    DerivedCoefficients,
    DerivedValues,
    NoiseConsumer,
};
use crate::noise::fold::{FOLD_WORDS, FoldSettings, NO_SCENE_SIGMA, STATE_LOW, STATE_WORDS, fold_words};
use crate::noise::gpu::fold::{GpuNoiseFold, fold_history};
use crate::noise::gpu::history::{GpuReadingHistory, record_reading};
use crate::noise::history::{WindowBounds, history_capacity};
use crate::noise::kernels::noise_window_fold;
use crate::noise::reading::{
    READING_BANDS,
    READING_FLAT_CUT,
    READING_IMMERKAER_LOW,
    READING_RHO,
    READING_SAMPLE_VALID_BASE,
    READING_SIGMA,
    READING_SIGMA_LOW,
    READING_WORDS,
    SPECTRUM_BANDS,
};
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::RESULTS_PER_SLOT;
use crate::noise::tests::fold::{
    check_a_fold_on_a_letterboxed_stream_keeps_every_derived_value_finite,
    check_a_perturbed_frame_leaves_the_derived_values_unmoved,
    check_a_reset_clears_the_history,
    check_sigma_scale_scales_each_reading,
    check_the_correlation_factor_matches_the_host_table,
    check_the_derived_values_follow_the_coefficients,
    check_the_fold_is_byte_identical_across_runs,
    check_the_fold_matches_the_host_window_over_a_stream,
};
use crate::noise::tests::fold_backend::{FoldBackend, FoldOutput, FoldSetup};
use crate::noise::tests::records::hashed_unit;
use crate::noise::tests::spectrum_fold::{
    check_a_centre_at_the_stream_start_reads_its_own_frame,
    check_a_centre_without_a_band_reading_gives_a_unit_factor,
    check_a_keyframe_spike_raises_its_bands_by_the_ratio_to_the_power,
    check_a_quiet_frame_never_lowers_a_band,
    check_a_stream_reset_drops_earlier_band_readings_from_the_median,
    check_frames_without_a_band_reading_stay_out_of_the_median,
    check_spectrum_off_writes_unit_factors,
    check_the_fold_carries_the_centre_frames_flat_cut,
};
use crate::noise::tests::tables::{
    check_a_zero_offset_gives_a_zero_table,
    check_the_pilot_table_is_flat_with_a_zero_centre,
    check_the_spatial_table_matches_the_host_table,
};
use crate::noise::tests::window::{
    check_a_channel_starved_for_the_whole_window_falls_back_alone,
    check_a_clipped_window_uses_only_frames_inside_the_stream,
    check_a_single_channel_window_fold_matches_today,
    check_a_starved_channel_keeps_its_windowed_value_from_neighbouring_frames,
    check_a_window_without_samples_falls_back_to_immerkaer,
    check_one_spiked_record_does_not_move_the_window,
    check_per_channel_samples_match_the_host_model,
    check_the_window_fold_is_byte_identical_across_runs,
    check_window_fold_matches_the_host_model,
};
use crate::noise::{NOISE_BLOCK_1D, NOISE_CHANNELS};
use crate::testing::test_gpu_client;
use crate::tune::gpu::bind;

/// The plane every parity fold reads its Immerkær scale from, neither side a power of two.
const PARITY_WIDTH: u32 = 641;
const PARITY_HEIGHT: u32 = 359;

/// The temporal radii the parity folds cover, which size the history.
const PARITY_TEMPORAL_RADII: [u32; 5] = [0, 1, 2, 3, 8];

/// The table radii the parity folds cover, none then every NLM search radius.
const PARITY_TABLE_RADII: [Option<u32>; 10] = [
    None,
    Some(0),
    Some(1),
    Some(2),
    Some(3),
    Some(4),
    Some(5),
    Some(6),
    Some(7),
    Some(8),
];

/// The scene sigmas each parity window folds with, none then a scene reading.
const PARITY_LUMA_SIGMAS: [Option<f32>; 2] = [None, Some(2.7 / 255.0)];

/// How far each state word may stray from CubeCL's.
///
/// The low chain's sigmas sum Fma squares and get about four times the largest gap seen. Every
/// other word matches exactly.
const STATE_BOUNDS: [FieldBound; STATE_WORDS as usize] = state_bounds();

/// How far each derived word may stray from CubeCL's.
///
/// The inverse norms and noise offsets follow the low chain and get about four times the largest
/// gap seen. Every other word matches exactly.
pub(super) const DERIVED_BOUNDS: [FieldBound; DERIVED_WORDS as usize] = derived_bounds();

/// How far an offset table entry may stray from CubeCL's, about four times the largest gap seen.
pub(super) const TABLE_BOUNDS: [FieldBound; 1] = [FieldBound::relative(9.0e-7)];

const fn state_bounds() -> [FieldBound; STATE_WORDS as usize] {
    let mut bounds = [FieldBound::EXACT; STATE_WORDS as usize];
    let mut channel = 0;
    while channel < NOISE_CHANNELS {
        let word = STATE_LOW + 1 + channel;
        bounds[word as usize] = FieldBound::relative(4.0e-7);
        channel += 1;
    }

    bounds
}

const fn derived_bounds() -> [FieldBound; DERIVED_WORDS as usize] {
    let mut bounds = [FieldBound::EXACT; DERIVED_WORDS as usize];
    bounds[DERIVED_H2_INV_NORM as usize] = FieldBound::relative(1.0e-6);
    bounds[DERIVED_PILOT_H2_INV_NORM as usize] = FieldBound::relative(1.0e-6);
    bounds[DERIVED_NOISE_OFFSET as usize] = FieldBound::relative(7.0e-7);
    bounds[DERIVED_INPUT_NOISE_OFFSET as usize] = FieldBound::relative(7.0e-7);
    bounds
}

/// The rust-gpu [FoldBackend], a reading history and a window fold.
struct RustGpuFold {
    /// The client the stream runs on.
    gpu: GpuClient,
    /// The readings of the latest stream frames.
    history: GpuReadingHistory,
    /// The buffers the folds write.
    fold: GpuNoiseFold,
}

impl RustGpuFold {
    fn read_words(&self, buffer: &GpuBuffer) -> Vec<f32> {
        self.gpu.read(buffer).expect("the buffer reads back")
    }
}

impl FoldBackend for RustGpuFold {
    fn record(&mut self, frame: u32, reading: &[f32], sums: [f32; RESULTS_PER_SLOT]) {
        let readings = self.gpu.upload(reading).expect("upload the reading");
        let results = self.gpu.upload(&sums).expect("upload the sums");

        let queued = record_reading(&self.gpu, &readings, &results, &self.history, 0, frame);
        queued.expect("the reading records");
    }

    /// A fold reads only the frames its bounds name, so the history needs no reset.
    fn reset(&mut self) {}

    fn fold(&mut self, bounds: WindowBounds) {
        let queued = fold_history(&self.gpu, &self.fold, &self.history, bounds, None);
        queued.expect("the window fold queues");
    }

    fn read(&self) -> FoldOutput {
        let state = self.read_words(self.fold.state());
        let derived_words = self.read_words(self.fold.derived());
        let derived = DerivedValues::from_words(&derived_words);
        let spatial = self.fold.spatial_offsets();
        let pilot = self.fold.pilot_offsets();

        FoldOutput {
            snapshot: NoiseSnapshot::from_state(&state, derived),
            spatial: spatial.map(|buffer| self.read_words(buffer)),
            pilot: pilot.map(|buffer| self.read_words(buffer)),
        }
    }
}

/// The rust-gpu [FoldMaker](crate::noise::tests::fold_backend::FoldMaker).
fn rust_gpu_fold(setup: FoldSetup) -> Box<dyn FoldBackend> {
    let gpu = test_gpu_client();
    let temporal_radius = setup.temporal_radius();
    let history = GpuReadingHistory::new(&gpu, temporal_radius);
    let built = GpuNoiseFold::new(
        &gpu,
        setup.width,
        setup.height,
        setup.channels,
        setup.settings.fold,
        setup.initial,
    );

    let backend = RustGpuFold {
        history: history.expect("the history allocates"),
        fold: built.expect("the fold allocates"),
        gpu,
    };
    Box::new(backend)
}

#[test]
fn window_fold_matches_the_host_model_on_rust_gpu() {
    check_window_fold_matches_the_host_model(rust_gpu_fold);
}

#[test]
fn one_spiked_record_does_not_move_the_window_on_rust_gpu() {
    check_one_spiked_record_does_not_move_the_window(rust_gpu_fold);
}

#[test]
fn a_window_without_samples_falls_back_to_immerkaer_on_rust_gpu() {
    check_a_window_without_samples_falls_back_to_immerkaer(rust_gpu_fold);
}

#[test]
fn a_clipped_window_uses_only_frames_inside_the_stream_on_rust_gpu() {
    check_a_clipped_window_uses_only_frames_inside_the_stream(rust_gpu_fold);
}

#[test]
fn the_window_fold_is_byte_identical_across_runs_on_rust_gpu() {
    check_the_window_fold_is_byte_identical_across_runs(rust_gpu_fold);
}

#[test]
fn per_channel_samples_match_the_host_model_on_rust_gpu() {
    check_per_channel_samples_match_the_host_model(rust_gpu_fold);
}

#[test]
fn a_starved_channel_keeps_its_windowed_value_from_neighbouring_frames_on_rust_gpu() {
    check_a_starved_channel_keeps_its_windowed_value_from_neighbouring_frames(rust_gpu_fold);
}

#[test]
fn a_channel_starved_for_the_whole_window_falls_back_alone_on_rust_gpu() {
    check_a_channel_starved_for_the_whole_window_falls_back_alone(rust_gpu_fold);
}

/// The recorded words are CubeCL's bits, which only a bit-exact API reproduces.
#[test]
fn a_single_channel_window_fold_matches_today_on_rust_gpu() {
    let api = test_gpu_client().api();
    if !is_bit_exact(api) {
        return;
    }

    check_a_single_channel_window_fold_matches_today(rust_gpu_fold);
}

#[test]
fn the_fold_matches_the_host_window_over_a_stream_on_rust_gpu() {
    check_the_fold_matches_the_host_window_over_a_stream(rust_gpu_fold);
}

#[test]
fn a_reset_clears_the_history_on_rust_gpu() {
    check_a_reset_clears_the_history(rust_gpu_fold);
}

#[test]
fn a_perturbed_frame_leaves_the_derived_values_unmoved_on_rust_gpu() {
    check_a_perturbed_frame_leaves_the_derived_values_unmoved(rust_gpu_fold);
}

#[test]
fn the_correlation_factor_matches_the_host_table_on_rust_gpu() {
    check_the_correlation_factor_matches_the_host_table(rust_gpu_fold);
}

#[test]
fn sigma_scale_scales_each_reading_on_rust_gpu() {
    check_sigma_scale_scales_each_reading(rust_gpu_fold);
}

#[test]
fn the_derived_values_follow_the_coefficients_on_rust_gpu() {
    check_the_derived_values_follow_the_coefficients(rust_gpu_fold);
}

#[test]
fn a_fold_on_a_letterboxed_stream_keeps_every_derived_value_finite_on_rust_gpu() {
    check_a_fold_on_a_letterboxed_stream_keeps_every_derived_value_finite(rust_gpu_fold);
}

#[test]
fn the_fold_is_byte_identical_across_runs_on_rust_gpu() {
    check_the_fold_is_byte_identical_across_runs(rust_gpu_fold);
}

#[test]
fn a_keyframe_spike_raises_its_bands_by_the_ratio_to_the_power_on_rust_gpu() {
    check_a_keyframe_spike_raises_its_bands_by_the_ratio_to_the_power(rust_gpu_fold);
}

#[test]
fn a_quiet_frame_never_lowers_a_band_on_rust_gpu() {
    check_a_quiet_frame_never_lowers_a_band(rust_gpu_fold);
}

#[test]
fn spectrum_off_writes_unit_factors_on_rust_gpu() {
    check_spectrum_off_writes_unit_factors(rust_gpu_fold);
}

#[test]
fn a_stream_reset_drops_earlier_band_readings_from_the_median_on_rust_gpu() {
    check_a_stream_reset_drops_earlier_band_readings_from_the_median(rust_gpu_fold);
}

#[test]
fn a_centre_at_the_stream_start_reads_its_own_frame_on_rust_gpu() {
    check_a_centre_at_the_stream_start_reads_its_own_frame(rust_gpu_fold);
}

#[test]
fn frames_without_a_band_reading_stay_out_of_the_median_on_rust_gpu() {
    check_frames_without_a_band_reading_stay_out_of_the_median(rust_gpu_fold);
}

#[test]
fn a_centre_without_a_band_reading_gives_a_unit_factor_on_rust_gpu() {
    check_a_centre_without_a_band_reading_gives_a_unit_factor(rust_gpu_fold);
}

#[test]
fn the_fold_carries_the_centre_frames_flat_cut_on_rust_gpu() {
    check_the_fold_carries_the_centre_frames_flat_cut(rust_gpu_fold);
}

#[test]
fn the_spatial_table_matches_the_host_table_on_rust_gpu() {
    check_the_spatial_table_matches_the_host_table(rust_gpu_fold);
}

#[test]
fn the_pilot_table_is_flat_with_a_zero_centre_on_rust_gpu() {
    check_the_pilot_table_is_flat_with_a_zero_centre(rust_gpu_fold);
}

#[test]
fn a_zero_offset_gives_a_zero_table_on_rust_gpu() {
    check_a_zero_offset_gives_a_zero_table(rust_gpu_fold);
}

/// One hashed reading of `channels` channels.
///
/// About a quarter of the channels have no sample. The correlation reaches past both ends of the
/// correlation table, and about a third of the bands have no reading.
fn parity_reading(seed: u32, channels: u32) -> [f32; READING_WORDS as usize] {
    let mut words = [0.0_f32; READING_WORDS as usize];

    for channel in 0..channels {
        let low_unit = hashed_unit(seed, channel);
        let valid_unit = hashed_unit(seed, 10 + channel);
        let sigma_unit = hashed_unit(seed, 20 + channel);
        let quartile_unit = hashed_unit(seed, 30 + channel);
        let sigma = (2.0 + 2.0 * sigma_unit) / 255.0;

        words[(READING_IMMERKAER_LOW + channel) as usize] = (1.0 + 2.0 * low_unit) / 255.0;

        if valid_unit < 0.75 {
            words[(READING_SAMPLE_VALID_BASE + channel) as usize] = 1.0;
            words[(READING_SIGMA + channel) as usize] = sigma;
            words[(READING_SIGMA_LOW + channel) as usize] = sigma * (0.7 + 0.2 * quartile_unit);
        }
    }

    let sampled = words[READING_SAMPLE_VALID_BASE as usize] != 0.0;
    if sampled {
        let rho_unit = hashed_unit(seed, 40);
        words[READING_RHO as usize] = rho_unit - 0.2;
    }

    for band in 0..SPECTRUM_BANDS {
        let present_unit = hashed_unit(seed, 50 + band);
        let rms_unit = hashed_unit(seed, 70 + band);
        let rms = if present_unit < 0.3 { 0.0 } else { 0.5 + rms_unit };
        words[(READING_BANDS + band) as usize] = rms;
    }

    let cut_unit = hashed_unit(seed, 90);
    words[READING_FLAT_CUT as usize] = 10.0 * cut_unit;

    words
}

/// A history of `capacity` slots, each with its own hashed reading and abs sums.
fn parity_history(capacity: u32, channels: u32, seed: u32) -> HistoryWords {
    let mut records = Vec::with_capacity((capacity * READING_WORDS) as usize);
    let mut results = Vec::with_capacity(capacity as usize * RESULTS_PER_SLOT);

    for slot in 0..capacity {
        let slot_seed = seed + 97 * slot;
        let reading = parity_reading(slot_seed, channels);
        records.extend(reading);

        for channel in 0..RESULTS_PER_SLOT as u32 {
            let sum_unit = hashed_unit(slot_seed, 100 + channel);
            results.push(2.0e3 + 4.0e4 * sum_unit);
        }
    }

    HistoryWords { records, results }
}

/// The windows every parity fold reads, from one frame to a full window, some wrapping the
/// history ring.
///
/// Frames 12 to 25 wrap a ring of 18 slots. Frames 12 to 28 are a full window that wraps every ring
/// from 17 to 25 slots, since each of those sizes divides a frame from 17 to 25.
fn parity_bounds() -> [WindowBounds; 8] {
    [
        WindowBounds::around(0, 0),
        WindowBounds::around(0, 5),
        WindowBounds::around(3, 11),
        WindowBounds::around(8, 30),
        WindowBounds::around(20, 25),
        WindowBounds::around(50, 53),
        WindowBounds::around(20, 36),
        WindowBounds::around(100, 100),
    ]
}

/// The fold settings of a parity case, alternating between every derived value in use and a fixed
/// strength without the band factors.
fn parity_settings(table_radius: Option<u32>, measured: bool) -> FoldSettings {
    let consumer = NoiseConsumer {
        weight_g_max: 1.3,
        ..NoiseConsumer::default()
    };

    if measured {
        let coefficients = DerivedCoefficients {
            h2_per_inverse_variance: Some(3.5e-5),
            h2_fixed: 0.0,
            pilot_h2_factor: 0.64,
            offset_per_variance: 50.0,
            main_offset: true,
        };

        return FoldSettings {
            sigma_scale: 1.05,
            consumer,
            coefficients,
            offset_tables: table_radius,
            spectrum: true,
        };
    }

    let coefficients = DerivedCoefficients {
        h2_per_inverse_variance: None,
        h2_fixed: 0.375,
        pilot_h2_factor: 0.81,
        offset_per_variance: 30.0,
        main_offset: false,
    };

    FoldSettings {
        sigma_scale: 0.9,
        consumer,
        coefficients,
        offset_tables: table_radius,
        spectrum: false,
    }
}

/// One stream shape and settings both backends fold every parity window of.
struct FoldCase {
    /// The channels of the plane.
    channels: u32,
    /// The temporal radius, which sizes the history.
    temporal_radius: u32,
    /// The fold settings, the table radius included.
    fold: FoldSettings,
}

impl FoldCase {
    fn capacity(&self) -> u32 {
        history_capacity(self.temporal_radius)
    }
}

/// Every word one fold writes.
struct FoldWords {
    /// The windowed chains and rho.
    state: Vec<f32>,
    /// The derived values.
    derived: Vec<f32>,
    /// The spatial offset table, `None` without tables.
    spatial: Option<Vec<f32>>,
    /// The pilot offset table, `None` without tables.
    pilot: Option<Vec<f32>>,
}

/// The offset tables of a `radius` search window built on the host from `derived` at a rho of 0.
fn host_tables(radius: u32, derived: DerivedValues) -> (Vec<f32>, Vec<f32>) {
    let spatial = build_spatial_offset_lut(radius, 0.0, derived.noise_offset);
    let pilot = build_spatial_offset_lut(radius, 0.0, derived.input_noise_offset);

    (spatial, pilot)
}

/// The derived values every parity fold starts from, with nonzero host tables.
fn parity_initial() -> DerivedValues {
    DerivedValues {
        noise_offset: 0.5,
        input_noise_offset: 0.75,
        ..DerivedValues::default()
    }
}

/// The offset tables a CubeCL parity fold writes.
struct CubeclTables {
    /// The spatial offset table.
    spatial: Handle,
    /// The pilot offset table.
    pilot: Handle,
    /// The entries of each table.
    len: usize,
    /// The search radius the tables cover.
    radius: u32,
}

fn upload_cubecl(client: &Client, words: &[f32]) -> Handle {
    let bytes = f32::as_bytes(words);
    client.create_from_slice(bytes)
}

/// The CubeCL window fold of `bounds` over `history`, launched as production launches it.
fn cubecl_fold_words(
    client: &Client,
    case: &FoldCase,
    history: &HistoryWords,
    bounds: WindowBounds,
    luma_sigma: Option<f32>,
) -> FoldWords {
    let initial = parity_initial();
    let settings_words = fold_words(PARITY_WIDTH, PARITY_HEIGHT, case.fold);
    let state_words = [0.0_f32; STATE_WORDS as usize];
    let derived_words = initial.to_words();

    let records = upload_cubecl(client, &history.records);
    let results = upload_cubecl(client, &history.results);
    let settings = upload_cubecl(client, &settings_words);
    let state = upload_cubecl(client, &state_words);
    let derived = upload_cubecl(client, &derived_words);

    let derived_len = DERIVED_WORDS as usize;
    let tables = case.fold.offset_tables.map(|radius| {
        let (spatial, pilot) = host_tables(radius, initial);

        CubeclTables {
            spatial: upload_cubecl(client, &spatial),
            pilot: upload_cubecl(client, &pilot),
            len: spatial.len(),
            radius,
        }
    });
    let (spatial_arg, pilot_arg, table_radius) = match &tables {
        Some(held) => (
            bind(&held.spatial, held.len),
            bind(&held.pilot, held.len),
            held.radius,
        ),
        None => (bind(&derived, derived_len), bind(&derived, derived_len), 0),
    };

    let scene_sigma = luma_sigma.unwrap_or(NO_SCENE_SIGMA);
    let records_arg = bind(&records, history.records.len());
    let results_arg = bind(&results, history.results.len());
    let settings_arg = bind(&settings, FOLD_WORDS as usize);
    let state_arg = bind(&state, STATE_WORDS as usize);
    let derived_arg = bind(&derived, derived_len);

    unsafe {
        noise_window_fold::launch_unchecked(
            client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(NOISE_BLOCK_1D),
            records_arg,
            results_arg,
            settings_arg,
            state_arg,
            derived_arg,
            spatial_arg,
            pilot_arg,
            bounds.centre(),
            bounds.first(),
            bounds.last(),
            scene_sigma,
            case.capacity(),
            case.channels,
            table_radius,
        );
    }

    let read = |handle: &Handle| read_cubecl(client, handle.clone());
    let spatial = tables.as_ref().map(|held| read(&held.spatial));
    let pilot = tables.as_ref().map(|held| read(&held.pilot));

    FoldWords {
        state: read(&state),
        derived: read(&derived),
        spatial,
        pilot,
    }
}

fn rust_gpu_fold_words(
    gpu: &GpuClient,
    case: &FoldCase,
    history: &HistoryWords,
    bounds: WindowBounds,
    luma_sigma: Option<f32>,
) -> FoldWords {
    let built = GpuReadingHistory::from_words(gpu, case.temporal_radius, &history.records, &history.results);
    let history_buffers = built.expect("upload the history");
    let initial = parity_initial();
    let built = GpuNoiseFold::new(
        gpu,
        PARITY_WIDTH,
        PARITY_HEIGHT,
        case.channels,
        case.fold,
        initial,
    );
    let fold = built.expect("the fold allocates");

    let queued = fold_history(gpu, &fold, &history_buffers, bounds, luma_sigma);
    queued.expect("the window fold queues");

    let read = |buffer: &GpuBuffer| -> Vec<f32> { gpu.read(buffer).expect("the fold reads back") };
    let spatial = fold.spatial_offsets().map(read);
    let pilot = fold.pilot_offsets().map(read);

    FoldWords {
        state: read(fold.state()),
        derived: read(fold.derived()),
        spatial,
        pilot,
    }
}

/// Compares a table whose entries share one scale.
fn assert_table_parity(api: GpuApi, label: &str, expected: &Option<Vec<f32>>, got: &Option<Vec<f32>>) {
    let presence = (expected.is_some(), got.is_some());
    assert_eq!(presence.0, presence.1, "{label}: one side has no table");

    if let (Some(expected_table), Some(got_table)) = (expected, got) {
        assert_fma_field_parity(api, label, expected_table, got_table, &TABLE_BOUNDS);
    }
}

#[test]
fn window_fold_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for temporal_radius in PARITY_TEMPORAL_RADII {
        for channels in [1, 2] {
            for (index, table_radius) in PARITY_TABLE_RADII.into_iter().enumerate() {
                let measured = index % 2 == 0;
                let case = FoldCase {
                    channels,
                    temporal_radius,
                    fold: parity_settings(table_radius, measured),
                };
                let seed = 1000 * temporal_radius + 100 * channels + index as u32;
                let capacity = case.capacity();
                let history = parity_history(capacity, channels, seed);

                for bounds in parity_bounds() {
                    for luma_sigma in PARITY_LUMA_SIGMAS {
                        let expected = cubecl_fold_words(&cubecl, &case, &history, bounds, luma_sigma);
                        let got = rust_gpu_fold_words(&gpu, &case, &history, bounds, luma_sigma);

                        let label = format!(
                            "radius {temporal_radius} channels {channels} tables {table_radius:?} \
                             {bounds:?} scene {luma_sigma:?}"
                        );
                        let state_label = format!("{label} state");
                        let derived_label = format!("{label} derived");
                        let spatial_label = format!("{label} spatial table");
                        let pilot_label = format!("{label} pilot table");

                        assert_fma_field_parity(
                            api,
                            &state_label,
                            &expected.state,
                            &got.state,
                            &STATE_BOUNDS,
                        );

                        assert_fma_field_parity(
                            api,
                            &derived_label,
                            &expected.derived,
                            &got.derived,
                            &DERIVED_BOUNDS,
                        );

                        assert_table_parity(api, &spatial_label, &expected.spatial, &got.spatial);
                        assert_table_parity(api, &pilot_label, &expected.pilot, &got.pilot);
                    }
                }
            }
        }
    }
}

#[test]
fn three_fold_channels_are_refused() {
    let gpu = test_gpu_client();
    let fold = FoldSettings::default();
    let initial = DerivedValues::default();

    let refused = GpuNoiseFold::new(&gpu, PARITY_WIDTH, PARITY_HEIGHT, 3, fold, initial);
    assert!(
        matches!(refused, Err(GpuError::ChannelCount { channels: 3, .. })),
        "three channels gave {:?}",
        refused.err()
    );
}

#[test]
fn a_fold_without_tables_leaves_the_dummy_buffer_alone() {
    let gpu = test_gpu_client();
    let dummy = gpu.dummy_buffer();
    let dummy_before: Vec<f32> = gpu.read(dummy).expect("the dummy reads back");
    let case = FoldCase {
        channels: 2,
        temporal_radius: 1,
        fold: parity_settings(None, true),
    };
    let capacity = case.capacity();
    let history = parity_history(capacity, case.channels, 7);
    let bounds = WindowBounds::around(8, 30);

    let got = rust_gpu_fold_words(&gpu, &case, &history, bounds, None);
    let dummy_after: Vec<f32> = gpu.read(dummy).expect("the dummy reads back");

    assert!(got.spatial.is_none(), "a fold without tables has no table");
    assert_eq!(dummy_after, dummy_before, "the dummy buffer is untouched");
}
