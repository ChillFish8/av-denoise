use crate::gpu::parity::is_bit_exact;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::noise::derived::DerivedValues;
use crate::noise::fold::FoldSettings;
use crate::noise::gpu::fold::{GpuNoiseFold, fold_history};
use crate::noise::gpu::history::{GpuReadingHistory, record_reading};
use crate::noise::history::WindowBounds;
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
use crate::testing::test_gpu_client;

/// The plane the fold tests read their Immerkær scale from, neither side a power of two.
const PARITY_WIDTH: u32 = 641;
const PARITY_HEIGHT: u32 = 359;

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

/// The recorded words are reference GPU bits, which only a bit-exact API reproduces.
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
    let history = GpuReadingHistory::new(&gpu, 1).expect("the history allocates");
    let fold_settings = FoldSettings {
        offset_tables: None,
        ..FoldSettings::default()
    };
    let initial = DerivedValues::default();
    let fold = GpuNoiseFold::new(&gpu, PARITY_WIDTH, PARITY_HEIGHT, 2, fold_settings, initial)
        .expect("the fold allocates");
    let bounds = WindowBounds::around(0, 0);

    fold_history(&gpu, &fold, &history, bounds, None).expect("the fold queues");
    let dummy_after: Vec<f32> = gpu.read(dummy).expect("the dummy reads back");

    assert!(
        fold.spatial_offsets().is_none(),
        "a fold without tables has no table"
    );
    assert_eq!(dummy_after, dummy_before, "the dummy buffer is untouched");
}
