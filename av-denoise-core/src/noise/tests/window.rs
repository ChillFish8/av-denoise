use super::fold_backend::{FoldMaker, FoldSetup, cubecl_fold};
use super::fold_reference::{
    COEFFICIENTS,
    CONSUMER,
    HostRecord,
    derived_pairs,
    fold_window,
    largest_relative,
    relative_gap,
    state_pairs,
};
use super::records::{hashed_unit, valid_channels};
use crate::noise::NOISE_CHANNELS;
use crate::noise::correlation::build_spatial_offset_lut;
use crate::noise::derived::DerivedValues;
use crate::noise::estimator::SIGMA_FLOOR;
use crate::noise::fold::{FoldSettings, NoiseSettings};
use crate::noise::history::{NOISE_WINDOW_RADIUS, WindowBounds, history_capacity};
use crate::noise::reading::ReadingRecord;
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::{RESULTS_PER_SLOT, immerkaer_sigma_scale};
use crate::noise::state::ReadingSettings;
use crate::noise::temporal::TemporalNoiseSample;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const RING_FRAMES: u32 = 3;
const TEMPORAL_RADIUS: u32 = 1;
const TABLE_RADIUS: u32 = 2;
const MAX_RELATIVE: f32 = 1.0e-5;
const RECORD_COUNT: u32 = 40;

fn settings(sigma_scale: f32) -> NoiseSettings {
    let reading = ReadingSettings::default();
    let fold = FoldSettings {
        sigma_scale,
        consumer: CONSUMER,
        coefficients: COEFFICIENTS,
        offset_tables: Some(TABLE_RADIUS),
        spectrum: true,
    };

    NoiseSettings { reading, fold }
}

/// The abs sum whose Immerkær sigma is about `sigma`.
fn abs_sum_for(sigma: f32) -> f32 {
    let interior = ((WIDTH - 2) * (HEIGHT - 2)) as f32;
    sigma * 6.0 * interior / immerkaer_sigma_scale()
}

/// A record with hashed values on the active channels and, when asked, a sample.
fn hashed_record(seed: u32, channels: u32, sampled: bool) -> HostRecord {
    let mut immerkaer = [0.0f32; NOISE_CHANNELS as usize];
    let mut immerkaer_low = [0.0f32; NOISE_CHANNELS as usize];
    let mut sigma = [0.0f32; NOISE_CHANNELS as usize];
    let mut sigma_low = [0.0f32; NOISE_CHANNELS as usize];
    for channel in 0..channels as usize {
        let index = channel as u32;
        immerkaer[channel] = (1.0 + 4.0 * hashed_unit(seed, 10 + index)) / 255.0;
        immerkaer_low[channel] = (1.0 + 2.0 * hashed_unit(seed, index)) / 255.0;
        sigma[channel] = (2.0 + 2.0 * hashed_unit(seed, 20 + index)) / 255.0;
        sigma_low[channel] = sigma[channel] * (0.7 + 0.2 * hashed_unit(seed, 30 + index));
    }

    let sample = sampled.then_some(TemporalNoiseSample {
        valid: valid_channels(channels),
        sigma,
        sigma_low,
        rho: 0.75 * hashed_unit(seed, 40),
        static_fraction: 0.5,
    });

    let reading = ReadingRecord {
        immerkaer_low,
        sample,
        accepted: 40,
    };

    HostRecord { reading, immerkaer }
}

/// Records whose every third frame has no sample.
fn hashed_records(count: u32, channels: u32, seed: u32) -> Vec<HostRecord> {
    (0..count)
        .map(|frame| hashed_record(seed + frame, channels, frame % 3 != 1))
        .collect()
}

/// A record with every value scaled by `level`, and a sample of correlation 0.2.
fn level_record(level: f32) -> HostRecord {
    let sample = TemporalNoiseSample {
        valid: valid_channels(1),
        sigma: [level, 0.0],
        sigma_low: [level * 0.8, 0.0],
        rho: 0.2,
        static_fraction: 0.5,
    };
    let reading = ReadingRecord {
        immerkaer_low: [level * 0.5, 0.0],
        sample: Some(sample),
        accepted: 40,
    };

    HostRecord {
        reading,
        immerkaer: [level * 0.75, 0.0],
    }
}

/// The Immerkær abs sums of `record`.
fn record_sums(record: &HostRecord) -> [f32; RESULTS_PER_SLOT] {
    record.immerkaer.map(abs_sum_for)
}

/// Everything one window fold writes.
#[derive(Debug, Clone, PartialEq)]
struct WindowRun {
    snapshot: NoiseSnapshot,
    spatial: Vec<f32>,
    pilot: Vec<f32>,
}

impl WindowRun {
    fn bits(&self) -> Vec<u32> {
        let derived = self.snapshot.derived.to_words();
        let words = derived.iter().chain(&self.spatial).chain(&self.pilot);

        words.map(|word| word.to_bits()).collect()
    }
}

/// Records frames `0..=newest` of `records` on the backend `make` builds, then folds the window
/// `bounds`.
fn run_window(
    make: FoldMaker,
    channels: u32,
    settings: NoiseSettings,
    records: &[HostRecord],
    bounds: WindowBounds,
    newest: u32,
) -> WindowRun {
    let setup = FoldSetup {
        width: WIDTH,
        height: HEIGHT,
        channels,
        ring_frames: RING_FRAMES,
        settings,
        initial: DerivedValues::default(),
    };
    let mut backend = make(setup);

    let recorded = &records[..=newest as usize];
    for (frame, record) in recorded.iter().enumerate() {
        let reading = record.reading.to_words();
        let sums = record_sums(record);
        backend.record(frame as u32, &reading, sums);
    }

    backend.fold(bounds);
    let output = backend.read();

    WindowRun {
        snapshot: output.snapshot,
        spatial: output.spatial.expect("the stream keeps tables"),
        pilot: output.pilot.expect("the stream keeps tables"),
    }
}

/// Checks `run` against the host model of the same window.
fn assert_matches_host(
    run: &WindowRun,
    records: &[HostRecord],
    bounds: WindowBounds,
    settings: NoiseSettings,
    channels: u32,
) {
    let host = fold_window(records, bounds, settings.fold.sigma_scale);
    let expected = host.snapshot(settings, channels);

    let mut pairs = state_pairs(&run.snapshot, &expected, channels);
    let derived = derived_pairs(&run.snapshot.derived, &expected.derived, channels);
    pairs.extend(derived);
    let relative = largest_relative(&pairs);
    assert!(relative <= MAX_RELATIVE, "the window is {relative:e} apart");

    let derived_values = run.snapshot.derived;
    let spatial = build_spatial_offset_lut(TABLE_RADIUS, derived_values.rho, derived_values.noise_offset);
    let pilot = build_spatial_offset_lut(TABLE_RADIUS, 0.0, derived_values.input_noise_offset);
    let table_pairs = run
        .spatial
        .iter()
        .zip(&spatial)
        .chain(run.pilot.iter().zip(&pilot));
    for (&gpu, &host) in table_pairs {
        let gap = relative_gap(gpu, host);
        assert!(gap <= MAX_RELATIVE, "a table entry is {gap:e} apart");
    }
}

pub(crate) fn check_window_fold_matches_the_host_model(make: FoldMaker) {
    let cases = [(1, settings(1.1)), (2, settings(1.0)), (1, settings(0.9))];
    let newest = RECORD_COUNT - 1;
    let centres = [0, RECORD_COUNT / 2, newest];

    for (channels, case_settings) in cases {
        let records = hashed_records(RECORD_COUNT, channels, 17);

        for centre in centres {
            let bounds = WindowBounds::around(centre, newest);
            let last = bounds.last();
            let run = run_window(make, channels, case_settings, &records, bounds, last);

            assert_matches_host(&run, &records, bounds, case_settings, channels);
        }
    }
}

#[test]
fn window_fold_matches_the_host_model() {
    check_window_fold_matches_the_host_model(cubecl_fold);
}

pub(crate) fn check_one_spiked_record_does_not_move_the_window(make: FoldMaker) {
    let window = 2 * NOISE_WINDOW_RADIUS + 1;
    let newest = window - 1;
    let calm: Vec<HostRecord> = (0..window).map(|_| level_record(2.0 / 255.0)).collect();
    let mut spiked = calm.clone();
    spiked[5] = level_record(6.0 / 255.0);

    let bounds = WindowBounds::around(NOISE_WINDOW_RADIUS, newest);
    let case_settings = settings(1.0);
    let calm_run = run_window(make, 1, case_settings, &calm, bounds, newest);
    let spiked_run = run_window(make, 1, case_settings, &spiked, bounds, newest);

    assert_eq!(bounds.len(), window);
    assert_eq!(spiked_run.bits(), calm_run.bits());
}

#[test]
fn one_spiked_record_does_not_move_the_window() {
    check_one_spiked_record_does_not_move_the_window(cubecl_fold);
}

pub(crate) fn check_a_window_without_samples_falls_back_to_immerkaer(make: FoldMaker) {
    let records: Vec<HostRecord> = (0..9).map(|frame| hashed_record(frame + 3, 1, false)).collect();
    let bounds = WindowBounds::around(4, 8);
    let case_settings = settings(1.0);
    let run = run_window(make, 1, case_settings, &records, bounds, 8);

    let mut unboosted: Vec<f32> = records
        .iter()
        .map(|record| record.reading.immerkaer_low[0])
        .collect();
    unboosted.sort_by(f32::total_cmp);
    let expected = unboosted[4].max(SIGMA_FLOOR);
    let derived = run.snapshot.derived;
    let words = derived.to_words();

    assert_eq!(derived.sigma[0], expected);
    assert_eq!(run.snapshot.temporal_only, None);
    assert_eq!(run.snapshot.rho, None);
    assert_eq!(derived.rho, 0.0);
    assert!(words.iter().all(|word| word.is_finite()));
}

#[test]
fn a_window_without_samples_falls_back_to_immerkaer() {
    check_a_window_without_samples_falls_back_to_immerkaer(cubecl_fold);
}

pub(crate) fn check_a_clipped_window_uses_only_frames_inside_the_stream(make: FoldMaker) {
    let newest = history_capacity(TEMPORAL_RADIUS) - 1;
    let inside = hashed_records(newest + 1, 1, 5);
    let mut outside = inside.clone();
    for record in outside.iter_mut().skip(9) {
        *record = level_record(1000.0 / 255.0);
    }

    let bounds = WindowBounds::around(4, 8);
    let case_settings = settings(1.0);
    let inside_run = run_window(make, 1, case_settings, &inside, bounds, newest);
    let outside_run = run_window(make, 1, case_settings, &outside, bounds, newest);

    assert_eq!((bounds.first(), bounds.last()), (0, 8));
    assert_eq!(bounds.len(), 9);
    assert_eq!(outside_run.bits(), inside_run.bits());
    assert_matches_host(&outside_run, &outside, bounds, case_settings, 1);
}

#[test]
fn a_clipped_window_uses_only_frames_inside_the_stream() {
    check_a_clipped_window_uses_only_frames_inside_the_stream(cubecl_fold);
}

pub(crate) fn check_the_window_fold_is_byte_identical_across_runs(make: FoldMaker) {
    let records = hashed_records(RECORD_COUNT, 1, 23);
    let newest = RECORD_COUNT - 1;
    let bounds = WindowBounds::around(RECORD_COUNT / 2, newest);
    let case_settings = settings(1.0);
    let last = bounds.last();

    let first = run_window(make, 1, case_settings, &records, bounds, last);
    let second = run_window(make, 1, case_settings, &records, bounds, last);

    assert_eq!(first.bits(), second.bits());
}

#[test]
fn the_window_fold_is_byte_identical_across_runs() {
    check_the_window_fold_is_byte_identical_across_runs(cubecl_fold);
}

/// Clears channel `channel`'s sample from `record`, as a reading writes a starved channel.
///
/// A starved channel 0 also clears the correlation and the static fraction.
fn starve_channel(record: &mut HostRecord, channel: usize) {
    let reading = &mut record.reading;
    let Some(sample) = reading.sample.as_mut() else {
        return;
    };

    sample.valid[channel] = false;
    sample.sigma[channel] = 0.0;
    sample.sigma_low[channel] = 0.0;

    if channel == 0 {
        sample.rho = 0.0;
        sample.static_fraction = 0.0;
    }

    if !sample.valid.contains(&true) {
        reading.sample = None;
    }
}

/// The floored median of `values`, the mean of the two middle values for an even count.
fn floored_median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);

    let count = values.len();
    let lower = values[(count - 1) / 2];
    let upper = values[count / 2];
    let median = (lower + upper) * 0.5;

    median.max(SIGMA_FLOOR)
}

/// Channel `channel`'s sigma over the frames of `records` with a sample of it.
fn sampled_sigmas(records: &[HostRecord], channel: usize) -> Vec<f32> {
    records
        .iter()
        .filter_map(|record| record.reading.sample)
        .filter(|sample| sample.valid[channel])
        .map(|sample| sample.sigma[channel])
        .collect()
}

/// Two-channel records where some frames starve channel 1 and some starve channel 0.
fn starved_records(count: u32, seed: u32) -> Vec<HostRecord> {
    let mut records = hashed_records(count, 2, seed);

    for (frame, record) in records.iter_mut().enumerate() {
        if frame % 5 == 3 {
            starve_channel(record, 1);
        }

        if frame % 7 == 0 {
            starve_channel(record, 0);
        }
    }

    records
}

pub(crate) fn check_per_channel_samples_match_the_host_model(make: FoldMaker) {
    let newest = RECORD_COUNT - 1;
    let records = starved_records(RECORD_COUNT, 37);
    let case_settings = settings(1.05);

    for centre in [0, 7, RECORD_COUNT / 2, newest] {
        let bounds = WindowBounds::around(centre, newest);
        let last = bounds.last();
        let run = run_window(make, 2, case_settings, &records, bounds, last);

        assert_matches_host(&run, &records, bounds, case_settings, 2);
    }
}

#[test]
fn per_channel_samples_match_the_host_model() {
    check_per_channel_samples_match_the_host_model(cubecl_fold);
}

pub(crate) fn check_a_starved_channel_keeps_its_windowed_value_from_neighbouring_frames(make: FoldMaker) {
    let mut records: Vec<HostRecord> = (0..5).map(|frame| hashed_record(frame + 80, 2, true)).collect();
    starve_channel(&mut records[2], 1);

    let bounds = WindowBounds::around(2, 4);
    let case_settings = settings(1.0);
    let run = run_window(make, 2, case_settings, &records, bounds, 4);

    let channel_0 = floored_median(sampled_sigmas(&records, 0));
    let channel_1 = floored_median(sampled_sigmas(&records, 1));
    let temporal = run.snapshot.temporal_only.expect("the window has samples");
    let derived = run.snapshot.derived;

    assert_eq!(bounds.len(), 5);
    assert_eq!(sampled_sigmas(&records, 1).len(), 4);
    assert_eq!(temporal, [channel_0, channel_1]);
    assert_eq!(derived.sigma, [channel_0, channel_1]);
    assert_matches_host(&run, &records, bounds, case_settings, 2);
}

#[test]
fn a_starved_channel_keeps_its_windowed_value_from_neighbouring_frames() {
    check_a_starved_channel_keeps_its_windowed_value_from_neighbouring_frames(cubecl_fold);
}

pub(crate) fn check_a_channel_starved_for_the_whole_window_falls_back_alone(make: FoldMaker) {
    let fed: Vec<HostRecord> = (0..9).map(|frame| hashed_record(frame + 90, 2, true)).collect();
    let mut starved = fed.clone();
    for record in &mut starved {
        starve_channel(record, 1);
    }

    let bounds = WindowBounds::around(4, 8);
    let case_settings = settings(1.0);
    let fed_run = run_window(make, 2, case_settings, &fed, bounds, 8);
    let starved_run = run_window(make, 2, case_settings, &starved, bounds, 8);

    let immerkaer_low: Vec<f32> = starved
        .iter()
        .map(|record| record.reading.immerkaer_low[1])
        .collect();
    let fallback = floored_median(immerkaer_low);
    let snapshot = &starved_run.snapshot;
    let fed_snapshot = &fed_run.snapshot;
    let temporal = snapshot.temporal_only.expect("channel 0 has samples");
    let fed_temporal = fed_snapshot.temporal_only.expect("channel 0 has samples");
    let low_unboosted = snapshot.low_unboosted.expect("the low chain is written");
    let derived = snapshot.derived;

    assert!(fallback.is_finite() && fallback > 0.0);
    assert_eq!(low_unboosted[1], fallback);
    assert_eq!(temporal[1], fallback);
    assert_eq!(derived.sigma[1], fallback);
    assert_eq!(temporal[0], fed_temporal[0]);
    assert_eq!(derived.sigma[0], fed_snapshot.derived.sigma[0]);
    assert_eq!(snapshot.rho, fed_snapshot.rho);
    assert_matches_host(&starved_run, &starved, bounds, case_settings, 2);
}

#[test]
fn a_channel_starved_for_the_whole_window_falls_back_alone() {
    check_a_channel_starved_for_the_whole_window_falls_back_alone(cubecl_fold);
}

/// The windowed chains and rho of `snapshot`, in the order the stream state holds them.
fn snapshot_words(snapshot: &NoiseSnapshot) -> Vec<f32> {
    let mut words = Vec::new();
    let chains = [
        snapshot.median,
        snapshot.low,
        snapshot.low_unboosted,
        snapshot.temporal_only,
    ];
    for chain in chains {
        let flag = if chain.is_some() { 1.0 } else { 0.0 };
        words.push(flag);
        words.extend(chain.unwrap_or_default());
    }

    let rho_flag = if snapshot.rho.is_some() { 1.0 } else { 0.0 };
    words.push(rho_flag);
    words.push(snapshot.rho.unwrap_or_default());

    words
}

/// The state and output words of two single-channel windows, recorded before each channel had its
/// own sample. The flat cut word at the end of each derived block reads 0.
///
/// The first window mixes frames with and without samples. The second has no sample.
const RECORDED_WINDOW_BITS: [u32; 178] = [
    0x3f800000, 0x3c522755, 0x00000000, 0x3f800000, 0x3c29fecc, 0x00000000, 0x3f800000, 0x3c1fdb37,
    0x00000000, 0x3f800000, 0x3c307c08, 0x00000000, 0x3f800000, 0x3ea24aa2, 0x3c307c08, 0x00000000,
    0x394d9e0d, 0x3e59d696, 0x3e0b6a9d, 0x3bb061c1, 0x3bb061c1, 0x3ea24aa2, 0x3f8ccccd, 0x3f800000,
    0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
    0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x00000000, 0x3ba98a5e,
    0x3ba2deba, 0x3b9ea8ff, 0x3ba2deba, 0x3ba98a5e, 0x3ba2deba, 0x3b8da4f7, 0x3b70f23a, 0x3b8da4f7,
    0x3ba2deba, 0x3b9ea8ff, 0x3b70f23a, 0x00000000, 0x3b70f23a, 0x3b9ea8ff, 0x3ba2deba, 0x3b8da4f7,
    0x3b70f23a, 0x3b8da4f7, 0x3ba2deba, 0x3ba98a5e, 0x3ba2deba, 0x3b9ea8ff, 0x3ba2deba, 0x3ba98a5e,
    0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1,
    0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x00000000, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1,
    0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1, 0x3bb061c1,
    0x3bb061c1, 0x3f800000, 0x3c262ed6, 0x00000000, 0x3f800000, 0x3bfc15e4, 0x00000000, 0x3f800000,
    0x3bfc15e4, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3bfc15e4,
    0x00000000, 0x38d1c14d, 0x3eae2ec3, 0x3e5ef42c, 0x3b41ee2d, 0x3b41ee2d, 0x00000000, 0x3f8ccccd,
    0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
    0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x00000000,
    0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d,
    0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x00000000, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d,
    0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d,
    0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d,
    0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x00000000, 0x3b41ee2d, 0x3b41ee2d,
    0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d, 0x3b41ee2d,
    0x3b41ee2d, 0x3b41ee2d,
];

pub(crate) fn check_a_single_channel_window_fold_matches_today(make: FoldMaker) {
    let newest = RECORD_COUNT - 1;
    let mixed = hashed_records(RECORD_COUNT, 1, 31);
    let unsampled: Vec<HostRecord> = (0..RECORD_COUNT)
        .map(|frame| hashed_record(frame + 41, 1, false))
        .collect();
    let case_settings = settings(1.1);
    let bounds = WindowBounds::around(RECORD_COUNT / 2, newest);
    let last = bounds.last();
    let mut bits = Vec::new();

    for records in [&mixed, &unsampled] {
        let run = run_window(make, 1, case_settings, records, bounds, last);
        let state = snapshot_words(&run.snapshot);
        let state_bits = state.iter().map(|word| word.to_bits());

        bits.extend(state_bits);
        bits.extend(run.bits());
    }

    assert_eq!(bits, RECORDED_WINDOW_BITS);
}

#[test]
fn a_single_channel_window_fold_matches_today() {
    check_a_single_channel_window_fold_matches_today(cubecl_fold);
}
