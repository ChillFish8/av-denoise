use super::fold_backend::{FoldBackend, FoldMaker, FoldOutput, FoldSetup};
use super::fold_reference::{
    COEFFICIENTS,
    CONSUMER,
    HostRecord,
    MAX_ULPS,
    derived_pairs,
    fold_window,
    largest_relative,
    state_pairs,
};
use super::records::{hashed_unit, ulp_gap, valid_channels};
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::noise::NOISE_CHANNELS;
use crate::noise::correlation::{CORRELATION_FACTOR_TABLE, correlation_factor};
use crate::noise::derived::{DerivedCoefficients, DerivedValues, NoiseConsumer};
use crate::noise::estimator::SIGMA_FLOOR;
use crate::noise::fold::{FoldSettings, NoiseSettings};
use crate::noise::gpu::state::GpuNoiseState;
use crate::noise::history::WindowBounds;
use crate::noise::reading::{READING_WORDS, ReadingRecord};
use crate::noise::snapshot::NoiseSnapshot;
use crate::noise::spatial::{RESULTS_PER_SLOT, immerkaer_sigma_scale, sigma_from_abs_sum};
use crate::noise::state::{NoiseShape, ReadingSettings};
use crate::noise::temporal::TemporalNoiseSample;
use crate::testing::test_gpu_client;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: u32 = 5;
const RADIUS: u32 = 2;
const MAX_RELATIVE: f32 = 1.0e-5;
const STREAM_FRAMES: u32 = 30;

fn setup(channels: u32, settings: NoiseSettings) -> FoldSetup {
    FoldSetup {
        width: WIDTH,
        height: HEIGHT,
        channels,
        ring_frames: FRAMES,
        settings,
        initial: DerivedValues::default(),
    }
}

fn settings() -> NoiseSettings {
    let reading = ReadingSettings::default();
    let fold = FoldSettings {
        sigma_scale: 1.0,
        consumer: CONSUMER,
        coefficients: COEFFICIENTS,
        offset_tables: None,
        spectrum: true,
    };

    NoiseSettings { reading, fold }
}

/// The abs sum whose Immerkær sigma is about `sigma`.
fn abs_sum_for(sigma: f32) -> f32 {
    let interior = ((WIDTH - 2) * (HEIGHT - 2)) as f32;
    sigma * 6.0 * interior / immerkaer_sigma_scale()
}

/// A sample with sigmas between 2 and 4 codes, lower quartiles at about 0.8 of them, and a
/// correlation between 0 and 0.75.
fn hashed_sample(seed: u32, channels: u32) -> TemporalNoiseSample {
    let mut sigma = [0.0f32; NOISE_CHANNELS as usize];
    let mut sigma_low = [0.0f32; NOISE_CHANNELS as usize];
    for channel in 0..channels {
        let unit = hashed_unit(seed, 20 + channel);
        let low_unit = hashed_unit(seed, 30 + channel);
        sigma[channel as usize] = (2.0 + 2.0 * unit) / 255.0;
        sigma_low[channel as usize] = sigma[channel as usize] * (0.7 + 0.2 * low_unit);
    }

    let rho_unit = hashed_unit(seed, 40);

    TemporalNoiseSample {
        valid: valid_channels(channels),
        sigma,
        sigma_low,
        rho: 0.75 * rho_unit,
        static_fraction: 0.5,
    }
}

/// A record with hashed Immerkær sigmas of between 1 and 5 codes, a hashed quartile and, when
/// asked, a sample.
fn hashed_record(seed: u32, channels: u32, sampled: bool) -> HostRecord {
    let mut immerkaer = [0.0f32; NOISE_CHANNELS as usize];
    let mut immerkaer_low = [0.0f32; NOISE_CHANNELS as usize];
    for channel in 0..channels {
        let sigma_unit = hashed_unit(seed, 10 + channel);
        let low_unit = hashed_unit(seed, channel);
        immerkaer[channel as usize] = (1.0 + 4.0 * sigma_unit) / 255.0;
        immerkaer_low[channel as usize] = (1.0 + 2.0 * low_unit) / 255.0;
    }

    let sample = sampled.then(|| hashed_sample(seed, channels));
    let reading = ReadingRecord {
        immerkaer_low,
        sample,
        accepted: 40,
    };

    HostRecord { reading, immerkaer }
}

/// A no-sample record with no Immerkær response.
fn empty_record() -> HostRecord {
    let reading = ReadingRecord {
        immerkaer_low: [0.0; NOISE_CHANNELS as usize],
        sample: None,
        accepted: 0,
    };

    HostRecord {
        reading,
        immerkaer: [0.0; NOISE_CHANNELS as usize],
    }
}

/// The Immerkær abs sums of `record`.
fn record_sums(record: &HostRecord) -> [f32; RESULTS_PER_SLOT] {
    let mut sums = [0.0f32; RESULTS_PER_SLOT];
    for (sum, &sigma) in sums.iter_mut().zip(&record.immerkaer) {
        *sum = abs_sum_for(sigma);
    }

    sums
}

/// The stream record of `frame`, every third without a sample.
fn stream_record(frame: u32, channels: u32, seed: u32) -> HostRecord {
    let sampled = frame % 3 != 1;

    hashed_record(seed + frame, channels, sampled)
}

/// Everything one window fold writes.
#[derive(Debug, Clone, PartialEq)]
struct FoldRun {
    snapshot: NoiseSnapshot,
}

impl FoldRun {
    fn bits(&self) -> Vec<u32> {
        let derived = self.snapshot.derived.to_words();

        derived.iter().map(|word| word.to_bits()).collect()
    }
}

/// A noise stream fed one frame per push through a ring of `FRAMES` slots, with the host records
/// of every frame since the last reset beside it.
struct Stream<B: FoldBackend> {
    /// The backend the stream records and folds on.
    backend: B,
    /// The channels of the plane.
    channels: u32,
    /// The settings the backend folds with.
    settings: NoiseSettings,
    /// The host records of every frame since the last reset.
    records: Vec<HostRecord>,
}

impl Stream<Box<dyn FoldBackend>> {
    fn new(make: FoldMaker, channels: u32, settings: NoiseSettings) -> Self {
        let backend_setup = setup(channels, settings);
        let backend = make(backend_setup);
        Self::with_backend(backend, channels, settings)
    }
}

struct GpuStateFold {
    client: GpuClient,
    state: GpuNoiseState,
    ring_frames: u32,
    ring: Vec<f32>,
    sums: Vec<[f32; RESULTS_PER_SLOT]>,
}

impl GpuStateFold {
    fn new(setup: FoldSetup) -> Self {
        let client = test_gpu_client();
        let shape = NoiseShape {
            width: setup.width,
            height: setup.height,
            channels: setup.channels,
            frames: setup.ring_frames,
            ring_radius: setup.temporal_radius(),
            temporal: true,
            align: StorageAlign::from_gpu_client(&client),
        };
        let state = GpuNoiseState::new(&client, shape, setup.settings, setup.initial).expect("gpu state");
        let slots = setup.ring_frames as usize;

        Self {
            client,
            state,
            ring_frames: setup.ring_frames,
            ring: vec![0.0; slots * READING_WORDS as usize],
            sums: vec![[0.0; RESULTS_PER_SLOT]; slots],
        }
    }

    fn read_words(&self, buffer: &GpuBuffer) -> Vec<f32> {
        self.client.read(buffer).expect("the buffer reads back")
    }
}

impl FoldBackend for GpuStateFold {
    fn record(&mut self, frame: u32, reading: &[f32], sums: [f32; RESULTS_PER_SLOT]) {
        let slot = frame % self.ring_frames;
        let start = slot as usize * READING_WORDS as usize;
        let end = start + READING_WORDS as usize;
        self.ring[start..end].copy_from_slice(reading);
        self.sums[slot as usize] = sums;

        self.state.set_reading_words_for_test(&self.ring, &self.sums);
        self.state.record_reading(slot, frame).expect("record reading");

        let recorded = self.state.stream_frame_count();
        assert_eq!(recorded, frame + 1, "one recorded frame per push");
    }

    fn reset(&mut self) {
        self.state.reset_stream();
    }

    fn fold(&mut self, bounds: WindowBounds) {
        let queued = self.state.queue_window_fold(bounds);
        queued.expect("the window fold queues");
    }

    fn read(&self) -> FoldOutput {
        let snapshot = self.state.snapshot().expect("the snapshot reads back");
        let spatial = self.state.spatial_offsets();
        let pilot = self.state.pilot_offsets();

        FoldOutput {
            snapshot,
            spatial: spatial.map(|buffer| self.read_words(buffer)),
            pilot: pilot.map(|buffer| self.read_words(buffer)),
        }
    }
}

impl Stream<GpuStateFold> {
    fn on_gpu(channels: u32, settings: NoiseSettings) -> Self {
        let backend_setup = setup(channels, settings);
        let backend = GpuStateFold::new(backend_setup);
        Self::with_backend(backend, channels, settings)
    }
}

impl<B: FoldBackend> Stream<B> {
    fn with_backend(backend: B, channels: u32, settings: NoiseSettings) -> Self {
        Self {
            backend,
            channels,
            settings,
            records: Vec::new(),
        }
    }

    /// Records `record` as the next stream frame.
    fn push(&mut self, record: HostRecord) {
        let frame = self.records.len() as u32;
        let reading = record.reading.to_words();
        let sums = record_sums(&record);

        self.backend.record(frame, &reading, sums);
        self.records.push(record);
    }

    /// Folds the window centred on `centre` over every recorded frame and checks it against the
    /// host model.
    fn fold(&mut self, centre: u32) -> FoldRun {
        let newest = self.records.len() as u32 - 1;
        let bounds = WindowBounds::around(centre, newest);
        self.backend.fold(bounds);

        let output = self.backend.read();
        let run = FoldRun {
            snapshot: output.snapshot,
        };
        self.check(&run, bounds);

        run
    }

    fn check(&self, run: &FoldRun, bounds: WindowBounds) {
        let channels = self.channels;
        let settings = self.settings;
        let host = fold_window(&self.records, bounds, settings.fold.sigma_scale);
        let expected = host.snapshot(settings, channels);

        let mut pairs = state_pairs(&run.snapshot, &expected, channels);
        let derived = derived_pairs(&run.snapshot.derived, &expected.derived, channels);
        pairs.extend(derived);
        let relative = largest_relative(&pairs);
        assert!(relative <= MAX_RELATIVE, "the window is {relative:e} apart");
    }

    fn reset(&mut self) {
        self.backend.reset();
        self.records.clear();
    }
}

/// Streams `STREAM_FRAMES` frames, folding the first frame alone and then the ring centre after
/// every push from a full ring.
fn run_stream(make: FoldMaker, channels: u32, settings: NoiseSettings, seed: u32) -> Vec<FoldRun> {
    let mut stream = Stream::new(make, channels, settings);
    let mut runs = Vec::new();

    for frame in 0..STREAM_FRAMES {
        let record = stream_record(frame, channels, seed);
        stream.push(record);

        if frame == 0 {
            let seeded = stream.fold(0);
            runs.push(seeded);
        }

        if frame >= 2 * RADIUS {
            let centred = stream.fold(frame - RADIUS);
            runs.push(centred);
        }
    }

    runs
}

pub(crate) fn check_the_fold_matches_the_host_window_over_a_stream(make: FoldMaker) {
    let cases = [(1, "luma"), (2, "chroma")];
    let stream_settings = settings();

    for (channels, what) in cases {
        let runs = run_stream(make, channels, stream_settings, 17);
        let sampled = runs
            .iter()
            .filter(|run| run.snapshot.temporal_only.is_some())
            .count();

        assert!(sampled > 0, "{what}: no fold holds a sample");
    }
}

pub(crate) fn check_a_reset_clears_the_history(make: FoldMaker) {
    const CHANNELS: u32 = 2;
    let stream_settings = settings();
    let mut used = Stream::new(make, CHANNELS, stream_settings);
    let mut fresh = Stream::new(make, CHANNELS, stream_settings);

    for frame in 0..12 {
        let record = hashed_record(300 + frame, CHANNELS, true);
        used.push(record);
    }

    used.fold(8);
    used.reset();

    for frame in 0..3 {
        let record = hashed_record(400 + frame, CHANNELS, frame != 1);
        used.push(record.clone());
        fresh.push(record);
    }

    let after_reset = used.fold(0);
    let from_fresh = fresh.fold(0);

    assert_eq!(after_reset.bits(), from_fresh.bits());
    assert_eq!(after_reset.snapshot, from_fresh.snapshot);
}

#[test]
fn a_fold_right_after_a_reset_is_refused() {
    let stream_settings = settings();
    let mut stream = Stream::on_gpu(2, stream_settings);

    for frame in 0..12 {
        let record = hashed_record(300 + frame, 2, true);
        stream.push(record);
    }

    stream.fold(8);
    stream.reset();

    let state = &stream.backend.state;
    let recorded = state.stream_frame_count();
    let early = WindowBounds::around(0, 0);
    let refused = state.queue_window_fold(early);
    assert_eq!(recorded, 0);
    assert!(refused.is_err(), "a fold before any frame is recorded");
}

#[test]
fn a_window_never_reaches_past_the_newest_recorded_frame() {
    let stream_settings = settings();
    let mut stream = Stream::on_gpu(1, stream_settings);
    let record = hashed_record(5, 1, true);
    stream.push(record);

    let bounds = WindowBounds::around(1, 1);
    let refused = stream.backend.state.queue_window_fold(bounds);

    assert!(refused.is_err(), "frame 1 is not recorded yet");
}

pub(crate) fn check_a_perturbed_frame_leaves_the_derived_values_unmoved(make: FoldMaker) {
    const PERTURBED_FRAME: u32 = 10;
    let channels = 1;
    let stream_settings = settings();
    let mut clean = Stream::new(make, channels, stream_settings);
    let mut perturbed = Stream::new(make, channels, stream_settings);
    let mut compared = 0;

    for frame in 0..STREAM_FRAMES {
        let record = hashed_record(200, channels, true);
        let mut changed = record.clone();
        if frame == PERTURBED_FRAME {
            let sample = changed.reading.sample.as_mut().expect("a sample");
            sample.sigma[0] *= 3.0;
            sample.sigma_low[0] *= 3.0;
            changed.immerkaer[0] *= 3.0;
        }

        clean.push(record);
        perturbed.push(changed);

        if frame < 2 * RADIUS {
            continue;
        }

        let centre = frame - RADIUS;
        let clean_run = clean.fold(centre);
        let perturbed_run = perturbed.fold(centre);

        assert_eq!(perturbed_run.bits(), clean_run.bits(), "fold at {centre}");
        assert_eq!(perturbed_run.snapshot, clean_run.snapshot, "fold at {centre}");
        compared += 1;
    }

    assert!(compared > 0);
}

pub(crate) fn check_the_correlation_factor_matches_the_host_table(make: FoldMaker) {
    let (first_rho, _) = CORRELATION_FACTOR_TABLE[0];
    let (last_rho, _) = CORRELATION_FACTOR_TABLE[CORRELATION_FACTOR_TABLE.len() - 1];
    let mut rhos = vec![first_rho - 0.2, last_rho + 0.2, 1.0];
    for segment in CORRELATION_FACTOR_TABLE.windows(2) {
        let (start, _) = segment[0];
        let (end, _) = segment[1];
        for step in 0..=8 {
            let fraction = step as f32 / 8.0;
            rhos.push(start + fraction * (end - start));
        }
    }

    // A unit sigma over no Immerkær response makes the median the factor itself.
    let mut stream_settings = settings();
    stream_settings.fold.coefficients = DerivedCoefficients::default();
    let mut stream = Stream::new(make, 1, stream_settings);
    let mut gaps = Vec::new();

    for rho in rhos {
        let sample = TemporalNoiseSample {
            valid: valid_channels(1),
            sigma: [1.0, 0.0],
            sigma_low: [1.0, 0.0],
            rho,
            static_fraction: 0.5,
        };
        let mut record = empty_record();
        record.reading.sample = Some(sample);

        stream.reset();
        stream.push(record);

        let run = stream.fold(0);
        let median = run.snapshot.median.expect("the median chain is written");
        let host = correlation_factor(rho);
        let gap = ulp_gap(median[0], host);
        gaps.push(gap);

        assert!(
            gap <= MAX_ULPS,
            "rho {rho}: factor {} against {host}, {gap} ulp",
            median[0]
        );
    }
}

pub(crate) fn check_sigma_scale_scales_each_reading(make: FoldMaker) {
    let mut scaled = settings();
    scaled.fold.sigma_scale = 1.5;
    let mut stream = Stream::new(make, 1, scaled);
    let record = hashed_record(31, 1, true);
    let sample = record.reading.sample.expect("the record has a sample");
    stream.push(record);

    let run = stream.fold(0);

    let temporal = run
        .snapshot
        .temporal_only
        .expect("the sample feeds the temporal chain");
    let expected = sample.sigma[0] * 1.5;
    assert_eq!(temporal[0], expected);
}

/// The snapshot of a one-frame window of a sampled record under `settings`.
fn derived_for(make: FoldMaker, settings: NoiseSettings) -> NoiseSnapshot {
    let channels = 2;
    let mut stream = Stream::new(make, channels, settings);
    let record = hashed_record(61, channels, true);
    stream.push(record);

    let run = stream.fold(0);

    run.snapshot
}

pub(crate) fn check_the_derived_values_follow_the_coefficients(make: FoldMaker) {
    let fixed = DerivedCoefficients {
        h2_per_inverse_variance: None,
        h2_fixed: 0.375,
        ..COEFFICIENTS
    };
    let floor_off = DerivedCoefficients {
        offset_per_variance: 0.0,
        ..COEFFICIENTS
    };
    let pilot = DerivedCoefficients {
        main_offset: false,
        ..COEFFICIENTS
    };
    for coefficients in [COEFFICIENTS, fixed, floor_off, pilot] {
        let mut case = settings();
        case.fold.coefficients = coefficients;
        let snapshot = derived_for(make, case);
        let derived = snapshot.derived;

        let pilot_h2 = derived.h2_inv_norm * coefficients.pilot_h2_factor;
        let main_offset = if coefficients.main_offset {
            derived.input_noise_offset
        } else {
            0.0
        };

        assert!(derived.h2_inv_norm > 0.0);
        assert_eq!(derived.pilot_h2_inv_norm, pilot_h2);
        assert_eq!(derived.noise_offset, main_offset);

        if coefficients.h2_per_inverse_variance.is_none() {
            assert_eq!(derived.h2_inv_norm, coefficients.h2_fixed);
        }
    }

    // No profile gain, and a gain small enough to put the norm under the floor, both clamp.
    let unread = NoiseConsumer {
        weight_g_max: 0.0,
        ..CONSUMER
    };
    let tiny_gain = NoiseConsumer {
        weight_g_max: 1.0e-5,
        ..CONSUMER
    };
    // The default consumer clamps at the same floor the host's weight scale does.
    let default_consumer = NoiseConsumer::default();
    for consumer in [unread, tiny_gain, default_consumer] {
        let mut case = settings();
        case.fold.consumer = consumer;
        let snapshot = derived_for(make, case);

        assert_eq!(snapshot.derived.weight_scale, consumer.weight_floor);
    }
}

pub(crate) fn check_a_fold_on_a_letterboxed_stream_keeps_every_derived_value_finite(make: FoldMaker) {
    let stream_settings = settings();
    let mut stream = Stream::new(make, 2, stream_settings);
    let mut runs = Vec::new();

    for frame in 0..FRAMES {
        stream.push(empty_record());

        let centre = frame.saturating_sub(RADIUS);
        let run = stream.fold(centre);
        runs.push(run);
    }

    for run in runs {
        let words = run.snapshot.derived.to_words();
        let finite = words.iter().all(|word| word.is_finite());
        let median = run.snapshot.median.expect("the median chain is written");

        assert!(finite, "derived words {words:?}");
        assert_eq!(median, [SIGMA_FLOOR, SIGMA_FLOOR]);
        assert!(run.snapshot.derived.weight_scale > 0.0);
    }
}

pub(crate) fn check_the_fold_is_byte_identical_across_runs(make: FoldMaker) {
    let stream_settings = settings();
    let first = run_stream(make, 1, stream_settings, 5);
    let second = run_stream(make, 1, stream_settings, 5);

    for (index, (first_run, second_run)) in first.iter().zip(&second).enumerate() {
        assert_eq!(first_run.bits(), second_run.bits(), "fold {index}");
    }
}

#[test]
fn set_settings_rebuilds_the_fold_settings() {
    let stream_settings = settings();
    let mut stream = Stream::on_gpu(1, stream_settings);
    let record = hashed_record(81, 1, true);
    let sample = record.reading.sample.expect("the record has a sample");
    stream.push(record.clone());
    let before = stream.fold(0);

    let mut after = settings();
    after.fold.sigma_scale = 2.0;
    stream.backend.state.set_settings(after).expect("set settings");
    stream.settings = after;
    stream.reset();
    stream.push(record);
    let scaled = stream.fold(0);

    let unscaled_chain = before
        .snapshot
        .temporal_only
        .expect("the sample feeds the temporal chain");
    let scaled_chain = scaled
        .snapshot
        .temporal_only
        .expect("the sample feeds the temporal chain");
    let doubled = sample.sigma[0] * 2.0;
    assert_eq!(unscaled_chain[0], sample.sigma[0]);
    assert_eq!(scaled_chain[0], doubled);
}

#[test]
fn recording_copies_a_slot_into_its_frame_slot() {
    let stream_settings = settings();
    let mut stream = Stream::on_gpu(2, stream_settings);
    let record = hashed_record(77, 2, true);
    stream.push(record.clone());

    let state = &stream.backend.state;
    state.record_reading(0, 21).expect("record reading");

    let (reading, results) = state.read_history_frame(21);
    let recorded = state.stream_frame_count();

    let expected_sums = record_sums(&record);
    assert_eq!(reading, record.reading);
    assert_eq!(results, expected_sums);
    assert_eq!(recorded, 22);

    let immerkaer = sigma_from_abs_sum(results[0], WIDTH, HEIGHT);
    assert!(immerkaer > 0.0);
}
