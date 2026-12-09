use super::fold_backend::{FoldBackend, FoldMaker, FoldSetup, cubecl_fold};
use crate::noise::derived::DerivedValues;
use crate::noise::fold::{FoldSettings, NoiseSettings};
use crate::noise::history::WindowBounds;
use crate::noise::reading::{
    READING_BANDS,
    READING_FLAT_CUT,
    READING_SAMPLE_VALID_BASE,
    READING_WORDS,
    SPECTRUM_BANDS,
};
use crate::noise::spatial::RESULTS_PER_SLOT;
use crate::noise::state::ReadingSettings;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const RING_FRAMES: u32 = 5;
const WINDOW_FRAMES: u32 = 17;
const BAND: u32 = 12;
const SPIKE: f32 = 1.5;
const SPIKE_FACTOR: f32 = 1.764;
const FACTOR_TOLERANCE: f32 = 1.0e-3;

/// A noise stream fed readings with a sample and one band word.
struct BandStream {
    /// The backend the stream records and folds on.
    backend: Box<dyn FoldBackend>,
    /// The frames recorded since the last reset.
    pushed: u32,
}

impl BandStream {
    fn new(make: FoldMaker, spectrum: bool) -> Self {
        let reading = ReadingSettings::default();
        let fold = FoldSettings {
            spectrum,
            ..FoldSettings::default()
        };
        let settings = NoiseSettings { reading, fold };
        let setup = FoldSetup {
            width: WIDTH,
            height: HEIGHT,
            channels: 1,
            ring_frames: RING_FRAMES,
            settings,
            initial: DerivedValues::default(),
        };

        Self {
            backend: make(setup),
            pushed: 0,
        }
    }

    /// Records the next stream frame with `rms` in band `BAND` and a sample of channel 0.
    fn push(&mut self, rms: f32) {
        self.push_with_cut(rms, 0.0);
    }

    /// Records the next stream frame as [Self::push] does, with `cut` as its flat cut.
    fn push_with_cut(&mut self, rms: f32, cut: f32) {
        let mut record = [0.0f32; READING_WORDS as usize];
        record[READING_SAMPLE_VALID_BASE as usize] = 1.0;
        record[(READING_BANDS + BAND - 1) as usize] = rms;
        record[READING_FLAT_CUT as usize] = cut;

        let sums = [0.0f32; RESULTS_PER_SLOT];
        self.backend.record(self.pushed, &record, sums);
        self.pushed += 1;
    }

    fn push_all(&mut self, count: u32, rms: impl Fn(u32) -> f32) {
        for frame in 0..count {
            self.push(rms(frame));
        }
    }

    fn reset(&mut self) {
        self.backend.reset();
        self.pushed = 0;
    }

    /// The band factors of the window centred on `centre`.
    fn factors(&mut self, centre: u32) -> Vec<f32> {
        let derived = self.derived(centre);

        derived.spectrum.to_vec()
    }

    fn derived(&mut self, centre: u32) -> DerivedValues {
        let newest = self.pushed - 1;
        let bounds = WindowBounds::around(centre, newest);
        self.backend.fold(bounds);

        let output = self.backend.read();
        output.snapshot.derived
    }
}

fn assert_unit_except_band(factors: &[f32]) {
    assert_eq!(
        factors.len(),
        SPECTRUM_BANDS as usize + 1,
        "one factor per band and the DC term"
    );

    for (band, factor) in factors.iter().enumerate() {
        if band != BAND as usize {
            assert_eq!(*factor, 1.0, "band {band}");
        }
    }
}

fn spike_at(spiked: u32) -> impl Fn(u32) -> f32 {
    move |frame| if frame == spiked { SPIKE } else { 1.0 }
}

pub(crate) fn check_a_keyframe_spike_raises_its_bands_by_the_ratio_to_the_power(make: FoldMaker) {
    let mut stream = BandStream::new(make, true);
    stream.push_all(WINDOW_FRAMES, spike_at(8));

    let factors = stream.factors(8);

    assert_unit_except_band(&factors);
    assert!(
        (factors[BAND as usize] - SPIKE_FACTOR).abs() <= FACTOR_TOLERANCE,
        "{factors:?}"
    );
}

#[test]
fn a_keyframe_spike_raises_its_bands_by_the_ratio_to_the_power() {
    check_a_keyframe_spike_raises_its_bands_by_the_ratio_to_the_power(cubecl_fold);
}

pub(crate) fn check_a_quiet_frame_never_lowers_a_band(make: FoldMaker) {
    let mut stream = BandStream::new(make, true);
    stream.push_all(WINDOW_FRAMES, |frame| if frame == 8 { 0.7 } else { 1.0 });

    let factors = stream.factors(8);

    assert!(factors.iter().all(|factor| *factor == 1.0), "{factors:?}");
}

#[test]
fn a_quiet_frame_never_lowers_a_band() {
    check_a_quiet_frame_never_lowers_a_band(cubecl_fold);
}

pub(crate) fn check_spectrum_off_writes_unit_factors(make: FoldMaker) {
    let mut stream = BandStream::new(make, false);
    stream.push_all(WINDOW_FRAMES, spike_at(8));

    let factors = stream.factors(8);

    assert!(factors.iter().all(|factor| *factor == 1.0), "{factors:?}");
}

#[test]
fn spectrum_off_writes_unit_factors() {
    check_spectrum_off_writes_unit_factors(cubecl_fold);
}

pub(crate) fn check_a_stream_reset_drops_earlier_band_readings_from_the_median(make: FoldMaker) {
    let mut stream = BandStream::new(make, true);
    stream.push_all(WINDOW_FRAMES, |_| 4.0);
    stream.reset();
    stream.push_all(9, spike_at(4));

    let factors = stream.factors(4);

    assert_unit_except_band(&factors);
    assert!(
        (factors[BAND as usize] - SPIKE_FACTOR).abs() <= FACTOR_TOLERANCE,
        "{factors:?}"
    );
}

#[test]
fn a_stream_reset_drops_earlier_band_readings_from_the_median() {
    check_a_stream_reset_drops_earlier_band_readings_from_the_median(cubecl_fold);
}

pub(crate) fn check_a_centre_at_the_stream_start_reads_its_own_frame(make: FoldMaker) {
    let mut stream = BandStream::new(make, true);
    stream.push_all(9, spike_at(0));

    let factors = stream.factors(0);

    assert!(
        (factors[BAND as usize] - SPIKE_FACTOR).abs() <= FACTOR_TOLERANCE,
        "{factors:?}"
    );
}

#[test]
fn a_centre_at_the_stream_start_reads_its_own_frame() {
    check_a_centre_at_the_stream_start_reads_its_own_frame(cubecl_fold);
}

pub(crate) fn check_frames_without_a_band_reading_stay_out_of_the_median(make: FoldMaker) {
    let mut stream = BandStream::new(make, true);
    stream.push_all(WINDOW_FRAMES, |frame| match frame {
        8 => SPIKE,
        1 | 3 | 5 | 11 | 13 | 15 => 1.0,
        _ => 0.0,
    });

    let factors = stream.factors(8);

    assert!(
        (factors[BAND as usize] - SPIKE_FACTOR).abs() <= FACTOR_TOLERANCE,
        "{factors:?}"
    );
}

#[test]
fn frames_without_a_band_reading_stay_out_of_the_median() {
    check_frames_without_a_band_reading_stay_out_of_the_median(cubecl_fold);
}

pub(crate) fn check_a_centre_without_a_band_reading_gives_a_unit_factor(make: FoldMaker) {
    let mut stream = BandStream::new(make, true);
    stream.push_all(WINDOW_FRAMES, |frame| if frame == 8 { 0.0 } else { 1.0 });

    let factors = stream.factors(8);

    assert!(factors.iter().all(|factor| *factor == 1.0), "{factors:?}");
}

#[test]
fn a_centre_without_a_band_reading_gives_a_unit_factor() {
    check_a_centre_without_a_band_reading_gives_a_unit_factor(cubecl_fold);
}

pub(crate) fn check_the_fold_carries_the_centre_frames_flat_cut(make: FoldMaker) {
    let mut stream = BandStream::new(make, true);

    for frame in 0..WINDOW_FRAMES {
        let cut = 10.0 + frame as f32;
        stream.push_with_cut(1.0, cut);
    }

    for centre in [8, 5, 12] {
        let derived = stream.derived(centre);

        assert_eq!(derived.flat_cut, 10.0 + centre as f32, "centre {centre}");
    }
}

#[test]
fn the_fold_carries_the_centre_frames_flat_cut() {
    check_the_fold_carries_the_centre_frames_flat_cut(cubecl_fold);
}

#[test]
fn derived_values_round_trip_the_flat_cut() {
    let values = DerivedValues {
        flat_cut: 2.5,
        ..DerivedValues::default()
    };

    let words = values.to_words();
    let restored = DerivedValues::from_words(&words);

    assert_eq!(restored, values);
}
