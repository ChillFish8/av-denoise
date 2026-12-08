use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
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
use crate::noise::state::{NoiseShape, NoiseState, ReadingSettings};
use crate::tune::gpu::sync;
use crate::tune::tests::runtime::test_client;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const RING_FRAMES: u32 = 5;
const WINDOW_FRAMES: u32 = 17;
const BAND: u32 = 12;
const SPIKE: f32 = 1.5;
const SPIKE_FACTOR: f32 = 1.764;
const FACTOR_TOLERANCE: f32 = 1.0e-3;

/// A GPU noise state fed readings with a sample and one band word.
struct BandStream {
    client: Client,
    state: NoiseState,
    ring: Vec<f32>,
    pushed: u32,
}

impl BandStream {
    fn new(spectrum: bool) -> Self {
        let client = test_client();
        let shape = NoiseShape {
            width: WIDTH,
            height: HEIGHT,
            channels: 1,
            frames: RING_FRAMES,
            ring_radius: RING_FRAMES / 2,
            temporal: true,
            align: StorageAlign::from_client(&client),
        };
        let reading = ReadingSettings::default();
        let fold = FoldSettings {
            spectrum,
            ..FoldSettings::default()
        };
        let settings = NoiseSettings { reading, fold };
        let words = vec![0.0f32; (RING_FRAMES * READING_WORDS) as usize];
        let sums = vec![[0.0f32; RESULTS_PER_SLOT]; RING_FRAMES as usize];
        let mut state = NoiseState::new(&client, shape, settings, DerivedValues::default());
        state.set_reading_words_for_test(&words, &sums);

        Self {
            client,
            state,
            ring: words,
            pushed: 0,
        }
    }

    /// Records the next stream frame with `rms` in band `BAND` and a sample of channel 0.
    fn push(&mut self, rms: f32) {
        self.push_with_cut(rms, 0.0);
    }

    /// Records the next stream frame as [Self::push] does, with `cut` as its flat cut.
    fn push_with_cut(&mut self, rms: f32, cut: f32) {
        let frame = self.pushed;
        let slot = frame % RING_FRAMES;
        let start = (slot * READING_WORDS) as usize;
        let record = &mut self.ring[start..start + READING_WORDS as usize];
        record.fill(0.0);
        record[READING_SAMPLE_VALID_BASE as usize] = 1.0;
        record[(READING_BANDS + BAND - 1) as usize] = rms;
        record[READING_FLAT_CUT as usize] = cut;

        let sums = vec![[0.0f32; RESULTS_PER_SLOT]; RING_FRAMES as usize];
        self.state.set_reading_words_for_test(&self.ring, &sums);
        self.state.record_reading(slot, frame);
        self.pushed += 1;
    }

    fn push_all(&mut self, count: u32, rms: impl Fn(u32) -> f32) {
        for frame in 0..count {
            self.push(rms(frame));
        }
    }

    fn reset(&mut self) {
        self.state.reset_stream();
        self.pushed = 0;
    }

    /// The band factors of the window centred on `centre`.
    fn factors(&self, centre: u32) -> Vec<f32> {
        let derived = self.derived(centre);

        derived.spectrum.to_vec()
    }

    fn derived(&self, centre: u32) -> DerivedValues {
        let newest = self.pushed - 1;
        let bounds = WindowBounds::around(centre, newest);
        self.state.queue_window_fold(bounds).expect("the window folds");
        sync(&self.client).expect("the device syncs");

        let snapshot = self.state.snapshot().expect("the snapshot reads back");

        snapshot.derived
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

#[test]
fn a_keyframe_spike_raises_its_bands_by_the_ratio_to_the_power() {
    let mut stream = BandStream::new(true);
    stream.push_all(WINDOW_FRAMES, spike_at(8));

    let factors = stream.factors(8);

    assert_unit_except_band(&factors);
    assert!(
        (factors[BAND as usize] - SPIKE_FACTOR).abs() <= FACTOR_TOLERANCE,
        "{factors:?}"
    );
}

#[test]
fn a_quiet_frame_never_lowers_a_band() {
    let mut stream = BandStream::new(true);
    stream.push_all(WINDOW_FRAMES, |frame| if frame == 8 { 0.7 } else { 1.0 });

    let factors = stream.factors(8);

    assert!(factors.iter().all(|factor| *factor == 1.0), "{factors:?}");
}

#[test]
fn spectrum_off_writes_unit_factors() {
    let mut stream = BandStream::new(false);
    stream.push_all(WINDOW_FRAMES, spike_at(8));

    let factors = stream.factors(8);

    assert!(factors.iter().all(|factor| *factor == 1.0), "{factors:?}");
}

#[test]
fn a_stream_reset_drops_earlier_band_readings_from_the_median() {
    let mut stream = BandStream::new(true);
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
fn a_centre_at_the_stream_start_reads_its_own_frame() {
    let mut stream = BandStream::new(true);
    stream.push_all(9, spike_at(0));

    let factors = stream.factors(0);

    assert!(
        (factors[BAND as usize] - SPIKE_FACTOR).abs() <= FACTOR_TOLERANCE,
        "{factors:?}"
    );
}

#[test]
fn frames_without_a_band_reading_stay_out_of_the_median() {
    let mut stream = BandStream::new(true);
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
fn a_centre_without_a_band_reading_gives_a_unit_factor() {
    let mut stream = BandStream::new(true);
    stream.push_all(WINDOW_FRAMES, |frame| if frame == 8 { 0.0 } else { 1.0 });

    let factors = stream.factors(8);

    assert!(factors.iter().all(|factor| *factor == 1.0), "{factors:?}");
}

#[test]
fn the_fold_carries_the_centre_frames_flat_cut() {
    let mut stream = BandStream::new(true);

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
fn derived_values_round_trip_the_flat_cut() {
    let values = DerivedValues {
        flat_cut: 2.5,
        ..DerivedValues::default()
    };

    let words = values.to_words();
    let restored = DerivedValues::from_words(&words);

    assert_eq!(restored, values);
}
