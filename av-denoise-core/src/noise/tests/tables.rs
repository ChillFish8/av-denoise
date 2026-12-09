use cubecl::prelude::*;
use cubecl::server::Handle;

use super::fold_backend::{FoldBackend, FoldMaker, FoldOutput, FoldSetup, cubecl_fold};
use super::fold_reference::{COEFFICIENTS, CONSUMER, relative_gap};
use super::records::valid_channels;
use crate::engine::align::StorageAlign;
use crate::noise::correlation::{build_spatial_offset_lut, spatial_offset_index};
use crate::noise::derived::{DerivedCoefficients, DerivedValues, SPECTRUM_FACTORS};
use crate::noise::fold::{FoldSettings, NoiseSettings};
use crate::noise::history::WindowBounds;
use crate::noise::reading::ReadingRecord;
use crate::noise::spatial::RESULTS_PER_SLOT;
use crate::noise::state::{NoiseShape, NoiseState, ReadingSettings};
use crate::noise::temporal::TemporalNoiseSample;
use crate::tune::gpu::sync;
use crate::tune::tests::runtime::test_client;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: u32 = 3;
const MAX_RELATIVE: f32 = 1.0e-5;
const RADII: [u32; 2] = [2, 8];
const RHOS: [f32; 3] = [0.0, 0.3, 0.65];
/// The derived values a test state starts from, whose host-built tables are nonzero off the
/// centre.
const STARTING_VALUES: DerivedValues = DerivedValues {
    sigma: [0.0; 2],
    weight_scale: 0.0,
    h2_inv_norm: 0.0,
    pilot_h2_inv_norm: 0.0,
    noise_offset: 0.5,
    input_noise_offset: 0.75,
    rho: 0.0,
    sigma_scale: 1.0,
    spectrum: [1.0; SPECTRUM_FACTORS as usize],
    flat_cut: 0.0,
};

fn shape(client: &Client, width: u32, height: u32) -> NoiseShape {
    NoiseShape {
        width,
        height,
        channels: 1,
        frames: FRAMES,
        ring_radius: FRAMES / 2,
        temporal: true,
        align: StorageAlign::from_client(client),
    }
}

fn settings(radius: u32, coefficients: DerivedCoefficients) -> NoiseSettings {
    let reading = ReadingSettings::default();
    let fold = FoldSettings {
        sigma_scale: 1.0,
        consumer: CONSUMER,
        coefficients,
        offset_tables: Some(radius),
        spectrum: true,
    };

    NoiseSettings { reading, fold }
}

/// A reading with a sample of correlation `rho`.
fn sampled_reading(rho: f32) -> ReadingRecord {
    let sample = TemporalNoiseSample {
        valid: valid_channels(1),
        sigma: [3.0 / 255.0, 0.0],
        sigma_low: [2.5 / 255.0, 0.0],
        rho,
        static_fraction: 0.5,
    };

    ReadingRecord {
        immerkaer_low: [1.0 / 255.0, 0.0],
        sample: Some(sample),
        accepted: 40,
    }
}

/// A stream on the backend `make` builds, started from [STARTING_VALUES], before any fold.
fn table_stream(make: FoldMaker, settings: NoiseSettings) -> Box<dyn FoldBackend> {
    let setup = FoldSetup {
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
        ring_frames: FRAMES,
        settings,
        initial: STARTING_VALUES,
    };

    make(setup)
}

/// Records frames `0..frames` with samples of the correlations `rhos`, then folds the window of
/// frame 0, which reaches every one of them.
fn fold_frames(backend: &mut dyn FoldBackend, rhos: [f32; FRAMES as usize], frames: u32) -> FoldOutput {
    for frame in 0..frames {
        let rho = rhos[frame as usize];
        let reading = sampled_reading(rho);
        let words = reading.to_words();
        backend.record(frame, &words, [0.0; RESULTS_PER_SLOT]);
    }

    let newest = frames - 1;
    let bounds = WindowBounds::around(0, newest);
    backend.fold(bounds);

    backend.read()
}

/// Whether every entry off the centre of the table is nonzero.
fn nonzero_off_centre(table: &[f32], radius: u32) -> bool {
    let centre = spatial_offset_index(radius, 0, 0) as usize;
    let mut entries = table.iter().enumerate();

    entries.all(|(index, &entry)| index == centre || entry != 0.0)
}

/// Checks that both tables of `backend` start nonzero off the centre, so a later zero table can
/// only come from a fold.
fn check_nonzero_start(backend: &dyn FoldBackend, radius: u32) {
    let output = backend.read();
    let (spatial, pilot) = output_tables(output);
    let spatial_nonzero = nonzero_off_centre(&spatial, radius);
    let pilot_nonzero = nonzero_off_centre(&pilot, radius);

    assert!(
        spatial_nonzero,
        "the spatial table starts nonzero at radius {radius}"
    );
    assert!(pilot_nonzero, "the pilot table starts nonzero at radius {radius}");
}

/// The spatial and pilot tables of `output`.
fn output_tables(output: FoldOutput) -> (Vec<f32>, Vec<f32>) {
    let spatial = output.spatial.expect("the stream keeps offset tables");
    let pilot = output.pilot.expect("the stream keeps offset tables");

    (spatial, pilot)
}

fn read_table(client: &Client, table: Option<&Handle>) -> Vec<f32> {
    let handle = table.expect("the state holds offset tables").clone();
    let bytes = client.read_one(handle).expect("the table reads back");
    let entries = f32::from_bytes(&bytes);

    entries.to_vec()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Checks the spatial table of `output` against the host table at its derived rho and noise
/// offset, returning the largest relative gap.
fn check_spatial_table(output: &FoldOutput, radius: u32) -> f32 {
    let derived = output.snapshot.derived;
    let table = output.spatial.as_ref().expect("the stream keeps offset tables");
    let expected = build_spatial_offset_lut(radius, derived.rho, derived.noise_offset);
    let table_len = table.len();
    let expected_len = expected.len();
    assert_eq!(table_len, expected_len, "the table's entries at radius {radius}");

    let centre = spatial_offset_index(radius, 0, 0) as usize;
    let centre_bits = table[centre].to_bits();
    assert_eq!(centre_bits, 0, "the centre at radius {radius}");

    let mut largest = 0.0f32;
    let pairs = table.iter().zip(&expected).enumerate();
    for (index, (&entry, &host)) in pairs {
        let gap = relative_gap(entry, host);
        assert!(
            gap <= MAX_RELATIVE,
            "entry {index} at radius {radius} is {gap:e} apart, gpu {entry:e} host {host:e}"
        );
        largest = largest.max(gap);
    }

    largest
}

pub(crate) fn check_the_spatial_table_matches_the_host_table(make: FoldMaker) {
    let mut largest = 0.0f32;

    for radius in RADII {
        for rho in RHOS {
            let table_settings = settings(radius, COEFFICIENTS);
            let second_rho = 0.5 * rho + 0.2;
            let rhos = [rho, second_rho, second_rho];
            let mut backend = table_stream(make, table_settings);

            let first = fold_frames(backend.as_mut(), rhos, 1);
            let first_rho = first.snapshot.derived.rho;
            assert_eq!(first_rho, rho, "a one-frame window takes its rho");

            let first_gap = check_spatial_table(&first, radius);

            let second = fold_frames(backend.as_mut(), rhos, 2);
            let derived = second.snapshot.derived;
            let median = (rho + second_rho) * 0.5;
            assert_eq!(
                derived.rho, median,
                "a two-frame window takes the mean of its rhos"
            );
            assert!(derived.noise_offset > 0.0, "the noise offset is in use");

            let second_gap = check_spatial_table(&second, radius);
            largest = largest.max(first_gap).max(second_gap);
        }
    }

    println!("largest spatial table gap {largest:e}");
}

#[test]
fn the_spatial_table_matches_the_host_table() {
    check_the_spatial_table_matches_the_host_table(cubecl_fold);
}

pub(crate) fn check_the_pilot_table_is_flat_with_a_zero_centre(make: FoldMaker) {
    let pilot_coefficients = DerivedCoefficients {
        main_offset: false,
        ..COEFFICIENTS
    };

    for radius in RADII {
        let table_settings = settings(radius, pilot_coefficients);
        let rhos = [0.65; FRAMES as usize];
        let mut backend = table_stream(make, table_settings);
        check_nonzero_start(backend.as_ref(), radius);

        let output = fold_frames(backend.as_mut(), rhos, 1);
        let derived = output.snapshot.derived;
        assert!(derived.input_noise_offset > 0.0, "the input offset is in use");

        let (spatial, pilot) = output_tables(output);
        let expected = build_spatial_offset_lut(radius, 0.0, derived.input_noise_offset);
        let pilot_bits = bits(&pilot);
        let expected_bits = bits(&expected);
        assert_eq!(pilot_bits, expected_bits, "the pilot table at radius {radius}");

        let spatial_bits = bits(&spatial);
        let zero_bits = vec![0u32; spatial.len()];
        assert_eq!(spatial_bits, zero_bits, "the spatial table at radius {radius}");
    }
}

#[test]
fn the_pilot_table_is_flat_with_a_zero_centre() {
    check_the_pilot_table_is_flat_with_a_zero_centre(cubecl_fold);
}

pub(crate) fn check_a_zero_offset_gives_a_zero_table(make: FoldMaker) {
    let unfloored = DerivedCoefficients {
        offset_per_variance: 0.0,
        ..COEFFICIENTS
    };

    for radius in RADII {
        let table_settings = settings(radius, unfloored);
        let rhos = [0.3; FRAMES as usize];
        let mut backend = table_stream(make, table_settings);
        check_nonzero_start(backend.as_ref(), radius);

        let output = fold_frames(backend.as_mut(), rhos, 1);
        let (spatial, pilot) = output_tables(output);
        let spatial_bits = bits(&spatial);
        let pilot_bits = bits(&pilot);
        let zero_bits = vec![0u32; spatial.len()];

        assert_eq!(spatial_bits, zero_bits, "the spatial table at radius {radius}");
        assert_eq!(pilot_bits, zero_bits, "the pilot table at radius {radius}");
    }
}

#[test]
fn a_zero_offset_gives_a_zero_table() {
    check_a_zero_offset_gives_a_zero_table(cubecl_fold);
}

fn fixed_values(noise_offset: f32, input_noise_offset: f32) -> DerivedValues {
    DerivedValues {
        noise_offset,
        input_noise_offset,
        rho: 0.4,
        ..DerivedValues::default()
    }
}

/// Checks both tables of `state` bit for bit against the host tables of `derived` at a rho of 0.
fn check_host_tables(client: &Client, state: &NoiseState, radius: u32, derived: DerivedValues) {
    let spatial = read_table(client, state.spatial_offsets());
    let pilot = read_table(client, state.pilot_offsets());
    let expected_spatial = build_spatial_offset_lut(radius, 0.0, derived.noise_offset);
    let expected_pilot = build_spatial_offset_lut(radius, 0.0, derived.input_noise_offset);

    let spatial_bits = bits(&spatial);
    let pilot_bits = bits(&pilot);
    let expected_spatial_bits = bits(&expected_spatial);
    let expected_pilot_bits = bits(&expected_pilot);

    assert_eq!(spatial_bits, expected_spatial_bits, "the spatial table");
    assert_eq!(pilot_bits, expected_pilot_bits, "the pilot table");
}

#[test]
fn a_fixed_state_builds_the_host_tables() {
    let client = test_client();
    let shape = shape(&client, WIDTH, HEIGHT);

    for radius in RADII {
        let derived = fixed_values(0.004, 0.006);
        let state = NoiseState::fixed(&client, shape, derived, Some(radius));

        check_host_tables(&client, &state, radius, derived);
    }

    let untabled = NoiseState::fixed(&client, shape, DerivedValues::default(), None);
    let spatial_absent = untabled.spatial_offsets().is_none();
    let pilot_absent = untabled.pilot_offsets().is_none();
    assert!(spatial_absent, "a state without tables has no spatial table");
    assert!(pilot_absent, "a state without tables has no pilot table");

    sync(&client).expect("the device syncs");
}

#[test]
fn new_fixed_values_and_a_new_radius_rebuild_the_host_tables() {
    let client = test_client();
    let shape = shape(&client, WIDTH, HEIGHT);
    let first = fixed_values(0.004, 0.006);
    let mut state = NoiseState::fixed(&client, shape, first, Some(2));

    let replaced = fixed_values(0.0, 0.009);
    state.set_fixed(replaced);
    check_host_tables(&client, &state, 2, replaced);

    let mut wider = state.settings();
    wider.fold.offset_tables = Some(8);
    state.set_settings(wider);
    check_host_tables(&client, &state, 8, replaced);

    let mut untabled = state.settings();
    untabled.fold.offset_tables = None;
    state.set_settings(untabled);
    let spatial_absent = state.spatial_offsets().is_none();
    let pilot_absent = state.pilot_offsets().is_none();
    assert!(spatial_absent, "dropping the radius drops the spatial table");
    assert!(pilot_absent, "dropping the radius drops the pilot table");

    sync(&client).expect("the device syncs");
}
