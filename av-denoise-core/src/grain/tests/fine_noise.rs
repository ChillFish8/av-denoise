use super::synthetic::{
    add_group_record,
    ar_field,
    cell_mean_removed_record,
    entry_count,
    fresh_runs,
    gaussian_field,
    sample_std,
    set_luma_sigma,
    table_chunk,
    table_text,
};
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{
    AR_COEFFS,
    AR_OFFSETS,
    BUCKETS_PER_GROUP,
    CHUNK_FRAMES,
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
};
use crate::grain::fit::{
    ar_spectrum,
    bucket_edges,
    bucket_of,
    floor_fraction,
    undo_mean_removal,
    yule_walker,
};
use crate::grain::segment::{FittedEntry, SceneGrain, fit_scenes, take_out_fine_noise};
use crate::grain::table::FitOptions;
use crate::grain::template::{TemplatePlane, seed_sigma};

const NTSC: (u64, u64) = (24_000, 1_001);
const SIZE: usize = 512;
/// The std of each synthetic grain part, 3 codes.
const PART_STD: f64 = 3.0 / 255.0;
/// The largest peak over mean a white grain's reduced spectrum may reach. Flat is 1.
const WHITE_PEAK_BOUND: f64 = 2.0;

/// Weights of a separable AR filter, `rho` both left and up.
fn strong_weights(rho: f64) -> [f64; AR_COEFFS] {
    let mut weights = [0.0f64; AR_COEFFS];
    let pairs = [((0, -1), rho), ((-1, 0), rho), ((-1, -1), -rho * rho)];
    for (offset, value) in pairs {
        let index = AR_OFFSETS
            .iter()
            .position(|&candidate| candidate == offset)
            .expect("a lag-3 offset");
        weights[index] = value;
    }

    weights
}

fn scaled_to(field: Vec<f64>, std: f64) -> Vec<f64> {
    let current = sample_std(&field);
    let gain = std / current;

    field.into_iter().map(|value| value * gain).collect()
}

fn textured_field(seed: u64) -> Vec<f64> {
    let weights = strong_weights(0.53);
    let field = ar_field(&weights, SIZE, SIZE, seed);

    scaled_to(field, PART_STD)
}

fn white_field(seed: u64) -> Vec<f64> {
    let field = gaussian_field(SIZE, SIZE, seed);

    scaled_to(field, PART_STD)
}

fn sum_of(first: &[f64], second: &[f64]) -> Vec<f64> {
    first
        .iter()
        .zip(second)
        .map(|(first_value, second_value)| first_value + second_value)
        .collect()
}

fn variance_of(field: &[f64]) -> f64 {
    let std = sample_std(field);

    std * std
}

/// Textured and white grain of equal variance summed, with each part's variance.
fn mixed_field() -> (Vec<f64>, f64, f64) {
    let textured = textured_field(11);
    let white = white_field(12);
    let textured_variance = variance_of(&textured);
    let white_variance = variance_of(&white);
    let field = sum_of(&textured, &white);

    (field, textured_variance, white_variance)
}

/// A chunk measured from `field`, its record in the field's strength group and its sigma in
/// `frame_sigma`.
fn chunk_of(field: &[f64]) -> GrainChunk {
    let edges = bucket_edges();
    let sigma = sample_std(field) as f32;
    let group = bucket_of(sigma, &edges) / BUCKETS_PER_GROUP;
    let record = cell_mean_removed_record(field, SIZE, SIZE);

    let mut chunk = table_chunk();
    set_luma_sigma(&mut chunk, sigma, [sigma; CURVE_KNOTS]);
    add_group_record(&mut chunk, group, &record);

    chunk
}

fn scenes_of(field: &[f64]) -> Vec<SceneGrain> {
    let chunk = chunk_of(field);
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![chunk],
        chroma_chunks: Vec::new(),
    };

    vec![scene]
}

/// The AR weights fitted to `field`'s measured record.
fn weights_of(field: &[f64]) -> [f64; AR_COEFFS] {
    let record = cell_mean_removed_record(field, SIZE, SIZE);
    let corrected = undo_mean_removal(&record);

    yule_walker(&corrected).expect("a solvable record")
}

fn floor_of(field: &[f64]) -> f64 {
    let weights = weights_of(field);

    floor_fraction(&weights)
}

/// The first frame's entry of `field`'s fit.
fn fit_with(field: &[f64], fine_noise: f64) -> FittedEntry {
    let scenes = scenes_of(field);
    let options = FitOptions::with_fine_noise(fine_noise);
    let runs = fresh_runs(&scenes);
    let scenes: Vec<&SceneGrain> = scenes.iter().collect();
    let mut entries = fit_scenes(&scenes, &options, &runs);

    assert_eq!(entries.len(), CHUNK_FRAMES as usize);
    entries.remove(0)
}

/// The whole-field variance each scaling point of `entry` synthesises from its seed.
fn fitted_variances(entry: &FittedEntry) -> Vec<f64> {
    let sigma_template = seed_sigma(
        &entry.ar_coeffs,
        entry.ar_shift,
        entry.grain_scale_shift,
        TemplatePlane::Luma,
        entry.seed,
    );
    let scale = (1u32 << entry.scaling_shift) as f64;
    let mut variances = Vec::with_capacity(entry.points.len());
    for &(_, value) in &entry.points {
        let sigma = value as f64 * sigma_template / (255.0 * scale);
        variances.push(sigma * sigma);
    }

    variances
}

/// The entry's quantised weights as real values.
fn real_weights(entry: &FittedEntry) -> [f64; AR_COEFFS] {
    let scale = (1u32 << entry.ar_shift) as f64;

    entry.ar_coeffs.map(|coeff| coeff as f64 / scale)
}

/// The weights' model spectrum, scaled to a mean of 1.
fn normalised_spectrum(weights: &[f64; AR_COEFFS]) -> Vec<f64> {
    let spectrum = ar_spectrum(weights);
    let total: f64 = spectrum.iter().sum();
    let mean = total / spectrum.len() as f64;

    spectrum.into_iter().map(|power| power / mean).collect()
}

/// The largest gap, in the entry's quantisation steps, between its weights and `reference`.
fn steps_from(entry: &FittedEntry, reference: &[f64; AR_COEFFS]) -> i32 {
    let scale = (1u32 << entry.ar_shift) as f64;
    let mut largest = 0;
    for (&fitted, &weight) in entry.ar_coeffs.iter().zip(reference) {
        let expected = (weight * scale).round() as i32;
        let gap = (fitted - expected).abs();
        largest = largest.max(gap);
    }

    largest
}

#[test]
fn zero_fine_noise_leaves_the_table_unchanged() {
    let (field, _, _) = mixed_field();
    let scenes = scenes_of(&field);
    let options = FitOptions::default();

    let text = table_text(&scenes, NTSC, &options);
    let entry = fit_with(&field, 0.0);
    let lumas: Vec<u8> = entry.points.iter().map(|&(luma, _)| luma).collect();

    assert_eq!(options.fine_noise, 0.0);
    assert_eq!(entry_count(&text), CHUNK_FRAMES as usize);
    assert_eq!(lumas, CURVE_LUMA_KNOTS);
}

#[test]
fn white_noise_alone_reads_as_all_floor() {
    let field = white_field(21);

    let floor = floor_of(&field);

    assert!((floor - 1.0).abs() < 0.05, "floor {floor}");
}

#[test]
fn textured_grain_alone_has_almost_no_floor() {
    let field = textured_field(31);

    let floor = floor_of(&field);

    assert!(floor < 0.1, "floor {floor}");
}

#[test]
fn fine_noise_keeps_the_measured_variance() {
    let (field, textured_variance, white_variance) = mixed_field();
    let expected = textured_variance + white_variance;

    let entry = fit_with(&field, 0.5);
    let variances = fitted_variances(&entry);

    for variance in variances {
        let error = (variance - expected).abs() / expected;
        assert!(error < 0.1, "variance {variance}, expected {expected}");
    }
}

#[test]
fn fine_noise_keeps_the_decoded_strength() {
    let (field, _, _) = mixed_field();

    let plain = fit_with(&field, 0.0);
    let shaped = fit_with(&field, 0.75);
    let plain_variances = fitted_variances(&plain);
    let shaped_variances = fitted_variances(&shaped);

    assert_eq!(plain_variances.len(), shaped_variances.len());
    for (plain_variance, shaped_variance) in plain_variances.iter().zip(&shaped_variances) {
        let error = (shaped_variance - plain_variance).abs() / plain_variance;
        assert!(error < 0.03, "shaped {shaped_variance}, plain {plain_variance}");
    }
}

#[test]
fn fine_noise_fits_the_texture_plus_what_is_left_of_the_white() {
    let (field, _, _) = mixed_field();
    let textured = textured_field(11);
    let white = white_field(12);
    let half_white: Vec<f64> = white.iter().map(|value| value * 0.5f64.sqrt()).collect();
    let reference_field = sum_of(&textured, &half_white);
    let reference_weights = weights_of(&reference_field);
    let reference = normalised_spectrum(&reference_weights);

    let entry = fit_with(&field, 0.5);
    let table_weights = real_weights(&entry);
    let fitted = normalised_spectrum(&table_weights);

    let mut total = 0.0;
    for (&fitted_power, &reference_power) in fitted.iter().zip(&reference) {
        total += (fitted_power - reference_power).abs() / reference_power;
    }

    let difference = total / reference.len() as f64;
    assert!(difference < 0.1, "mean relative difference {difference}");
}

#[test]
fn fine_noise_moves_the_weights_toward_the_texture() {
    let (field, _, _) = mixed_field();
    let textured = textured_field(11);
    let reference = weights_of(&textured);

    let mut distances = Vec::new();
    for fine_noise in [0.0, 0.5, 1.0] {
        let entry = fit_with(&field, fine_noise);
        let distance = steps_from(&entry, &reference);
        distances.push(distance);
    }

    assert!(distances[1] < distances[0], "distances {distances:?}");
    assert!(distances[2] < distances[1], "distances {distances:?}");
}

#[test]
fn fine_noise_never_drives_a_bin_to_zero() {
    let (field, _, _) = mixed_field();

    let entry = fit_with(&field, 1.0);

    assert!(
        entry.points.iter().all(|&(_, value)| value > 0),
        "{:?}",
        entry.points
    );
}

/// The peak over the mean of the spectrum solved after `take_out` reduces white grain's record.
fn reduced_white_peak(take_out: impl Fn(&mut [f64], f64)) -> f64 {
    let field = white_field(21);
    let record = cell_mean_removed_record(&field, SIZE, SIZE);
    let mut corrected = undo_mean_removal(&record);
    let measured = yule_walker(&corrected).expect("a solvable record");
    let floor = floor_fraction(&measured);

    take_out(&mut corrected, floor);
    let reduced = yule_walker(&corrected).expect("a solvable reduced record");
    let spectrum = normalised_spectrum(&reduced);

    spectrum.into_iter().fold(0.0, f64::max)
}

#[test]
fn the_full_share_keeps_the_reduced_white_spectrum_bounded() {
    let capped = reduced_white_peak(|corrected, floor| take_out_fine_noise(corrected, floor, 1.0));
    let uncapped = reduced_white_peak(|corrected, floor| corrected[0] -= floor * corrected[0]);

    assert!(capped < WHITE_PEAK_BOUND, "capped peak {capped}");
    assert!(uncapped > WHITE_PEAK_BOUND, "uncapped peak {uncapped}");
}

#[test]
fn pure_white_grain_at_the_full_share_keeps_a_finite_table() {
    let field = white_field(21);

    let entry = fit_with(&field, 1.0);
    let variances = fitted_variances(&entry);

    assert!(
        variances.iter().all(|variance| variance.is_finite()),
        "{variances:?}"
    );
}

#[test]
fn build_table_clamps_the_fine_noise_share() {
    let (field, _, _) = mixed_field();
    let scenes = scenes_of(&field);
    let none = FitOptions::with_fine_noise(0.0);
    let full = FitOptions::with_fine_noise(1.0);
    let none_table = table_text(&scenes, NTSC, &none);
    let full_table = table_text(&scenes, NTSC, &full);

    for (share, expected) in [(-0.5, &none_table), (f64::NAN, &none_table), (1.5, &full_table)] {
        let options = FitOptions::with_fine_noise(share);

        let table = table_text(&scenes, NTSC, &options);

        assert_eq!(&table, expected, "share {share}");
    }

    assert_ne!(none_table, full_table);
}
