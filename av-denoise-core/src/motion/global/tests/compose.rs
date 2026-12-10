use cubecl::prelude::*;

use crate::motion::global::{
    AFFINE_WORDS,
    MODEL_WORDS,
    ModelRing,
    NO_PAIR,
    compose_gaps,
    run_compose_models,
};
use crate::tune::gpu::read_f32;
use crate::tune::tests::fixtures::upload;
use crate::tune::tests::runtime::test_client;

pub(super) const RING_DEPTH: u32 = 8;
const RADIUS: usize = 2;
const NEIGHBOURS: usize = 2 * RADIUS;
const TOLERANCE: f64 = 1e-4;

/// A pair model as `a, b, tx, ty` in luma pixels.
#[derive(Debug, Clone, Copy)]
pub(super) struct Similarity {
    /// The zoom times the cosine of the roll.
    pub a: f64,
    /// The zoom times the sine of the roll.
    pub b: f64,
    /// The shift along x.
    pub tx: f64,
    /// The shift along y.
    pub ty: f64,
}

impl Similarity {
    pub(super) fn new(degrees: f64, zoom: f64, tx: f64, ty: f64) -> Self {
        let radians = degrees.to_radians();
        Self {
            a: zoom * radians.cos(),
            b: zoom * radians.sin(),
            tx,
            ty,
        }
    }
}

/// A 2x2 matrix and translation, `m00, m01, m10, m11, tx, ty`.
type Affine = [f64; 6];

const IDENTITY: Affine = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

fn as_affine(model: Similarity) -> Affine {
    [model.a, -model.b, model.b, model.a, model.tx, model.ty]
}

/// `outer` applied after `inner`.
fn then(inner: Affine, outer: Affine) -> Affine {
    let m00 = outer[0] * inner[0] + outer[1] * inner[2];
    let m01 = outer[0] * inner[1] + outer[1] * inner[3];
    let m10 = outer[2] * inner[0] + outer[3] * inner[2];
    let m11 = outer[2] * inner[1] + outer[3] * inner[3];
    let tx = outer[0] * inner[4] + outer[1] * inner[5] + outer[4];
    let ty = outer[2] * inner[4] + outer[3] * inner[5] + outer[5];

    [m00, m01, m10, m11, tx, ty]
}

fn inverse(affine: Affine) -> Affine {
    let det = affine[0] * affine[3] - affine[1] * affine[2];
    let m00 = affine[3] / det;
    let m01 = -affine[1] / det;
    let m10 = -affine[2] / det;
    let m11 = affine[0] / det;
    let tx = -(m00 * affine[4] + m01 * affine[5]);
    let ty = -(m10 * affine[4] + m11 * affine[5]);

    [m00, m01, m10, m11, tx, ty]
}

/// The words of a ring whose slot for each listed stream frame holds that pair model.
pub(super) fn ring_words(pairs: &[(u32, Similarity, bool)]) -> Vec<f32> {
    let mut words = vec![0.0f32; (RING_DEPTH * MODEL_WORDS) as usize];
    for &(frame, model, valid) in pairs {
        let base = ((frame % RING_DEPTH) * MODEL_WORDS) as usize;
        words[base] = model.a as f32;
        words[base + 1] = model.b as f32;
        words[base + 2] = model.tx as f32;
        words[base + 3] = model.ty as f32;
        words[base + 4] = if valid { 1.0 } else { 0.0 };
    }

    words
}

/// One compose launch the checks run, with every input as plain values.
pub(super) struct ComposeCase<'a> {
    /// The model ring's words.
    pub models: &'a [f32],
    /// The gap table, `max_steps` entries per neighbour.
    pub gaps: &'a [u32],
    /// The neighbours to compose.
    pub neighbours: u32,
    /// The neighbours behind the centre, first in the table.
    pub past_neighbours: u32,
    /// The gap entries of each neighbour.
    pub max_steps: u32,
}

/// Composes one case on a backend and reads back its [AFFINE_WORDS] words per neighbour.
pub(super) type ComposeRunner = fn(&ComposeCase) -> Vec<f32>;

/// Composes `case` on CubeCL.
fn compose_on_cubecl(case: &ComposeCase) -> Vec<f32> {
    let client = test_client();
    let handle = upload(&client, case.models);
    let ring = ModelRing {
        handle,
        depth: RING_DEPTH,
    };
    let gap_bytes = u32::as_bytes(case.gaps);
    let gaps = client.create_from_slice(gap_bytes);
    let out_len = (case.neighbours * AFFINE_WORDS) as usize;
    let out = client.empty(out_len * size_of::<f32>());

    run_compose_models(
        &client,
        &ring,
        &gaps,
        &out,
        case.neighbours,
        case.past_neighbours,
        case.max_steps,
    );

    read_f32(&client, &out, out_len).expect("composed predictions read back")
}

/// Composes every neighbour of the window `slot_frames` from `models`, centred on logical slot
/// `centre`, with at least [RADIUS] steps per neighbour.
fn compose(runner: ComposeRunner, models: &[f32], slot_frames: &[u32], centre: usize) -> Vec<Affine> {
    let max_steps = centre.max(RADIUS);
    let gaps = compose_gaps(slot_frames, centre, max_steps, RING_DEPTH);
    let case = ComposeCase {
        models,
        gaps: &gaps,
        neighbours: NEIGHBOURS as u32,
        past_neighbours: centre as u32,
        max_steps: max_steps as u32,
    };

    let words = runner(&case);
    let (predictions, _) = words.as_chunks::<{ AFFINE_WORDS as usize }>();
    predictions
        .iter()
        .map(|prediction| prediction.map(f64::from))
        .collect()
}

fn assert_affine_close(actual: Affine, expected: Affine, label: &str) {
    for word in 0..6 {
        let difference = (actual[word] - expected[word]).abs();
        assert!(
            difference < TOLERANCE,
            "{label}: word {word} is {}, expected {} (all {actual:?} vs {expected:?})",
            actual[word],
            expected[word],
        );
    }
}

pub(super) fn window_pairs() -> [(u32, Similarity, bool); 4] {
    [
        (9, Similarity::new(2.0, 1.02, 3.0, 1.5), true),
        (10, Similarity::new(-4.0, 0.98, -6.0, 2.0), true),
        (11, Similarity::new(3.0, 1.01, 5.0, -2.0), true),
        (12, Similarity::new(-1.5, 0.99, -3.0, 4.0), true),
    ]
}

pub(super) fn check_composed_forward_matches_the_product_of_pair_models(runner: ComposeRunner) {
    let pairs = window_pairs();
    let models = ring_words(&pairs);
    let predictions = compose(runner, &models, &[8, 9, 10, 11, 12], RADIUS);

    let one_step = as_affine(pairs[2].1);
    let second_step = as_affine(pairs[3].1);
    let two_steps = then(one_step, second_step);

    assert_affine_close(predictions[2], one_step, "+1");
    assert_affine_close(predictions[3], two_steps, "+2");
}

#[test]
fn composed_forward_matches_the_product_of_pair_models() {
    check_composed_forward_matches_the_product_of_pair_models(compose_on_cubecl);
}

pub(super) fn check_composed_past_neighbour_is_the_inverse_product(runner: ComposeRunner) {
    let pairs = window_pairs();
    let models = ring_words(&pairs);
    let predictions = compose(runner, &models, &[8, 9, 10, 11, 12], RADIUS);

    let older_pair = as_affine(pairs[0].1);
    let newer_pair = as_affine(pairs[1].1);
    let one_step = inverse(newer_pair);
    let older_to_centre = then(older_pair, newer_pair);
    let two_steps = inverse(older_to_centre);

    assert_affine_close(predictions[1], one_step, "-1");
    assert_affine_close(predictions[0], two_steps, "-2");
}

#[test]
fn composed_past_neighbour_is_the_inverse_product() {
    check_composed_past_neighbour_is_the_inverse_product(compose_on_cubecl);
}

pub(super) fn check_no_pair_gaps_compose_to_identity(runner: ComposeRunner) {
    let pairs = window_pairs();
    let models = ring_words(&pairs);
    let predictions = compose(runner, &models, &[10, 10, 10, 10, 10], RADIUS);

    for (neighbour, prediction) in predictions.into_iter().enumerate() {
        let label = format!("neighbour {neighbour}");
        assert_affine_close(prediction, IDENTITY, &label);
    }
}

#[test]
fn no_pair_gaps_compose_to_identity() {
    check_no_pair_gaps_compose_to_identity(compose_on_cubecl);
}

pub(super) fn check_invalid_models_compose_to_identity(runner: ComposeRunner) {
    let pairs = window_pairs().map(|(frame, model, _)| (frame, model, false));
    let models = ring_words(&pairs);
    let predictions = compose(runner, &models, &[8, 9, 10, 11, 12], RADIUS);

    for (neighbour, prediction) in predictions.into_iter().enumerate() {
        let label = format!("neighbour {neighbour}");
        assert_affine_close(prediction, IDENTITY, &label);
    }
}

#[test]
fn invalid_models_compose_to_identity() {
    check_invalid_models_compose_to_identity(compose_on_cubecl);
}

#[test]
fn compose_gaps_skips_duplicated_frames() {
    let gaps = compose_gaps(&[0, 0, 0, 1, 2], RADIUS, RADIUS, RING_DEPTH);

    let expected = vec![
        NO_PAIR, NO_PAIR, // -2
        NO_PAIR, NO_PAIR, // -1
        1, NO_PAIR, // +1
        1, 2, // +2
    ];
    assert_eq!(gaps, expected);
}

#[test]
fn compose_gaps_lists_past_gaps_from_the_centre_outward() {
    let gaps = compose_gaps(&[13, 14, 15, 16, 16], RADIUS, RADIUS, RING_DEPTH);

    let ends_at_14 = 14 % RING_DEPTH;
    let ends_at_15 = 15 % RING_DEPTH;
    let ends_at_16 = 16 % RING_DEPTH;
    let expected = vec![
        ends_at_15, ends_at_14, // -2
        ends_at_15, NO_PAIR, // -1
        ends_at_16, NO_PAIR, // +1
        ends_at_16, NO_PAIR, // +2
    ];
    assert_eq!(gaps, expected);
}

#[test]
fn compose_gaps_walks_an_off_centre_window() {
    let gaps = compose_gaps(&[8, 9, 10, 11, 12], 0, 4, RING_DEPTH);

    let ends_at_9 = 9 % RING_DEPTH;
    let ends_at_10 = 10 % RING_DEPTH;
    let ends_at_11 = 11 % RING_DEPTH;
    let ends_at_12 = 12 % RING_DEPTH;
    let expected = vec![
        ends_at_9, NO_PAIR, NO_PAIR, NO_PAIR, // +1
        ends_at_9, ends_at_10, NO_PAIR, NO_PAIR, // +2
        ends_at_9, ends_at_10, ends_at_11, NO_PAIR, // +3
        ends_at_9, ends_at_10, ends_at_11, ends_at_12, // +4
    ];
    assert_eq!(gaps, expected);
}

pub(super) fn check_an_off_centre_window_composes_its_past_neighbours(runner: ComposeRunner) {
    let pairs = window_pairs();
    let models = ring_words(&pairs);
    let predictions = compose(runner, &models, &[8, 9, 10, 11, 12], 3);
    let three_back = predictions[0];
    let one_ahead = predictions[3];

    let first_pair = as_affine(pairs[0].1);
    let second_pair = as_affine(pairs[1].1);
    let third_pair = as_affine(pairs[2].1);
    let first_two = then(first_pair, second_pair);
    let older_to_centre = then(first_two, third_pair);
    let three_back_expected = inverse(older_to_centre);
    let one_ahead_expected = as_affine(pairs[3].1);

    assert_affine_close(three_back, three_back_expected, "-3");
    assert_affine_close(one_ahead, one_ahead_expected, "+1");
}

#[test]
fn an_off_centre_window_composes_its_past_neighbours() {
    check_an_off_centre_window_composes_its_past_neighbours(compose_on_cubecl);
}
