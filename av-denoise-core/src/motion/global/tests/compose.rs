#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuClient, GpuError};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::global::compose::run_compose_models;
use crate::motion::global::{AFFINE_WORDS, MODEL_WORDS, NO_PAIR, compose_gaps};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::tests::UNWRITTEN;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::testing::test_gpu_client;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::tests::fixtures::hashed_unit;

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

pub(super) fn check_no_pair_gaps_compose_to_identity(runner: ComposeRunner) {
    let pairs = window_pairs();
    let models = ring_words(&pairs);
    let predictions = compose(runner, &models, &[10, 10, 10, 10, 10], RADIUS);

    for (neighbour, prediction) in predictions.into_iter().enumerate() {
        let label = format!("neighbour {neighbour}");
        assert_affine_close(prediction, IDENTITY, &label);
    }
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

/// The neighbours the compose workgroup holds, past which nothing may be written.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WORKGROUP_NEIGHBOURS: u32 = 32;

/// Composes `case` on rust-gpu.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn compose_on_rust_gpu(case: &ComposeCase) -> Vec<f32> {
    let gpu = test_gpu_client();
    let out_len = (case.neighbours * AFFINE_WORDS) as usize;
    let out_words = vec![UNWRITTEN; out_len];
    let composed = rust_gpu_compose(&gpu, case, &out_words);

    composed.expect("the compose queues")
}

/// Composes `case` on rust-gpu into an output starting as `out_words`, and reads all of it back.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn rust_gpu_compose(gpu: &GpuClient, case: &ComposeCase, out_words: &[f32]) -> Result<Vec<f32>, GpuError> {
    let models = gpu.upload(case.models)?;
    let gaps = gpu.upload(case.gaps)?;
    let out = gpu.upload(out_words)?;

    run_compose_models(
        gpu,
        &models,
        &gaps,
        &out,
        case.neighbours,
        case.past_neighbours,
        case.max_steps,
    )?;

    gpu.read(&out)
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn composed_forward_matches_the_product_of_pair_models_on_rust_gpu() {
    check_composed_forward_matches_the_product_of_pair_models(compose_on_rust_gpu);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn composed_past_neighbour_is_the_inverse_product_on_rust_gpu() {
    check_composed_past_neighbour_is_the_inverse_product(compose_on_rust_gpu);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn no_pair_gaps_compose_to_identity_on_rust_gpu() {
    check_no_pair_gaps_compose_to_identity(compose_on_rust_gpu);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn invalid_models_compose_to_identity_on_rust_gpu() {
    check_invalid_models_compose_to_identity(compose_on_rust_gpu);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn an_off_centre_window_composes_its_past_neighbours_on_rust_gpu() {
    check_an_off_centre_window_composes_its_past_neighbours(compose_on_rust_gpu);
}

/// A ring with a hashed similarity in every slot, and slot 3 invalid.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn hashed_ring() -> Vec<f32> {
    let mut pairs = Vec::with_capacity(RING_DEPTH as usize);
    for slot in 0..RING_DEPTH {
        let roll = 6.0 * hashed_unit(slot, 1) as f64 - 3.0;
        let zoom = 0.95 + 0.15 * hashed_unit(slot, 2) as f64;
        let shift_x = 40.0 * hashed_unit(slot, 3) as f64 - 20.0;
        let shift_y = 40.0 * hashed_unit(slot, 4) as f64 - 20.0;
        let model = Similarity::new(roll, zoom, shift_x, shift_y);
        pairs.push((slot, model, slot != 3));
    }

    ring_words(&pairs)
}

/// `count` gap entries, each a hashed ring slot or, about one in five, [NO_PAIR].
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn hashed_gaps(count: u32, seed: u32) -> Vec<u32> {
    (0..count)
        .map(|entry| {
            let draw = hashed_unit(entry, seed);
            let slot = (draw * 1000.0) as u32 % RING_DEPTH;
            if draw < 0.32 { NO_PAIR } else { slot }
        })
        .collect()
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn compose_refuses_more_neighbours_than_its_workgroup() {
    let neighbours = WORKGROUP_NEIGHBOURS + 1;

    assert_compose_refused(neighbours, 1);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn compose_refuses_zero_steps() {
    assert_compose_refused(4, 0);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn compose_refuses_zero_neighbours() {
    assert_compose_refused(0, 1);
}

/// Panics unless a compose of `neighbours` neighbours over `max_steps` steps is refused.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn assert_compose_refused(neighbours: u32, max_steps: u32) {
    let gpu = test_gpu_client();
    let models = hashed_ring();
    let entries = (neighbours * max_steps).max(1);
    let gaps = hashed_gaps(entries, 7);
    let case = ComposeCase {
        models: &models,
        gaps: &gaps,
        neighbours,
        past_neighbours: 0,
        max_steps,
    };
    let out_len = (neighbours.max(1) * AFFINE_WORDS) as usize;
    let out_words = vec![UNWRITTEN; out_len];

    let composed = rust_gpu_compose(&gpu, &case, &out_words);

    assert!(
        matches!(composed, Err(GpuError::LaunchMismatch { .. })),
        "{neighbours} neighbours over {max_steps} steps should be refused"
    );
}
