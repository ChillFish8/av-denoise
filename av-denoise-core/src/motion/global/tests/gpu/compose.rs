use cubecl::prelude::*;

use crate::gpu::parity::{FieldBound, assert_fma_field_parity, assert_same_bits, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::global::tests::compose::{
    ComposeCase,
    RING_DEPTH,
    Similarity,
    check_an_off_centre_window_composes_its_past_neighbours,
    check_composed_forward_matches_the_product_of_pair_models,
    check_composed_past_neighbour_is_the_inverse_product,
    check_invalid_models_compose_to_identity,
    check_no_pair_gaps_compose_to_identity,
    ring_words,
};
use crate::motion::global::{AFFINE_WORDS, ModelRing, NO_PAIR};
use crate::motion::gpu::compose::run_compose_models;
use crate::motion::run_compose_models as cubecl_compose_models;
use crate::motion::tests::gpu::UNWRITTEN;
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::{hashed_unit, upload};

/// The most neighbours a production window composes.
const MAX_NEIGHBOURS: u32 = 16;

/// The neighbours the compose workgroup holds, past which nothing may be written.
const WORKGROUP_NEIGHBOURS: u32 = 32;

/// How far a composed matrix word may drift from CubeCL.
///
/// The largest drift seen is 2.1e-7 of the expected value.
const MATRIX_BOUND: FieldBound = FieldBound::with_floor(1.0e-6, 1.0e-7);

/// How far a composed translation may drift from CubeCL, in pixels.
///
/// The largest drift seen is 1.1e-6 of the expected value.
const TRANSLATION_BOUND: FieldBound = FieldBound::with_floor(4.0e-6, 1.0e-5);

/// How far each output word may drift from CubeCL, `m00, m01, m10, m11, tx, ty`.
const COMPOSE_BOUNDS: [FieldBound; 6] = [
    MATRIX_BOUND,
    MATRIX_BOUND,
    MATRIX_BOUND,
    MATRIX_BOUND,
    TRANSLATION_BOUND,
    TRANSLATION_BOUND,
];

/// Composes `case` on rust-gpu.
fn compose_on_rust_gpu(case: &ComposeCase) -> Vec<f32> {
    let gpu = test_gpu_client();
    let out_len = (case.neighbours * AFFINE_WORDS) as usize;
    let out_words = vec![UNWRITTEN; out_len];
    let composed = rust_gpu_compose(&gpu, case, &out_words);

    composed.expect("the compose queues")
}

/// Composes `case` on rust-gpu into an output starting as `out_words`, and reads all of it back.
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

/// Composes `case` on CubeCL and reads back [AFFINE_WORDS] words per neighbour.
fn cubecl_compose(client: &Client, case: &ComposeCase) -> Vec<f32> {
    let handle = upload(client, case.models);
    let ring = ModelRing {
        handle,
        depth: RING_DEPTH,
    };
    let gap_bytes = u32::as_bytes(case.gaps);
    let gaps = client.create_from_slice(gap_bytes);
    let out_len = (case.neighbours * AFFINE_WORDS) as usize;
    let out_words = vec![UNWRITTEN; out_len];
    let out = upload(client, &out_words);

    cubecl_compose_models(
        client,
        &ring,
        &gaps,
        &out,
        case.neighbours,
        case.past_neighbours,
        case.max_steps,
    );

    read_cubecl(client, out)
}

#[test]
fn composed_forward_matches_the_product_of_pair_models_on_rust_gpu() {
    check_composed_forward_matches_the_product_of_pair_models(compose_on_rust_gpu);
}

#[test]
fn composed_past_neighbour_is_the_inverse_product_on_rust_gpu() {
    check_composed_past_neighbour_is_the_inverse_product(compose_on_rust_gpu);
}

#[test]
fn no_pair_gaps_compose_to_identity_on_rust_gpu() {
    check_no_pair_gaps_compose_to_identity(compose_on_rust_gpu);
}

#[test]
fn invalid_models_compose_to_identity_on_rust_gpu() {
    check_invalid_models_compose_to_identity(compose_on_rust_gpu);
}

#[test]
fn an_off_centre_window_composes_its_past_neighbours_on_rust_gpu() {
    check_an_off_centre_window_composes_its_past_neighbours(compose_on_rust_gpu);
}

/// A ring with a hashed similarity in every slot, and slot 3 invalid.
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
fn hashed_gaps(count: u32, seed: u32) -> Vec<u32> {
    (0..count)
        .map(|entry| {
            let draw = hashed_unit(entry, seed);
            let slot = (draw * 1000.0) as u32 % RING_DEPTH;
            if draw < 0.32 { NO_PAIR } else { slot }
        })
        .collect()
}

#[test]
fn compose_matches_cubecl_for_every_neighbour_count() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let models = hashed_ring();

    for neighbours in 1..=MAX_NEIGHBOURS {
        // An odd count splits both ways, so a lone neighbour runs both future and past.
        let mut past_counts = vec![neighbours / 2, neighbours.div_ceil(2)];
        past_counts.dedup();

        for past_neighbours in past_counts {
            for max_steps in [1, 2, MAX_NEIGHBOURS] {
                let entries = neighbours * max_steps;
                let gaps = hashed_gaps(entries, neighbours * 31 + max_steps);
                let case = ComposeCase {
                    models: &models,
                    gaps: &gaps,
                    neighbours,
                    past_neighbours,
                    max_steps,
                };
                let label = format!("{neighbours} neighbours, {past_neighbours} past, {max_steps} steps");
                let written = (neighbours * AFFINE_WORDS) as usize;
                let out_len = (WORKGROUP_NEIGHBOURS * AFFINE_WORDS) as usize + 1;
                let out_words = vec![UNWRITTEN; out_len];

                let expected = cubecl_compose(&cubecl, &case);
                let composed = rust_gpu_compose(&gpu, &case, &out_words);
                let got = composed.expect("the compose queues");

                let api = gpu.api();
                let composed_words = &got[..written];
                assert_fma_field_parity(api, &label, &expected, composed_words, &COMPOSE_BOUNDS);

                let tail_label = format!("{label}, past the neighbours");
                assert_same_bits(&tail_label, &out_words[written..], &got[written..]);
            }
        }
    }
}

#[test]
fn compose_refuses_more_neighbours_than_its_workgroup() {
    let neighbours = WORKGROUP_NEIGHBOURS + 1;

    assert_compose_refused(neighbours, 1);
}

#[test]
fn compose_refuses_zero_steps() {
    assert_compose_refused(4, 0);
}

#[test]
fn compose_refuses_zero_neighbours() {
    assert_compose_refused(0, 1);
}

/// Panics unless a compose of `neighbours` neighbours over `max_steps` steps is refused.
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
