use cubecl::prelude::*;

use crate::gpu::parity::{
    FieldBound,
    assert_bits_eq,
    assert_fma_field_parity,
    assert_sum_parity,
    cubecl_client,
    read_cubecl,
    read_cubecl_u32,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::MotionCtx;
use crate::motion::global::tests::fit::{
    BlockStats,
    DETAILED,
    FIT_SLOT,
    FLAT_DARK,
    FitCase,
    Fitted,
    PRIOR_SLOT,
    RING_DEPTH,
    Similarity,
    block_count,
    block_matched_pair,
    camera_field,
    check_a_block_matched_roll_and_shift_follows_the_field_sign,
    check_a_moving_layer_under_a_still_top_falls_back_to_identity,
    check_a_moving_strip_down_one_side_falls_back_to_identity,
    check_a_moving_subject_on_a_still_camera_falls_back_to_identity,
    check_a_nonsense_field_falls_back_to_identity,
    check_a_pillarboxed_pan_is_recovered,
    check_a_stale_prior_does_not_bias_the_fit,
    check_a_static_border_band_does_not_anchor_the_fit,
    check_a_uniform_zero_field_fits_identity,
    check_a_valid_prior_holds_the_fit_on_the_camera,
    check_accepts_a_roll_inside_15_degrees,
    check_fails_plausibility_beyond_15_degrees,
    check_fails_plausibility_beyond_15_percent_zoom,
    check_fails_plausibility_beyond_400_px_at_a_corner,
    check_only_dark_flat_bands_are_bars,
    check_recovers_a_known_roll_zoom_and_shift,
    check_rejects_an_independently_moving_block_group,
    check_still_dark_bands_with_detail_are_not_bars,
    check_the_fit_is_bit_identical_across_runs,
    check_weights_survive_high_grain,
    field_with_independent_group,
    field_with_still_bands,
    fit_grid,
    pair_words,
    pillarboxed_field,
    random_field,
    ring_words,
    stats_words,
};
use crate::motion::global::{
    FIT_INLIER_CAP,
    FitField,
    FitScratch,
    MODEL_WORDS,
    ModelRing,
    run_model_fit as cubecl_model_fit,
};
use crate::motion::gpu::fit::{GpuFitField, GpuFitScratch, run_model_fit};
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, gpu_align, shared_align};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::{hashed_unit, upload};

/// The state words a fit writes.
///
/// The last state word is padding no stage writes.
const WRITTEN_STATE_WORDS: u32 = 7;

/// The state word holding the residual scale limit, which the gate sets on adopting its prior.
const STATE_SCALE_LIMIT: usize = 6;

/// The model word that is 1 for an accepted model.
const MODEL_VALID: u32 = 4;

/// How far a fitted rotation term `b` may drift from CubeCL.
///
/// It sits near zero, where the largest drift seen is 6.0e-8.
const ROTATION_BOUND: FieldBound = FieldBound::with_floor(1.0e-6, 2.5e-7);

/// How far the reference's translation may drift from CubeCL, in pixels.
///
/// The largest drift seen is 1.9e-6.
const REFERENCE_SHIFT_BOUND: FieldBound = FieldBound::with_floor(1.0e-6, 8.0e-6);

/// How far an accepted model's translation may drift from CubeCL, in pixels.
///
/// The largest drift seen is 6.6e-6 of the expected value.
const MODEL_SHIFT_BOUND: FieldBound = FieldBound::with_floor(3.0e-5, 1.0e-5);

/// How far the model score lane may drift from CubeCL.
///
/// The largest drift seen is 5.4e-7 of the expected value.
const SCORE_BOUND: FieldBound = FieldBound::with_floor(2.0e-6, 1.0e-6);

/// How far each state word may drift from CubeCL, the SAD scale, the reference's `valid`, `a`,
/// `b`, `tx` and `ty`, then the scale limit.
const STATE_BOUNDS: [FieldBound; 7] = [
    FieldBound::EXACT,
    FieldBound::EXACT,
    FieldBound::EXACT,
    ROTATION_BOUND,
    REFERENCE_SHIFT_BOUND,
    REFERENCE_SHIFT_BOUND,
    FieldBound::EXACT,
];

/// How far each score lane may drift from CubeCL, the model score, the still score and the
/// weight, then the unused lanes.
const PARTIAL_BOUNDS: [FieldBound; 8] = [
    SCORE_BOUND,
    FieldBound::EXACT,
    FieldBound::EXACT,
    FieldBound::EXACT,
    FieldBound::EXACT,
    FieldBound::EXACT,
    FieldBound::EXACT,
    FieldBound::EXACT,
];

/// How far each model word may drift from CubeCL, `a`, `b`, `tx`, `ty`, then `valid`.
const MODEL_BOUNDS: [FieldBound; 5] = [
    FieldBound::EXACT,
    ROTATION_BOUND,
    MODEL_SHIFT_BOUND,
    MODEL_SHIFT_BOUND,
    FieldBound::EXACT,
];

/// The bar bounds and running state a fit leaves, with the model ring it writes.
struct FitTrace {
    /// The four bar bounds.
    bands: Vec<u32>,
    /// Each block's base weight.
    weights: Vec<f32>,
    /// The fit's running state.
    state: Vec<f32>,
    /// The score stage's lane totals per sums workgroup.
    partials: Vec<f32>,
    /// The model ring after the fit.
    models: Vec<f32>,
}

/// The device buffers of one rust-gpu fit, uploaded from a case.
struct GpuFitInputs {
    /// The pair slot holding both directions.
    pairs: GpuBuffer,
    /// The SAD statistics in the producer's layout.
    sad: GpuBuffer,
    /// The model ring.
    models: GpuBuffer,
}

impl GpuFitInputs {
    fn upload(gpu: &GpuClient, ctx: &MotionCtx, case: &FitCase) -> Result<Self, GpuError> {
        let pair_values = pair_words(ctx, case.field, case.other);
        let sad_values = stats_words(ctx, case.stats);
        let ring_values = ring_words(case.prior);

        Ok(Self {
            pairs: gpu.upload(&pair_values)?,
            sad: gpu.upload(&sad_values)?,
            models: gpu.upload(&ring_values)?,
        })
    }
}

/// Fits `case` on rust-gpu over `ctx`'s grid and reads back everything the fit leaves.
fn rust_gpu_fit(gpu: &GpuClient, ctx: &MotionCtx, case: &FitCase) -> Result<FitTrace, GpuError> {
    let inputs = GpuFitInputs::upload(gpu, ctx, case)?;
    let scratch = GpuFitScratch::new(gpu, ctx.blocks_x, ctx.blocks_y)?;
    let field = GpuFitField {
        field: &inputs.pairs,
        sad: &inputs.sad,
    };
    let prior = case.prior.map(|_| PRIOR_SLOT);

    run_model_fit(
        gpu,
        ctx,
        case.width,
        case.height,
        field,
        &scratch,
        prior,
        &inputs.models,
        FIT_SLOT,
    )?;

    Ok(FitTrace {
        bands: gpu.read(&scratch.bands)?,
        weights: gpu.read(&scratch.weights)?,
        state: gpu.read(&scratch.state)?,
        partials: gpu.read(&scratch.partials)?,
        models: gpu.read(&inputs.models)?,
    })
}

/// Fits `case` on CubeCL over `ctx`'s grid and reads back everything the fit leaves.
fn cubecl_fit(client: &Client, ctx: &MotionCtx, case: &FitCase) -> FitTrace {
    let pair_values = pair_words(ctx, case.field, case.other);
    let pair_bytes = i32::as_bytes(&pair_values);
    let pairs = client.create_from_slice(pair_bytes);
    let sad_values = stats_words(ctx, case.stats);
    let sad = upload(client, &sad_values);
    let ring_values = ring_words(case.prior);
    let handle = upload(client, &ring_values);
    let ring = ModelRing {
        handle,
        depth: RING_DEPTH,
    };
    let blocks = ctx.blocks_x * ctx.blocks_y;
    let scratch = FitScratch::new(client, blocks);
    let prior = case.prior.map(|_| PRIOR_SLOT);
    let field = FitField {
        field: &pairs,
        sad: &sad,
    };

    cubecl_model_fit(
        client,
        ctx,
        case.width,
        case.height,
        field,
        &scratch,
        prior,
        &ring,
        FIT_SLOT,
    );

    let bands_handle = scratch.bands().clone();
    let weights_handle = scratch.weights().clone();
    let state_handle = scratch.state().clone();
    let partials_handle = scratch.partials().clone();
    let models_handle = ring.handle().clone();

    FitTrace {
        bands: read_cubecl_u32(client, &bands_handle),
        weights: read_cubecl(client, weights_handle),
        state: read_cubecl(client, state_handle),
        partials: read_cubecl(client, partials_handle),
        models: read_cubecl(client, models_handle),
    }
}

/// Fits `case` on rust-gpu.
fn fit_on_rust_gpu(case: &FitCase) -> Fitted {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let ctx = fit_grid(case.width, case.height, align);
    let trace = rust_gpu_fit(&gpu, &ctx, case);
    let trace = trace.expect("the fit queues");

    Fitted::from_ring(&trace.models)
}

#[test]
fn recovers_a_known_roll_zoom_and_shift_on_rust_gpu() {
    check_recovers_a_known_roll_zoom_and_shift(fit_on_rust_gpu);
}

#[test]
fn rejects_an_independently_moving_block_group_on_rust_gpu() {
    check_rejects_an_independently_moving_block_group(fit_on_rust_gpu);
}

#[test]
fn a_uniform_zero_field_fits_identity_on_rust_gpu() {
    check_a_uniform_zero_field_fits_identity(fit_on_rust_gpu);
}

#[test]
fn a_nonsense_field_falls_back_to_identity_on_rust_gpu() {
    check_a_nonsense_field_falls_back_to_identity(fit_on_rust_gpu);
}

#[test]
fn a_static_border_band_does_not_anchor_the_fit_on_rust_gpu() {
    check_a_static_border_band_does_not_anchor_the_fit(fit_on_rust_gpu);
}

#[test]
fn accepts_a_roll_inside_15_degrees_on_rust_gpu() {
    check_accepts_a_roll_inside_15_degrees(fit_on_rust_gpu);
}

#[test]
fn fails_plausibility_beyond_15_degrees_on_rust_gpu() {
    check_fails_plausibility_beyond_15_degrees(fit_on_rust_gpu);
}

#[test]
fn a_moving_subject_on_a_still_camera_falls_back_to_identity_on_rust_gpu() {
    check_a_moving_subject_on_a_still_camera_falls_back_to_identity(fit_on_rust_gpu);
}

#[test]
fn a_moving_layer_under_a_still_top_falls_back_to_identity_on_rust_gpu() {
    check_a_moving_layer_under_a_still_top_falls_back_to_identity(fit_on_rust_gpu);
}

#[test]
fn a_moving_strip_down_one_side_falls_back_to_identity_on_rust_gpu() {
    check_a_moving_strip_down_one_side_falls_back_to_identity(fit_on_rust_gpu);
}

#[test]
fn a_pillarboxed_pan_is_recovered_on_rust_gpu() {
    check_a_pillarboxed_pan_is_recovered(fit_on_rust_gpu);
}

#[test]
fn still_dark_bands_with_detail_are_not_bars_on_rust_gpu() {
    check_still_dark_bands_with_detail_are_not_bars(fit_on_rust_gpu);
}

#[test]
fn only_dark_flat_bands_are_bars_on_rust_gpu() {
    check_only_dark_flat_bands_are_bars(fit_on_rust_gpu);
}

#[test]
fn fails_plausibility_beyond_15_percent_zoom_on_rust_gpu() {
    check_fails_plausibility_beyond_15_percent_zoom(fit_on_rust_gpu);
}

#[test]
fn fails_plausibility_beyond_400_px_at_a_corner_on_rust_gpu() {
    check_fails_plausibility_beyond_400_px_at_a_corner(fit_on_rust_gpu);
}

#[test]
fn weights_survive_high_grain_on_rust_gpu() {
    check_weights_survive_high_grain(fit_on_rust_gpu);
}

#[test]
fn a_stale_prior_does_not_bias_the_fit_on_rust_gpu() {
    check_a_stale_prior_does_not_bias_the_fit(fit_on_rust_gpu);
}

#[test]
fn a_valid_prior_holds_the_fit_on_the_camera_on_rust_gpu() {
    check_a_valid_prior_holds_the_fit_on_the_camera(fit_on_rust_gpu);
}

#[test]
fn the_fit_is_bit_identical_across_runs_on_rust_gpu() {
    check_the_fit_is_bit_identical_across_runs(fit_on_rust_gpu);
}

#[test]
fn a_block_matched_roll_and_shift_follows_the_field_sign() {
    let pair = block_matched_pair();

    check_a_block_matched_roll_and_shift_follows_the_field_sign(fit_on_rust_gpu, &pair);
}

/// A camera at the centre of a `width` by `height` frame, rolled, zoomed and shifted.
fn parity_camera(width: u32, height: u32, degrees: f64, zoom: f64, shift_x: f64, shift_y: f64) -> Similarity {
    let radians = degrees.to_radians();
    let a = zoom * radians.cos();
    let b = zoom * radians.sin();
    let centre_x = width as f64 / 2.0;
    let centre_y = height as f64 / 2.0;
    let mapped_x = a * centre_x - b * centre_y;
    let mapped_y = b * centre_x + a * centre_y;
    let tx = centre_x - mapped_x + shift_x;
    let ty = centre_y - mapped_y + shift_y;

    Similarity { a, b, tx, ty }
}

/// Hashed stats around [FLAT_DARK] and [DETAILED], so every block weighs differently.
fn hashed_stats(ctx: &MotionCtx, seed: u32) -> Vec<BlockStats> {
    let blocks = block_count(ctx) as u32;
    (0..blocks)
        .map(|block| {
            let draw = hashed_unit(block, seed);
            let base = if draw < 0.5 { FLAT_DARK } else { DETAILED };
            let jitter = hashed_unit(block, seed + 1);
            BlockStats {
                best: base.best * (0.5 + jitter),
                mean: base.mean * (0.6 + jitter),
                luma: base.luma,
            }
        })
        .collect()
}

/// One field shape the parity test fits at every size.
#[derive(Debug, Clone, Copy)]
enum ParityField {
    /// A rolled camera with a group of blocks moving on their own.
    IndependentGroup,
    /// A panning camera between still letterbox bars.
    Letterboxed,
    /// A panning camera between still pillarbox bars.
    Pillarboxed,
    /// Random vectors that fit no camera.
    Nonsense,
}

impl ParityField {
    const ALL: [ParityField; 4] = [
        ParityField::IndependentGroup,
        ParityField::Letterboxed,
        ParityField::Pillarboxed,
        ParityField::Nonsense,
    ];

    fn vectors(self, ctx: &MotionCtx, camera: Similarity) -> Vec<[i32; 2]> {
        match self {
            ParityField::IndependentGroup => field_with_independent_group(ctx, camera),
            ParityField::Letterboxed => {
                let band_rows = (ctx.blocks_y / 6).max(1);
                field_with_still_bands(ctx, camera, band_rows)
            },
            ParityField::Pillarboxed => pillarboxed_field(ctx, camera),
            ParityField::Nonsense => random_field(ctx, 17),
        }
    }

    /// The block stats of this shape, flat and dark for the barred fields so their bars count.
    fn stats(self, ctx: &MotionCtx) -> Vec<BlockStats> {
        let blocks = block_count(ctx);
        match self {
            ParityField::Letterboxed | ParityField::Pillarboxed => vec![FLAT_DARK; blocks],
            ParityField::IndependentGroup | ParityField::Nonsense => hashed_stats(ctx, 7),
        }
    }
}

/// Compares the bands, weights, state, partials and models of two fits of one case.
///
/// The exact words, the reference's `valid`, the gate's scale limit and each model's `valid`,
/// also hold every case to the same accept and adopt decisions.
fn assert_trace_parity(gpu: &GpuClient, label: &str, expected: &FitTrace, got: &FitTrace) {
    let api = gpu.api();
    let bands_label = format!("{label} bands");
    let weights_label = format!("{label} weights");
    let state_label = format!("{label} state");
    let partials_label = format!("{label} partials");
    let models_label = format!("{label} models");

    assert_bits_eq(&bands_label, &expected.bands, &got.bands);
    assert_sum_parity(api, &weights_label, &expected.weights, &got.weights);

    let written = WRITTEN_STATE_WORDS as usize;
    let expected_state = &expected.state[..written];
    let got_state = &got.state[..written];
    assert_fma_field_parity(api, &state_label, expected_state, got_state, &STATE_BOUNDS);
    assert_fma_field_parity(
        api,
        &partials_label,
        &expected.partials,
        &got.partials,
        &PARTIAL_BOUNDS,
    );
    assert_fma_field_parity(api, &models_label, &expected.models, &got.models, &MODEL_BOUNDS);
}

/// What the parity cases reach, so the comparison covers the fit's real paths.
#[derive(Default)]
struct ParityCoverage {
    /// A case found a bar.
    found_bars: bool,
    /// A case adopted its prior at the gate.
    adopted_prior: bool,
    /// A case accepted a model.
    accepted_model: bool,
}

impl ParityCoverage {
    fn record(&mut self, ctx: &MotionCtx, trace: &FitTrace) {
        let no_bars = [0, ctx.blocks_y, 0, ctx.blocks_x];
        let scale_limit = trace.state[STATE_SCALE_LIMIT];
        let valid_word = (FIT_SLOT * MODEL_WORDS + MODEL_VALID) as usize;

        self.found_bars |= trace.bands != no_bars;
        self.adopted_prior |= scale_limit == FIT_INLIER_CAP;
        self.accepted_model |= trace.models[valid_word] == 1.0;
    }
}

/// One prior the parity cases start from.
struct ParityPrior {
    /// The prior's name in failure labels.
    name: &'static str,
    /// The prior model, if any.
    model: Option<Similarity>,
}

#[test]
fn fit_matches_cubecl_at_every_parity_size() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);
    let mut coverage = ParityCoverage::default();

    for (width, height) in MOTION_PARITY_SIZES {
        let ctx = fit_grid(width, height, align);
        let camera = parity_camera(width, height, 1.2, 1.01, 4.0, -3.0);
        let near_prior = parity_camera(width, height, 1.1, 1.01, 3.5, -3.0);
        let stale_prior = parity_camera(width, height, 4.0, 1.0, 30.0, 0.0);
        let priors = [
            ParityPrior {
                name: "none",
                model: None,
            },
            ParityPrior {
                name: "near",
                model: Some(near_prior),
            },
            ParityPrior {
                name: "stale",
                model: Some(stale_prior),
            },
        ];
        let other = random_field(&ctx, 41);

        for shape in ParityField::ALL {
            let field = shape.vectors(&ctx, camera);
            let stats = shape.stats(&ctx);

            for prior in &priors {
                let case = FitCase {
                    width,
                    height,
                    field: &field,
                    other: &other,
                    stats: &stats,
                    prior: prior.model,
                };
                let label = format!("{width}x{height} {shape:?} prior {}", prior.name);

                let expected = cubecl_fit(&cubecl, &ctx, &case);
                let traced = rust_gpu_fit(&gpu, &ctx, &case);
                let got = traced.expect("the fit queues");

                coverage.record(&ctx, &expected);
                assert_trace_parity(&gpu, &label, &expected, &got);
            }
        }
    }

    assert!(coverage.found_bars, "a parity case should find a bar");
    assert!(coverage.adopted_prior, "a parity case should adopt its prior");
    assert!(coverage.accepted_model, "a parity case should accept a model");
}

#[test]
fn the_fit_refuses_a_scratch_for_another_grid() {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let ctx = fit_grid(96, 64, align);
    let camera = Similarity::about_centre(0.0, 1.0, 2.0, 1.0);
    let field = camera_field(&ctx, camera);
    let other = random_field(&ctx, 3);
    let stats = vec![FLAT_DARK; block_count(&ctx)];
    let case = FitCase {
        width: 96,
        height: 64,
        field: &field,
        other: &other,
        stats: &stats,
        prior: None,
    };
    let inputs = GpuFitInputs::upload(&gpu, &ctx, &case).expect("the inputs upload");
    let scratch = GpuFitScratch::new(&gpu, ctx.blocks_x + 1, ctx.blocks_y).expect("the scratch allocates");
    let fit_field = GpuFitField {
        field: &inputs.pairs,
        sad: &inputs.sad,
    };

    let queued = run_model_fit(
        &gpu,
        &ctx,
        96,
        64,
        fit_field,
        &scratch,
        None,
        &inputs.models,
        FIT_SLOT,
    );

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "a scratch for another grid should be refused"
    );
}

#[test]
fn the_fit_refuses_a_slot_past_the_ring() {
    let queued = fit_with_slots(None, RING_DEPTH);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "a slot past the ring should be refused"
    );
}

#[test]
fn the_fit_refuses_a_prior_slot_past_the_ring() {
    let queued = fit_with_slots(Some(RING_DEPTH), FIT_SLOT);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "a prior slot past the ring should be refused"
    );
}

/// Queues a small fit from ring slot `prior` into ring slot `slot`.
fn fit_with_slots(prior: Option<u32>, slot: u32) -> Result<(), GpuError> {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let ctx = fit_grid(96, 64, align);
    let field = random_field(&ctx, 3);
    let stats = vec![FLAT_DARK; block_count(&ctx)];
    let case = FitCase {
        width: 96,
        height: 64,
        field: &field,
        other: &field,
        stats: &stats,
        prior: None,
    };
    let inputs = GpuFitInputs::upload(&gpu, &ctx, &case).expect("the inputs upload");
    let scratch = GpuFitScratch::new(&gpu, ctx.blocks_x, ctx.blocks_y).expect("the scratch allocates");
    let fit_field = GpuFitField {
        field: &inputs.pairs,
        sad: &inputs.sad,
    };

    run_model_fit(
        &gpu,
        &ctx,
        96,
        64,
        fit_field,
        &scratch,
        prior,
        &inputs.models,
        slot,
    )
}
