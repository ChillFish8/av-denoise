use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::MotionCtx;
use crate::motion::global::fit::{FitField, FitScratch, run_model_fit, run_model_fit_multi};
use crate::motion::global::tests::fit_checks::{
    DETAILED,
    FIT_SLOT,
    FLAT_DARK,
    FitCase,
    Fitted,
    HEIGHT,
    PRIOR_SLOT,
    RING_DEPTH,
    Similarity,
    WIDTH,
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
    fit_grid,
    pair_words,
    random_field,
    ring_words,
    stats_words,
};
use crate::motion::tests::gpu_align;
use crate::testing::test_gpu_client;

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

/// Fits `case` on rust-gpu over `ctx`'s grid and reads back the model ring.
fn rust_gpu_fit_models(gpu: &GpuClient, ctx: &MotionCtx, case: &FitCase) -> Result<Vec<f32>, GpuError> {
    let inputs = GpuFitInputs::upload(gpu, ctx, case)?;
    let scratch = FitScratch::new(gpu, ctx.blocks_x, ctx.blocks_y)?;
    let field = FitField {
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

    gpu.read(&inputs.models)
}

/// Fits `case` on rust-gpu.
fn fit_on_rust_gpu(case: &FitCase) -> Fitted {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let ctx = fit_grid(case.width, case.height, align);
    let models = rust_gpu_fit_models(&gpu, &ctx, case);
    let models = models.expect("the fit queues");

    Fitted::from_ring(&models)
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
    let scratch = FitScratch::new(&gpu, ctx.blocks_x + 1, ctx.blocks_y).expect("the scratch allocates");
    let fit_field = FitField {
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
    let scratch = FitScratch::new(&gpu, ctx.blocks_x, ctx.blocks_y).expect("the scratch allocates");
    let fit_field = FitField {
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

#[test]
fn fused_fit_chain_matches_multi_dispatch_chain_with_and_without_prior() {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let ctx = fit_grid(WIDTH, HEIGHT, align);
    let camera = Similarity::about_centre(1.5, 1.02, 5.5, -3.25);
    let field = camera_field(&ctx, camera);
    let other = random_field(&ctx, 11);
    let stats = vec![DETAILED; block_count(&ctx)];

    for prior in [None, Some(camera)] {
        let case = FitCase {
            width: WIDTH,
            height: HEIGHT,
            field: &field,
            other: &other,
            stats: &stats,
            prior,
        };
        let fused_models = rust_gpu_fit_models(&gpu, &ctx, &case).expect("the fused fit queues");
        let multi_inputs = GpuFitInputs::upload(&gpu, &ctx, &case).expect("the multi inputs upload");
        let multi_scratch = FitScratch::new(&gpu, ctx.blocks_x, ctx.blocks_y).expect("the scratch allocates");
        let multi_field = FitField {
            field: &multi_inputs.pairs,
            sad: &multi_inputs.sad,
        };
        let prior_slot = prior.map(|_| PRIOR_SLOT);

        let queued = run_model_fit_multi(
            &gpu,
            &ctx,
            WIDTH,
            HEIGHT,
            multi_field,
            &multi_scratch,
            prior_slot,
            &multi_inputs.models,
            FIT_SLOT,
        );
        queued.expect("the multi-dispatch fit queues");

        let multi_models: Vec<f32> = gpu.read(&multi_inputs.models).expect("the multi models read");
        let fused = Fitted::from_ring(&fused_models);
        let multi = Fitted::from_ring(&multi_models);

        assert_eq!(
            fused.valid, 1.0,
            "fused fit should be accepted for prior={prior:?}"
        );
        assert_eq!(fused.valid, multi.valid, "validity mismatch for prior={prior:?}");
        assert!(
            (fused.a - multi.a).abs() < 1.0e-5,
            "a mismatch: fused={} multi={}",
            fused.a,
            multi.a
        );
        assert!(
            (fused.b - multi.b).abs() < 1.0e-5,
            "b mismatch: fused={} multi={}",
            fused.b,
            multi.b
        );
        assert!(
            (fused.tx - multi.tx).abs() < 1.0e-4,
            "tx mismatch: fused={} multi={}",
            fused.tx,
            multi.tx
        );
        assert!(
            (fused.ty - multi.ty).abs() < 1.0e-4,
            "ty mismatch: fused={} multi={}",
            fused.ty,
            multi.ty
        );
    }
}
