use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{
    BAND_BOTTOM,
    BAND_LEFT,
    BAND_RIGHT,
    BAND_TOP,
    CONTRAST_HALF_WEIGHT,
    FIT_THREADS,
    Similarity,
    block_contrast,
};
use crate::helpers::{ffma, fmax, fmin, fsqrt, read_unchecked, sync_cube, unroll, write_unchecked};
use crate::motion::MODEL_WORDS;
use crate::sized::sized_entries;

/// The weighted sums each fit workgroup reduces.
pub(super) const FIT_LANES: u32 = 8;

/// The words of the reduction scratch, one per lane and thread.
const SCRATCH_WORDS: usize = (FIT_LANES * FIT_THREADS) as usize;

const _: () = assert!(1 << 8 == FIT_THREADS, "the reduction halves 256 sums in 8 rounds");
const _: () = assert!(FIT_LANES == 8, "the lane loops unroll over eight lanes");

/// The stage that weighs each block and measures the mean SAD.
const FIT_STAGE_WEIGH: u32 = 0;

/// The stage that scores the prior and starts the fit from it when it would be accepted.
const FIT_STAGE_GATE: u32 = 1;

/// The stage that solves one reweighted least-squares pass.
const FIT_STAGE_SOLVE: u32 = 2;

/// The stage that solves one equal-weight least-squares pass over the previous model's inliers.
const FIT_STAGE_POLISH: u32 = 3;

/// The stage that scores the fit against no motion and writes the model.
const FIT_STAGE_SCORE: u32 = 4;

/// Weigh lane holding the base weight.
pub(super) const LANE_BASE: u32 = 0;

/// Weigh lane holding the base-weighted SAD.
pub(super) const LANE_BASE_SAD: u32 = 1;

/// Solve lane holding the weight.
pub(super) const LANE_WEIGHT: u32 = 0;

/// Solve lane holding the weighted point's x.
pub(super) const LANE_POINT_X: u32 = 1;

/// Solve lane holding the weighted point's y.
pub(super) const LANE_POINT_Y: u32 = 2;

/// Solve lane holding the weighted motion's x.
pub(super) const LANE_MOTION_X: u32 = 3;

/// Solve lane holding the weighted motion's y.
pub(super) const LANE_MOTION_Y: u32 = 4;

/// Solve lane holding the weighted dot product of point and motion.
pub(super) const LANE_DOT: u32 = 5;

/// Solve lane holding the weighted cross product of point and motion.
pub(super) const LANE_CROSS: u32 = 6;

/// Solve lane holding the weighted squared distance of the point.
pub(super) const LANE_SPREAD: u32 = 7;

/// Score lane holding the weighted capped squared residual of the model.
pub(super) const LANE_MODEL_SCORE: u32 = 0;

/// Score lane holding the weighted capped squared motion, the residual of no motion.
pub(super) const LANE_STILL_SCORE: u32 = 1;

/// Score lane holding the weight.
pub(super) const LANE_SCORE_WEIGHT: u32 = 2;

/// Fit state word holding the field's mean SAD, or 0 when it has none.
pub(super) const STATE_SAD_SCALE: u32 = 0;

/// Fit state word that is 1 when the reference model words hold a model.
pub(super) const STATE_REFERENCE_VALID: u32 = 1;

/// The first of the reference model's `a, b, tx, ty` state words, with `t` about the frame centre.
pub(super) const STATE_REFERENCE: u32 = 2;

/// Fit state word holding the largest residual scale the solve passes use.
pub(super) const STATE_SCALE_LIMIT: u32 = 6;

/// The model word that is non-zero when the model holds motion.
const MODEL_VALID: u32 = 4;

/// The scale limit of a fit that starts from scratch, high enough to never bind.
const UNLIMITED_SCALE: f32 = 1.0e30;

/// The residual, in luma pixels, within which a block counts as an inlier when polishing and
/// scoring.
pub(super) const FIT_INLIER_CAP: f32 = 2.0;

/// The tangent of the largest roll a model may carry, 15 degrees.
const MAX_ROLL_TAN: f32 = 0.267_949_2;

/// The smallest SAD scale the SAD weight divides by.
pub(super) const MIN_SAD_SCALE: f32 = 1e-12;

/// How much a zero vector counts in a solve, so static overlays cannot anchor a moving fit.
pub(super) const ZERO_VECTOR_WEIGHT: f32 = 0.2;

/// Agreeing neighbours added to every block's count, so a block no neighbour agrees with keeps a
/// little weight.
const NEIGHBOUR_PRIOR: f32 = 0.5;

/// The least total weight a solve needs.
const MIN_FIT_WEIGHT: f32 = 1e-3;

/// The least weighted mean squared distance of the blocks from their centroid, in luma pixels.
const MIN_FIT_SPREAD: f32 = 64.0;

/// How far below the no-motion score the model's score must land to be accepted.
const ACCEPT_MARGIN: f32 = 0.7;

/// The least weighted mean capped no-motion score, in squared luma pixels, that counts as motion.
const MIN_MOTION_SCORE: f32 = 1e-3;

/// The largest change of scale a model may carry.
const MAX_ZOOM_CHANGE: f32 = 0.15;

/// The largest shift a model may give a frame corner, in luma pixels.
const MAX_CORNER_SHIFT: f32 = 400.0;

/// Push constants for the `mc_fit_sums` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FitSumsParams {
    /// The residual scale of the stage, in luma pixels.
    pub scale: f32,
    /// The ring slot of the prior the gate scores.
    pub prior_slot: u32,
}

/// Push constants for the `mc_fit_finish` entries.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FitFinishParams {
    /// The sums workgroups whose lanes the finish adds.
    pub num_partials: u32,
    /// The ring slot of the prior the gate adopts.
    pub prior_slot: u32,
    /// The ring slot the score writes.
    pub slot: u32,
}

/// The block grid of the fitted field.
#[derive(Copy, Clone)]
pub(super) struct FitGrid {
    /// The frame width in pixels.
    pub(super) width: u32,
    /// The frame height in pixels.
    pub(super) height: u32,
    /// The side of one block in pixels.
    pub(super) blksize: u32,
    /// The pixels between blocks.
    pub(super) step: u32,
    /// Blocks along x.
    pub(super) blocks_x: u32,
    /// Blocks along y.
    pub(super) blocks_y: u32,
}

/// One block of the field, with its motion in luma pixels.
#[derive(Copy, Clone)]
pub(super) struct FitBlock {
    /// The block's column.
    pub(super) col: u32,
    /// The block's row.
    pub(super) row: u32,
    /// The vector's x.
    pub(super) mvx: i32,
    /// The vector's y.
    pub(super) mvy: i32,
    /// The vector's x as a float.
    pub(super) motion_x: f32,
    /// The vector's y as a float.
    pub(super) motion_y: f32,
}

/// Accumulates one stage of the camera-model fit over a pair field.
///
/// One thread handles one block and each workgroup reduces the [FIT_LANES] stage sums of its
/// blocks into `partials` in a fixed order. Each point is a block centre, `origin + blksize / 2`,
/// measured from the frame centre, and its motion is the block's vector in the older-to-newer
/// `field`. `sad` holds each block's window mean SAD `means_offset` words after its winning SAD,
/// and the weigh stage scales each block by its contrast. `full_agreement_bits` holds the bits of
/// `4 + NEIGHBOUR_PRIOR`, the divisor of a block's neighbour agreement.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
fn mc_fit_sums<const STAGE: u32>(
    global_id: UVec3,
    workgroup_id: UVec3,
    thread_id: u32,
    params: &FitSumsParams,
    width: u32,
    height: u32,
    blksize: u32,
    step: u32,
    blocks_x: u32,
    blocks_y: u32,
    means_offset: u32,
    full_agreement_bits: u32,
    field: &[i32],
    sad: &[f32],
    bands: &[u32],
    weights: &mut [f32],
    state: &[f32],
    models: &[f32],
    partials: &mut [f32],
    scratch: &mut [f32; SCRATCH_WORDS],
) {
    let weigh = STAGE == FIT_STAGE_WEIGH;
    let gate = STAGE == FIT_STAGE_GATE;
    let polish = STAGE == FIT_STAGE_POLISH;
    let solve = (STAGE == FIT_STAGE_SOLVE) | (STAGE == FIT_STAGE_POLISH);
    let grid = FitGrid {
        width,
        height,
        blksize,
        step,
        blocks_x,
        blocks_y,
    };
    let blocks = blocks_x * blocks_y;
    let block = global_id.x;

    unroll!(LANE in 0..8 => {
        set_lane(scratch, LANE, thread_id, 0.0);
    });

    if block < blocks {
        let col = block % blocks_x;
        let row = block / blocks_x;
        let mvx = read_unchecked(field, block * 2);
        let mvy = read_unchecked(field, block * 2 + 1);
        let block_sad = read_unchecked(sad, block);

        let half = blksize as f32 * 0.5;
        let centre_x = width as f32 * 0.5;
        let centre_y = height as f32 * 0.5;
        let origin_x = (col * step) as f32;
        let origin_y = (row * step) as f32;
        let point_x = origin_x + half - centre_x;
        let point_y = origin_y + half - centre_y;
        let spread = ffma(point_x, point_x, point_y * point_y);
        let fit_block = FitBlock {
            col,
            row,
            mvx,
            mvy,
            motion_x: mvx as f32,
            motion_y: mvy as f32,
        };

        let scale = params.scale;
        let scale_sq = scale * scale;

        if weigh {
            let full_agreement = f32::from_bits(full_agreement_bits);
            let mut base = block_base_weight(field, bands, &grid, &fit_block, full_agreement);
            let mean_sad = read_unchecked(sad, means_offset + block);
            let contrast = contrast_weight(block_sad, mean_sad);
            base *= contrast;

            write_unchecked(weights, block, base);

            let base_sad = base * block_sad;
            set_lane(scratch, LANE_BASE, thread_id, base);
            set_lane(scratch, LANE_BASE_SAD, thread_id, base_sad);
        } else {
            let mut matched = read_unchecked(weights, block);
            let sad_scale = read_unchecked(state, STATE_SAD_SCALE);
            let safe_scale = fmax(sad_scale, MIN_SAD_SCALE);
            let ratio = block_sad / safe_scale;
            let ratio_sq = ratio * ratio;
            let damped = ffma(ratio_sq, ratio_sq, 1.0);
            let sad_weight = 1.0 / damped;
            let scaled = if sad_scale > 0.0 { sad_weight } else { 1.0 };
            matched *= scaled;

            let reference_valid = read_unchecked(state, STATE_REFERENCE_VALID) != 0.0;
            let reference = read_model(state, STATE_REFERENCE);
            let motion_x = fit_block.motion_x;
            let motion_y = fit_block.motion_y;
            let reference_sq = residual_sq(reference, point_x, point_y, motion_x, motion_y);

            if solve {
                // Geman-McClure weights, `1 / (1 + (r / scale)^2)^2`, or the inliers at equal weight.
                let scale_limit = read_unchecked(state, STATE_SCALE_LIMIT);
                let limited_scale = fmin(scale, scale_limit);
                let limited_sq = limited_scale * limited_scale;
                let relative = reference_sq / limited_sq;
                let damping = 1.0 / (1.0 + relative);
                let mut residual_weight = damping * damping;
                if polish {
                    let inlier = reference_sq <= limited_sq;
                    residual_weight = if inlier { 1.0 } else { 0.0 };
                }

                let still = (mvx == 0) & (mvy == 0);
                let zero_weight = if still { ZERO_VECTOR_WEIGHT } else { 1.0 };
                let fit_weight = if reference_valid { residual_weight } else { 1.0 };
                let weight = matched * zero_weight * fit_weight;
                let dot = ffma(point_x, motion_x, point_y * motion_y);
                let negated_cross = point_y * motion_x;
                let cross = ffma(point_x, motion_y, -negated_cross);

                set_lane(scratch, LANE_WEIGHT, thread_id, weight);
                set_lane(scratch, LANE_POINT_X, thread_id, weight * point_x);
                set_lane(scratch, LANE_POINT_Y, thread_id, weight * point_y);
                set_lane(scratch, LANE_MOTION_X, thread_id, weight * motion_x);
                set_lane(scratch, LANE_MOTION_Y, thread_id, weight * motion_y);
                set_lane(scratch, LANE_DOT, thread_id, weight * dot);
                set_lane(scratch, LANE_CROSS, thread_id, weight * cross);
                set_lane(scratch, LANE_SPREAD, thread_id, weight * spread);
            } else {
                // The gate scores the prior, which is in absolute pixels, at the absolute point.
                let mut model_sq = reference_sq;
                if gate {
                    let prior_base = params.prior_slot * MODEL_WORDS;
                    let prior = read_model(models, prior_base);
                    let absolute_x = origin_x + half;
                    let absolute_y = origin_y + half;
                    model_sq = residual_sq(prior, absolute_x, absolute_y, motion_x, motion_y);
                }

                let motion_sq = ffma(motion_x, motion_x, motion_y * motion_y);
                let capped_model = fmin(model_sq, scale_sq);
                let capped_still = fmin(motion_sq, scale_sq);
                let model_score = matched * capped_model;
                let still_score = matched * capped_still;

                set_lane(scratch, LANE_MODEL_SCORE, thread_id, model_score);
                set_lane(scratch, LANE_STILL_SCORE, thread_id, still_score);
                set_lane(scratch, LANE_SCORE_WEIGHT, thread_id, matched);
            }
        }
    }

    sync_cube();

    reduce_lanes(scratch, thread_id);

    if thread_id < FIT_LANES {
        let total = lane_total(scratch, thread_id);
        let index = workgroup_id.x * FIT_LANES + thread_id;
        write_unchecked(partials, index, total);
    }
}

/// Emits one `mc_fit_sums` entry per `(suffix, stage)` row.
macro_rules! sums_entries {
    ($(($suffix:ident, $stage:ident)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                mc_fit_sums(
                    #[spirv(global_invocation_id)] global_id: UVec3,
                    #[spirv(workgroup_id)] workgroup_id: UVec3,
                    #[spirv(local_invocation_index)] thread_id: u32,
                    #[spirv(push_constant)] params: &FitSumsParams,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(spec_constant(id = 2))] blksize: u32,
                    #[spirv(spec_constant(id = 3))] step: u32,
                    #[spirv(spec_constant(id = 4))] blocks_x: u32,
                    #[spirv(spec_constant(id = 5))] blocks_y: u32,
                    #[spirv(spec_constant(id = 6))] means_offset: u32,
                    #[spirv(spec_constant(id = 7))] full_agreement_bits: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] field: &[i32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sad: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] bands: &[u32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] weights: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] state: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] models: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] partials: &mut [f32],
                    #[spirv(workgroup)] scratch: &mut [f32; SCRATCH_WORDS],
                ),
                [($suffix, 256, $stage)],
            );
        )*
    };
}

sums_entries!(
    (weigh, FIT_STAGE_WEIGH),
    (gate, FIT_STAGE_GATE),
    (solve, FIT_STAGE_SOLVE),
    (polish, FIT_STAGE_POLISH),
    (score, FIT_STAGE_SCORE),
);

/// Finishes one stage of the camera-model fit in a single workgroup.
///
/// It adds the [FIT_LANES] sums of all `num_partials` workgroups in a fixed order, then:
///
/// - weigh stores the mean SAD and clears the reference model,
/// - gate adopts the model in ring slot `prior_slot` when it is valid and would pass acceptance,
/// - solve and polish replace the reference with the closed-form least-squares similarity,
/// - score writes the reference, or identity with `valid` at 0, to ring slot `slot`.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
#[inline(always)]
fn mc_fit_finish<const STAGE: u32>(
    thread_id: u32,
    params: &FitFinishParams,
    width: u32,
    height: u32,
    partials: &[f32],
    state: &mut [f32],
    models: &mut [f32],
    scratch: &mut [f32; SCRATCH_WORDS],
) {
    let num_partials = params.num_partials;

    unroll!(LANE in 0..8 => {
        let mut sum = 0.0;
        let mut index = thread_id;
        if index < num_partials {
            loop {
                sum += read_unchecked(partials, index * FIT_LANES + LANE);
                index += FIT_THREADS;

                if index >= num_partials {
                    break;
                }
            }
        }

        set_lane(scratch, LANE, thread_id, sum);
    });

    sync_cube();

    reduce_lanes(scratch, thread_id);

    if thread_id != 0 {
        return;
    }

    let centre_x = width as f32 * 0.5;
    let centre_y = height as f32 * 0.5;

    match STAGE {
        FIT_STAGE_WEIGH => finish_weigh(scratch, state),
        FIT_STAGE_GATE => finish_gate(scratch, state, models, params.prior_slot, centre_x, centre_y),
        FIT_STAGE_SCORE => finish_score(scratch, state, models, params.slot, width, height),
        _ => finish_solve(scratch, state),
    }
}

/// Stores the mean SAD and clears the reference model.
#[inline(always)]
fn finish_weigh(scratch: &[f32; SCRATCH_WORDS], state: &mut [f32]) {
    let base = lane_total(scratch, LANE_BASE);
    let base_sad = lane_total(scratch, LANE_BASE_SAD);

    weigh_from_totals(base, base_sad, state);
}

/// Computes the mean SAD from reduced totals and initializes `state`.
#[inline(always)]
pub(super) fn weigh_from_totals<S: IndexUnchecked<f32> + ?Sized>(base: f32, base_sad: f32, state: &mut S) {
    let safe_base = fmax(base, MIN_SAD_SCALE);
    let mean_sad = base_sad / safe_base;
    let sad_scale = if base > 0.0 { mean_sad } else { 0.0 };

    write_unchecked(state, STATE_SAD_SCALE, sad_scale);
    write_unchecked(state, STATE_SCALE_LIMIT, UNLIMITED_SCALE);
    write_reference(state, 0.0, Similarity::IDENTITY);
}

/// Adopts the prior in ring slot `prior_slot` as the reference when it is valid and passes.
#[inline(always)]
fn finish_gate(
    scratch: &[f32; SCRATCH_WORDS],
    state: &mut [f32],
    models: &[f32],
    prior_slot: u32,
    centre_x: f32,
    centre_y: f32,
) {
    let model_score = lane_total(scratch, LANE_MODEL_SCORE);
    let still_score = lane_total(scratch, LANE_STILL_SCORE);
    let weight = lane_total(scratch, LANE_SCORE_WEIGHT);

    gate_from_totals(
        model_score,
        still_score,
        weight,
        state,
        models,
        prior_slot,
        centre_x,
        centre_y,
    );
}

/// Adopts the prior in `prior_slot` into `state` when it is valid and beats no motion.
#[expect(
    clippy::too_many_arguments,
    reason = "takes the reduced gate totals, state slice, ring buffer and frame centre"
)]
#[inline(always)]
pub(super) fn gate_from_totals<S: IndexUnchecked<f32> + ?Sized>(
    model_score: f32,
    still_score: f32,
    weight: f32,
    state: &mut S,
    models: &[f32],
    prior_slot: u32,
    centre_x: f32,
    centre_y: f32,
) {
    let base = prior_slot * MODEL_WORDS;
    let prior_valid = read_unchecked(models, base + MODEL_VALID) != 0.0;
    let passes = beats_still(model_score, still_score, weight);

    // A prior already holds the inliers, so the passes refine it at the inlier scale.
    if prior_valid & passes {
        let prior = read_model(models, base);
        let shifted_x = ffma(prior.a, centre_x, prior.tx);
        let rolled_x = ffma(-prior.b, centre_y, shifted_x);
        let centred_tx = rolled_x - centre_x;
        let shifted_y = ffma(prior.b, centre_x, prior.ty);
        let rolled_y = ffma(prior.a, centre_y, shifted_y);
        let centred_ty = rolled_y - centre_y;
        let centred = Similarity {
            a: prior.a,
            b: prior.b,
            tx: centred_tx,
            ty: centred_ty,
        };

        write_unchecked(state, STATE_SCALE_LIMIT, FIT_INLIER_CAP);
        write_reference(state, 1.0, centred);
    }
}

/// Replaces the reference with the closed-form least-squares similarity of the lane sums.
#[inline(always)]
fn finish_solve(scratch: &[f32; SCRATCH_WORDS], state: &mut [f32]) {
    let weight = lane_total(scratch, LANE_WEIGHT);
    let sum_px = lane_total(scratch, LANE_POINT_X);
    let sum_py = lane_total(scratch, LANE_POINT_Y);
    let sum_dx = lane_total(scratch, LANE_MOTION_X);
    let sum_dy = lane_total(scratch, LANE_MOTION_Y);
    let sum_dot = lane_total(scratch, LANE_DOT);
    let sum_cross = lane_total(scratch, LANE_CROSS);
    let sum_spread = lane_total(scratch, LANE_SPREAD);

    solve_from_totals(
        weight, sum_px, sum_py, sum_dx, sum_dy, sum_dot, sum_cross, sum_spread, state,
    );
}

/// Computes the closed-form least-squares similarity from reduced totals and writes it to `state`.
#[expect(
    clippy::too_many_arguments,
    reason = "takes the eight reduced solve lanes and the target state slice"
)]
#[inline(always)]
pub(super) fn solve_from_totals<S: IndexUnchecked<f32> + ?Sized>(
    weight: f32,
    sum_px: f32,
    sum_py: f32,
    sum_dx: f32,
    sum_dy: f32,
    sum_dot: f32,
    sum_cross: f32,
    sum_spread: f32,
    state: &mut S,
) {
    let safe_weight = fmax(weight, MIN_FIT_WEIGHT);
    let inverse_weight = 1.0 / safe_weight;
    let mean_px = sum_px * inverse_weight;
    let mean_py = sum_py * inverse_weight;
    let mean_dx = sum_dx * inverse_weight;
    let mean_dy = sum_dy * inverse_weight;
    let negated_weight = -weight;
    let mean_spread = ffma(mean_px, mean_px, mean_py * mean_py);
    let spread = ffma(negated_weight, mean_spread, sum_spread);
    let mean_dot = ffma(mean_px, mean_dx, mean_py * mean_dy);
    let dot = ffma(negated_weight, mean_dot, sum_dot);
    let mean_cross = ffma(mean_px, mean_dy, -(mean_py * mean_dx));
    let cross = ffma(negated_weight, mean_cross, sum_cross);

    let mut reference_valid = 0.0;
    let mut reference = Similarity::IDENTITY;

    let enough_weight = weight >= MIN_FIT_WEIGHT;
    let enough_spread = spread > MIN_FIT_SPREAD * weight;
    if enough_weight & enough_spread {
        let moved_x = mean_px + mean_dx;
        let moved_y = mean_py + mean_dy;
        let inverse_spread = 1.0 / spread;
        let a = ffma(dot, inverse_spread, 1.0);
        let b = cross * inverse_spread;
        let scaled_y = a * mean_py;
        let rolled_y = b * mean_py;
        let mapped_x = ffma(a, mean_px, -rolled_y);
        let tx = moved_x - mapped_x;
        let mapped_y = ffma(b, mean_px, scaled_y);
        let ty = moved_y - mapped_y;
        reference_valid = 1.0;
        reference = Similarity { a, b, tx, ty };
    }

    write_reference(state, reference_valid, reference);
}

/// Writes the reference to ring slot `slot` when it is valid, passes and is plausible, and
/// identity with `valid` at 0 otherwise.
#[inline(always)]
fn finish_score(
    scratch: &[f32; SCRATCH_WORDS],
    state: &[f32],
    models: &mut [f32],
    slot: u32,
    width: u32,
    height: u32,
) {
    let model_score = lane_total(scratch, LANE_MODEL_SCORE);
    let still_score = lane_total(scratch, LANE_STILL_SCORE);
    let weight = lane_total(scratch, LANE_SCORE_WEIGHT);

    score_from_totals(
        model_score,
        still_score,
        weight,
        state,
        models,
        slot,
        width,
        height,
    );
}

/// Writes the scored reference or identity to ring slot `slot`.
#[expect(
    clippy::too_many_arguments,
    reason = "takes the reduced score totals, state slice, ring buffer and frame dimensions"
)]
#[inline(always)]
pub(super) fn score_from_totals<S: IndexUnchecked<f32> + ?Sized>(
    model_score: f32,
    still_score: f32,
    weight: f32,
    state: &S,
    models: &mut [f32],
    slot: u32,
    width: u32,
    height: u32,
) {
    let centre_x = width as f32 * 0.5;
    let centre_y = height as f32 * 0.5;

    let reference_valid = read_unchecked(state, STATE_REFERENCE_VALID) != 0.0;
    let centred = read_model(state, STATE_REFERENCE);
    let model_a = centred.a;
    let model_b = centred.b;
    let shifted_x = centred.tx + centre_x;
    let mapped_x = ffma(model_a, centre_x, -(model_b * centre_y));
    let tx = shifted_x - mapped_x;
    let shifted_y = centred.ty + centre_y;
    let mapped_y = ffma(model_b, centre_x, model_a * centre_y);
    let ty = shifted_y - mapped_y;
    let model = Similarity {
        a: model_a,
        b: model_b,
        tx,
        ty,
    };

    let passes = beats_still(model_score, still_score, weight);
    let norm = ffma(model_a, model_a, model_b * model_b);
    let zoom = fsqrt(norm);
    let zoom_change = (zoom - 1.0).abs();
    let zoom_ok = zoom_change <= MAX_ZOOM_CHANGE;
    let roll_ok = (model_a > 0.0) & (model_b.abs() <= MAX_ROLL_TAN * model_a);
    let far_x = width as f32;
    let far_y = height as f32;
    let corner_limit = MAX_CORNER_SHIFT * MAX_CORNER_SHIFT;
    let top_left = corner_shift_sq(model, 0.0, 0.0);
    let top_right = corner_shift_sq(model, far_x, 0.0);
    let bottom_left = corner_shift_sq(model, 0.0, far_y);
    let bottom_right = corner_shift_sq(model, far_x, far_y);
    let top_ok = (top_left <= corner_limit) & (top_right <= corner_limit);
    let bottom_ok = (bottom_left <= corner_limit) & (bottom_right <= corner_limit);
    let plausible = zoom_ok & roll_ok & top_ok & bottom_ok;
    let accepted = reference_valid & passes & plausible;

    let base = slot * MODEL_WORDS;
    let a_word = if accepted { model.a } else { 1.0 };
    let b_word = if accepted { model.b } else { 0.0 };
    let tx_word = if accepted { model.tx } else { 0.0 };
    let ty_word = if accepted { model.ty } else { 0.0 };
    let valid_word = if accepted { 1.0 } else { 0.0 };
    write_unchecked(models, base, a_word);
    write_unchecked(models, base + 1, b_word);
    write_unchecked(models, base + 2, tx_word);
    write_unchecked(models, base + 3, ty_word);
    write_unchecked(models, base + MODEL_VALID, valid_word);
}

/// Emits one `mc_fit_finish` entry per `(suffix, stage)` row.
macro_rules! finish_entries {
    ($(($suffix:ident, $stage:ident)),* $(,)?) => {
        $(
            sized_entries!(
                #[expect(
                    clippy::too_many_arguments,
                    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
                )]
                mc_fit_finish(
                    #[spirv(local_invocation_index)] thread_id: u32,
                    #[spirv(push_constant)] params: &FitFinishParams,
                    #[spirv(spec_constant(id = 0))] width: u32,
                    #[spirv(spec_constant(id = 1))] height: u32,
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] state: &mut [f32],
                    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] models: &mut [f32],
                    #[spirv(workgroup)] scratch: &mut [f32; SCRATCH_WORDS],
                ),
                [($suffix, 256, $stage)],
            );
        )*
    };
}

finish_entries!(
    (weigh, FIT_STAGE_WEIGH),
    (gate, FIT_STAGE_GATE),
    (solve, FIT_STAGE_SOLVE),
    (polish, FIT_STAGE_POLISH),
    (score, FIT_STAGE_SCORE),
);

/// Whether a model's score cuts the no-motion score by [ACCEPT_MARGIN] on a moving field.
#[inline(always)]
fn beats_still(model_score: f32, still_score: f32, weight: f32) -> bool {
    let moving = (weight > 0.0) & (still_score > MIN_MOTION_SCORE * weight);
    let better = model_score <= ACCEPT_MARGIN * still_score;

    moving & better
}

/// How much a block's match stands out from its window, between 0 and 1.
///
/// A winner of zero SAD counts fully when the window holds any other SAD, and not at all when the
/// whole window is zero.
#[inline(always)]
pub(super) fn contrast_weight(best_sad: f32, mean_sad: f32) -> f32 {
    let contrast = block_contrast(best_sad, mean_sad);

    contrast / (contrast + CONTRAST_HALF_WEIGHT)
}

/// The base weight of one block of the pair field.
///
/// Border blocks, bar blocks, blocks reaching past the frame and blocks whose match lands outside
/// it weigh nothing. The rest weigh by how many of their four neighbours agree with them.
#[inline(always)]
pub(super) fn block_base_weight(
    field: &[i32],
    bands: &[u32],
    grid: &FitGrid,
    block: &FitBlock,
    full_agreement: f32,
) -> f32 {
    // Neighbours of a block moving with the camera differ by up to 3/10 of a step at 15 degrees.
    let tolerance = (1 + (3 * grid.step) / 10) as i32;
    let col = block.col;
    let row = block.row;
    let origin_x = (col * grid.step) as i32;
    let origin_y = (row * grid.step) as i32;
    let size = grid.blksize as i32;
    let width = grid.width as i32;
    let height = grid.height as i32;
    let interior = (col >= 1) & (row >= 1) & (col + 1 < grid.blocks_x) & (row + 1 < grid.blocks_y);
    let inside = (origin_x + size <= width) & (origin_y + size <= height);
    let target_x = origin_x + block.mvx;
    let target_y = origin_y + block.mvy;
    let lands_x = (target_x >= 0) & (target_x + size <= width);
    let lands_y = (target_y >= 0) & (target_y + size <= height);
    let top = read_unchecked(bands, BAND_TOP);
    let bottom = read_unchecked(bands, BAND_BOTTOM);
    let left = read_unchecked(bands, BAND_LEFT);
    let right = read_unchecked(bands, BAND_RIGHT);
    let in_rows = (row >= top) & (row < bottom);
    let in_cols = (col >= left) & (col < right);

    let mut weight = 0.0;

    if interior & inside & lands_x & lands_y & in_rows & in_cols {
        let index = row * grid.blocks_x + col;
        let vector = Agreement {
            field,
            mvx: block.mvx,
            mvy: block.mvy,
            tolerance,
        };
        let left_agrees = vector.agrees(index - 1);
        let right_agrees = vector.agrees(index + 1);
        let up_agrees = vector.agrees(index - grid.blocks_x);
        let down_agrees = vector.agrees(index + grid.blocks_x);
        let agreeing = (left_agrees + right_agrees + up_agrees + down_agrees) as f32;
        weight = (agreeing + NEIGHBOUR_PRIOR) / full_agreement;
    }

    weight
}

/// One block's vector, compared with its neighbours'.
struct Agreement<'a> {
    /// The older-to-newer field, two `i32` per block.
    field: &'a [i32],
    /// The block's vector x.
    mvx: i32,
    /// The block's vector y.
    mvy: i32,
    /// The largest gap on either axis that still agrees.
    tolerance: i32,
}

impl Agreement<'_> {
    /// 1 when block `neighbour`'s vector is within the tolerance on both axes.
    #[inline(always)]
    fn agrees(&self, neighbour: u32) -> u32 {
        let other_x = read_unchecked(self.field, neighbour * 2);
        let other_y = read_unchecked(self.field, neighbour * 2 + 1);
        let gap_x = other_x - self.mvx;
        let gap_y = other_y - self.mvy;
        let close_x = gap_x.max(-gap_x) <= self.tolerance;
        let close_y = gap_y.max(-gap_y) <= self.tolerance;

        u32::from(close_x & close_y)
    }
}

/// Writes `value` to `lane` of `thread_id`'s slot in the reduction scratch.
#[inline(always)]
fn set_lane(scratch: &mut [f32; SCRATCH_WORDS], lane: u32, thread_id: u32, value: f32) {
    write_unchecked(scratch, lane * FIT_THREADS + thread_id, value);
}

/// The reduced total of `lane` after [reduce_lanes].
#[inline(always)]
fn lane_total(scratch: &[f32; SCRATCH_WORDS], lane: u32) -> f32 {
    read_unchecked(scratch, lane * FIT_THREADS)
}

/// Halves every lane's [FIT_THREADS] partial sums in `scratch` down to its first slot.
///
/// The pairing never changes, so the totals are the same bits on every run. Every thread reaches
/// every barrier.
#[inline(always)]
fn reduce_lanes(scratch: &mut [f32; SCRATCH_WORDS], thread_id: u32) {
    unroll!(ROUND in 0..8 => {
        const STRIDE: u32 = FIT_THREADS >> (ROUND + 1);

        if thread_id < STRIDE {
            unroll!(LANE in 0..8 => {
                let here = LANE * FIT_THREADS + thread_id;
                let own = read_unchecked(scratch, here);
                let partner = read_unchecked(scratch, here + STRIDE);
                write_unchecked(scratch, here, own + partner);
            });
        }

        sync_cube();
    });
}

/// The `a, b, tx, ty` words of `words` from `base`.
#[inline(always)]
pub(super) fn read_model<S: IndexUnchecked<f32> + ?Sized>(words: &S, base: u32) -> Similarity {
    Similarity {
        a: read_unchecked(words, base),
        b: read_unchecked(words, base + 1),
        tx: read_unchecked(words, base + 2),
        ty: read_unchecked(words, base + 3),
    }
}

/// Writes the reference model words of the fit state.
#[inline(always)]
fn write_reference<S: IndexUnchecked<f32> + ?Sized>(state: &mut S, valid: f32, model: Similarity) {
    write_unchecked(state, STATE_REFERENCE_VALID, valid);
    write_unchecked(state, STATE_REFERENCE, model.a);
    write_unchecked(state, STATE_REFERENCE + 1, model.b);
    write_unchecked(state, STATE_REFERENCE + 2, model.tx);
    write_unchecked(state, STATE_REFERENCE + 3, model.ty);
}

/// The squared distance between `(motion_x, motion_y)` and the motion `model` gives `(x, y)`.
#[inline(always)]
pub(super) fn residual_sq(model: Similarity, x: f32, y: f32, motion_x: f32, motion_y: f32) -> f32 {
    let stretch = model.a - 1.0;
    let rolled_y = model.b * y;
    let stretched_y = stretch * y;
    let moved_x = ffma(stretch, x, -rolled_y);
    let predicted_x = moved_x + model.tx;
    let moved_y = ffma(model.b, x, stretched_y);
    let predicted_y = moved_y + model.ty;
    let residual_x = motion_x - predicted_x;
    let residual_y = motion_y - predicted_y;

    ffma(residual_x, residual_x, residual_y * residual_y)
}

/// The squared distance `model` moves point `(x, y)`.
#[inline(always)]
fn corner_shift_sq(model: Similarity, x: f32, y: f32) -> f32 {
    let rolled_y = model.b * y;
    let scaled_y = model.a * y;
    let rotated_x = ffma(model.a, x, -rolled_y);
    let mapped_x = rotated_x + model.tx;
    let shift_x = mapped_x - x;
    let rotated_y = ffma(model.b, x, scaled_y);
    let mapped_y = rotated_y + model.ty;
    let shift_y = mapped_y - y;

    ffma(shift_x, shift_x, shift_y * shift_y)
}
