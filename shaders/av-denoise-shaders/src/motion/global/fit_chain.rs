use spirv_std::spirv;

use super::Similarity;
use super::fit::{
    FIT_INLIER_CAP,
    FIT_LANES,
    FitBlock,
    FitGrid,
    LANE_BASE,
    LANE_BASE_SAD,
    LANE_CROSS,
    LANE_DOT,
    LANE_MODEL_SCORE,
    LANE_MOTION_X,
    LANE_MOTION_Y,
    LANE_POINT_X,
    LANE_POINT_Y,
    LANE_SCORE_WEIGHT,
    LANE_SPREAD,
    LANE_STILL_SCORE,
    LANE_WEIGHT,
    MIN_SAD_SCALE,
    STATE_REFERENCE,
    STATE_REFERENCE_VALID,
    STATE_SAD_SCALE,
    STATE_SCALE_LIMIT,
    ZERO_VECTOR_WEIGHT,
    block_base_weight,
    contrast_weight,
    gate_from_totals,
    read_model,
    residual_sq,
    score_from_totals,
    solve_from_totals,
    weigh_from_totals,
};
use crate::helpers::{ffma, fmax, fmin, plane_sum, read_unchecked, sync_cube, write_unchecked};
use crate::motion::MODEL_WORDS;

/// Push constants for [mc_fit_chain].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FitChainParams {
    /// Non-zero when the fit starts by gating the prior in `prior_slot`.
    pub has_prior: u32,
    /// The ring slot of the prior the gate scores and may adopt.
    pub prior_slot: u32,
    /// The ring slot the score writes.
    pub slot: u32,
}

/// Threads in the single-workgroup fused fit chain.
const CHAIN_THREADS: u32 = 1024;

/// Subgroups one fused fit workgroup may span, covering 1024 threads down to a subgroup width of 8.
const CHAIN_MAX_PLANES: u32 = CHAIN_THREADS / 8;

/// Shared reduction words of [mc_fit_chain], one per lane and subgroup.
const CHAIN_SCRATCH_WORDS: usize = (FIT_LANES * CHAIN_MAX_PLANES) as usize;

/// Shared state words of [mc_fit_chain].
const CHAIN_STATE_WORDS: usize = 8;

/// Residual scales of the four reweighted least-squares passes in [mc_fit_chain].
const CHAIN_SOLVE_SCALES: [f32; 4] = [16.0, 8.0, 4.0, 2.0];

/// Subgroup coordinates of one thread inside [mc_fit_chain].
#[derive(Copy, Clone)]
struct ChainThread {
    /// The thread's index in the workgroup.
    id: u32,
    /// The subgroup's index in the workgroup.
    plane: u32,
    /// The thread's lane within its subgroup.
    lane: u32,
    /// The number of subgroups in the workgroup.
    planes: u32,
}

/// Precomputed grid stepping for one thread's strided block loop in [mc_fit_chain].
#[derive(Copy, Clone)]
struct ChainStep {
    /// Starting block column for `thread.id`.
    start_col: u32,
    /// Starting block row for `thread.id`.
    start_row: u32,
    /// Column advance per [CHAIN_THREADS] block stride.
    step_cols: u32,
    /// Row advance per [CHAIN_THREADS] block stride.
    step_rows: u32,
}

/// Runs the full camera-model fit chain in a single workgroup.
///
/// Executes weigh, optional prior gate, four reweighted least-squares passes, inlier polish and
/// final scoring against no motion, writing the accepted model or identity to ring slot `slot`.
#[spirv(compute(threads(1024)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, a spec constant or a shared array"
)]
pub fn mc_fit_chain(
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(subgroup_size)] plane_dim: u32,
    #[spirv(subgroup_local_invocation_id)] plane_lane: u32,
    #[spirv(push_constant)] params: &FitChainParams,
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
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] models: &mut [f32],
    #[spirv(workgroup)] plane_scratch: &mut [f32; CHAIN_SCRATCH_WORDS],
    #[spirv(workgroup)] fit_state: &mut [f32; CHAIN_STATE_WORDS],
) {
    let grid = FitGrid {
        width,
        height,
        blksize,
        step,
        blocks_x,
        blocks_y,
    };
    let blocks = blocks_x * blocks_y;
    let thread = ChainThread {
        id: thread_id,
        plane: thread_id / plane_dim,
        lane: plane_lane,
        planes: CHAIN_THREADS / plane_dim,
    };
    let stride = ChainStep {
        start_col: thread.id % blocks_x,
        start_row: thread.id / blocks_x,
        step_cols: CHAIN_THREADS % blocks_x,
        step_rows: CHAIN_THREADS / blocks_x,
    };
    let full_agreement = f32::from_bits(full_agreement_bits);
    let half = blksize as f32 * 0.5;
    let centre_x = width as f32 * 0.5;
    let centre_y = height as f32 * 0.5;

    let mut sum_base = 0.0_f32;
    let mut sum_base_sad = 0.0_f32;
    let mut block = thread.id;
    let mut col = stride.start_col;
    let mut row = stride.start_row;
    if block < blocks {
        loop {
            let mvx = read_unchecked(field, block * 2);
            let mvy = read_unchecked(field, block * 2 + 1);
            let block_sad = read_unchecked(sad, block);
            let mean_sad = read_unchecked(sad, means_offset + block);
            let fit_block = FitBlock {
                col,
                row,
                mvx,
                mvy,
                motion_x: mvx as f32,
                motion_y: mvy as f32,
            };
            let base = block_base_weight(field, bands, &grid, &fit_block, full_agreement);
            let contrast = contrast_weight(block_sad, mean_sad);
            let weighed = base * contrast;
            write_unchecked(weights, block, weighed);

            sum_base += weighed;
            sum_base_sad = ffma(weighed, block_sad, sum_base_sad);
            block += CHAIN_THREADS;
            col += stride.step_cols;
            row += stride.step_rows;
            if col >= blocks_x {
                col -= blocks_x;
                row += 1;
            }

            if block >= blocks {
                break;
            }
        }
    }

    store_plane_sum(plane_scratch, LANE_BASE, thread, sum_base);
    store_plane_sum(plane_scratch, LANE_BASE_SAD, thread, sum_base_sad);
    sync_cube();

    if thread.id == 0 {
        let base_total = sum_plane_lane(plane_scratch, LANE_BASE, thread.planes);
        let base_sad_total = sum_plane_lane(plane_scratch, LANE_BASE_SAD, thread.planes);
        weigh_from_totals(base_total, base_sad_total, fit_state);
    }

    sync_cube();

    let sad_scale = read_unchecked(fit_state, STATE_SAD_SCALE);
    if sad_scale > 0.0 {
        let safe_scale = fmax(sad_scale, MIN_SAD_SCALE);
        let mut block = thread.id;
        if block < blocks {
            loop {
                let base = read_unchecked(weights, block);
                let block_sad = read_unchecked(sad, block);
                let ratio = block_sad / safe_scale;
                let ratio_sq = ratio * ratio;
                let damped = ffma(ratio_sq, ratio_sq, 1.0);
                let sad_weight = 1.0 / damped;
                write_unchecked(weights, block, base * sad_weight);
                block += CHAIN_THREADS;

                if block >= blocks {
                    break;
                }
            }
        }
    }

    if params.has_prior != 0 {
        let prior = read_model(models, params.prior_slot * MODEL_WORDS);
        chain_score_blocks(
            thread,
            stride,
            &grid,
            blocks,
            prior,
            half,
            half,
            field,
            weights,
            plane_scratch,
        );

        if thread.id == 0 {
            let total_model = sum_plane_lane(plane_scratch, LANE_MODEL_SCORE, thread.planes);
            let total_still = sum_plane_lane(plane_scratch, LANE_STILL_SCORE, thread.planes);
            let total_weight = sum_plane_lane(plane_scratch, LANE_SCORE_WEIGHT, thread.planes);
            gate_from_totals(
                total_model,
                total_still,
                total_weight,
                fit_state,
                models,
                params.prior_slot,
                centre_x,
                centre_y,
            );
        }

        sync_cube();
    }

    let mut round = 0_u32;
    loop {
        let polish = round == 4;
        let scale = if polish {
            FIT_INLIER_CAP
        } else {
            read_unchecked(&CHAIN_SOLVE_SCALES, round)
        };
        chain_solve_round(
            thread,
            stride,
            &grid,
            blocks,
            half - centre_x,
            half - centre_y,
            scale,
            polish,
            field,
            weights,
            plane_scratch,
            fit_state,
        );

        round += 1;

        if round >= 5 {
            break;
        }
    }

    let reference = read_model(fit_state, STATE_REFERENCE);
    chain_score_blocks(
        thread,
        stride,
        &grid,
        blocks,
        reference,
        half - centre_x,
        half - centre_y,
        field,
        weights,
        plane_scratch,
    );

    if thread.id == 0 {
        let total_model = sum_plane_lane(plane_scratch, LANE_MODEL_SCORE, thread.planes);
        let total_still = sum_plane_lane(plane_scratch, LANE_STILL_SCORE, thread.planes);
        let total_weight = sum_plane_lane(plane_scratch, LANE_SCORE_WEIGHT, thread.planes);
        score_from_totals(
            total_model,
            total_still,
            total_weight,
            fit_state,
            models,
            params.slot,
            width,
            height,
        );
    }
}

/// Scores `model` against no motion over every block and reduces the three score lanes into
/// `plane_scratch`.
#[expect(
    clippy::too_many_arguments,
    reason = "threads the grid, model, coordinate origin, buffers and shared scratch"
)]
#[inline(always)]
fn chain_score_blocks(
    thread: ChainThread,
    stride: ChainStep,
    grid: &FitGrid,
    blocks: u32,
    model: Similarity,
    offset_x: f32,
    offset_y: f32,
    field: &[i32],
    weights: &[f32],
    plane_scratch: &mut [f32; CHAIN_SCRATCH_WORDS],
) {
    let cap_sq = FIT_INLIER_CAP * FIT_INLIER_CAP;
    let mut model_score = 0.0_f32;
    let mut still_score = 0.0_f32;
    let mut score_weight = 0.0_f32;
    let mut block = thread.id;
    let mut col = stride.start_col;
    let mut row = stride.start_row;
    if block < blocks {
        loop {
            let point_x = (col * grid.step) as f32 + offset_x;
            let point_y = (row * grid.step) as f32 + offset_y;
            let motion_x = read_unchecked(field, block * 2) as f32;
            let motion_y = read_unchecked(field, block * 2 + 1) as f32;
            let matched = read_unchecked(weights, block);
            let model_sq = residual_sq(model, point_x, point_y, motion_x, motion_y);
            let motion_sq = ffma(motion_x, motion_x, motion_y * motion_y);
            let capped_model = fmin(model_sq, cap_sq);
            let capped_still = fmin(motion_sq, cap_sq);
            model_score = ffma(matched, capped_model, model_score);
            still_score = ffma(matched, capped_still, still_score);
            score_weight += matched;
            block += CHAIN_THREADS;
            col += stride.step_cols;
            row += stride.step_rows;
            if col >= grid.blocks_x {
                col -= grid.blocks_x;
                row += 1;
            }

            if block >= blocks {
                break;
            }
        }
    }

    store_plane_sum(plane_scratch, LANE_MODEL_SCORE, thread, model_score);
    store_plane_sum(plane_scratch, LANE_STILL_SCORE, thread, still_score);
    store_plane_sum(plane_scratch, LANE_SCORE_WEIGHT, thread, score_weight);
    sync_cube();
}

/// Runs one solve or polish round of [mc_fit_chain] and updates `fit_state`.
#[expect(
    clippy::too_many_arguments,
    reason = "threads the grid, buffers and shared arrays into the solve round"
)]
#[inline(always)]
fn chain_solve_round(
    thread: ChainThread,
    stride: ChainStep,
    grid: &FitGrid,
    blocks: u32,
    offset_x: f32,
    offset_y: f32,
    scale: f32,
    polish: bool,
    field: &[i32],
    weights: &[f32],
    plane_scratch: &mut [f32; CHAIN_SCRATCH_WORDS],
    fit_state: &mut [f32; CHAIN_STATE_WORDS],
) {
    let reference_valid = read_unchecked(fit_state, STATE_REFERENCE_VALID) != 0.0;
    let reference = read_model(fit_state, STATE_REFERENCE);
    let scale_limit = read_unchecked(fit_state, STATE_SCALE_LIMIT);
    let limited_scale = fmin(scale, scale_limit);
    let limited_sq = limited_scale * limited_scale;

    let mut sum_weight = 0.0_f32;
    let mut sum_px = 0.0_f32;
    let mut sum_py = 0.0_f32;
    let mut sum_dx = 0.0_f32;
    let mut sum_dy = 0.0_f32;
    let mut sum_dot = 0.0_f32;
    let mut sum_cross = 0.0_f32;
    let mut sum_spread = 0.0_f32;

    let mut block = thread.id;
    let mut col = stride.start_col;
    let mut row = stride.start_row;
    if block < blocks {
        loop {
            let point_x = (col * grid.step) as f32 + offset_x;
            let point_y = (row * grid.step) as f32 + offset_y;
            let spread = ffma(point_x, point_x, point_y * point_y);
            let mvx = read_unchecked(field, block * 2);
            let mvy = read_unchecked(field, block * 2 + 1);
            let motion_x = mvx as f32;
            let motion_y = mvy as f32;
            let matched = read_unchecked(weights, block);
            let reference_sq = residual_sq(reference, point_x, point_y, motion_x, motion_y);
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

            sum_weight += weight;
            sum_px = ffma(weight, point_x, sum_px);
            sum_py = ffma(weight, point_y, sum_py);
            sum_dx = ffma(weight, motion_x, sum_dx);
            sum_dy = ffma(weight, motion_y, sum_dy);
            sum_dot = ffma(weight, dot, sum_dot);
            sum_cross = ffma(weight, cross, sum_cross);
            sum_spread = ffma(weight, spread, sum_spread);

            block += CHAIN_THREADS;
            col += stride.step_cols;
            row += stride.step_rows;
            if col >= grid.blocks_x {
                col -= grid.blocks_x;
                row += 1;
            }

            if block >= blocks {
                break;
            }
        }
    }

    store_plane_sum(plane_scratch, LANE_WEIGHT, thread, sum_weight);
    store_plane_sum(plane_scratch, LANE_POINT_X, thread, sum_px);
    store_plane_sum(plane_scratch, LANE_POINT_Y, thread, sum_py);
    store_plane_sum(plane_scratch, LANE_MOTION_X, thread, sum_dx);
    store_plane_sum(plane_scratch, LANE_MOTION_Y, thread, sum_dy);
    store_plane_sum(plane_scratch, LANE_DOT, thread, sum_dot);
    store_plane_sum(plane_scratch, LANE_CROSS, thread, sum_cross);
    store_plane_sum(plane_scratch, LANE_SPREAD, thread, sum_spread);
    sync_cube();

    if thread.id == 0 {
        let weight = sum_plane_lane(plane_scratch, LANE_WEIGHT, thread.planes);
        let total_px = sum_plane_lane(plane_scratch, LANE_POINT_X, thread.planes);
        let total_py = sum_plane_lane(plane_scratch, LANE_POINT_Y, thread.planes);
        let total_dx = sum_plane_lane(plane_scratch, LANE_MOTION_X, thread.planes);
        let total_dy = sum_plane_lane(plane_scratch, LANE_MOTION_Y, thread.planes);
        let total_dot = sum_plane_lane(plane_scratch, LANE_DOT, thread.planes);
        let total_cross = sum_plane_lane(plane_scratch, LANE_CROSS, thread.planes);
        let total_spread = sum_plane_lane(plane_scratch, LANE_SPREAD, thread.planes);

        solve_from_totals(
            weight,
            total_px,
            total_py,
            total_dx,
            total_dy,
            total_dot,
            total_cross,
            total_spread,
            fit_state,
        );
    }

    sync_cube();
}

/// Sums `value` across the subgroup and stores lane 0's subtotal into `plane_scratch`.
#[inline(always)]
fn store_plane_sum(
    plane_scratch: &mut [f32; CHAIN_SCRATCH_WORDS],
    lane: u32,
    thread: ChainThread,
    value: f32,
) {
    let subtotal = plane_sum(value);
    if thread.lane == 0 {
        write_unchecked(plane_scratch, lane * CHAIN_MAX_PLANES + thread.plane, subtotal);
    }
}

/// Sums all `planes` subgroup subtotals of `lane` from `plane_scratch`.
#[inline(always)]
fn sum_plane_lane(plane_scratch: &[f32; CHAIN_SCRATCH_WORDS], lane: u32, planes: u32) -> f32 {
    let base = lane * CHAIN_MAX_PLANES;
    let mut total = 0.0_f32;
    let mut plane_index = 0;
    loop {
        total += read_unchecked(plane_scratch, base + plane_index);
        plane_index += 1;

        if plane_index >= planes {
            break;
        }
    }

    total
}
