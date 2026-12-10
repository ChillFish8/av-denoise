use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
use crate::motion::global::{FitField, FitScratch, MAX_ROLL_TAN, MODEL_WORDS, ModelRing, run_model_fit};
use crate::motion::{MatchTargets, MotionCtx, run_block_search};
use crate::tune::gpu::{read_f32, zeroed_words};
use crate::tune::tests::fixtures::{hashed_unit, upload};
use crate::tune::tests::runtime::test_client;

pub(super) const WIDTH: u32 = 960;
pub(super) const HEIGHT: u32 = 540;
pub(super) const RING_DEPTH: u32 = 4;
pub(super) const PRIOR_SLOT: u32 = 0;
pub(super) const FIT_SLOT: u32 = 1;
const RATIO_TOLERANCE: f64 = 1e-3;
const SHIFT_TOLERANCE: f64 = 0.05;

/// The side of each block the fit grid matches, as the producer's.
const FIT_BLKSIZE: u32 = 16;

/// The pixels between neighbouring blocks of the fit grid, as the producer's.
const FIT_STEP: u32 = 8;

/// The search radius of the fit grid, which the fit never reads.
const FIT_SEARCH_RADIUS: u32 = 4;

/// The pyramid levels of the fit grid, which the fit never reads.
const FIT_LEVELS: u32 = 2;

/// The storage alignment of the grid the checks build their fields on.
///
/// Only the grid's block counts matter there, so any alignment works.
const CHECK_ALIGN_BYTES: u64 = 256;

/// A camera model in luma pixels, `x' = a*x - b*y + tx` and `y' = b*x + a*y + ty`.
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
    /// A roll and zoom about the frame centre, followed by a shift.
    pub(super) fn about_centre(degrees: f64, zoom: f64, shift_x: f64, shift_y: f64) -> Self {
        let radians = degrees.to_radians();
        let a = zoom * radians.cos();
        let b = zoom * radians.sin();
        let centre_x = WIDTH as f64 / 2.0;
        let centre_y = HEIGHT as f64 / 2.0;
        let tx = centre_x - (a * centre_x - b * centre_y) + shift_x;
        let ty = centre_y - (b * centre_x + a * centre_y) + shift_y;

        Self { a, b, tx, ty }
    }

    fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let mapped_x = self.a * x - self.b * y + self.tx;
        let mapped_y = self.b * x + self.a * y + self.ty;

        (mapped_x, mapped_y)
    }

    fn inverse(&self) -> Self {
        let norm = self.a * self.a + self.b * self.b;
        let a = self.a / norm;
        let b = -self.b / norm;
        let tx = -(a * self.tx - b * self.ty);
        let ty = -(b * self.tx + a * self.ty);

        Self { a, b, tx, ty }
    }
}

/// The five words a fit writes to its ring slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Fitted {
    /// The zoom times the cosine of the roll.
    pub a: f32,
    /// The zoom times the sine of the roll.
    pub b: f32,
    /// The shift along x.
    pub tx: f32,
    /// The shift along y.
    pub ty: f32,
    /// 1 when the fit was accepted, 0 otherwise.
    pub valid: f32,
}

impl Fitted {
    /// The model in ring slot [FIT_SLOT] of the ring `words`.
    pub(super) fn from_ring(words: &[f32]) -> Self {
        let base = (FIT_SLOT * MODEL_WORDS) as usize;

        Self {
            a: words[base],
            b: words[base + 1],
            tx: words[base + 2],
            ty: words[base + 3],
            valid: words[base + 4],
        }
    }

    fn assert_matches(&self, expected: Similarity) {
        assert_eq!(self.valid, 1.0, "the fit should be accepted, got {self:?}");

        let a_error = (self.a as f64 - expected.a).abs();
        let b_error = (self.b as f64 - expected.b).abs();
        let tx_error = (self.tx as f64 - expected.tx).abs();
        let ty_error = (self.ty as f64 - expected.ty).abs();
        assert!(
            a_error < RATIO_TOLERANCE,
            "a off by {a_error}: {self:?} vs {expected:?}"
        );
        assert!(
            b_error < RATIO_TOLERANCE,
            "b off by {b_error}: {self:?} vs {expected:?}"
        );
        assert!(
            tx_error < SHIFT_TOLERANCE,
            "tx off by {tx_error}: {self:?} vs {expected:?}"
        );
        assert!(
            ty_error < SHIFT_TOLERANCE,
            "ty off by {ty_error}: {self:?} vs {expected:?}"
        );
    }

    fn assert_identity_fallback(&self) {
        let expected = Fitted {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
            valid: 0.0,
        };
        assert_eq!(*self, expected);
    }
}

/// One block's winning SAD, window mean SAD and mean sample.
#[derive(Debug, Clone, Copy)]
pub(super) struct BlockStats {
    /// The winning SAD.
    pub best: f32,
    /// The mean SAD over the search window.
    pub mean: f32,
    /// The mean sample of the block.
    pub luma: f32,
}

/// A flat, dark block.
///
/// When every block carries it, each has the same contrast weight and only a block's vector
/// decides whether it can form a bar.
pub(super) const FLAT_DARK: BlockStats = BlockStats {
    best: 1.0,
    mean: 1.24,
    luma: 18.0 / 255.0,
};

/// A bright block whose match stands well out from its window.
pub(super) const DETAILED: BlockStats = BlockStats {
    best: 1.0,
    mean: 4.0,
    luma: 0.4,
};

/// One fit the checks run, with every input as plain values.
pub(super) struct FitCase<'a> {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// Each block's older-to-newer vector, the direction the fit reads.
    pub field: &'a [[i32; 2]],
    /// Each block's newer-to-older vector, which the fit never reads.
    pub other: &'a [[i32; 2]],
    /// Each block's SAD statistics.
    pub stats: &'a [BlockStats],
    /// The model in ring slot [PRIOR_SLOT], when the fit starts from one.
    pub prior: Option<Similarity>,
}

/// Fits one case on a backend and reads back the model in ring slot [FIT_SLOT].
pub(super) type FitRunner = fn(&FitCase) -> Fitted;

/// The producer's fit grid over a `width` by `height` frame, laid out on `align`.
pub(super) fn fit_grid(width: u32, height: u32, align: StorageAlign) -> MotionCtx {
    MotionCtx::new(
        FIT_BLKSIZE,
        FIT_STEP,
        FIT_SEARCH_RADIUS,
        FIT_LEVELS,
        width,
        height,
        align,
    )
}

/// The grid the checks build their fields on.
fn check_grid() -> MotionCtx {
    let align = StorageAlign::new(CHECK_ALIGN_BYTES);

    fit_grid(WIDTH, HEIGHT, align)
}

/// The position each block's vector is measured from, `origin + blksize / 2`.
fn block_centre(ctx: &MotionCtx, block: usize) -> (f64, f64) {
    let col = block as u32 % ctx.blocks_x;
    let row = block as u32 / ctx.blocks_x;
    let half = ctx.blksize as f64 / 2.0;
    let centre_x = (col * ctx.step) as f64 + half;
    let centre_y = (row * ctx.step) as f64 + half;

    (centre_x, centre_y)
}

pub(super) fn block_count(ctx: &MotionCtx) -> usize {
    (ctx.blocks_x * ctx.blocks_y) as usize
}

/// The rounded vector of each block when `model` maps its centre frame onto its neighbour.
pub(super) fn camera_field(ctx: &MotionCtx, model: Similarity) -> Vec<[i32; 2]> {
    let blocks = block_count(ctx);
    let mut field = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let (centre_x, centre_y) = block_centre(ctx, block);
        let (mapped_x, mapped_y) = model.apply(centre_x, centre_y);
        let mvx = (mapped_x - centre_x).round() as i32;
        let mvy = (mapped_y - centre_y).round() as i32;
        field.push([mvx, mvy]);
    }

    field
}

/// A vector between -12 and 12 per component, hashed from the block index and `seed`.
fn random_vector(block: usize, seed: u32) -> [i32; 2] {
    let unit_x = (hashed_unit(block as u32, seed) - 0.2) / 0.6;
    let unit_y = (hashed_unit(block as u32, seed + 1) - 0.2) / 0.6;
    let mvx = (unit_x * 24.99).floor() as i32 - 12;
    let mvy = (unit_y * 24.99).floor() as i32 - 12;

    [mvx, mvy]
}

pub(super) fn random_field(ctx: &MotionCtx, seed: u32) -> Vec<[i32; 2]> {
    let blocks = block_count(ctx);

    (0..blocks).map(|block| random_vector(block, seed)).collect()
}

/// One pair slot with both directions at their padded offsets.
pub(super) fn pair_words(
    ctx: &MotionCtx,
    older_to_newer: &[[i32; 2]],
    newer_to_older: &[[i32; 2]],
) -> Vec<i32> {
    let stride = ctx.pair_direction_stride() as usize;
    let mut values = vec![0i32; 2 * stride];
    let directions = [older_to_newer, newer_to_older];
    for (direction, field) in directions.iter().enumerate() {
        let start = direction * stride;
        let flat = field.as_flattened();
        values[start..start + flat.len()].copy_from_slice(flat);
    }

    values
}

/// The words of a ring holding `prior` in [PRIOR_SLOT] and nothing else.
pub(super) fn ring_words(prior: Option<Similarity>) -> Vec<f32> {
    let mut words = vec![0.0f32; (RING_DEPTH * MODEL_WORDS) as usize];
    if let Some(model) = prior {
        let base = (PRIOR_SLOT * MODEL_WORDS) as usize;
        words[base] = model.a as f32;
        words[base + 1] = model.b as f32;
        words[base + 2] = model.tx as f32;
        words[base + 3] = model.ty as f32;
        words[base + 4] = 1.0;
    }

    words
}

fn block_row(ctx: &MotionCtx, block: usize) -> u32 {
    block as u32 / ctx.blocks_x
}

/// The SAD buffer with `stats` for each block, laid out as the producer writes it.
pub(super) fn stats_words(ctx: &MotionCtx, stats: &[BlockStats]) -> Vec<f32> {
    let stride = ctx.conf_stride() as usize;
    let mut values = vec![0.0f32; 3 * stride];
    for (block, block_stats) in stats.iter().enumerate() {
        values[block] = block_stats.best;
        values[stride + block] = block_stats.mean;
        values[2 * stride + block] = block_stats.luma;
    }

    values
}

/// `stats(block)` for every block of `ctx`.
fn collect_stats(ctx: &MotionCtx, stats: impl Fn(usize) -> BlockStats) -> Vec<BlockStats> {
    let blocks = block_count(ctx);

    (0..blocks).map(stats).collect()
}

/// Fits `case` on CubeCL.
fn fit_on_cubecl(case: &FitCase) -> Fitted {
    let client = test_client();
    let align = StorageAlign::from_client(&client);
    let ctx = fit_grid(case.width, case.height, align);
    let pair_values = pair_words(&ctx, case.field, case.other);
    let pair_bytes = i32::as_bytes(&pair_values);
    let pairs = client.create_from_slice(pair_bytes);
    let sad_values = stats_words(&ctx, case.stats);
    let sad = upload(&client, &sad_values);
    let ring_values = ring_words(case.prior);
    let handle = upload(&client, &ring_values);
    let ring = ModelRing {
        handle,
        depth: RING_DEPTH,
    };
    let blocks = ctx.blocks_x * ctx.blocks_y;
    let scratch = FitScratch::new(&client, blocks);
    let prior_slot = case.prior.map(|_| PRIOR_SLOT);
    let field = FitField {
        field: &pairs,
        sad: &sad,
    };

    run_model_fit(
        &client,
        &ctx,
        case.width,
        case.height,
        field,
        &scratch,
        prior_slot,
        &ring,
        FIT_SLOT,
    );

    let words = read_f32(&client, ring.handle(), ring.words()).unwrap();
    Fitted::from_ring(&words)
}

/// Fits an older-to-newer field whose blocks carry `stats(block)`, with a random field in the other
/// direction.
fn fit_forward_with_stats(
    runner: FitRunner,
    ctx: &MotionCtx,
    field: &[[i32; 2]],
    stats: impl Fn(usize) -> BlockStats,
) -> Fitted {
    let other = random_field(ctx, 91);
    let stats = collect_stats(ctx, stats);
    let case = FitCase {
        width: WIDTH,
        height: HEIGHT,
        field,
        other: &other,
        stats: &stats,
        prior: None,
    };

    runner(&case)
}

/// Fits an older-to-newer field of [FLAT_DARK] blocks.
fn fit_forward(runner: FitRunner, ctx: &MotionCtx, field: &[[i32; 2]]) -> Fitted {
    fit_forward_with_stats(runner, ctx, field, |_| FLAT_DARK)
}

/// Fits an older-to-newer field of [FLAT_DARK] blocks next to `other`, from `prior`.
fn fit_flat_pairs(
    runner: FitRunner,
    ctx: &MotionCtx,
    field: &[[i32; 2]],
    other: &[[i32; 2]],
    prior: Option<Similarity>,
) -> Fitted {
    let stats = collect_stats(ctx, |_| FLAT_DARK);
    let case = FitCase {
        width: WIDTH,
        height: HEIGHT,
        field,
        other,
        stats: &stats,
        prior,
    };

    runner(&case)
}

/// A camera roll with a block group moving on its own over 30% of the blocks.
pub(super) fn field_with_independent_group(ctx: &MotionCtx, camera: Similarity) -> Vec<[i32; 2]> {
    let mut field = camera_field(ctx, camera);
    for (block, vector) in field.iter_mut().enumerate() {
        let col = block as u32 % ctx.blocks_x;
        let row = block as u32 / ctx.blocks_x;
        if col < 60 && row < 41 {
            *vector = [-12, 7];
        }
    }

    field
}

pub(super) fn check_recovers_a_known_roll_zoom_and_shift(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(2.5, 1.01, 6.0, -4.0);
    let field = camera_field(&ctx, camera);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_matches(camera);
}

#[test]
fn recovers_a_known_roll_zoom_and_shift() {
    check_recovers_a_known_roll_zoom_and_shift(fit_on_cubecl);
}

pub(super) fn check_rejects_an_independently_moving_block_group(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(1.5, 1.0, 5.0, 2.0);
    let field = field_with_independent_group(&ctx, camera);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_matches(camera);
}

#[test]
fn rejects_an_independently_moving_block_group() {
    check_rejects_an_independently_moving_block_group(fit_on_cubecl);
}

pub(super) fn check_a_uniform_zero_field_fits_identity(runner: FitRunner) {
    let ctx = check_grid();
    let field = vec![[0, 0]; block_count(&ctx)];

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_identity_fallback();
}

#[test]
fn a_uniform_zero_field_fits_identity() {
    check_a_uniform_zero_field_fits_identity(fit_on_cubecl);
}

pub(super) fn check_a_nonsense_field_falls_back_to_identity(runner: FitRunner) {
    let ctx = check_grid();
    let field = random_field(&ctx, 5);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_identity_fallback();
}

#[test]
fn a_nonsense_field_falls_back_to_identity() {
    check_a_nonsense_field_falls_back_to_identity(fit_on_cubecl);
}

/// A camera pan with still rows covering the top and bottom `band_rows` block rows.
pub(super) fn field_with_still_bands(ctx: &MotionCtx, camera: Similarity, band_rows: u32) -> Vec<[i32; 2]> {
    let mut field = camera_field(ctx, camera);
    for (block, vector) in field.iter_mut().enumerate() {
        let row = block as u32 / ctx.blocks_x;
        if row < band_rows || row >= ctx.blocks_y - band_rows {
            *vector = [0, 0];
        }
    }

    field
}

pub(super) fn check_a_static_border_band_does_not_anchor_the_fit(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(0.0, 1.0, 18.0, 3.0);
    // The bands cover most of the frame, so only finding them as bars keeps them from winning.
    let field = field_with_still_bands(&ctx, camera, 20);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_matches(camera);
}

#[test]
fn a_static_border_band_does_not_anchor_the_fit() {
    check_a_static_border_band_does_not_anchor_the_fit(fit_on_cubecl);
}

pub(super) fn check_accepts_a_roll_inside_15_degrees(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(14.0, 1.0, 0.0, 0.0);
    let field = camera_field(&ctx, camera);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_matches(camera);
}

#[test]
fn accepts_a_roll_inside_15_degrees() {
    check_accepts_a_roll_inside_15_degrees(fit_on_cubecl);
}

pub(super) fn check_fails_plausibility_beyond_15_degrees(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(20.0, 1.0, 0.0, 0.0);
    let field = camera_field(&ctx, camera);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_identity_fallback();
}

#[test]
fn fails_plausibility_beyond_15_degrees() {
    check_fails_plausibility_beyond_15_degrees(fit_on_cubecl);
}

/// A still field with a centred group of blocks moving `(6, -2)` over about `share` of the frame.
fn still_field_with_moving_group(ctx: &MotionCtx, share: f64) -> Vec<[i32; 2]> {
    let side = share.sqrt();
    let group_cols = (ctx.blocks_x as f64 * side).round() as u32;
    let group_rows = (ctx.blocks_y as f64 * side).round() as u32;
    let first_col = (ctx.blocks_x - group_cols) / 2;
    let first_row = (ctx.blocks_y - group_rows) / 2;
    let cols = first_col..first_col + group_cols;
    let rows = first_row..first_row + group_rows;

    let mut field = vec![[0, 0]; block_count(ctx)];
    for (block, vector) in field.iter_mut().enumerate() {
        let col = block as u32 % ctx.blocks_x;
        let row = block as u32 / ctx.blocks_x;
        if cols.contains(&col) && rows.contains(&row) {
            *vector = [6, -2];
        }
    }

    field
}

pub(super) fn check_a_moving_subject_on_a_still_camera_falls_back_to_identity(runner: FitRunner) {
    let ctx = check_grid();

    for share in [0.2, 0.3, 0.4] {
        let field = still_field_with_moving_group(&ctx, share);

        let fitted = fit_forward(runner, &ctx, &field);

        assert_eq!(fitted.valid, 0.0, "a {share} share was accepted as {fitted:?}");
    }
}

#[test]
fn a_moving_subject_on_a_still_camera_falls_back_to_identity() {
    check_a_moving_subject_on_a_still_camera_falls_back_to_identity(fit_on_cubecl);
}

pub(super) fn check_a_moving_layer_under_a_still_top_falls_back_to_identity(runner: FitRunner) {
    let ctx = check_grid();

    for share in [0.2, 0.3, 0.4, 0.5] {
        let layer_rows = (ctx.blocks_y as f64 * share).round() as u32;
        let first_row = ctx.blocks_y - layer_rows;
        let mut field = vec![[0, 0]; block_count(&ctx)];
        for (block, vector) in field.iter_mut().enumerate() {
            let row = block as u32 / ctx.blocks_x;
            if row >= first_row {
                *vector = [6, 0];
            }
        }

        let fitted = fit_forward(runner, &ctx, &field);

        assert_eq!(fitted.valid, 0.0, "a {share} layer was accepted as {fitted:?}");
    }
}

#[test]
fn a_moving_layer_under_a_still_top_falls_back_to_identity() {
    check_a_moving_layer_under_a_still_top_falls_back_to_identity(fit_on_cubecl);
}

pub(super) fn check_a_moving_strip_down_one_side_falls_back_to_identity(runner: FitRunner) {
    let ctx = check_grid();
    let strip_cols = (ctx.blocks_x as f64 * 0.3).round() as u32;
    let first_col = ctx.blocks_x - strip_cols;
    let mut field = vec![[0, 0]; block_count(&ctx)];
    for (block, vector) in field.iter_mut().enumerate() {
        let col = block as u32 % ctx.blocks_x;
        if col >= first_col {
            *vector = [6, 0];
        }
    }

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_identity_fallback();
}

#[test]
fn a_moving_strip_down_one_side_falls_back_to_identity() {
    check_a_moving_strip_down_one_side_falls_back_to_identity(fit_on_cubecl);
}

/// A camera pan with still columns covering the left and right 12% of the block columns.
pub(super) fn pillarboxed_field(ctx: &MotionCtx, camera: Similarity) -> Vec<[i32; 2]> {
    let mut field = camera_field(ctx, camera);
    let bar_cols = (ctx.blocks_x as f64 * 0.12).round() as u32;
    for (block, vector) in field.iter_mut().enumerate() {
        let col = block as u32 % ctx.blocks_x;
        if col < bar_cols || col >= ctx.blocks_x - bar_cols {
            *vector = [0, 0];
        }
    }

    field
}

pub(super) fn check_a_pillarboxed_pan_is_recovered(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(0.0, 1.0, 5.0, 1.0);
    let field = pillarboxed_field(&ctx, camera);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_matches(camera);
}

#[test]
fn a_pillarboxed_pan_is_recovered() {
    check_a_pillarboxed_pan_is_recovered(fit_on_cubecl);
}

/// A still field with a layer moving across the middle third of the block rows.
fn layer_between_bands(ctx: &MotionCtx) -> (Vec<[i32; 2]>, impl Fn(u32) -> bool + Copy) {
    let band_rows = (ctx.blocks_y as f64 * 0.33).floor() as u32;
    let first_layer_row = band_rows;
    let last_layer_row = ctx.blocks_y - band_rows;
    let in_layer = move |row: u32| row >= first_layer_row && row < last_layer_row;
    let mut field = vec![[0, 0]; block_count(ctx)];
    for (block, vector) in field.iter_mut().enumerate() {
        let row = block as u32 / ctx.blocks_x;
        if in_layer(row) {
            *vector = [6, 0];
        }
    }

    (field, in_layer)
}

/// [DETAILED] stats on the rows `in_layer` picks, and `band` on every other row.
fn banded_stats<'a>(
    ctx: &'a MotionCtx,
    in_layer: impl Fn(u32) -> bool + 'a,
    band: BlockStats,
) -> impl Fn(usize) -> BlockStats + 'a {
    move |block: usize| {
        let row = block_row(ctx, block);
        if in_layer(row) { DETAILED } else { band }
    }
}

pub(super) fn check_still_dark_bands_with_detail_are_not_bars(runner: FitRunner) {
    let ctx = check_grid();
    let (field, in_layer) = layer_between_bands(&ctx);
    let dark_detail = BlockStats {
        luma: 18.0 / 255.0,
        ..DETAILED
    };
    let stats = banded_stats(&ctx, in_layer, dark_detail);

    let flat_bands = fit_forward(runner, &ctx, &field);
    let detailed_bands = fit_forward_with_stats(runner, &ctx, &field, stats);

    assert_eq!(flat_bands.valid, 1.0, "premise: flat bands pass as bars");
    detailed_bands.assert_identity_fallback();
}

#[test]
fn still_dark_bands_with_detail_are_not_bars() {
    check_still_dark_bands_with_detail_are_not_bars(fit_on_cubecl);
}

pub(super) fn check_only_dark_flat_bands_are_bars(runner: FitRunner) {
    let ctx = check_grid();
    let (field, in_layer) = layer_between_bands(&ctx);
    // A contrast of 0.24 sits just inside the bar limit and still keeps about half its weight.
    let grey = BlockStats {
        luma: 0.5,
        ..FLAT_DARK
    };
    let grey_stats = banded_stats(&ctx, in_layer, grey);
    let black_stats = banded_stats(&ctx, in_layer, FLAT_DARK);

    let grey_bands = fit_forward_with_stats(runner, &ctx, &field, grey_stats);
    let black_bands = fit_forward_with_stats(runner, &ctx, &field, black_stats);

    grey_bands.assert_identity_fallback();
    assert_eq!(
        black_bands.valid, 1.0,
        "black bars should leave the layer, got {black_bands:?}"
    );
}

#[test]
fn only_dark_flat_bands_are_bars() {
    check_only_dark_flat_bands_are_bars(fit_on_cubecl);
}

pub(super) fn check_fails_plausibility_beyond_15_percent_zoom(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(0.0, 1.2, 0.0, 0.0);
    let field = camera_field(&ctx, camera);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_identity_fallback();
}

#[test]
fn fails_plausibility_beyond_15_percent_zoom() {
    check_fails_plausibility_beyond_15_percent_zoom(fit_on_cubecl);
}

pub(super) fn check_fails_plausibility_beyond_400_px_at_a_corner(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(0.0, 1.0, 410.0, 0.0);
    let field = camera_field(&ctx, camera);

    let fitted = fit_forward(runner, &ctx, &field);

    fitted.assert_identity_fallback();
}

#[test]
fn fails_plausibility_beyond_400_px_at_a_corner() {
    check_fails_plausibility_beyond_400_px_at_a_corner(fit_on_cubecl);
}

pub(super) fn check_weights_survive_high_grain(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(1.0, 1.0, 9.0, -3.0);
    let mut field = camera_field(&ctx, camera);
    // A block SAD at a mean error of 0.02 per pixel.
    let block_area = (ctx.blksize * ctx.blksize) as f32;
    let threshold = 0.02 * block_area;
    let mut sad = Vec::with_capacity(field.len());
    for (block, vector) in field.iter_mut().enumerate() {
        let col = block as u32 % ctx.blocks_x;
        let jitter = hashed_unit(block as u32, 33);
        let grain = threshold * (3.0 + 2.0 * jitter);

        // Half the blocks share one wrong vector, and only their SADs, three times the rest, mark them.
        if col >= 60 {
            *vector = [10, -8];
            sad.push(3.0 * grain);
        } else {
            sad.push(grain);
        }
    }

    // Each mean keeps FLAT_DARK's ratio to its best SAD, so every block has the same contrast and
    // only the SADs tell the groups apart.
    let mean_ratio = FLAT_DARK.mean / FLAT_DARK.best;
    let stats = |block: usize| BlockStats {
        best: sad[block],
        mean: sad[block] * mean_ratio,
        ..FLAT_DARK
    };
    let fitted = fit_forward_with_stats(runner, &ctx, &field, stats);

    fitted.assert_matches(camera);
}

#[test]
fn weights_survive_high_grain() {
    check_weights_survive_high_grain(fit_on_cubecl);
}

pub(super) fn check_a_stale_prior_does_not_bias_the_fit(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(-1.0, 1.0, -3.0, 2.0);
    let stale = Similarity::about_centre(4.0, 1.0, 30.0, 0.0);
    let field = field_with_independent_group(&ctx, camera);
    let other = random_field(&ctx, 23);

    let fitted = fit_flat_pairs(runner, &ctx, &field, &other, Some(stale));

    fitted.assert_matches(camera);
}

#[test]
fn a_stale_prior_does_not_bias_the_fit() {
    check_a_stale_prior_does_not_bias_the_fit(fit_on_cubecl);
}

pub(super) fn check_a_valid_prior_holds_the_fit_on_the_camera(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(1.0, 1.0, 9.0, -3.0);
    let previous = Similarity::about_centre(1.1, 1.0, 8.5, -3.0);
    let mut field = camera_field(&ctx, camera);
    for (block, vector) in field.iter_mut().enumerate() {
        let col = block as u32 % ctx.blocks_x;
        if col >= 48 {
            *vector = [10, -8];
        }
    }

    let other = random_field(&ctx, 29);

    let without_prior = fit_flat_pairs(runner, &ctx, &field, &other, None);
    let with_prior = fit_flat_pairs(runner, &ctx, &field, &other, Some(previous));

    let b_error = (without_prior.b as f64 - camera.b).abs();
    assert!(
        b_error > 0.01,
        "the majority group should win without a prior: {without_prior:?}"
    );
    with_prior.assert_matches(camera);
}

#[test]
fn a_valid_prior_holds_the_fit_on_the_camera() {
    check_a_valid_prior_holds_the_fit_on_the_camera(fit_on_cubecl);
}

pub(super) fn check_the_fit_is_bit_identical_across_runs(runner: FitRunner) {
    let ctx = check_grid();
    let camera = Similarity::about_centre(1.5, 1.0, 5.0, 2.0);
    let field = field_with_independent_group(&ctx, camera);

    let first = fit_forward(runner, &ctx, &field);
    let second = fit_forward(runner, &ctx, &field);

    let first_bits = [first.a, first.b, first.tx, first.ty, first.valid].map(f32::to_bits);
    let second_bits = [second.a, second.b, second.tx, second.ty, second.valid].map(f32::to_bits);
    assert_eq!(first_bits, second_bits);
}

#[test]
fn the_fit_is_bit_identical_across_runs() {
    check_the_fit_is_bit_identical_across_runs(fit_on_cubecl);
}

/// A smooth texture with no repeat inside the search window.
fn texture(x: f64, y: f64) -> f32 {
    let wave_one = (0.31 * x + 0.17 * y).sin();
    let wave_two = (0.13 * x - 0.29 * y).sin();
    let wave_three = (0.07 * x + 0.05 * y).sin();
    let value = 0.5 + 0.18 * wave_one + 0.14 * wave_two + 0.12 * wave_three;

    value as f32
}

/// A frame of [texture], with each pixel sampled where `model` came from in the older frame.
fn render_frame(model: Similarity) -> Vec<f32> {
    let backward = model.inverse();
    let mut frame = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (source_x, source_y) = backward.apply(x as f64, y as f64);
            frame.push(texture(source_x, source_y));
        }
    }

    frame
}

/// The camera the block-matched check renders.
fn block_matched_camera() -> Similarity {
    Similarity::about_centre(0.3, 1.002, 2.0, -1.5)
}

/// A field and its block stats, as a block search over two rendered frames wrote them.
pub(super) struct MatchedPair {
    /// Each block's older-to-newer vector.
    pub field: Vec<[i32; 2]>,
    /// Each block's newer-to-older vector.
    pub other: Vec<[i32; 2]>,
    /// Each block's SAD statistics.
    pub stats: Vec<BlockStats>,
}

/// Block-matches two frames [block_matched_camera] apart on CubeCL and reads back what the fit reads.
pub(super) fn block_matched_pair() -> MatchedPair {
    let client = test_client();
    let align = StorageAlign::from_client(&client);
    let ctx = MotionCtx::new(FIT_BLKSIZE, FIT_STEP, 8, 1, WIDTH, HEIGHT, align);
    let identity = Similarity::about_centre(0.0, 1.0, 0.0, 0.0);
    let camera = block_matched_camera();
    let older = render_frame(identity);
    let newer = render_frame(camera);

    let mut frames = older;
    frames.extend_from_slice(&newer);
    let pyramid = upload(&client, &frames);
    let neighbour_table = [1u32];
    let neighbour_bytes = u32::as_bytes(&neighbour_table);
    let neighbour_slots = client.create_from_slice(neighbour_bytes);
    let pair_len = 2 * ctx.pair_direction_stride() as usize;
    let pairs = zeroed_words(&client, pair_len);
    // The match writes both SADs. The mean sample stays bright, so no block can form a bar.
    let detailed = collect_stats(&ctx, |_| DETAILED);
    let sad_values = stats_words(&ctx, &detailed);
    let sad = upload(&client, &sad_values);

    let targets = MatchTargets {
        pyramid: &pyramid,
        frame_count: 2,
        centre_slot: 0,
        neighbour_slots: &neighbour_slots,
        neighbours: 1,
        mv_field: &pairs,
        mv_len: ctx.pair_direction_len() as usize,
        predictions: None,
        sad: Some(&sad),
    };
    run_block_search(&client, &ctx, WIDTH, HEIGHT, &targets);

    let pair_bytes = client.read_one(pairs).expect("the pair field reads back");
    let pair_values = i32::from_bytes(&pair_bytes);
    let sad_values = read_f32(&client, &sad, sad_values.len()).expect("the SADs read back");
    unpack_pair(&ctx, pair_values, &sad_values)
}

/// The per-block field, other field and stats of a pair slot and a SAD buffer laid out on `ctx`.
fn unpack_pair(ctx: &MotionCtx, pair_values: &[i32], sad_values: &[f32]) -> MatchedPair {
    let blocks = block_count(ctx);
    let direction_stride = ctx.pair_direction_stride() as usize;
    let conf_stride = ctx.conf_stride() as usize;
    let vector_at = |start: usize, block: usize| {
        let index = start + 2 * block;
        [pair_values[index], pair_values[index + 1]]
    };
    let stats_at = |block: usize| BlockStats {
        best: sad_values[block],
        mean: sad_values[conf_stride + block],
        luma: sad_values[2 * conf_stride + block],
    };

    let field = (0..blocks).map(|block| vector_at(0, block)).collect();
    let other = (0..blocks)
        .map(|block| vector_at(direction_stride, block))
        .collect();
    let stats = (0..blocks).map(stats_at).collect();

    MatchedPair { field, other, stats }
}

pub(super) fn check_a_block_matched_roll_and_shift_follows_the_field_sign(
    runner: FitRunner,
    pair: &MatchedPair,
) {
    let case = FitCase {
        width: WIDTH,
        height: HEIGHT,
        field: &pair.field,
        other: &pair.other,
        stats: &pair.stats,
        prior: None,
    };

    let fitted = runner(&case);

    let camera = block_matched_camera();
    fitted.assert_matches(camera);
}

#[test]
fn a_block_matched_roll_and_shift_follows_the_field_sign() {
    let pair = block_matched_pair();

    check_a_block_matched_roll_and_shift_follows_the_field_sign(fit_on_cubecl, &pair);
}

#[test]
fn the_roll_bound_is_the_tangent_of_15_degrees() {
    let expected = 15.0f32.to_radians().tan();

    assert!((MAX_ROLL_TAN - expected).abs() < 1e-6);
}
