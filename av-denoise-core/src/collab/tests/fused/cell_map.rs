use super::noise_curve::assert_identical;
use super::{Aggregated, Setup, SetupCellMap, run_fused};
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::collab::tests::helpers::noisy_flat_field;

/// The side of the square frame most tests filter.
const SIDE: u32 = 64;

/// A side that is not a multiple of the cell size, so the last cell is partial.
const RAGGED_SIDE: u32 = 61;

/// The frame's raw sigma. Its product with 255 is exact in `f32`, so a map value of `n` times
/// [CODE_UNIT] divides back to exactly `n`.
const SIGMA: f32 = 1.0 / 64.0;

/// A threshold low enough that scaling it still changes which noise coefficients survive.
const LAMBDA: f32 = 1.0;

/// The map value that gives a luma threshold scale of 1.
const CODE_UNIT: f32 = SIGMA * 255.0;

/// The cell column the left half of a split map ends at.
const SPLIT_CELL: usize = 4;

fn setup_for(side: u32) -> Setup {
    let frame = noisy_flat_field(side, side, 0.5, 0.02);
    let mut setup = Setup::spatial_only(frame, side, side);
    setup.sigma = SIGMA;
    setup.lambda_ht = LAMBDA;

    setup
}

fn base_setup() -> Setup {
    setup_for(SIDE)
}

fn plain_run() -> Aggregated {
    let setup = base_setup();

    run_fused(&setup)
}

fn lambda_run(side: u32, lambda_ht: f32) -> Aggregated {
    let mut setup = setup_for(side);
    setup.lambda_ht = lambda_ht;

    run_fused(&setup)
}

fn constant_cells(side: u32, value: f32) -> Vec<f32> {
    let len = cell_map_len(side, side);

    vec![value; len]
}

fn mapped_run(side: u32, cells: Vec<f32>, sigma_scale: f32) -> Aggregated {
    let mut setup = setup_for(side);
    setup.cell_map = Some(SetupCellMap { cells, sigma_scale });

    run_fused(&setup)
}

fn mapped_constant(value: f32) -> Aggregated {
    let cells = constant_cells(SIDE, value);

    mapped_run(SIDE, cells, 1.0)
}

/// A map whose left cells hold `left` and whose right cells hold `right`, in threshold scales.
fn split_cells(left: f32, right: f32) -> Vec<f32> {
    let cells_per_side = SIDE.div_ceil(CELL_SIZE) as usize;
    let len = cell_map_len(SIDE, SIDE);
    let mut cells = Vec::with_capacity(len);
    for _row in 0..cells_per_side {
        for column in 0..cells_per_side {
            let scale = if column < SPLIT_CELL { left } else { right };
            cells.push(scale * CODE_UNIT);
        }
    }

    cells
}

fn mapped_split(left: f32, right: f32) -> Aggregated {
    let cells = split_cells(left, right);

    mapped_run(SIDE, cells, 1.0)
}

#[test]
fn an_all_nan_map_changes_nothing() {
    let plain = plain_run();

    let nan = mapped_constant(f32::NAN);
    assert_identical("nan map", &nan, &plain);

    let zero = mapped_constant(0.0);
    assert_identical("zero map", &zero, &plain);

    let negative = mapped_constant(-3.0);
    assert_identical("negative map", &negative, &plain);
}

#[test]
fn a_constant_map_sets_the_luma_scale() {
    let plain = plain_run();

    // With no curve and no colour gains the luma scale is 1, so doubling lambda doubles it.
    let want = lambda_run(SIDE, LAMBDA * 2.0);
    assert_ne!(want.accum, plain.accum, "doubling lambda changed nothing");

    let got = mapped_constant(2.0 * CODE_UNIT);

    assert_identical("map at twice the frame sigma", &got, &want);
}

#[test]
fn the_luma_scale_is_clamped_at_exactly_the_limits() {
    let above = mapped_constant(40.0 * CODE_UNIT);
    let at_ceiling = lambda_run(SIDE, LAMBDA * 6.0);
    assert_identical("far above the ceiling", &above, &at_ceiling);

    let below = mapped_constant(0.01 * CODE_UNIT);
    let at_floor = lambda_run(SIDE, LAMBDA * 0.1);
    assert_identical("far below the floor", &below, &at_floor);

    let inside_ceiling = mapped_constant(5.5 * CODE_UNIT);
    assert_ne!(
        inside_ceiling.accum, at_ceiling.accum,
        "a scale just inside the ceiling was clamped"
    );

    let inside_floor = mapped_constant(0.2 * CODE_UNIT);
    assert_ne!(
        inside_floor.accum, at_floor.accum,
        "a scale just inside the floor was clamped"
    );
}

/// Doubling the derived sigma and its scale together leaves the raw sigma, so the map still reads
/// as the same scale. The threshold still doubles, because the coefficient variance uses the scaled
/// sigma.
#[test]
fn sigma_scale_still_scales_a_mapped_threshold() {
    let cells = constant_cells(SIDE, 2.0 * CODE_UNIT);
    let doubled_cells = constant_cells(SIDE, 4.0 * CODE_UNIT);

    let mut base = base_setup();
    base.cell_map = Some(SetupCellMap {
        cells: cells.clone(),
        sigma_scale: 1.0,
    });
    let unscaled = run_fused(&base);

    let mut scaled = base_setup();
    scaled.sigma = SIGMA * 2.0;
    scaled.cell_map = Some(SetupCellMap {
        cells: cells.clone(),
        sigma_scale: 2.0,
    });
    let got = run_fused(&scaled);

    // The same threshold from the other side. The map reads as twice the scale of the raw sigma
    // at the doubled sigma.
    let mut unscaled_wide = base_setup();
    unscaled_wide.sigma = SIGMA * 2.0;
    unscaled_wide.cell_map = Some(SetupCellMap {
        cells: doubled_cells,
        sigma_scale: 1.0,
    });
    let want = run_fused(&unscaled_wide);
    assert_identical("sigma and scale doubled", &got, &want);
    assert_ne!(got.accum, unscaled.accum, "the threshold did not double");

    // Without the scale the doubled sigma halves the map's scale.
    let mut halved = base_setup();
    halved.sigma = SIGMA * 2.0;
    halved.cell_map = Some(SetupCellMap {
        cells,
        sigma_scale: 1.0,
    });
    let halved_run = run_fused(&halved);
    assert_ne!(
        halved_run.accum, got.accum,
        "the sigma scale divided out of nothing"
    );
}

#[test]
fn a_zero_sigma_scale_keeps_the_existing_scale() {
    let plain = plain_run();
    let cells = constant_cells(SIDE, 2.0 * CODE_UNIT);
    let zero_scale = mapped_run(SIDE, cells, 0.0);

    assert_identical("zero sigma scale", &zero_scale, &plain);
}

#[test]
fn the_map_blends_between_cell_centres() {
    // Both halves clamp where they are read alone, so only the patch centred on the boundary sees
    // the sum of the two cells.
    let low = 1.0 / 64.0;
    let high = 7.0;
    let blended = mapped_split(low, high);

    let same_sum = mapped_split(low * 2.0, high - low);
    assert_identical("equal midpoint", &blended, &same_sum);

    let other_sum = mapped_split(low, 6.5);
    assert_ne!(
        blended.accum, other_sum.accum,
        "the boundary patch ignored a cell"
    );
}

/// Cells without a value sit beside cells of scale 1, which is also the scale a patch keeps when
/// it reads no value. A read that does not renormalise over the valid taps comes out below 1.
#[test]
fn taps_without_a_value_do_not_dilute_the_read() {
    let cells_per_side = SIDE.div_ceil(CELL_SIZE) as usize;
    let len = cell_map_len(SIDE, SIDE);
    let mut cells = Vec::with_capacity(len);
    for row in 0..cells_per_side {
        for column in 0..cells_per_side {
            let value = if column % 2 == 1 {
                f32::NAN
            } else if row % 2 == 1 {
                0.0
            } else {
                CODE_UNIT
            };
            cells.push(value);
        }
    }

    let got = mapped_run(SIDE, cells, 1.0);
    let plain = plain_run();
    assert_identical("sparse map of scale 1", &got, &plain);

    let diluted = mapped_constant(0.5 * CODE_UNIT);
    assert_ne!(diluted.accum, plain.accum, "a diluted read matches the plain run");
}

/// Valid cells of scale 2 alternate with gaps. A patch between a valid cell and a gap reads 2, and
/// a patch on a gap keeps scale 1, so a NaN gap that is not skipped would read as no value and
/// differ from a zero gap.
#[test]
fn a_nan_tap_is_skipped_like_a_zero_tap() {
    let cells_per_side = SIDE.div_ceil(CELL_SIZE) as usize;
    let len = cell_map_len(SIDE, SIDE);
    let mut nan_gaps = Vec::with_capacity(len);
    let mut zero_gaps = Vec::with_capacity(len);
    for _row in 0..cells_per_side {
        for column in 0..cells_per_side {
            let valid = column % 2 == 0;
            nan_gaps.push(if valid { 2.0 * CODE_UNIT } else { f32::NAN });
            zero_gaps.push(if valid { 2.0 * CODE_UNIT } else { 0.0 });
        }
    }

    let nan_run = mapped_run(SIDE, nan_gaps, 1.0);
    let zero_run = mapped_run(SIDE, zero_gaps, 1.0);
    assert_identical("nan gaps against zero gaps", &nan_run, &zero_run);

    let plain = plain_run();
    assert_ne!(nan_run.accum, plain.accum, "the valid cells changed nothing");
}

#[test]
fn a_frame_that_is_not_a_multiple_of_the_cell_size_reads_its_partial_cells() {
    let want = lambda_run(RAGGED_SIDE, LAMBDA * 2.0);
    let cells = constant_cells(RAGGED_SIDE, 2.0 * CODE_UNIT);
    let got = mapped_run(RAGGED_SIDE, cells, 1.0);
    assert_identical("ragged frame, constant map", &got, &want);
    assert!(
        got.group_weight.iter().all(|weight| weight.is_finite()),
        "a group weight is not finite"
    );

    // The last column and row of cells are partial. Each side holds 61 pixels, so the last patch
    // reads the final cell with a weight above half.
    let cells_per_side = RAGGED_SIDE.div_ceil(CELL_SIZE) as usize;
    let mut edge_cells = constant_cells(RAGGED_SIDE, 2.0 * CODE_UNIT);
    for index in 0..cells_per_side {
        let last_row = (cells_per_side - 1) * cells_per_side + index;
        let last_column = index * cells_per_side + cells_per_side - 1;
        edge_cells[last_row] = 5.0 * CODE_UNIT;
        edge_cells[last_column] = 5.0 * CODE_UNIT;
    }

    let edge = mapped_run(RAGGED_SIDE, edge_cells, 1.0);
    assert!(
        edge.group_weight.iter().all(|weight| weight.is_finite()),
        "an edge group weight is not finite"
    );
    assert_ne!(edge.accum, got.accum, "the partial edge cells were not read");
}
