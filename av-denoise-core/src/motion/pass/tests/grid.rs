use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVELS, PassParams};

#[test]
fn fine_grid_covers_1080p_at_stride_four() {
    let grid = PassGrid::for_level(1920, 1080, &FINE);
    assert_eq!((grid.blocks_x, grid.blocks_y), (480, 270));
}

#[test]
fn level_blocks_overlap_by_half() {
    let grid = PassGrid::for_level(256, 256, &LEVELS[0]);
    assert_eq!(grid.block_origin(0, 0), (-16, -16));
    assert_eq!(grid.block_origin(1, 0), (16, -16));
}

#[test]
fn partial_blocks_round_up() {
    let grid = PassGrid::for_level(100, 50, &LEVELS[2]);
    assert_eq!((grid.blocks_x, grid.blocks_y), (13, 7));
}

#[test]
fn decimation_scales_block_step_and_radius() {
    let coarse = LEVELS[0];
    assert_eq!(coarse.decimated_block(), 16);
    assert_eq!(coarse.decimated_step(), 8);
    assert_eq!(coarse.decimated_radius(), 3);
    assert_eq!(LEVELS[1].decimated_radius(), 1);
    assert_eq!(LEVELS[2].decimated_block(), 16);
}

#[test]
fn default_params_use_the_fitted_constants() {
    let params = PassParams::default();
    assert_eq!(params.lambda_flat, 2.0);
    assert_eq!(params.recalc_radius, 2);
    assert_eq!(params.lk_rounds, 3);
    assert_eq!(params.cut_factor, 8.0);
}
