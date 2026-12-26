use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LevelSpec};

#[test]
fn fine_grid_covers_1080p_at_stride_four() {
    let grid = PassGrid::for_level(1920, 1080, &FINE);
    assert_eq!((grid.blocks_x, grid.blocks_y), (480, 270));
}

#[test]
fn level_blocks_overlap_by_half() {
    let coarse = LevelSpec { block: 64, step: 32 };
    let grid = PassGrid::for_level(256, 256, &coarse);
    assert_eq!(grid.block_origin(0, 0), (-16, -16));
    assert_eq!(grid.block_origin(1, 0), (16, -16));
}

#[test]
fn partial_blocks_round_up() {
    let level = LevelSpec { block: 16, step: 8 };
    let grid = PassGrid::for_level(100, 50, &level);
    assert_eq!((grid.blocks_x, grid.blocks_y), (13, 7));
}
