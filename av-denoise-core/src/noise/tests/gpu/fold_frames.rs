use super::frames::open_rust_gpu;
use crate::noise::tests::fold_frames::{check_one_sided_flip, check_synthetic_folds, check_texture_folds};

#[test]
fn synthetic_folds_track_the_host_window_on_rust_gpu() {
    check_synthetic_folds(&open_rust_gpu);
}

#[test]
fn a_one_sided_flip_only_reaches_the_windows_that_hold_it_on_rust_gpu() {
    check_one_sided_flip(&open_rust_gpu);
}

#[test]
fn texture_folds_track_the_host_window_on_rust_gpu() {
    check_texture_folds(&open_rust_gpu);
}
