use super::run::RustGpuPasses;
use crate::motion::pass::tests::coarse::{
    check_a_fast_object_on_a_still_background_is_tracked,
    check_a_pan_matches_today,
    check_a_still_scene_matches_the_pass_without_the_coarse_level,
};

#[test]
fn a_fast_object_on_a_still_background_is_tracked_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_fast_object_on_a_still_background_is_tracked(&backend);
}

#[test]
fn a_still_scene_matches_the_pass_without_the_coarse_level_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_still_scene_matches_the_pass_without_the_coarse_level(&backend);
}

#[test]
fn a_pan_matches_today_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_pan_matches_today(&backend);
}
