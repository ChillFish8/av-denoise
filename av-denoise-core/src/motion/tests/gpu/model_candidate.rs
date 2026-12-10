use super::match_runner::GpuRunner;
use crate::motion::tests::model_candidate::{
    check_a_coarse_model_at_the_window_edge_adds_no_window,
    check_a_coarse_model_at_the_window_edge_on_y_adds_no_window,
    check_a_model_inside_the_seed_window_gives_the_seed_only_result,
    check_a_model_inside_the_seed_window_on_y_gives_the_seed_only_result,
    check_a_model_one_past_the_seed_window_on_y_searches_its_own_window,
    check_a_model_one_past_the_seed_window_searches_its_own_window,
    check_a_pan_beyond_reach_takes_the_model_candidate,
    check_a_slightly_lower_sad_takes_the_model_candidate,
    check_a_static_overlay_on_a_pan_keeps_its_own_seed,
    check_an_exact_tie_keeps_the_existing_seed,
    check_an_identity_prediction_keeps_a_non_zero_seed,
    check_each_neighbour_reads_its_own_prediction,
    check_roll_predictions_differ_per_block,
    check_static_content_keeps_the_existing_seed,
    check_the_block_search_follows_a_pan_beyond_reach_with_predictions,
    check_the_coarse_pass_centres_on_the_model,
    check_the_coarse_pass_keeps_zero_on_static_content,
    check_the_sad_output_stays_untouched_when_off,
    check_the_window_mean_averages_every_offset,
    check_the_winning_sad_lands_in_each_neighbours_slice,
};

#[test]
fn a_pan_beyond_reach_takes_the_model_candidate_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_pan_beyond_reach_takes_the_model_candidate(&runner);
}

#[test]
fn static_content_keeps_the_existing_seed_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_static_content_keeps_the_existing_seed(&runner);
}

#[test]
fn an_identity_prediction_keeps_a_non_zero_seed_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_an_identity_prediction_keeps_a_non_zero_seed(&runner);
}

#[test]
fn an_exact_tie_keeps_the_existing_seed_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_an_exact_tie_keeps_the_existing_seed(&runner);
}

#[test]
fn a_slightly_lower_sad_takes_the_model_candidate_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_slightly_lower_sad_takes_the_model_candidate(&runner);
}

#[test]
fn a_model_inside_the_seed_window_gives_the_seed_only_result_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_model_inside_the_seed_window_gives_the_seed_only_result(&runner);
}

#[test]
fn a_model_one_past_the_seed_window_searches_its_own_window_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_model_one_past_the_seed_window_searches_its_own_window(&runner);
}

#[test]
fn a_model_inside_the_seed_window_on_y_gives_the_seed_only_result_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_model_inside_the_seed_window_on_y_gives_the_seed_only_result(&runner);
}

#[test]
fn a_model_one_past_the_seed_window_on_y_searches_its_own_window_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_model_one_past_the_seed_window_on_y_searches_its_own_window(&runner);
}

#[test]
fn a_static_overlay_on_a_pan_keeps_its_own_seed_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_static_overlay_on_a_pan_keeps_its_own_seed(&runner);
}

#[test]
fn each_neighbour_reads_its_own_prediction_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_each_neighbour_reads_its_own_prediction(&runner);
}

#[test]
fn roll_predictions_differ_per_block_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_roll_predictions_differ_per_block(&runner);
}

#[test]
fn the_winning_sad_lands_in_each_neighbours_slice_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_the_winning_sad_lands_in_each_neighbours_slice(&runner);
}

#[test]
fn the_window_mean_averages_every_offset_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_the_window_mean_averages_every_offset(&runner);
}

#[test]
fn the_sad_output_stays_untouched_when_off_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_the_sad_output_stays_untouched_when_off(&runner);
}

#[test]
fn the_coarse_pass_centres_on_the_model_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_the_coarse_pass_centres_on_the_model(&runner);
}

#[test]
fn the_coarse_pass_keeps_zero_on_static_content_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_the_coarse_pass_keeps_zero_on_static_content(&runner);
}

#[test]
fn a_coarse_model_at_the_window_edge_adds_no_window_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_coarse_model_at_the_window_edge_adds_no_window(&runner);
}

#[test]
fn a_coarse_model_at_the_window_edge_on_y_adds_no_window_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_a_coarse_model_at_the_window_edge_on_y_adds_no_window(&runner);
}

#[test]
fn the_block_search_follows_a_pan_beyond_reach_with_predictions_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_the_block_search_follows_a_pan_beyond_reach_with_predictions(&runner);
}
