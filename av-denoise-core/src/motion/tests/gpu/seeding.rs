use super::match_runner::GpuRunner;
use crate::motion::tests::seeding::check_coarse_seeding_covers_ragged_last_block;

#[test]
fn coarse_seeding_covers_ragged_last_block_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_seeding_covers_ragged_last_block(&runner);
}
