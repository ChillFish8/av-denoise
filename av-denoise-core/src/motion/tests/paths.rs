#[expect(unused_imports, reason = "naming each kernel path is the check")]
use crate::bench_api::kernels::motion::{
    BLOCK_MATCH_THREADS,
    mc_block_match_coarse,
    mc_block_match_fine,
    mc_downscale,
    mc_extract_luma,
    mc_map_luma_fields,
    mc_warp,
};
use crate::{bench_api, nlmeans};

#[test]
fn the_public_motion_paths_resolve() {
    let _mode: nlmeans::MotionCompensationMode = bench_api::motion::MotionCompensationMode::None;
    let _levels = bench_api::motion::MAX_PYRAMID_LEVELS;
}
