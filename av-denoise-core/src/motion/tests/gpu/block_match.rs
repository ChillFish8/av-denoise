use super::match_runner::GpuRunner;
use crate::engine::align::StorageAlign;
#[cfg(feature = "vulkan")]
use crate::gpu::GpuApi;
use crate::gpu::shader_index::{
    MC_BLOCK_MATCH_COARSE_DEEP,
    MC_BLOCK_MATCH_COARSE_REFIT,
    MC_BLOCK_MATCH_COARSE_SERIAL_PROBE,
    MC_BLOCK_MATCH_FINE_REFINE,
    MC_BLOCK_MATCH_FINE_SAD,
    MC_BLOCK_MATCH_FINE_SAD_MODEL,
    MC_BLOCK_MATCH_FINE_SERIAL_PROBE,
};
use crate::gpu::{GpuClient, KernelEntry};
use crate::motion::MotionCtx;
use crate::motion::block_match::coarse_level;
use crate::motion::gpu::block_match::{coarse_variant, fine_variant};
use crate::motion::tests::argmin::{
    Content,
    FINE_SHAPES,
    PRODUCER_SHAPE,
    check_coarse_matches_the_serial_scan,
    check_fine_matches_the_serial_scan,
};
use crate::motion::tests::block_match::{
    check_coarse_flat_region_tie_resolves_to_zero_motion,
    check_fine_argmin_finds_clean_shift,
    check_fine_exact_sad_uniform_mismatch,
    check_fine_flat_region_tie_resolves_to_zero_motion,
};
use crate::motion::tests::runner::{COARSE_PROFILES, REFIT_PROFILE};
#[cfg(feature = "vulkan")]
use crate::testing::probe_runs_pinned;

/// The radius the motion refine searches around its seed.
const REFINE_RADIUS: u32 = 1;

/// Frame slots in the pyramid, the centre's included.
const FRAME_COUNT: u32 = 4;

#[test]
fn block_match_fine_exact_sad_uniform_mismatch_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_exact_sad_uniform_mismatch(&runner);
}

#[test]
fn block_match_fine_argmin_finds_clean_shift_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_argmin_finds_clean_shift(&runner);
}

#[test]
fn block_match_fine_flat_region_tie_resolves_to_zero_motion_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_flat_region_tie_resolves_to_zero_motion(&runner);
}

#[test]
fn block_match_coarse_flat_region_tie_resolves_to_zero_motion_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_flat_region_tie_resolves_to_zero_motion(&runner);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_flat_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Flat, &FINE_SHAPES);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_periodic_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Periodic, &FINE_SHAPES);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_textured_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Textured, &FINE_SHAPES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_flat_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Flat, &COARSE_PROFILES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_periodic_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Periodic, &COARSE_PROFILES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_textured_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Textured, &COARSE_PROFILES);
}

/// The probe entry runs the producer's fine search on a subgroup wider than its workgroup, which
/// forces the serial scan.
#[test]
fn argmin_serial_fallback_matches_on_rust_gpu() {
    let probe = &MC_BLOCK_MATCH_FINE_SERIAL_PROBE;
    let runner = GpuRunner::with_fine_entry(probe);
    let client = runner.client();
    if !probe_can_run(client, probe) {
        return;
    }

    for content in [Content::Flat, Content::Periodic, Content::Textured] {
        check_fine_matches_the_serial_scan(&runner, content, &[PRODUCER_SHAPE]);
    }
}

/// The probe entry runs the refit coarse search on a subgroup wider than its workgroup, which
/// forces the serial scan.
#[test]
fn coarse_argmin_serial_fallback_matches_on_rust_gpu() {
    let probe = &MC_BLOCK_MATCH_COARSE_SERIAL_PROBE;
    let runner = GpuRunner::with_coarse_entry(probe);
    let client = runner.client();
    if !probe_can_run(client, probe) {
        return;
    }

    for content in [Content::Flat, Content::Periodic, Content::Textured] {
        check_coarse_matches_the_serial_scan(&runner, content, &[REFIT_PROFILE]);
    }
}

/// Whether `client` can run `probe` on the subgroup size it pins.
///
/// A Vulkan device needs to pin wave64, and the test is skipped without it. Metal never pins a
/// size, so its probes run on the driver's width.
#[cfg_attr(
    not(feature = "vulkan"),
    expect(unused_variables, reason = "only Vulkan pins sizes")
)]
fn probe_can_run(client: &GpuClient, probe: &KernelEntry) -> bool {
    #[cfg(feature = "vulkan")]
    if client.api() == GpuApi::Vulkan {
        return probe_runs_pinned(client, probe);
    }

    true
}

/// One production search a parity case runs.
#[derive(Debug, Clone, Copy)]
enum ParitySearch {
    /// The camera producer's deep match, a three-level search with a wide coarse window.
    Deep,
    /// The camera producer's refit match, a two-level search around each camera model.
    Refit,
    /// The motion refine, one pixel around each seed already in the field.
    Refine,
}

const PARITY_SEARCHES: [ParitySearch; 3] = [ParitySearch::Deep, ParitySearch::Refit, ParitySearch::Refine];

impl ParitySearch {
    fn ctx(self, width: u32, height: u32, align: StorageAlign) -> MotionCtx {
        match self {
            ParitySearch::Deep => {
                let ctx = MotionCtx::new(16, 8, 4, 3, width, height, align);
                ctx.with_coarse_search(12, 2)
            },
            ParitySearch::Refit => MotionCtx::new(16, 8, 4, 2, width, height, align),
            ParitySearch::Refine => {
                let ctx = MotionCtx::new(8, 4, 4, 1, width, height, align);
                ctx.single_level(REFINE_RADIUS)
            },
        }
    }

    fn reads_predictions(self) -> bool {
        matches!(self, ParitySearch::Refit)
    }

    fn writes_sad(self) -> bool {
        !matches!(self, ParitySearch::Refine)
    }
}

#[test]
fn parity_covers_every_block_match_entry() {
    let align = StorageAlign::new(32);
    let mut covered = Vec::new();

    for search in PARITY_SEARCHES {
        let ctx = search.ctx(1920, 1080, align);
        let model_candidate = search.reads_predictions();

        if let Some(level) = coarse_level(&ctx, 1920, 1080, FRAME_COUNT) {
            let coarse = coarse_variant(&level, ctx.coarse_search_radius, model_candidate);
            let coarse = coarse.expect("every parity coarse search has an entry");
            covered.push(coarse.kernel.name);
        }

        let fine = fine_variant(
            ctx.blksize,
            ctx.search_radius,
            search.writes_sad(),
            model_candidate,
        );
        let fine = fine.expect("every parity fine search has an entry");
        covered.push(fine.kernel.name);
    }

    let mut every = vec![
        MC_BLOCK_MATCH_COARSE_DEEP.name,
        MC_BLOCK_MATCH_COARSE_REFIT.name,
        MC_BLOCK_MATCH_FINE_REFINE.name,
        MC_BLOCK_MATCH_FINE_SAD.name,
        MC_BLOCK_MATCH_FINE_SAD_MODEL.name,
    ];
    covered.sort_unstable();
    covered.dedup();
    every.sort_unstable();
    assert_eq!(covered, every);
}
