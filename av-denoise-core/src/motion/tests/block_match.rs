#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::argmin::{
    Content,
    FINE_SHAPES,
    PRODUCER_SHAPE,
    check_coarse_matches_the_serial_scan,
    check_fine_matches_the_serial_scan,
};
use super::frame_shifted_by;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::match_runner::Runner;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::runner::REFIT_PROFILE;
use super::runner::{
    COARSE_PROFILES,
    CoarseJob,
    CoarseProfile,
    CoarseShape,
    FineJob,
    FineShape,
    MatchRunner,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::engine::align::StorageAlign;
#[cfg(feature = "vulkan")]
use crate::gpu::GpuApi;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    MC_BLOCK_MATCH_COARSE_DEEP,
    MC_BLOCK_MATCH_COARSE_REFIT,
    MC_BLOCK_MATCH_COARSE_SERIAL_PROBE,
    MC_BLOCK_MATCH_FINE_REFINE,
    MC_BLOCK_MATCH_FINE_SAD,
    MC_BLOCK_MATCH_FINE_SAD_MODEL,
    MC_BLOCK_MATCH_FINE_SERIAL_PROBE,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuClient, KernelEntry};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::MotionCtx;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::block_match::{coarse_level, coarse_variant, fine_variant};
#[cfg(feature = "vulkan")]
use crate::testing::probe_runs_pinned;
use crate::tune::tests::fixtures::noisy_copy;

const BLKSIZE: u32 = 16;
const SEARCH_RADIUS: u32 = 4;

/// The neighbour table of a centre frame in slot 0 matched against slot 1.
const PAIR_SLOTS: [u32; 1] = [1];

fn pair_frames(centre: &[f32], neighbour: &[f32]) -> Vec<f32> {
    let mut frames = centre.to_vec();
    frames.extend_from_slice(neighbour);

    frames
}

/// Runs the fine block match over one block covering the whole frame.
///
/// It returns the winning motion vector and its SAD, with no seed and no pyramid.
fn run_fine_single_block(runner: &dyn MatchRunner, centre: &[f32], neighbour: &[f32]) -> (i32, i32, f32) {
    let level_len = (BLKSIZE * BLKSIZE) as usize;
    assert_eq!(centre.len(), level_len);
    assert_eq!(neighbour.len(), level_len);

    let frames = pair_frames(centre, neighbour);
    let field = [0i32; 2];
    // The winning SAD, then the window mean.
    let sad = [f32::NAN; 2];
    let job = FineJob {
        shape: FineShape {
            width: BLKSIZE,
            height: BLKSIZE,
            blksize: BLKSIZE,
            step: BLKSIZE,
            search_radius: SEARCH_RADIUS,
        },
        frames: &frames,
        slot_pixels: level_len as u32,
        centre_slot: 0,
        neighbour_slots: &PAIR_SLOTS,
        mv_stride: 2,
        conf_stride: 1,
        field: &field,
        use_seed: false,
        predictions: None,
        write_sad: true,
        sad: Some(&sad),
    };

    let output = runner.fine(&job);
    (output.vectors[0], output.vectors[1], output.sad[0])
}

/// Runs the coarse block match of `profile` over one block covering the whole level.
///
/// The block seeds one fine block, so the returned vector is the coarse offset times the scale.
fn run_coarse_single_block(
    runner: &dyn MatchRunner,
    profile: CoarseProfile,
    centre: &[f32],
    neighbour: &[f32],
) -> (i32, i32) {
    let blksize = profile.blksize;
    let level_len = (blksize * blksize) as usize;
    assert_eq!(centre.len(), level_len);
    assert_eq!(neighbour.len(), level_len);

    let frames = pair_frames(centre, neighbour);
    let field = [0i32; 2];
    let predictions = profile.identity_predictions(1);
    let job = CoarseJob {
        shape: CoarseShape {
            level_width: blksize,
            level_height: blksize,
            blksize,
            step: blksize,
            search_radius: profile.search_radius,
            scale: profile.scale,
            fine_blocks_x: 1,
            fine_blocks_y: 1,
            fine_step: blksize * profile.scale,
        },
        frames: &frames,
        level_offset: 0,
        slot_pixels: level_len as u32,
        centre_slot: 0,
        neighbour_slots: &PAIR_SLOTS,
        mv_stride: 2,
        field: &field,
        predictions: predictions.as_deref(),
    };

    let field = runner.coarse(&job);
    (field[0], field[1])
}

/// A racy shared-memory SAD reduction drops contributions and undercounts by orders of magnitude.
pub(crate) fn check_fine_exact_sad_uniform_mismatch(runner: &dyn MatchRunner) {
    let mismatch = 0.1f32;
    let pixels = (BLKSIZE * BLKSIZE) as usize;
    let centre = vec![0.25f32; pixels];
    let neighbour = vec![0.25f32 + mismatch; pixels];

    let expected_sad = pixels as f32 * mismatch;

    let (_, _, measured_sad) = run_fine_single_block(runner, &centre, &neighbour);

    assert!(
        (measured_sad - expected_sad).abs() < expected_sad * 0.01,
        "uniform |Δ|={mismatch} over a {BLKSIZE}x{BLKSIZE} block should give best_sad \
         = {expected_sad} (blksize²·d), measured {measured_sad}",
    );
}

/// The neighbour is the centre shifted by `(+2, +1)`, so the argmin must land exactly there.
///
/// Rich content keeps every other candidate's SAD strictly larger. The middle blocks of the grid
/// get the same clamped addressing the production dispatch uses. The SAD write is off.
pub(crate) fn check_fine_argmin_finds_clean_shift(runner: &dyn MatchRunner) {
    let width = 64u32;
    let height = 64u32;
    let shape = FineShape {
        width,
        height,
        blksize: BLKSIZE,
        step: BLKSIZE,
        search_radius: SEARCH_RADIUS,
    };

    let centre = noisy_copy(width, 0.5, 0.2, 123);
    let neighbour = frame_shifted_by(&centre, width, height, 2, 1);
    let frames = pair_frames(&centre, &neighbour);
    let mv_len = 2 * shape.blocks() as usize;
    let field = vec![0i32; mv_len];
    let job = FineJob {
        shape,
        frames: &frames,
        slot_pixels: width * height,
        centre_slot: 0,
        neighbour_slots: &PAIR_SLOTS,
        mv_stride: mv_len as u32,
        conf_stride: shape.blocks(),
        field: &field,
        use_seed: false,
        predictions: None,
        write_sad: false,
        sad: None,
    };

    let mv = runner.fine(&job).vectors;

    // The block and its search window sit `blksize` pixels from every edge, so no clamped read is
    // hit.
    let middle_block_x = 1u32;
    let middle_block_y = 1u32;
    let mv_index = ((middle_block_y * shape.blocks_x() + middle_block_x) * 2) as usize;
    assert_eq!(
        (mv[mv_index], mv[mv_index + 1]),
        (2, 1),
        "a clean (+2, +1) shift of the centre content should give exactly \
         MV=(2, 1) at blksize={BLKSIZE}/search_radius={SEARCH_RADIUS}, got ({}, {})",
        mv[mv_index],
        mv[mv_index + 1],
    );
}

/// Every candidate ties at a SAD of 0, and the raster scan reaches the window corner first.
pub(crate) fn check_fine_flat_region_tie_resolves_to_zero_motion(runner: &dyn MatchRunner) {
    let value = 0.5f32;
    let pixels = (BLKSIZE * BLKSIZE) as usize;
    let centre = vec![value; pixels];
    let neighbour = vec![value; pixels];

    let (mv_x, mv_y, best_sad) = run_fine_single_block(runner, &centre, &neighbour);

    assert_eq!(
        (mv_x, mv_y),
        (0, 0),
        "a flat region gives an exact SAD tie at every candidate, which must \
         resolve to the zero-motion seed, not the window corner \
         (-{SEARCH_RADIUS}, -{SEARCH_RADIUS}); got ({mv_x}, {mv_y})",
    );

    assert_eq!(best_sad, 0.0, "a flat region matches with a SAD of exactly 0");
}

/// A corner-biased tie here mis-seeds every fine block under it.
pub(crate) fn check_coarse_flat_region_tie_resolves_to_zero_motion(runner: &dyn MatchRunner) {
    let value = 0.5f32;

    for profile in COARSE_PROFILES {
        let pixels = (profile.blksize * profile.blksize) as usize;
        let centre = vec![value; pixels];
        let neighbour = vec![value; pixels];

        let (mv_x, mv_y) = run_coarse_single_block(runner, profile, &centre, &neighbour);

        let radius = profile.search_radius;
        assert_eq!(
            (mv_x, mv_y),
            (0, 0),
            "a flat region gives an exact SAD tie at every candidate, which the \
             coarse pass must resolve to the zero-motion candidate, not the window \
             corner (-{radius}, -{radius}); got ({mv_x}, {mv_y})",
        );
    }
}

/// The radius the motion refine searches around its seed.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const REFINE_RADIUS: u32 = 1;

/// Frame slots in the pyramid, the centre's included.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FRAME_COUNT: u32 = 4;

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn block_match_fine_exact_sad_uniform_mismatch_on_rust_gpu() {
    let runner = Runner::new();
    check_fine_exact_sad_uniform_mismatch(&runner);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn block_match_fine_argmin_finds_clean_shift_on_rust_gpu() {
    let runner = Runner::new();
    check_fine_argmin_finds_clean_shift(&runner);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn block_match_fine_flat_region_tie_resolves_to_zero_motion_on_rust_gpu() {
    let runner = Runner::new();
    check_fine_flat_region_tie_resolves_to_zero_motion(&runner);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn block_match_fine_flat_block_with_seed_resolves_to_centre_and_zero_mean_on_rust_gpu() {
    let runner = Runner::new();
    let pixels = (BLKSIZE * BLKSIZE) as usize;
    let centre = vec![0.4f32; pixels];
    let neighbour = vec![0.4f32; pixels];
    let frames = pair_frames(&centre, &neighbour);
    let field = [3i32, -2i32];
    let sad = [f32::NAN; 2];
    let job = FineJob {
        shape: FineShape {
            width: BLKSIZE,
            height: BLKSIZE,
            blksize: BLKSIZE,
            step: BLKSIZE,
            search_radius: SEARCH_RADIUS,
        },
        frames: &frames,
        slot_pixels: pixels as u32,
        centre_slot: 0,
        neighbour_slots: &PAIR_SLOTS,
        mv_stride: 2,
        conf_stride: 1,
        field: &field,
        use_seed: true,
        predictions: None,
        write_sad: true,
        sad: Some(&sad),
    };

    let output = runner.fine(&job);
    assert_eq!(
        (output.vectors[0], output.vectors[1]),
        (3, -2),
        "a flat block with a non-zero seed must resolve exact ties to the seed centre"
    );
    assert_eq!(output.sad[0], 0.0, "winning SAD on a flat block must be 0");
    assert_eq!(
        output.sad[1], 0.0,
        "online window mean SAD on a flat block must be 0"
    );
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn block_match_fine_online_window_mean_matches_uniform_mismatch_on_rust_gpu() {
    let runner = Runner::new();
    let mismatch = 0.1f32;
    let pixels = (BLKSIZE * BLKSIZE) as usize;
    let centre = vec![0.25f32; pixels];
    let neighbour = vec![0.25f32 + mismatch; pixels];
    let frames = pair_frames(&centre, &neighbour);
    let field = [0i32; 2];
    let sad = [f32::NAN; 2];
    let job = FineJob {
        shape: FineShape {
            width: BLKSIZE,
            height: BLKSIZE,
            blksize: BLKSIZE,
            step: BLKSIZE,
            search_radius: SEARCH_RADIUS,
        },
        frames: &frames,
        slot_pixels: pixels as u32,
        centre_slot: 0,
        neighbour_slots: &PAIR_SLOTS,
        mv_stride: 2,
        conf_stride: 1,
        field: &field,
        use_seed: false,
        predictions: None,
        write_sad: true,
        sad: Some(&sad),
    };

    let output = runner.fine(&job);
    let expected_sad = pixels as f32 * mismatch;
    let measured_mean = output.sad[1];
    assert!(
        (measured_mean - expected_sad).abs() < expected_sad * 1.0e-4,
        "uniform |Δ|={mismatch} should give window mean ≈ {expected_sad}, got {measured_mean}",
    );
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn block_match_coarse_flat_region_tie_resolves_to_zero_motion_on_rust_gpu() {
    let runner = Runner::new();
    check_coarse_flat_region_tie_resolves_to_zero_motion(&runner);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn fine_argmin_matches_the_serial_scan_on_flat_frames_on_rust_gpu() {
    let runner = Runner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Flat, &FINE_SHAPES);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn fine_argmin_matches_the_serial_scan_on_periodic_frames_on_rust_gpu() {
    let runner = Runner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Periodic, &FINE_SHAPES);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn fine_argmin_matches_the_serial_scan_on_textured_frames_on_rust_gpu() {
    let runner = Runner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Textured, &FINE_SHAPES);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn coarse_argmin_matches_the_serial_scan_on_flat_frames_on_rust_gpu() {
    let runner = Runner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Flat, &COARSE_PROFILES);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn coarse_argmin_matches_the_serial_scan_on_periodic_frames_on_rust_gpu() {
    let runner = Runner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Periodic, &COARSE_PROFILES);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn coarse_argmin_matches_the_serial_scan_on_textured_frames_on_rust_gpu() {
    let runner = Runner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Textured, &COARSE_PROFILES);
}

/// The probe entry runs the producer's fine search on a subgroup wider than its workgroup, which
/// forces the serial scan.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn argmin_serial_fallback_matches_on_rust_gpu() {
    let probe = &MC_BLOCK_MATCH_FINE_SERIAL_PROBE;
    let runner = Runner::with_fine_entry(probe);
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn coarse_argmin_serial_fallback_matches_on_rust_gpu() {
    let probe = &MC_BLOCK_MATCH_COARSE_SERIAL_PROBE;
    let runner = Runner::with_coarse_entry(probe);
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Debug, Clone, Copy)]
enum ParitySearch {
    /// The camera producer's deep match, a three-level search with a wide coarse window.
    Deep,
    /// The camera producer's refit match, a two-level search around each camera model.
    Refit,
    /// The motion refine, one pixel around each seed already in the field.
    Refine,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
const PARITY_SEARCHES: [ParitySearch; 3] = [ParitySearch::Deep, ParitySearch::Refit, ParitySearch::Refine];

#[cfg(any(feature = "vulkan", feature = "metal"))]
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

#[cfg(any(feature = "vulkan", feature = "metal"))]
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
