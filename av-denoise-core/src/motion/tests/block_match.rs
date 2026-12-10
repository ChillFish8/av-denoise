use super::frame_shifted_by;
use super::runner::{
    COARSE_PROFILES,
    CoarseJob,
    CoarseProfile,
    CoarseShape,
    CubeclRunner,
    FineJob,
    FineShape,
    MatchRunner,
};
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

#[test]
fn block_match_fine_exact_sad_uniform_mismatch() {
    let runner = CubeclRunner::new();
    check_fine_exact_sad_uniform_mismatch(&runner);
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

#[test]
fn block_match_fine_argmin_finds_clean_shift() {
    let runner = CubeclRunner::new();
    check_fine_argmin_finds_clean_shift(&runner);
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

#[test]
fn block_match_fine_flat_region_tie_resolves_to_zero_motion() {
    let runner = CubeclRunner::new();
    check_fine_flat_region_tie_resolves_to_zero_motion(&runner);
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

#[test]
fn block_match_coarse_flat_region_tie_resolves_to_zero_motion() {
    let runner = CubeclRunner::new();
    check_coarse_flat_region_tie_resolves_to_zero_motion(&runner);
}
