use crate::nl4d::MotionSnapshot;
use crate::nl4d::harness::score::{covering_blocks, score};
use crate::nl4d::harness::synth::Clip;

/// A 32x32 clip at radius 1 whose truth toward k = +1 is a uniform `[3, 1]`, with nothing
/// occluded.
fn uniform_clip() -> Clip {
    let (width, height) = (32u32, 32u32);
    let pixels = (width * height) as usize;

    Clip {
        width,
        height,
        radius: 1,
        frames: vec![vec![0.5; pixels]; 3],
        truth: vec![vec![[-3.0, -1.0]; pixels], vec![[3.0, 1.0]; pixels]],
        occluded: vec![vec![false; pixels]; 2],
        expected_cuts: vec![false; 2],
    }
}

/// One vector for every block of every neighbour.
fn uniform_snapshot(vector_x: i32, vector_y: i32) -> MotionSnapshot {
    let (blocks_x, blocks_y) = (4u32, 4u32);
    let blocks = (blocks_x * blocks_y) as usize;

    MotionSnapshot {
        blocks_x,
        blocks_y,
        step: 8,
        blksize: 16,
        offsets: vec![-1, 1],
        vectors: vec![
            vec![[-vector_x, -vector_y]; blocks],
            vec![[vector_x, vector_y]; blocks],
        ],
        confidence: vec![vec![0.9; blocks]; 2],
    }
}

#[test]
#[should_panic(expected = "neighbour count must match")]
fn score_asserts_the_snapshots_neighbour_count_matches_the_clips_truth() {
    let mut snapshot = uniform_snapshot(3, 1);
    snapshot.vectors.truncate(1);
    snapshot.confidence.truncate(1);

    let clip = uniform_clip();
    score(&clip, &snapshot, 2);
}

#[test]
#[should_panic(expected = "same neighbour count and convention")]
fn score_asserts_vectors_and_confidence_carry_the_same_neighbour_count() {
    let mut snapshot = uniform_snapshot(3, 1);
    snapshot.confidence.pop();

    let clip = uniform_clip();
    score(&clip, &snapshot, 2);
}

#[test]
fn covering_blocks_for_the_default_geometry() {
    // At blksize 16 and step 8, the patch at 0 is covered by block 0 only, the patch at 8 by
    // blocks 0 and 1, and the patch at 16 by blocks 1 and 2.
    let at_zero = covering_blocks(0, 16, 8, 8);
    let at_eight = covering_blocks(8, 16, 8, 8);
    let at_sixteen = covering_blocks(16, 16, 8, 8);
    // step == blksize gives exactly one block.
    let step_equals_blksize = covering_blocks(24, 8, 8, 8);
    // The upper end clamps to the grid.
    let clamped = covering_blocks(56, 16, 8, 7);

    assert_eq!(at_zero, (0, 0));
    assert_eq!(at_eight, (0, 1));
    assert_eq!(at_sixteen, (1, 2));
    assert_eq!(step_equals_blksize, (3, 3));
    assert_eq!(clamped, (6, 6));
}

#[test]
fn a_straddling_patch_at_step_equal_blksize_falls_back_to_the_corner_block() {
    // The patch spans 10..18, which neither block 0..16 nor block 16..32 fully contains.
    let covering = covering_blocks(10, 16, 16, 8);
    assert_eq!(covering, (0, 0));
}

#[test]
fn an_exact_field_scores_every_patch_in_window_with_zero_error() {
    let clip = uniform_clip();
    let snapshot = uniform_snapshot(3, 1);
    let scores = score(&clip, &snapshot, 2);
    assert!(scores.plain.patches > 0);
    assert_eq!(scores.boundary.patches, 0);
    assert_eq!(scores.occluded.patches, 0);
    assert_eq!(scores.plain.in_window_rate_corner(), 1.0);
    assert_eq!(scores.plain.in_window_rate_covering(), 1.0);
    assert_eq!(scores.plain.epe_mean(), 0.0);
    assert!((scores.plain.confidence_median() - 0.9).abs() < 1e-6);
}

#[test]
fn an_error_past_the_refine_window_scores_out_of_window() {
    // Off by 3 on x, so refine 2 puts it out of window with an endpoint error of 3.
    let clip = uniform_clip();
    let snapshot = uniform_snapshot(6, 1);
    let scores = score(&clip, &snapshot, 2);
    assert_eq!(scores.plain.in_window_rate_corner(), 0.0);
    assert!((scores.plain.epe_mean() - 3.0).abs() < 1e-6);
    assert!((scores.plain.epe_p95() - 3.0).abs() < 1e-6);

    let scores = score(&clip, &snapshot, 3);
    assert_eq!(scores.plain.in_window_rate_corner(), 1.0);
}

#[test]
fn the_covering_reading_takes_the_best_covering_block() {
    // Every other block is wrong, so patches whose corner block is wrong still count in the
    // covering reading through another block.
    let mut snapshot = uniform_snapshot(3, 1);
    for block_y in 0..4u32 {
        for block_x in 0..4u32 {
            if (block_x + block_y) % 2 == 0 {
                snapshot.vectors[1][(block_y * 4 + block_x) as usize] = [30, 30];
            }
        }
    }

    let clip = uniform_clip();
    let scores = score(&clip, &snapshot, 2);
    let covering_rate = scores.plain.in_window_rate_covering();
    let corner_rate = scores.plain.in_window_rate_corner();
    assert!(covering_rate > corner_rate);
}

#[test]
fn boundary_and_occluded_patches_are_classified_by_the_truth() {
    let mut clip = uniform_clip();
    let width = clip.width as usize;

    // A vertical motion boundary at x = 16 toward k = +1.
    for y in 0..32usize {
        for x in 16..32usize {
            clip.truth[1][y * width + x] = [0.0, 0.0];
        }
    }

    // Pixel column 20 occluded toward k = +1.
    for y in 0..32usize {
        clip.occluded[1][y * width + 20] = true;
    }

    let snapshot = uniform_snapshot(3, 1);
    let scores = score(&clip, &snapshot, 2);
    assert!(
        scores.boundary.patches > 0,
        "patches straddling x = 16 are boundary patches"
    );
    assert!(
        scores.occluded.patches > 0,
        "patches touching column 20 are occluded"
    );
    assert!(scores.plain.patches > 0);
}

#[test]
fn cut_lags_track_hits_misses_false_cuts_and_skip_epe() {
    let mut clip = uniform_clip();
    clip.expected_cuts = vec![false, true];

    let mut snapshot = uniform_snapshot(3, 1);
    // Neighbour 0 is non-cut with high confidence; neighbour 1 is cut with negative confidence.
    snapshot.confidence[0].fill(0.9);
    snapshot.confidence[1].fill(-1.0);
    snapshot.vectors[1].fill([99, 99]);

    let hit_score = score(&clip, &snapshot, 2);
    assert_eq!(hit_score.cut_hits, 1);
    assert_eq!(hit_score.cut_misses, 0);
    assert_eq!(hit_score.false_cuts, 0);
    // EPE must only come from neighbour 0 (zero error), skipping the cut lag's [99, 99].
    assert_eq!(hit_score.plain.epe_mean(), 0.0);

    // Now flip confidences: neighbour 0 falsely flagged cut, neighbour 1 missed cut.
    snapshot.confidence[0].fill(-1.0);
    snapshot.confidence[1].fill(0.8);
    let miss_score = score(&clip, &snapshot, 2);
    assert_eq!(miss_score.cut_hits, 0);
    assert_eq!(miss_score.cut_misses, 1);
    assert_eq!(miss_score.false_cuts, 1);
}
