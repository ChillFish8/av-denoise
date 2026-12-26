use super::synth::Clip;
use crate::collab::PATCH_SIZE;
use crate::collab::geometry::{ref_pos, refs_along};
use crate::nl4d::MotionSnapshot;

/// The inclusive range of blocks whose span contains the patch starting at `patch_start`.
///
/// Each block spans `b * step..b * step + blksize`, and the range is clamped to the grid. When
/// `step == blksize` and the patch straddles a tile boundary, no block contains it, so the corner
/// block is returned as the best available.
pub fn covering_blocks(patch_start: u32, blksize: u32, step: u32, blocks: u32) -> (u32, u32) {
    let last_block = (patch_start / step).min(blocks - 1);
    let first_block = if patch_start + PATCH_SIZE <= blksize {
        0
    } else {
        (patch_start + PATCH_SIZE - blksize).div_ceil(step)
    };

    (first_block.min(last_block), last_block)
}

/// How a patch's ground truth classifies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchKind {
    Plain,
    Boundary,
    Occluded,
}

/// Aggregated results for one patch kind.
#[derive(Debug, Clone, Default)]
pub struct KindScore {
    pub patches: usize,
    pub in_window_corner: usize,
    pub in_window_covering: usize,
    pub epe: Vec<f32>,
    pub confidence: Vec<f32>,
}

impl KindScore {
    pub fn in_window_rate_corner(&self) -> f64 {
        if self.patches == 0 {
            0.0
        } else {
            self.in_window_corner as f64 / self.patches as f64
        }
    }

    pub fn in_window_rate_covering(&self) -> f64 {
        if self.patches == 0 {
            0.0
        } else {
            self.in_window_covering as f64 / self.patches as f64
        }
    }

    pub fn epe_mean(&self) -> f64 {
        if self.epe.is_empty() {
            0.0
        } else {
            self.epe.iter().map(|&error| error as f64).sum::<f64>() / self.epe.len() as f64
        }
    }

    pub fn epe_p95(&self) -> f64 {
        percentile(&self.epe, 0.95)
    }

    pub fn confidence_median(&self) -> f64 {
        percentile(&self.confidence, 0.5)
    }
}

fn percentile(values: &[f32], quantile: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).expect("no NaN in scores"));
    let index = ((sorted.len() - 1) as f64 * quantile).round() as usize;

    sorted[index] as f64
}

/// The full score of one field against one clip.
#[derive(Debug, Clone, Default)]
pub struct Score {
    pub plain: KindScore,
    pub boundary: KindScore,
    pub occluded: KindScore,
    pub cut_hits: usize,
    pub cut_misses: usize,
    pub false_cuts: usize,
}

impl Score {
    fn kind_mut(&mut self, kind: PatchKind) -> &mut KindScore {
        match kind {
            PatchKind::Plain => &mut self.plain,
            PatchKind::Boundary => &mut self.boundary,
            PatchKind::Occluded => &mut self.occluded,
        }
    }
}

/// The largest-axis distance between a truth and an integer vector.
fn endpoint_error(truth: [f32; 2], vector: [i32; 2]) -> f32 {
    let error_x = (truth[0] - vector[0] as f32).abs();
    let error_y = (truth[1] - vector[1] as f32).abs();

    error_x.max(error_y)
}

fn patch_truth_stats(
    truth: &[[f32; 2]],
    occluded: &[bool],
    width: u32,
    patch_x: u32,
    patch_y: u32,
) -> (PatchKind, [f32; 2]) {
    let mut sum = [0.0f32; 2];
    let mut any_occluded = false;
    for y in patch_y..patch_y + PATCH_SIZE {
        for x in patch_x..patch_x + PATCH_SIZE {
            let idx = (y * width + x) as usize;
            sum[0] += truth[idx][0];
            sum[1] += truth[idx][1];
            any_occluded |= occluded[idx];
        }
    }

    let area = (PATCH_SIZE * PATCH_SIZE) as f32;
    let mean = [sum[0] / area, sum[1] / area];
    let mut spread = 0.0f32;
    for y in patch_y..patch_y + PATCH_SIZE {
        for x in patch_x..patch_x + PATCH_SIZE {
            let displacement = truth[(y * width + x) as usize];
            let spread_x = (displacement[0] - mean[0]).abs();
            let spread_y = (displacement[1] - mean[1]).abs();
            spread = spread.max(spread_x).max(spread_y);
        }
    }

    let kind = if any_occluded {
        PatchKind::Occluded
    } else if spread > 0.5 {
        PatchKind::Boundary
    } else {
        PatchKind::Plain
    };

    (kind, mean)
}

fn score_patch(
    clip: &Clip,
    snapshot: &MotionSnapshot,
    neighbour_idx: usize,
    patch_x: u32,
    patch_y: u32,
    refine: u32,
    result: &mut Score,
) {
    let (kind, mean) = patch_truth_stats(
        &clip.truth[neighbour_idx],
        &clip.occluded[neighbour_idx],
        clip.width,
        patch_x,
        patch_y,
    );

    let (first_block_x, last_block_x) =
        covering_blocks(patch_x, snapshot.blksize, snapshot.step, snapshot.blocks_x);
    let (first_block_y, last_block_y) =
        covering_blocks(patch_y, snapshot.blksize, snapshot.step, snapshot.blocks_y);
    let corner = (last_block_y * snapshot.blocks_x + last_block_x) as usize;
    let corner_vector = snapshot.vectors[neighbour_idx][corner];
    let corner_error = endpoint_error(mean, corner_vector);

    let mut best_error = corner_error;
    for by in first_block_y..=last_block_y {
        for bx in first_block_x..=last_block_x {
            let vector = snapshot.vectors[neighbour_idx][(by * snapshot.blocks_x + bx) as usize];
            let block_error = endpoint_error(mean, vector);
            best_error = best_error.min(block_error);
        }
    }

    let kind_score = result.kind_mut(kind);
    kind_score.patches += 1;
    if corner_error <= refine as f32 {
        kind_score.in_window_corner += 1;
    }

    if best_error <= refine as f32 {
        kind_score.in_window_covering += 1;
    }

    kind_score.epe.push(corner_error);
    kind_score
        .confidence
        .push(snapshot.confidence[neighbour_idx][corner]);
}

/// Scores `snapshot` against `clip` over nl4d's reference grid and every neighbour.
///
/// A patch is in window when its truth lies within `refine` pixels of the vector on both axes.
/// The corner reading uses the block the patch's corner sits on. The covering reading takes the
/// best of every block that covers the patch.
pub fn score(clip: &Clip, snapshot: &MotionSnapshot, refine: u32) -> Score {
    let (width, height) = (clip.width, clip.height);
    let mut result = Score::default();

    assert_eq!(
        snapshot.vectors.len(),
        snapshot.confidence.len(),
        "vectors and confidence must carry the same neighbour count and convention"
    );
    assert_eq!(
        snapshot.vectors.len(),
        clip.truth.len(),
        "the snapshot's neighbour count must match the clip's truth, which both index by \
         `neighbour_idx_for_k`"
    );

    for neighbour_idx in 0..clip.truth.len() {
        let detected_cut = percentile(&snapshot.confidence[neighbour_idx], 0.5) <= 0.0;
        let expected_cut = clip.expected_cuts.get(neighbour_idx).copied().unwrap_or(false);
        if expected_cut {
            if detected_cut {
                result.cut_hits += 1;
            } else {
                result.cut_misses += 1;
            }

            continue;
        }

        if detected_cut {
            result.false_cuts += 1;
        }

        for ref_y in 0..refs_along(height) {
            let patch_y = ref_pos(ref_y, height);
            for ref_x in 0..refs_along(width) {
                let patch_x = ref_pos(ref_x, width);
                score_patch(
                    clip,
                    snapshot,
                    neighbour_idx,
                    patch_x,
                    patch_y,
                    refine,
                    &mut result,
                );
            }
        }
    }

    result
}
