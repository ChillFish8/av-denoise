use std::collections::HashSet;

use super::frame_shifted_by;
use super::runner::{
    CoarseJob,
    CoarseShape,
    CubeclRunner,
    FineJob,
    FineOutput,
    FineShape,
    MatchRunner,
    SearchJob,
};
use crate::motion::MotionCtx;

/// Unwritten values after each neighbour's SAD slice.
const CONF_PADDING: u32 = 3;

/// A hashed texture with every value between 0.2 and 0.8.
fn texture(width: u32, height: u32, seed: u32) -> Vec<f32> {
    (0..width * height)
        .map(|index| {
            let seed_offset = seed.wrapping_mul(0x9E37_79B9);
            let mut hash = index.wrapping_add(seed_offset);
            hash = hash.wrapping_mul(2_654_435_761);
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(0x85EB_CA6B);
            hash ^= hash >> 13;
            0.2 + 0.6 * (hash as f32 / u32::MAX as f32)
        })
        .collect()
}

fn translation(tx: f32, ty: f32) -> [f32; 6] {
    [1.0, 0.0, 0.0, 1.0, tx, ty]
}

/// `centre` as slot 0 and each neighbour after it, with a table naming slots 1 onward.
fn slot_frames(centre: &[f32], neighbours: &[Vec<f32>]) -> (Vec<f32>, Vec<u32>) {
    let mut frames = centre.to_vec();
    for neighbour in neighbours {
        frames.extend_from_slice(neighbour);
    }

    let table = (1..=neighbours.len() as u32).collect();
    (frames, table)
}

/// A fine search over a frame, and whether it writes its SADs.
struct FineSearch {
    /// The block grid and search radius.
    shape: FineShape,
    /// Whether the search writes each block's winning and window mean SADs.
    write_sad: bool,
}

impl FineSearch {
    fn conf_stride(&self) -> u32 {
        self.shape.blocks() + CONF_PADDING
    }

    /// Runs the unseeded fine search against each neighbour, with the model candidate on when
    /// `predictions` holds six words per neighbour.
    fn run(
        &self,
        runner: &dyn MatchRunner,
        centre: &[f32],
        neighbours: &[Vec<f32>],
        predictions: Option<&[f32]>,
    ) -> FineOutput {
        self.run_seeded(runner, centre, neighbours, predictions, None)
    }

    /// [Self::run] with every block seeded at `seed` when given.
    fn run_seeded(
        &self,
        runner: &dyn MatchRunner,
        centre: &[f32],
        neighbours: &[Vec<f32>],
        predictions: Option<&[f32]>,
        seed: Option<(i32, i32)>,
    ) -> FineOutput {
        let neighbour_count = neighbours.len() as u32;
        let (frames, table) = slot_frames(centre, neighbours);

        let mv_stride = 2 * self.shape.blocks();
        let mv_len = (mv_stride * neighbour_count) as usize;
        let sad_len = 2 * (self.conf_stride() * neighbour_count) as usize;
        let (seed_dx, seed_dy) = seed.unwrap_or((0, 0));
        let seeds: Vec<i32> = (0..mv_len)
            .map(|index| if index % 2 == 0 { seed_dx } else { seed_dy })
            .collect();
        let unwritten = vec![f32::NAN; sad_len];
        let sad = self.write_sad.then_some(unwritten.as_slice());

        let job = FineJob {
            shape: self.shape,
            frames: &frames,
            slot_pixels: self.shape.width * self.shape.height,
            centre_slot: 0,
            neighbour_slots: &table,
            mv_stride,
            conf_stride: self.conf_stride(),
            field: &seeds,
            use_seed: seed.is_some(),
            predictions,
            write_sad: self.write_sad,
            sad,
        };

        runner.fine(&job)
    }

    fn vector(&self, output: &FineOutput, neighbour: u32, col: u32, row: u32) -> (i32, i32) {
        let block = row * self.shape.blocks_x() + col;
        let index = (neighbour * 2 * self.shape.blocks() + 2 * block) as usize;
        (output.vectors[index], output.vectors[index + 1])
    }

    fn winning_sad(&self, output: &FineOutput, col: u32, row: u32) -> f32 {
        let block = row * self.shape.blocks_x() + col;
        output.sad[block as usize]
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// A `width` by `height` frame cut into 16-pixel blocks every `step` pixels, searched 4 pixels out.
fn producer_search(width: u32, height: u32, step: u32, write_sad: bool) -> FineSearch {
    FineSearch {
        shape: FineShape {
            width,
            height,
            blksize: 16,
            step,
            search_radius: 4,
        },
        write_sad,
    }
}

/// A 160x64 frame cut into 16-pixel blocks every 8 pixels, searched 4 pixels around its centre.
fn pan_search() -> FineSearch {
    producer_search(160, 64, 8, false)
}

pub(crate) fn check_a_pan_beyond_reach_takes_the_model_candidate(runner: &dyn MatchRunner) {
    let mut search = pan_search();
    search.write_sad = true;
    let shape = search.shape;
    let centre = texture(shape.width, shape.height, 1);
    let neighbour = frame_shifted_by(&centre, shape.width, shape.height, 20, 0);
    let neighbours = [neighbour];
    let predictions = translation(20.0, 0.0);

    let without_model = search.run(runner, &centre, &neighbours, None);
    let with_model = search.run(runner, &centre, &neighbours, Some(&predictions));

    // Blocks up to x = 124 find their content fully inside the neighbour.
    for row in 0..shape.blocks_y() {
        for col in 0..=124 / shape.step {
            let unseeded = search.vector(&without_model, 0, col, row);
            let seeded = search.vector(&with_model, 0, col, row);
            let best_sad = search.winning_sad(&with_model, col, row);

            assert_ne!(unseeded, (20, 0), "premise: block ({col}, {row}) is out of reach");
            assert_eq!(seeded, (20, 0), "block ({col}, {row})");
            assert!(best_sad < 1e-3, "block ({col}, {row}) SAD {best_sad}");
        }
    }
}

#[test]
fn a_pan_beyond_reach_takes_the_model_candidate() {
    let runner = CubeclRunner::new();
    check_a_pan_beyond_reach_takes_the_model_candidate(&runner);
}

pub(crate) fn check_static_content_keeps_the_existing_seed(runner: &dyn MatchRunner) {
    let mut search = pan_search();
    search.write_sad = true;
    let shape = search.shape;
    let centre = texture(shape.width, shape.height, 2);
    let neighbours = [centre.clone()];
    let predictions = translation(20.0, 0.0);

    let without_model = search.run(runner, &centre, &neighbours, None);
    let with_model = search.run(runner, &centre, &neighbours, Some(&predictions));

    assert_eq!(with_model.vectors, without_model.vectors);
    assert_eq!(bits(&with_model.sad), bits(&without_model.sad));
}

#[test]
fn static_content_keeps_the_existing_seed() {
    let runner = CubeclRunner::new();
    check_static_content_keeps_the_existing_seed(&runner);
}

/// One 16x16 block at the origin, whose seed and model positions differ from it by a uniform
/// `seed_offset` and `model_offset`, on texture that gives every other offset a far larger SAD.
fn offset_pair(runner: &dyn MatchRunner, seed_offset: f32, model_offset: f32) -> (i32, i32) {
    let search = producer_search(64, 16, 16, false);
    let centre = texture(64, 16, 3);
    let mut neighbour = texture(64, 16, 4);

    for y in 0..16 {
        for x in 0..16 {
            let source = centre[y * 64 + x];
            neighbour[y * 64 + x] = source + seed_offset;
            neighbour[y * 64 + x + 20] = source + model_offset;
        }
    }

    let neighbours = [neighbour];
    let predictions = translation(20.0, 0.0);
    let output = search.run(runner, &centre, &neighbours, Some(&predictions));

    search.vector(&output, 0, 0, 0)
}

pub(crate) fn check_an_identity_prediction_keeps_a_non_zero_seed(runner: &dyn MatchRunner) {
    let search = producer_search(64, 16, 16, true);
    let centre = texture(64, 16, 5);
    let neighbours = [frame_shifted_by(&centre, 64, 16, 20, 0)];
    let identity = translation(0.0, 0.0);
    let seed = Some((20, 0));

    let without_model = search.run_seeded(runner, &centre, &neighbours, None, seed);
    let with_model = search.run_seeded(runner, &centre, &neighbours, Some(&identity), seed);

    let seeded_vector = search.vector(&with_model, 0, 0, 0);
    assert_eq!(seeded_vector, (20, 0), "the seed is kept, not the zero window");
    assert_eq!(with_model.vectors, without_model.vectors);
    assert_eq!(bits(&with_model.sad), bits(&without_model.sad));
}

#[test]
fn an_identity_prediction_keeps_a_non_zero_seed() {
    let runner = CubeclRunner::new();
    check_an_identity_prediction_keeps_a_non_zero_seed(&runner);
}

pub(crate) fn check_an_exact_tie_keeps_the_existing_seed(runner: &dyn MatchRunner) {
    let vector = offset_pair(runner, 0.0, 0.0);

    assert_eq!(vector, (0, 0));
}

#[test]
fn an_exact_tie_keeps_the_existing_seed() {
    let runner = CubeclRunner::new();
    check_an_exact_tie_keeps_the_existing_seed(&runner);
}

pub(crate) fn check_a_slightly_lower_sad_takes_the_model_candidate(runner: &dyn MatchRunner) {
    // 256 pixels apart by 0.0003 give a SAD gap of 0.077.
    let vector = offset_pair(runner, 0.01, 0.0097);

    assert_eq!(vector, (20, 0));
}

#[test]
fn a_slightly_lower_sad_takes_the_model_candidate() {
    let runner = CubeclRunner::new();
    check_a_slightly_lower_sad_takes_the_model_candidate(&runner);
}

/// How far the matched content sits from its block, one past the search radius of 4.
const PAST_REACH: usize = 6;

/// One 16x16 block at the origin whose content sits [PAST_REACH] pixels right in the neighbour,
/// so only a model window can reach the match.
fn match_past_reach(runner: &dyn MatchRunner, predictions: Option<&[f32]>) -> FineOutput {
    let search = producer_search(64, 16, 16, true);
    let centre = texture(64, 16, 7);
    let mut neighbour = texture(64, 16, 8);

    for y in 0..16 {
        for x in 0..16 {
            neighbour[y * 64 + x + PAST_REACH] = centre[y * 64 + x];
        }
    }

    let neighbours = [neighbour];

    search.run(runner, &centre, &neighbours, predictions)
}

pub(crate) fn check_a_model_inside_the_seed_window_gives_the_seed_only_result(runner: &dyn MatchRunner) {
    let at_reach = translation(4.0, 0.0);

    let without_model = match_past_reach(runner, None);
    let with_model = match_past_reach(runner, Some(&at_reach));

    assert_ne!(
        &without_model.vectors[..2],
        &[PAST_REACH as i32, 0],
        "premise: the seed window cannot reach the match"
    );
    assert_eq!(with_model.vectors, without_model.vectors);
    assert_eq!(bits(&with_model.sad), bits(&without_model.sad));
}

#[test]
fn a_model_inside_the_seed_window_gives_the_seed_only_result() {
    let runner = CubeclRunner::new();
    check_a_model_inside_the_seed_window_gives_the_seed_only_result(&runner);
}

pub(crate) fn check_a_model_one_past_the_seed_window_searches_its_own_window(runner: &dyn MatchRunner) {
    let past_reach = translation(5.0, 0.0);

    let with_model = match_past_reach(runner, Some(&past_reach));

    assert_eq!(&with_model.vectors[..2], &[PAST_REACH as i32, 0]);
}

#[test]
fn a_model_one_past_the_seed_window_searches_its_own_window() {
    let runner = CubeclRunner::new();
    check_a_model_one_past_the_seed_window_searches_its_own_window(&runner);
}

/// One 16x16 block at the origin whose content sits [PAST_REACH] pixels down in the neighbour, so
/// only a model window can reach the match.
fn match_past_reach_down(runner: &dyn MatchRunner, predictions: Option<&[f32]>) -> FineOutput {
    let search = producer_search(16, 64, 16, true);
    let centre = texture(16, 64, 17);
    let mut neighbour = texture(16, 64, 18);

    for y in 0..16 {
        for x in 0..16 {
            neighbour[(y + PAST_REACH) * 16 + x] = centre[y * 16 + x];
        }
    }

    let neighbours = [neighbour];

    search.run(runner, &centre, &neighbours, predictions)
}

pub(crate) fn check_a_model_inside_the_seed_window_on_y_gives_the_seed_only_result(runner: &dyn MatchRunner) {
    let at_reach = translation(0.0, 4.0);

    let without_model = match_past_reach_down(runner, None);
    let with_model = match_past_reach_down(runner, Some(&at_reach));

    assert_ne!(
        &without_model.vectors[..2],
        &[0, PAST_REACH as i32],
        "premise: the seed window cannot reach the match"
    );
    assert_eq!(with_model.vectors, without_model.vectors);
    assert_eq!(bits(&with_model.sad), bits(&without_model.sad));
}

#[test]
fn a_model_inside_the_seed_window_on_y_gives_the_seed_only_result() {
    let runner = CubeclRunner::new();
    check_a_model_inside_the_seed_window_on_y_gives_the_seed_only_result(&runner);
}

pub(crate) fn check_a_model_one_past_the_seed_window_on_y_searches_its_own_window(runner: &dyn MatchRunner) {
    let past_reach = translation(0.0, 5.0);

    let with_model = match_past_reach_down(runner, Some(&past_reach));

    assert_eq!(&with_model.vectors[..2], &[0, PAST_REACH as i32]);
}

#[test]
fn a_model_one_past_the_seed_window_on_y_searches_its_own_window() {
    let runner = CubeclRunner::new();
    check_a_model_one_past_the_seed_window_on_y_searches_its_own_window(&runner);
}

pub(crate) fn check_a_static_overlay_on_a_pan_keeps_its_own_seed(runner: &dyn MatchRunner) {
    let search = pan_search();
    let shape = search.shape;
    let width = shape.width as usize;
    let world = texture(shape.width, shape.height, 5);
    let overlay = texture(shape.width, shape.height, 6);
    let mut centre = world.clone();
    let mut neighbour = frame_shifted_by(&world, shape.width, shape.height, 20, 0);

    // The overlay covers x between 48 and 96 and y between 16 and 48 in both frames.
    for y in 16..48 {
        for x in 48..96 {
            centre[y * width + x] = overlay[y * width + x];
            neighbour[y * width + x] = overlay[y * width + x];
        }
    }

    let neighbours = [neighbour];
    let predictions = translation(20.0, 0.0);
    let output = search.run(runner, &centre, &neighbours, Some(&predictions));

    for row in 2..=4 {
        for col in 6..=10 {
            let vector = search.vector(&output, 0, col, row);
            assert_eq!(vector, (0, 0), "overlay block ({col}, {row})");
        }
    }

    for col in 0..=124 / shape.step {
        let vector = search.vector(&output, 0, col, 0);
        assert_eq!(vector, (20, 0), "background block ({col}, 0)");
    }
}

#[test]
fn a_static_overlay_on_a_pan_keeps_its_own_seed() {
    let runner = CubeclRunner::new();
    check_a_static_overlay_on_a_pan_keeps_its_own_seed(&runner);
}

pub(crate) fn check_each_neighbour_reads_its_own_prediction(runner: &dyn MatchRunner) {
    let search = pan_search();
    let shape = search.shape;
    let centre = texture(shape.width, shape.height, 7);
    let forward = frame_shifted_by(&centre, shape.width, shape.height, 20, 0);
    let backward = frame_shifted_by(&centre, shape.width, shape.height, -20, 0);
    let neighbours = [forward, backward];
    let backward_prediction = translation(-20.0, 0.0);
    let mut predictions = translation(20.0, 0.0).to_vec();
    predictions.extend_from_slice(&backward_prediction);

    let output = search.run(runner, &centre, &neighbours, Some(&predictions));

    // Block 8 sits at x = 64, far enough from both edges for either pan.
    let forward_vector = search.vector(&output, 0, 8, 3);
    let backward_vector = search.vector(&output, 1, 8, 3);

    assert_eq!(forward_vector, (20, 0));
    assert_eq!(backward_vector, (-20, 0));
}

#[test]
fn each_neighbour_reads_its_own_prediction() {
    let runner = CubeclRunner::new();
    check_each_neighbour_reads_its_own_prediction(&runner);
}

/// A roll of 0.05 radians about the frame centre followed by a shift of `(10, -6)`.
fn roll_predictions(size: f32) -> [f32; 6] {
    let (sin, cos) = 0.05f32.sin_cos();
    let pivot = size / 2.0;
    let tx = pivot - (cos * pivot - sin * pivot) + 10.0;
    let ty = pivot - (sin * pivot + cos * pivot) - 6.0;

    [cos, -sin, sin, cos, tx, ty]
}

/// The rounded displacement `predictions` gives at `(centre_x, centre_y)`, computed as the kernel
/// does.
fn predicted_vector(predictions: &[f32; 6], centre_x: f32, centre_y: f32) -> (i32, i32) {
    let mapped_x = predictions[0] * centre_x + predictions[1] * centre_y + predictions[4];
    let mapped_y = predictions[2] * centre_x + predictions[3] * centre_y + predictions[5];
    let dx = mapped_x - centre_x;
    let dy = mapped_y - centre_y;

    for value in [dx, dy] {
        let distance_to_half = (value.fract().abs() - 0.5).abs();
        assert!(
            distance_to_half > 0.02,
            "premise: {value} rounds the same on any backend"
        );
    }

    let rounded_dx = (dx + 0.5).floor();
    let rounded_dy = (dy + 0.5).floor();
    (rounded_dx as i32, rounded_dy as i32)
}

pub(crate) fn check_roll_predictions_differ_per_block(runner: &dyn MatchRunner) {
    // 16-pixel blocks every 32 pixels leave gaps, so per-block copies a few pixels apart never
    // overlap.
    let search = producer_search(128, 128, 32, false);
    let shape = search.shape;
    let size = shape.width as usize;
    let blksize = shape.blksize as usize;
    let half = (shape.blksize / 2) as i32;
    let predictions = roll_predictions(shape.width as f32);
    let centre = texture(shape.width, shape.height, 8);
    let mut neighbour = texture(shape.width, shape.height, 9);
    let mut expected = Vec::new();

    for row in 0..shape.blocks_y() {
        for col in 0..shape.blocks_x() {
            let origin_x = (col * shape.step) as i32;
            let origin_y = (row * shape.step) as i32;
            let centre_x = (origin_x + half) as f32;
            let centre_y = (origin_y + half) as f32;
            let vector = predicted_vector(&predictions, centre_x, centre_y);
            let target_x = origin_x + vector.0;
            let target_y = origin_y + vector.1;
            let limit = (size - blksize) as i32;
            if target_x < 0 || target_y < 0 || target_x > limit || target_y > limit {
                continue;
            }

            for y in 0..blksize {
                for x in 0..blksize {
                    let source = (origin_y as usize + y) * size + origin_x as usize + x;
                    let target = (target_y as usize + y) * size + target_x as usize + x;
                    neighbour[target] = centre[source];
                }
            }

            expected.push((col, row, vector));
        }
    }

    let neighbours = [neighbour];
    let output = search.run(runner, &centre, &neighbours, Some(&predictions));

    let distinct: HashSet<(i32, i32)> = expected.iter().map(|entry| entry.2).collect();
    assert!(
        distinct.len() >= 4,
        "premise: the roll spreads the vectors, got {distinct:?}"
    );

    for (col, row, vector) in expected {
        let found = search.vector(&output, 0, col, row);
        assert_eq!(found, vector, "block ({col}, {row})");
    }
}

#[test]
fn roll_predictions_differ_per_block() {
    let runner = CubeclRunner::new();
    check_roll_predictions_differ_per_block(&runner);
}

pub(crate) fn check_the_winning_sad_lands_in_each_neighbours_slice(runner: &dyn MatchRunner) {
    let search = producer_search(64, 16, 16, true);
    let centre = vec![0.25f32; 64 * 16];
    let first = vec![0.35f32; 64 * 16];
    let second = vec![0.3f32; 64 * 16];
    let neighbours = [first, second];

    let output = search.run(runner, &centre, &neighbours, None);

    // Every offset of a flat pair has the same SAD, so the window mean equals the winning SAD.
    let blocks = search.shape.blocks() as usize;
    let stride = search.conf_stride() as usize;
    let means_base = 2 * stride;
    for (neighbour, expected) in [(0usize, 25.6f32), (1, 12.8)] {
        for base in [0, means_base] {
            let start = base + neighbour * stride;
            let values = &output.sad[start..start + blocks];
            let padding = &output.sad[start + blocks..start + stride];

            for value in values {
                assert!(
                    (value - expected).abs() < 0.01,
                    "neighbour {neighbour} at {base}: value {value}"
                );
            }

            assert!(
                padding.iter().all(|value| value.is_nan()),
                "neighbour {neighbour} at {base}: padding"
            );
        }
    }
}

#[test]
fn the_winning_sad_lands_in_each_neighbours_slice() {
    let runner = CubeclRunner::new();
    check_the_winning_sad_lands_in_each_neighbours_slice(&runner);
}

/// The SAD of the block at `(origin_x, 0)` against `neighbour` shifted by `(dx, dy)`, read clamped
/// to the frame as the kernel stages it.
fn clamped_sad(centre: &[f32], neighbour: &[f32], shape: &FineShape, origin_x: i32, dx: i32, dy: i32) -> f32 {
    let width = shape.width as i32;
    let height = shape.height as i32;
    let mut total = 0.0f32;

    for y in 0..shape.blksize as i32 {
        for x in 0..shape.blksize as i32 {
            let source_x = (origin_x + x + dx).clamp(0, width - 1);
            let source_y = (y + dy).clamp(0, height - 1);
            let centre_value = centre[(y * width + origin_x + x) as usize];
            let neighbour_value = neighbour[(source_y * width + source_x) as usize];
            total += (centre_value - neighbour_value).abs();
        }
    }

    total
}

pub(crate) fn check_the_window_mean_averages_every_offset(runner: &dyn MatchRunner) {
    let search = producer_search(64, 16, 16, true);
    let shape = search.shape;
    let radius = shape.search_radius as i32;
    let centre = texture(shape.width, shape.height, 15);
    let neighbour = texture(shape.width, shape.height, 16);
    let neighbours = [neighbour.clone()];

    let output = search.run(runner, &centre, &neighbours, None);

    let means_base = search.conf_stride() as usize;
    let side = 2 * radius + 1;
    let candidates = (side * side) as f32;
    for block in 0..shape.blocks() {
        let origin_x = (block * shape.step) as i32;
        let mut total = 0.0f32;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                total += clamped_sad(&centre, &neighbour, &shape, origin_x, dx, dy);
            }
        }

        let expected = total / candidates;
        let mean = output.sad[means_base + block as usize];
        let error = (mean - expected).abs();
        assert!(
            error < 1e-3 * expected,
            "block {block}: mean {mean}, expected {expected}"
        );
    }
}

#[test]
fn the_window_mean_averages_every_offset() {
    let runner = CubeclRunner::new();
    check_the_window_mean_averages_every_offset(&runner);
}

pub(crate) fn check_the_sad_output_stays_untouched_when_off(runner: &dyn MatchRunner) {
    // The motion refine's search, the one production runs without a SAD output.
    let search = FineSearch {
        shape: FineShape {
            width: 64,
            height: 32,
            blksize: 8,
            step: 4,
            search_radius: 1,
        },
        write_sad: false,
    };
    let shape = search.shape;
    let centre = texture(shape.width, shape.height, 10);
    let neighbours = [texture(shape.width, shape.height, 11)];
    let (frames, table) = slot_frames(&centre, &neighbours);
    let mv_stride = 2 * shape.blocks();
    let field = vec![0i32; mv_stride as usize];
    let conf_stride = search.conf_stride();
    let sad = vec![f32::NAN; 2 * conf_stride as usize];
    let job = FineJob {
        shape,
        frames: &frames,
        slot_pixels: shape.width * shape.height,
        centre_slot: 0,
        neighbour_slots: &table,
        mv_stride,
        conf_stride,
        field: &field,
        use_seed: false,
        predictions: None,
        write_sad: false,
        sad: Some(&sad),
    };

    let output = runner.fine(&job);

    assert!(output.sad.iter().all(|value| value.is_nan()));
}

#[test]
fn the_sad_output_stays_untouched_when_off() {
    let runner = CubeclRunner::new();
    check_the_sad_output_stays_untouched_when_off(&runner);
}

/// A coarse search over the half-resolution level of a 160x64 frame.
struct CoarseSearch {
    /// The level width in pixels.
    level_width: u32,
    /// The level height in pixels.
    level_height: u32,
    /// The full-resolution pixels between fine blocks.
    fine_step: u32,
}

impl CoarseSearch {
    fn fine_blocks_x(&self) -> u32 {
        (2 * self.level_width).div_ceil(self.fine_step)
    }

    fn fine_blocks_y(&self) -> u32 {
        (2 * self.level_height).div_ceil(self.fine_step)
    }

    /// Runs the refit coarse search, 8-pixel blocks every 4 pixels searched 4 pixels out at a
    /// level scale of 2, and returns the fine seeds it writes.
    fn run(
        &self,
        runner: &dyn MatchRunner,
        centre: &[f32],
        neighbour: &[f32],
        predictions: Option<&[f32]>,
    ) -> Vec<i32> {
        let neighbours = [neighbour.to_vec()];
        let (frames, table) = slot_frames(centre, &neighbours);
        let mv_len = 2 * self.fine_blocks_x() * self.fine_blocks_y();
        let zeros = vec![0i32; mv_len as usize];
        let job = CoarseJob {
            shape: CoarseShape {
                level_width: self.level_width,
                level_height: self.level_height,
                blksize: 8,
                step: 4,
                search_radius: 4,
                scale: 2,
                fine_blocks_x: self.fine_blocks_x(),
                fine_blocks_y: self.fine_blocks_y(),
                fine_step: self.fine_step,
            },
            frames: &frames,
            level_offset: 0,
            slot_pixels: self.level_width * self.level_height,
            centre_slot: 0,
            neighbour_slots: &table,
            mv_stride: mv_len,
            field: &zeros,
            predictions,
        };

        runner.coarse(&job)
    }
}

fn coarse_search() -> CoarseSearch {
    CoarseSearch {
        level_width: 80,
        level_height: 32,
        fine_step: 8,
    }
}

pub(crate) fn check_the_coarse_pass_centres_on_the_model(runner: &dyn MatchRunner) {
    let search = coarse_search();
    let centre = texture(search.level_width, search.level_height, 12);
    let neighbour = frame_shifted_by(&centre, search.level_width, search.level_height, 10, 0);
    let predictions = translation(20.0, 0.0);

    let without_model = search.run(runner, &centre, &neighbour, None);
    let with_model = search.run(runner, &centre, &neighbour, Some(&predictions));

    // Coarse blocks up to x = 60 match fully inside the level, and seed fine columns up to 14.
    for row in 0..search.fine_blocks_y() {
        for col in 0..=14 {
            let index = (2 * (row * search.fine_blocks_x() + col)) as usize;
            let unseeded = (without_model[index], without_model[index + 1]);
            let seeded = (with_model[index], with_model[index + 1]);

            assert_ne!(
                unseeded,
                (20, 0),
                "premise: fine block ({col}, {row}) is out of reach"
            );
            assert_eq!(seeded, (20, 0), "fine block ({col}, {row})");
        }
    }
}

#[test]
fn the_coarse_pass_centres_on_the_model() {
    let runner = CubeclRunner::new();
    check_the_coarse_pass_centres_on_the_model(&runner);
}

pub(crate) fn check_the_coarse_pass_keeps_zero_on_static_content(runner: &dyn MatchRunner) {
    let search = coarse_search();
    let centre = texture(search.level_width, search.level_height, 13);
    let predictions = translation(20.0, 0.0);

    let without_model = search.run(runner, &centre, &centre, None);
    let with_model = search.run(runner, &centre, &centre, Some(&predictions));

    assert_eq!(with_model, without_model);
}

#[test]
fn the_coarse_pass_keeps_zero_on_static_content() {
    let runner = CubeclRunner::new();
    check_the_coarse_pass_keeps_zero_on_static_content(&runner);
}

pub(crate) fn check_a_coarse_model_at_the_window_edge_adds_no_window(runner: &dyn MatchRunner) {
    let search = coarse_search();
    let centre = texture(search.level_width, search.level_height, 14);
    let neighbour = frame_shifted_by(&centre, search.level_width, search.level_height, 5, 0);
    // 8 full-resolution pixels are 4 on the level, exactly the search radius.
    let at_reach = translation(8.0, 0.0);
    // 10 full-resolution pixels are 5 on the level, one past it.
    let past_reach = translation(10.0, 0.0);

    let without_model = search.run(runner, &centre, &neighbour, None);
    let inside = search.run(runner, &centre, &neighbour, Some(&at_reach));
    let outside = search.run(runner, &centre, &neighbour, Some(&past_reach));

    assert_ne!(
        &without_model[..2],
        &[10, 0],
        "premise: the zero window cannot reach the match"
    );
    assert_eq!(inside, without_model);
    assert_eq!(&outside[..2], &[10, 0]);
}

#[test]
fn a_coarse_model_at_the_window_edge_adds_no_window() {
    let runner = CubeclRunner::new();
    check_a_coarse_model_at_the_window_edge_adds_no_window(&runner);
}

pub(crate) fn check_a_coarse_model_at_the_window_edge_on_y_adds_no_window(runner: &dyn MatchRunner) {
    let search = coarse_search();
    let centre = texture(search.level_width, search.level_height, 15);
    let neighbour = frame_shifted_by(&centre, search.level_width, search.level_height, 0, 5);
    // 8 full-resolution pixels are 4 on the level, exactly the search radius.
    let at_reach = translation(0.0, 8.0);
    // 10 full-resolution pixels are 5 on the level, one past it.
    let past_reach = translation(0.0, 10.0);

    let without_model = search.run(runner, &centre, &neighbour, None);
    let inside = search.run(runner, &centre, &neighbour, Some(&at_reach));
    let outside = search.run(runner, &centre, &neighbour, Some(&past_reach));

    assert_ne!(
        &without_model[..2],
        &[0, 10],
        "premise: the zero window cannot reach the match"
    );
    assert_eq!(inside, without_model);
    assert_eq!(&outside[..2], &[0, 10]);
}

#[test]
fn a_coarse_model_at_the_window_edge_on_y_adds_no_window() {
    let runner = CubeclRunner::new();
    check_a_coarse_model_at_the_window_edge_on_y_adds_no_window(&runner);
}

/// Runs the camera producer's refit search over one neighbour and returns its field.
fn analyse_pan(runner: &dyn MatchRunner, frames: &[f32], predictions: Option<&[f32]>) -> Vec<i32> {
    let align = runner.align();
    let ctx = MotionCtx::new(16, 8, 4, 2, 192, 64, align);
    let job = SearchJob {
        ctx: &ctx,
        width: 192,
        height: 64,
        frames,
        predictions,
    };

    runner.block_search(&job)
}

pub(crate) fn check_the_block_search_follows_a_pan_beyond_reach_with_predictions(runner: &dyn MatchRunner) {
    let align = runner.align();
    let ctx = MotionCtx::new(16, 8, 4, 2, 192, 64, align);
    let centre = texture(192, 64, 14);
    let neighbour = frame_shifted_by(&centre, 192, 64, 30, 0);
    let mut frames = centre;
    frames.extend_from_slice(&neighbour);
    let pan = translation(30.0, 0.0);

    let without_model = analyse_pan(runner, &frames, None);
    let with_model = analyse_pan(runner, &frames, Some(&pan));

    // Blocks up to x = 144 find their content fully inside the neighbour.
    for row in 0..ctx.blocks_y {
        for col in 0..=144 / ctx.step {
            let index = (2 * (row * ctx.blocks_x + col)) as usize;
            let unseeded = (without_model[index], without_model[index + 1]);
            let seeded = (with_model[index], with_model[index + 1]);

            assert_ne!(unseeded, (30, 0), "premise: block ({col}, {row}) is out of reach");
            assert_eq!(seeded, (30, 0), "block ({col}, {row})");
        }
    }
}

#[test]
fn the_block_search_follows_a_pan_beyond_reach_with_predictions() {
    let runner = CubeclRunner::new();
    check_the_block_search_follows_a_pan_beyond_reach_with_predictions(&runner);
}
