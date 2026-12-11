use crate::engine::align::StorageAlign;
use crate::noise::gpu::FrameGeometry;
use crate::noise::gpu::temporal::{MotionFieldShape, StatsSlots, run_temporal_noise_stats};
use crate::noise::stats::lower_quartile;
use crate::noise::temporal::{
    BLOCK_MOVED_LANE,
    BLOCK_TEXTURE_LANE,
    COMPENSATION_GAIN_MAX,
    TEMPORAL_NOISE_BLOCK,
    temporal_stats_blocks,
    temporal_stats_buf_bytes,
    temporal_stats_record_len,
    temporal_stats_slot_len,
    temporal_stats_slot_stride_bytes,
    texture_lane,
};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::{hashed_ring, hashed_unit, noisy_field_over};

#[test]
fn lower_quartile_odd_count_exact_index() {
    // With 5 values the quartile lands exactly on index 1.
    let got = lower_quartile(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(got, 2.0);
}

#[test]
fn lower_quartile_even_count() {
    // With 4 values the quartile lands at 0.75, between the first two.
    let got = lower_quartile(&[1.0, 2.0, 3.0, 4.0]);
    assert!((got - 1.75).abs() < 1e-6, "expected 1.75, got {got}");
}

#[test]
fn lower_quartile_interpolates_at_a_fractional_index() {
    // With 3 values the quartile lands halfway between the first two.
    let got = lower_quartile(&[10.0, 20.0, 30.0]);
    assert!((got - 15.0).abs() < 1e-6, "expected 15.0, got {got}");
}

#[test]
fn lower_quartile_single_element_returns_it() {
    let got = lower_quartile(&[42.0]);
    assert_eq!(got, 42.0);
}

/// A whole-pixel motion grid in the per-neighbour layout a pass's `mv_field` holds.
pub(crate) struct MotionGrid {
    /// The x and y of each block's vector, block after block.
    pub(crate) vectors: Vec<i32>,
    /// The pixel side of one grid block.
    pub(crate) step: u32,
    /// The grid's block columns.
    pub(crate) blocks_x: u32,
    /// The grid's block rows.
    pub(crate) blocks_y: u32,
}

impl MotionGrid {
    fn from_fn(width: u32, height: u32, step: u32, vector_at: impl Fn(u32, u32) -> [i32; 2]) -> Self {
        let blocks_x = width.div_ceil(step);
        let blocks_y = height.div_ceil(step);

        let mut vectors = Vec::with_capacity((blocks_x * blocks_y * 2) as usize);
        for row in 0..blocks_y {
            for col in 0..blocks_x {
                let vector = vector_at(col, row);
                vectors.extend_from_slice(&vector);
            }
        }

        Self {
            vectors,
            step,
            blocks_x,
            blocks_y,
        }
    }

    fn uniform(width: u32, height: u32, step: u32, vector: [i32; 2]) -> Self {
        Self::from_fn(width, height, step, |_, _| vector)
    }
}

/// A vector far outside any test frame, which zeroes every block that reads it.
pub(crate) const DECOY_VECTOR: [i32; 2] = [1000, 1000];

/// Two frames packed as `pixels * channels`, `previous` in ring slot 0 and `new` in slot 1.
pub(crate) struct StatsFrames {
    /// The frame width in pixels.
    pub(crate) width: u32,
    /// The frame height in pixels.
    pub(crate) height: u32,
    /// The interleaved channels per pixel.
    pub(crate) channels: u32,
    /// The earlier frame, in ring slot 0.
    pub(crate) previous: Vec<f32>,
    /// The later frame, in ring slot 1.
    pub(crate) new: Vec<f32>,
}

impl StatsFrames {
    fn record_len(&self) -> usize {
        temporal_stats_record_len(self.channels) as usize
    }

    fn record<'a>(&self, records: &'a [f32], block_x: u32, block_y: u32) -> &'a [f32] {
        let (blocks_x, _) = temporal_stats_blocks(self.width, self.height);
        let record_len = self.record_len();
        let start = (block_y * blocks_x + block_x) as usize * record_len;

        &records[start..start + record_len]
    }

    fn block_extent(&self, block_x: u32, block_y: u32) -> (u32, u32) {
        let block_width = TEMPORAL_NOISE_BLOCK.min(self.width - block_x * TEMPORAL_NOISE_BLOCK);
        let block_height = TEMPORAL_NOISE_BLOCK.min(self.height - block_y * TEMPORAL_NOISE_BLOCK);
        (block_width, block_height)
    }
}

/// A motion grid laid out behind a slice of [DECOY_VECTOR]s, so a launch that ignores `mv_offset`
/// zeroes every record.
pub(crate) struct DecoyField {
    /// The decoys, then the grid's vectors.
    pub(crate) vectors: Vec<i32>,
    /// The word of `vectors` the grid starts at.
    pub(crate) offset: u32,
    /// The pixel side of one grid block.
    pub(crate) step: u32,
    /// The grid's block columns.
    pub(crate) blocks_x: u32,
    /// The grid's block rows.
    pub(crate) blocks_y: u32,
}

impl DecoyField {
    /// Lays out `motion`, or a grid of zero vectors over the noise blocks of `frames` without one.
    pub(crate) fn new(frames: &StatsFrames, motion: Option<&MotionGrid>) -> DecoyField {
        let still = MotionGrid::uniform(frames.width, frames.height, TEMPORAL_NOISE_BLOCK, [0, 0]);
        let grid = motion.unwrap_or(&still);

        let block_count = grid.vectors.len() / 2;
        let mut vectors = DECOY_VECTOR.repeat(block_count);
        let offset = vectors.len() as u32;
        vectors.extend_from_slice(&grid.vectors);

        DecoyField {
            vectors,
            offset,
            step: grid.step,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
        }
    }
}

/// Runs the stats kernel on two frames and returns slot 1's records.
///
/// Without a motion grid the kernel follows a field of zero vectors, which holds the frames still.
pub(crate) type StatsRunner = fn(&StatsFrames, Option<&MotionGrid>) -> Vec<f32>;

/// Runs the rust-gpu stats kernel on `frames` and reads slot 1's records back.
fn run_stats(frames: &StatsFrames, motion: Option<&MotionGrid>) -> Vec<f32> {
    let client = test_gpu_client();
    let frame_count = 2u32;
    let align = StorageAlign::from_gpu_client(&client);

    let mut ring = frames.previous.clone();
    ring.extend_from_slice(&frames.new);
    let input_buf = client.upload(&ring).expect("upload input ring");

    let stats_bytes =
        temporal_stats_buf_bytes(frames.width, frames.height, frames.channels, frame_count, align);
    let stats_fill = vec![-7.0f32; stats_bytes / size_of::<f32>()];
    let stats_buf = client.upload(&stats_fill).expect("upload stats fill");

    let field = DecoyField::new(frames, motion);
    let field_buf = client.upload(&field.vectors).expect("upload mv field");
    let stats_motion = MotionFieldShape {
        offset: field.offset,
        step: field.step,
        blocks_x: field.blocks_x,
        blocks_y: field.blocks_y,
    };
    let stride = temporal_stats_slot_stride_bytes(frames.width, frames.height, frames.channels, align);
    let slot_words = temporal_stats_slot_len(frames.width, frames.height, frames.channels);
    let slot_range = stats_buf.range(stride, (slot_words * size_of::<f32>()) as u64);
    let geometry = FrameGeometry {
        width: frames.width,
        height: frames.height,
    };
    let slots = StatsSlots { new: 1, prev: 0 };

    run_temporal_noise_stats(
        &client,
        &input_buf,
        &field_buf,
        slot_range,
        geometry,
        frames.channels,
        stats_motion,
        slots,
    )
    .expect("the stats queue");

    let all_records: Vec<f32> = client.read(&stats_buf).expect("the stats read back");
    let start = stride as usize / size_of::<f32>();
    all_records[start..start + slot_words].to_vec()
}

/// Hashed texture over a `width x height` frame, sampled at `(x + shift_x, y + shift_y)` of a
/// larger field so a shifted copy stays defined at the edges.
fn texture_frame(width: u32, height: u32, shift_x: u32, shift_y: u32) -> Vec<f32> {
    let field_width = width + 16;
    let mut frame = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let index = (y + shift_y) * field_width + x + shift_x;
            let value = hashed_unit(index, 11);
            frame.push(value);
        }
    }

    frame
}

/// Channel 0's per-block sigma for every block with a non-zero record.
fn block_sigmas(frames: &StatsFrames, records: &[f32]) -> Vec<f32> {
    let (blocks_x, blocks_y) = temporal_stats_blocks(frames.width, frames.height);
    let channels = frames.channels as usize;

    let mut sigmas = Vec::new();
    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let record = frames.record(records, block_x, block_y);
            if record[channels] == 0.0 {
                continue;
            }

            let (block_width, block_height) = frames.block_extent(block_x, block_y);
            let pixels = (block_width * block_height) as f32;
            let mean = record[0] / pixels;
            let variance = record[channels] / pixels - mean * mean;
            let sigma = variance.max(0.0).sqrt() / std::f32::consts::SQRT_2;
            sigmas.push(sigma);
        }
    }

    sigmas
}

fn median_of(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values[values.len() / 2]
}

/// Channel 0's summed squared residual of one block shifted by `vector`, computed on the host.
fn host_sum_d2(frames: &StatsFrames, block_x: u32, block_y: u32, vector: [i32; 2]) -> f32 {
    let (block_width, block_height) = frames.block_extent(block_x, block_y);
    let stride = frames.channels as usize;

    let mut sum_d2 = 0.0f32;
    for local_y in 0..block_height {
        for local_x in 0..block_width {
            let x = block_x * TEMPORAL_NOISE_BLOCK + local_x;
            let y = block_y * TEMPORAL_NOISE_BLOCK + local_y;
            let prev_x = (x as i32 + vector[0]) as u32;
            let prev_y = (y as i32 + vector[1]) as u32;
            let new_index = (y * frames.width + x) as usize * stride;
            let prev_index = (prev_y * frames.width + prev_x) as usize * stride;
            let residual = frames.new[new_index] - frames.previous[prev_index];
            sum_d2 += residual * residual;
        }
    }

    sum_d2
}

/// Channel 0's residual variance of one block over the pixels whose match by `vector` stays in
/// the frame, or `None` when no match does.
fn host_variance(frames: &StatsFrames, block_x: u32, block_y: u32, vector: [i32; 2]) -> Option<f32> {
    let (block_width, block_height) = frames.block_extent(block_x, block_y);
    let stride = frames.channels as usize;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0u32;
    for local_y in 0..block_height {
        for local_x in 0..block_width {
            let x = block_x * TEMPORAL_NOISE_BLOCK + local_x;
            let y = block_y * TEMPORAL_NOISE_BLOCK + local_y;
            let prev_x = x as i32 + vector[0];
            let prev_y = y as i32 + vector[1];
            let in_frame =
                prev_x >= 0 && prev_x < frames.width as i32 && prev_y >= 0 && prev_y < frames.height as i32;
            if !in_frame {
                continue;
            }

            let new_index = (y * frames.width + x) as usize * stride;
            let prev_index = (prev_y as u32 * frames.width + prev_x as u32) as usize * stride;
            let residual = (frames.new[new_index] - frames.previous[prev_index]) as f64;
            sum += residual;
            sum_sq += residual * residual;
            count += 1;
        }
    }

    if count == 0 {
        return None;
    }

    let mean = sum / count as f64;
    let variance = sum_sq / count as f64 - mean * mean;
    Some(variance as f32)
}

/// The share of its zero-vector variance one block keeps along `vector`, or `None` when no match
/// stays in the frame.
fn host_gain(frames: &StatsFrames, block_x: u32, block_y: u32, vector: [i32; 2]) -> Option<f32> {
    let zero_variance = host_variance(frames, block_x, block_y, [0, 0])?;
    let vector_variance = host_variance(frames, block_x, block_y, vector)?;

    Some(vector_variance / zero_variance)
}

#[test]
fn compensated_stats_cancel_a_known_pan() {
    check_compensated_stats_cancel_a_known_pan(run_stats);
}

#[test]
fn a_zero_field_reads_the_plain_frame_difference() {
    check_a_zero_field_reads_the_plain_frame_difference(run_stats);
}

#[test]
fn off_frame_displacement_zeroes_the_record() {
    check_off_frame_displacement_zeroes_the_record(run_stats);
}

#[test]
fn texture_lane_reads_mean_cell_energy() {
    check_texture_lane_reads_mean_cell_energy(run_stats);
}

#[test]
fn each_channel_texture_lane_reads_its_own_cell_energy() {
    check_each_channel_texture_lane_reads_its_own_cell_energy(run_stats);
}

#[test]
fn moved_lane_flags_non_zero_vectors() {
    check_moved_lane_flags_non_zero_vectors(run_stats);
}

#[test]
fn covering_block_rule_picks_the_origin_block() {
    check_covering_block_rule_picks_the_origin_block(run_stats);
}

#[test]
fn noise_fitted_vector_keeps_the_zero_vector_residual() {
    check_noise_fitted_vector_keeps_the_zero_vector_residual(run_stats);
}

#[test]
fn gain_limit_splits_blocks_either_side_of_it() {
    check_gain_limit_splits_blocks_either_side_of_it(run_stats);
}

pub(crate) fn check_compensated_stats_cancel_a_known_pan(run: StatsRunner) {
    let (width, height) = (128u32, 96u32);
    let sigma = 2.0 / 255.0;

    // `previous` is `new` shifted by `(+3, -2)`, so `new(x, y)` matches `previous(x + 3, y - 2)`.
    let new_clean = texture_frame(width, height, 3, 2);
    let previous_clean = texture_frame(width, height, 0, 4);
    let frames = StatsFrames {
        width,
        height,
        channels: 1,
        previous: noisy_field_over(&previous_clean, width, height, sigma, 1),
        new: noisy_field_over(&new_clean, width, height, sigma, 2),
    };

    let grid = MotionGrid::uniform(width, height, 8, [3, -2]);
    let compensated = run(&frames, Some(&grid));
    let raw = run(&frames, None);

    let compensated_sigma = median_of(block_sigmas(&frames, &compensated));
    let raw_sigma = median_of(block_sigmas(&frames, &raw));

    let relative_error = (compensated_sigma - sigma).abs() / sigma;
    assert!(
        relative_error <= 0.05,
        "compensated sigma {compensated_sigma} vs true {sigma} (rel err {relative_error:.3})"
    );
    assert!(
        raw_sigma > 3.0 * sigma,
        "raw sigma {raw_sigma} should read the pan, not the noise"
    );
}

pub(crate) fn check_a_zero_field_reads_the_plain_frame_difference(run: StatsRunner) {
    let (width, height) = (45u32, 29u32);

    for channels in [1u32, 2] {
        let ring = hashed_ring(width, height, channels, 2, 5);
        let frame_len = (width * height * channels) as usize;
        let frames = StatsFrames {
            width,
            height,
            channels,
            previous: ring[..frame_len].to_vec(),
            new: ring[frame_len..].to_vec(),
        };
        let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
        let sum_d2_lane = channels as usize;
        let moved_lane = 2 * channels as usize + BLOCK_MOVED_LANE as usize;

        let records = run(&frames, None);

        for block_y in 0..blocks_y {
            for block_x in 0..blocks_x {
                let record = frames.record(&records, block_x, block_y);
                let label = format!("channels {channels}, block ({block_x}, {block_y})");
                let expected = host_sum_d2(&frames, block_x, block_y, [0, 0]);
                let sum_d2 = record[sum_d2_lane];
                let relative_error = (sum_d2 - expected).abs() / expected;

                assert!(
                    relative_error <= 1e-4,
                    "{label}: sum_d2 {sum_d2}, expected {expected}"
                );
                assert_eq!(record[moved_lane], 0.0, "{label}");
            }
        }
    }
}

pub(crate) fn check_off_frame_displacement_zeroes_the_record(run: StatsRunner) {
    let (width, height) = (96u32, 48u32);

    // `new(x, y)` matches `previous(x + 20, y)`, so every block follows the vector.
    let frames = StatsFrames {
        width,
        height,
        channels: 1,
        previous: texture_frame(width, height, 0, 0),
        new: texture_frame(width, height, 20, 0),
    };
    let grid = MotionGrid::uniform(width, height, 8, [20, 0]);
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);

    let records = run(&frames, Some(&grid));

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let record = frames.record(&records, block_x, block_y);
            let zeroed = record.iter().all(|&value| value == 0.0);
            let expect_zeroed = block_x + 2 >= blocks_x;
            assert_eq!(zeroed, expect_zeroed, "block ({block_x}, {block_y}): {record:?}");
        }
    }
}

pub(crate) fn check_texture_lane_reads_mean_cell_energy(run: StatsRunner) {
    // The last block column is 8 pixels wide, so it holds 2 by 4 full cells and 10 pairs.
    let (width, height) = (56u32, 32u32);
    let slope = 3.0f32 / 1024.0;
    let ramp: Vec<f32> = (0..width * height)
        .map(|index| (index % width) as f32 * slope)
        .collect();
    let frames = StatsFrames {
        width,
        height,
        channels: 1,
        previous: vec![0.5; ramp.len()],
        new: ramp,
    };
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    // Horizontal cell pairs differ by `4 * slope` and vertical pairs by nothing. A full block holds
    // 12 of each, and the ragged block 4 horizontal and 6 vertical.
    let cell_step = 4.0 * slope;
    let full_expected = 12.0 * cell_step * cell_step / 24.0;
    let ragged_expected = 4.0 * cell_step * cell_step / 10.0;
    let texture_lane = 2 + BLOCK_TEXTURE_LANE as usize;

    let records = run(&frames, None);

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let record = frames.record(&records, block_x, block_y);
            let texture = record[texture_lane];
            let ragged = block_x + 1 == blocks_x;
            let expected = if ragged { ragged_expected } else { full_expected };
            let relative_error = (texture - expected).abs() / expected;
            assert!(
                relative_error <= 1e-5,
                "block ({block_x}, {block_y}): texture {texture}, expected {expected}"
            );
        }
    }
}

pub(crate) fn check_each_channel_texture_lane_reads_its_own_cell_energy(run: StatsRunner) {
    // Channel 0 ramps across and channel 1 ramps down, so each channel's texture has its own value.
    let (width, height) = (56u32, 32u32);
    let across_slope = 3.0f32 / 1024.0;
    let down_slope = 5.0f32 / 1024.0;
    let mut new = Vec::with_capacity((2 * width * height) as usize);
    for index in 0..width * height {
        let across = (index % width) as f32 * across_slope;
        let down = (index / width) as f32 * down_slope;
        new.push(across);
        new.push(down);
    }

    let frames = StatsFrames {
        width,
        height,
        channels: 2,
        previous: vec![0.5; new.len()],
        new,
    };
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    // A full block holds 12 pairs along each ramp out of 24. The ragged block holds 4 horizontal
    // and 6 vertical pairs out of 10.
    let across_step = 4.0 * across_slope;
    let down_step = 4.0 * down_slope;
    let full_expected = [
        12.0 * across_step * across_step / 24.0,
        12.0 * down_step * down_step / 24.0,
    ];
    let ragged_expected = [
        4.0 * across_step * across_step / 10.0,
        6.0 * down_step * down_step / 10.0,
    ];
    let still = MotionGrid::from_fn(width, height, TEMPORAL_NOISE_BLOCK, |_, _| [0, 0]);

    for motion in [None, Some(&still)] {
        let records = run(&frames, motion);

        for block_y in 0..blocks_y {
            for block_x in 0..blocks_x {
                let record = frames.record(&records, block_x, block_y);
                let ragged = block_x + 1 == blocks_x;
                let expected = if ragged { ragged_expected } else { full_expected };

                for channel in 0..2u32 {
                    let lane = texture_lane(2, channel) as usize;
                    let texture = record[lane];
                    let wanted = expected[channel as usize];
                    let relative_error = (texture - wanted).abs() / wanted;
                    let what = format!("block ({block_x}, {block_y}) channel {channel}");
                    assert!(
                        relative_error <= 1e-5,
                        "{what}: texture {texture}, expected {wanted}"
                    );
                }
            }
        }
    }
}

pub(crate) fn check_moved_lane_flags_non_zero_vectors(run: StatsRunner) {
    // Five block columns leave the rightmost one even, so no shifted block leaves the frame.
    // `new(x, y)` matches `previous(x + 1, y)`, so every odd column follows its vector.
    let (width, height) = (80u32, 32u32);
    let frames = StatsFrames {
        width,
        height,
        channels: 1,
        previous: texture_frame(width, height, 0, 0),
        new: texture_frame(width, height, 1, 0),
    };
    let vector_at = |col: u32, _row: u32| if col.is_multiple_of(2) { [0, 0] } else { [1, 0] };
    let grid = MotionGrid::from_fn(width, height, TEMPORAL_NOISE_BLOCK, vector_at);
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let moved_lane = 2 + BLOCK_MOVED_LANE as usize;

    let records = run(&frames, Some(&grid));

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let record = frames.record(&records, block_x, block_y);
            let expected = (block_x % 2) as f32;
            assert_eq!(record[moved_lane], expected, "block ({block_x}, {block_y})");
        }
    }
}

pub(crate) fn check_covering_block_rule_picks_the_origin_block(run: StatsRunner) {
    for step in [4u32, 8, 32] {
        assert_covering_block_rule(step, run);
    }
}

/// Every noise block reads the vector of the motion block covering its origin, and every other
/// motion block holds the decoy.
///
/// At step 32 each motion block covers some noise block's origin, so no decoy fits.
fn assert_covering_block_rule(step: u32, run: StatsRunner) {
    let (width, height) = (64u32, 64u32);
    let motion_blocks_x = width.div_ceil(step);
    let motion_blocks_y = height.div_ceil(step);
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let covering_col = |block_x: u32| (block_x * TEMPORAL_NOISE_BLOCK / step).min(motion_blocks_x - 1);
    let covering_row = |block_y: u32| (block_y * TEMPORAL_NOISE_BLOCK / step).min(motion_blocks_y - 1);

    // Each motion block's own vector points inwards, so no noise block it covers leaves the frame.
    let motion_vector = |col: u32, row: u32| {
        let reach_x = 1 + ((col + 2 * row) % 3) as i32;
        let reach_y = ((col * row) % 3) as i32;
        let shift_x = if col * step < width / 2 { reach_x } else { -reach_x };
        let shift_y = if row * step < height / 2 {
            reach_y
        } else {
            -reach_y
        };
        [shift_x, shift_y]
    };
    let block_vector = |block_x: u32, block_y: u32| {
        let col = covering_col(block_x);
        let row = covering_row(block_y);
        motion_vector(col, row)
    };

    let ring = hashed_ring(width, height, 1, 2, 13);
    let frame_len = (width * height) as usize;
    let mut frames = StatsFrames {
        width,
        height,
        channels: 1,
        previous: ring[..frame_len].to_vec(),
        new: ring[frame_len..].to_vec(),
    };
    plant_block_matches(&mut frames, block_vector);
    frames.new = noisy_field_over(&frames.new, width, height, 0.01, 14);

    let vector_at = |col: u32, row: u32| {
        let origin_col = (0..blocks_x).any(|block_x| covering_col(block_x) == col);
        let origin_row = (0..blocks_y).any(|block_y| covering_row(block_y) == row);
        if origin_col && origin_row {
            motion_vector(col, row)
        } else {
            DECOY_VECTOR
        }
    };
    let grid = MotionGrid::from_fn(width, height, step, vector_at);

    let records = run(&frames, Some(&grid));

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let record = frames.record(&records, block_x, block_y);
            let vector = block_vector(block_x, block_y);
            let label = format!("step {step}, block ({block_x}, {block_y})");
            let gain = host_gain(&frames, block_x, block_y, vector).expect("the match stays in the frame");
            assert!(gain <= COMPENSATION_GAIN_MAX, "{label}: gain {gain}");

            let expected = host_sum_d2(&frames, block_x, block_y, vector);
            let relative_error = (record[1] - expected).abs() / expected;
            assert!(
                relative_error <= 1e-4,
                "{label}: sum_d2 {}, expected {expected}",
                record[1]
            );
        }
    }
}

/// Copies each block of `new` into `previous` at its shifted position, so a block matches along
/// its own vector except where a neighbour's copy overlaps it.
fn plant_block_matches(frames: &mut StatsFrames, vector_at: impl Fn(u32, u32) -> [i32; 2]) {
    let (blocks_x, blocks_y) = temporal_stats_blocks(frames.width, frames.height);

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let vector = vector_at(block_x, block_y);
            let (block_width, block_height) = frames.block_extent(block_x, block_y);

            for local_y in 0..block_height {
                for local_x in 0..block_width {
                    let x = block_x * TEMPORAL_NOISE_BLOCK + local_x;
                    let y = block_y * TEMPORAL_NOISE_BLOCK + local_y;
                    let prev_x = (x as i32 + vector[0]) as u32;
                    let prev_y = (y as i32 + vector[1]) as u32;
                    let new_index = (y * frames.width + x) as usize;
                    let prev_index = (prev_y * frames.width + prev_x) as usize;
                    frames.previous[prev_index] = frames.new[new_index];
                }
            }
        }
    }
}

/// On independent noise a forced vector explains nothing, so most blocks keep the zero-vector
/// residual. A block whose gain still falls to the limit by chance follows the vector, as the host
/// rule says.
pub(crate) fn check_noise_fitted_vector_keeps_the_zero_vector_residual(run: StatsRunner) {
    let (width, height) = (64u32, 48u32);
    let sigma = 2.0 / 255.0;
    let clean = vec![0.5f32; (width * height) as usize];
    let frames = StatsFrames {
        width,
        height,
        channels: 1,
        previous: noisy_field_over(&clean, width, height, sigma, 31),
        new: noisy_field_over(&clean, width, height, sigma, 32),
    };
    let vector = [1, 0];
    let grid = MotionGrid::uniform(width, height, 8, vector);
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let moved_lane = 2 + BLOCK_MOVED_LANE as usize;

    let compensated = run(&frames, Some(&grid));
    let raw = run(&frames, None);

    let mut kept = 0;
    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let gain = host_gain(&frames, block_x, block_y, vector).expect("the match stays in the frame");
            let follows = gain <= COMPENSATION_GAIN_MAX;
            let record = frames.record(&compensated, block_x, block_y);
            let label = format!("block ({block_x}, {block_y}) gain {gain}");
            let expected_moved = if follows { 1.0 } else { 0.0 };
            assert_eq!(record[moved_lane], expected_moved, "{label}");

            if follows {
                continue;
            }

            let raw_record = frames.record(&raw, block_x, block_y);
            let record_bits: Vec<u32> = record.iter().map(|value| value.to_bits()).collect();
            let raw_bits: Vec<u32> = raw_record.iter().map(|value| value.to_bits()).collect();
            assert_eq!(record_bits, raw_bits, "{label}");
            kept += 1;
        }
    }

    let blocks = blocks_x * blocks_y;
    assert!(
        kept * 4 >= blocks * 3,
        "only {kept} of {blocks} blocks kept the zero vector"
    );
}

/// `new` is `previous` panned by one pixel plus fresh noise of twice its variance, so the pan's
/// gain sits near [COMPENSATION_GAIN_MAX] and blocks land on both sides of the limit.
pub(crate) fn check_gain_limit_splits_blocks_either_side_of_it(run: StatsRunner) {
    let (width, height) = (128u32, 128u32);
    let sigma = 0.02;
    let clean = vec![0.5f32; (width * height) as usize];
    let previous = noisy_field_over(&clean, width, height, sigma, 41);
    let panned: Vec<f32> = (0..width * height)
        .map(|index| {
            let x = (index % width + 1).min(width - 1);
            let y = index / width;
            previous[(y * width + x) as usize]
        })
        .collect();
    let fresh_sigma = sigma * std::f32::consts::SQRT_2;
    let new = noisy_field_over(&panned, width, height, fresh_sigma, 42);
    let frames = StatsFrames {
        width,
        height,
        channels: 1,
        previous,
        new,
    };
    let vector = [1, 0];
    let grid = MotionGrid::uniform(width, height, TEMPORAL_NOISE_BLOCK, vector);
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let moved_lane = 2 + BLOCK_MOVED_LANE as usize;

    let records = run(&frames, Some(&grid));

    let mut followed_near = 0;
    let mut kept_near = 0;
    for block_y in 0..blocks_y {
        // The last column's shifted block leaves the frame, which zeroes it whatever its gain.
        for block_x in 0..blocks_x - 1 {
            let gain = host_gain(&frames, block_x, block_y, vector).expect("the match stays in the frame");
            if (gain - COMPENSATION_GAIN_MAX).abs() < 1e-3 {
                continue;
            }

            let follows = gain <= COMPENSATION_GAIN_MAX;
            let record = frames.record(&records, block_x, block_y);
            let expected_moved = if follows { 1.0 } else { 0.0 };
            let label = format!("block ({block_x}, {block_y}) gain {gain}");
            assert_eq!(record[moved_lane], expected_moved, "{label}");

            let near = (gain - COMPENSATION_GAIN_MAX).abs() <= 0.1;
            if near && follows {
                followed_near += 1;
            } else if near {
                kept_near += 1;
            }
        }
    }

    assert!(
        followed_near > 0 && kept_near > 0,
        "{followed_near} followed and {kept_near} kept blocks sit within 0.1 of the limit"
    );
}
