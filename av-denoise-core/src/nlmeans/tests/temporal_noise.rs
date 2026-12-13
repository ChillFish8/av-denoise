use super::helpers::*;
use crate::noise::temporal::{MotionFieldShape, StatsSlots, run_temporal_noise_stats};
use crate::noise::{
    BLOCK_MOVED_LANE,
    BLOCK_TEXTURE_LANE,
    FrameGeometry,
    TEMPORAL_NOISE_BLOCK,
    aggregate_temporal_noise_stats,
    temporal_stats_blocks,
    temporal_stats_record_len,
    temporal_stats_slot_len,
};
use crate::testing::signals::{correlated_noisy_frame, noisy_copy, noisy_field_over};

/// Runs the temporal-residual stats kernel on `previous` and `new` as ring slots 0 and 1.
///
/// Both frames are packed as `pixels * channels`, and slot 1's stats are returned. The stats
/// buffer starts full of garbage, so a lane the kernel never writes shows up as a mismatch.
fn run_temporal_stats(width: u32, height: u32, channels: u32, previous: &[f32], new: &[f32]) -> Vec<f32> {
    let client = make_client();
    let frame_count = 2u32;
    let frame_len = (width * height * channels) as usize;
    assert_eq!(previous.len(), frame_len);
    assert_eq!(new.len(), frame_len);

    let mut ring = vec![0.0f32; frame_len * frame_count as usize];
    ring[..frame_len].copy_from_slice(previous);
    ring[frame_len..].copy_from_slice(new);

    let input_buf = client.upload(&ring).expect("upload ring");
    let slot_words = temporal_stats_slot_len(width, height, channels);
    let stats_fill = vec![-7.0f32; slot_words];
    let stats_buf = client.upload(&stats_fill).expect("upload stats fill");
    let mv_field = client.upload(&[0i32; 2]).expect("upload still mv field");

    let geometry = FrameGeometry { width, height };
    let slots = StatsSlots { new: 1, prev: 0 };
    run_temporal_noise_stats(
        &client,
        &input_buf,
        &mv_field,
        stats_buf.whole(),
        geometry,
        channels,
        MotionFieldShape::STILL,
        slots,
    )
    .expect("temporal noise stats dispatch failed");

    client.read(&stats_buf).expect("readback failed")
}

/// CPU oracle for `nlm_temporal_noise_stats`, written from scratch rather than from a closed form.
///
/// Only valid for `channels == 1`, because it fills only channel 0's texture.
fn reference_temporal_stats(
    width: u32,
    height: u32,
    channels: u32,
    previous: &[f32],
    new: &[f32],
) -> Vec<f32> {
    let channel_stride = channels as usize;
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let record_len = temporal_stats_record_len(channels) as usize;
    let mut out = vec![0.0f32; (blocks_x * blocks_y) as usize * record_len];

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let origin_x = block_x * TEMPORAL_NOISE_BLOCK;
            let origin_y = block_y * TEMPORAL_NOISE_BLOCK;
            let block_width = TEMPORAL_NOISE_BLOCK.min(width - origin_x);
            let block_height = TEMPORAL_NOISE_BLOCK.min(height - origin_y);

            let mut sum_d = vec![0.0f32; channel_stride];
            let mut sum_d2 = vec![0.0f32; channel_stride];
            let mut sum_lag = 0.0f32;

            for local_y in 0..block_height {
                let y = origin_y + local_y;
                let mut luma_residual_row = Vec::with_capacity(block_width as usize);
                for local_x in 0..block_width {
                    let x = origin_x + local_x;
                    let idx = (y * width + x) as usize;
                    for channel in 0..channel_stride {
                        let sample = idx * channel_stride + channel;
                        let residual = new[sample] - previous[sample];
                        sum_d[channel] += residual;
                        sum_d2[channel] += residual * residual;
                        if channel == 0 {
                            luma_residual_row.push(residual);
                        }
                    }
                }

                for local_x in 0..(block_width as usize).saturating_sub(1) {
                    sum_lag += luma_residual_row[local_x] * luma_residual_row[local_x + 1];
                }
            }

            let block_index = (block_y * blocks_x + block_x) as usize;
            let base = block_index * record_len;
            out[base..base + channel_stride].copy_from_slice(&sum_d);
            out[base + channel_stride..base + 2 * channel_stride].copy_from_slice(&sum_d2);
            out[base + 2 * channel_stride] = sum_lag;

            let luma_at = |x: u32, y: u32| new[(y * width + x) as usize * channel_stride];
            let texture = host_block_texture(luma_at, origin_x, origin_y, block_width, block_height);

            let lanes_base = base + 2 * channel_stride;
            out[lanes_base + BLOCK_TEXTURE_LANE as usize] = texture;
            out[lanes_base + BLOCK_MOVED_LANE as usize] = 0.0;
        }
    }

    out
}

/// The mean squared difference between adjacent 4x4-cell means of a block, over the cells fully
/// inside the frame, or 0 with fewer than two such cells.
fn host_block_texture(
    luma_at: impl Fn(u32, u32) -> f32,
    origin_x: u32,
    origin_y: u32,
    block_width: u32,
    block_height: u32,
) -> f32 {
    let full_cols = block_width / 4;
    let full_rows = block_height / 4;
    let cell_mean = |cell_x: u32, cell_y: u32| {
        let mut sum = 0.0f32;
        for dy in 0..4 {
            for dx in 0..4 {
                let x = origin_x + 4 * cell_x + dx;
                let y = origin_y + 4 * cell_y + dy;
                sum += luma_at(x, y);
            }
        }

        sum / 16.0
    };

    let mut energy = 0.0f32;
    let mut pairs = 0u32;
    for cell_y in 0..full_rows {
        for cell_x in 0..full_cols {
            let here = cell_mean(cell_x, cell_y);
            if cell_x + 1 < full_cols {
                let right = cell_mean(cell_x + 1, cell_y);
                let step_x = here - right;
                energy += step_x * step_x;
                pairs += 1;
            }

            if cell_y + 1 < full_rows {
                let below = cell_mean(cell_x, cell_y + 1);
                let step_y = here - below;
                energy += step_y * step_y;
                pairs += 1;
            }
        }
    }

    if pairs == 0 {
        return 0.0;
    }

    energy / pairs as f32
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, message: &str) {
    assert_eq!(actual.len(), expected.len(), "{message}: length mismatch");
    for (i, (&actual_value, &expected_value)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual_value - expected_value).abs() <= tolerance,
            "{message}: index {i}: got {actual_value}, expected {expected_value} (tol {tolerance})"
        );
    }
}

/// The frame grids into exactly four full blocks, so every block's sums have a closed form.
#[test]
fn kernel_uniform_diff_exact_sums() {
    let width = 32;
    let height = 32;
    let difference = 0.1f32;
    let previous = vec![0.0f32; (width * height) as usize];
    let new = vec![difference; (width * height) as usize];

    let block_pixels = 256.0f32;
    let lag_pairs = 240.0f32;
    let expected_block = [
        block_pixels * difference,
        block_pixels * difference * difference,
        lag_pairs * difference * difference,
    ];

    let got = run_temporal_stats(width, height, 1, &previous, &new);
    let oracle = reference_temporal_stats(width, height, 1, &previous, &new);

    let record_len = temporal_stats_record_len(1) as usize;
    for block in 0..4 {
        let record = &got[block * record_len..block * record_len + 3];
        let label = format!("block {block}");
        assert_close(record, &expected_block, 1e-4, &label);
    }

    assert_close(&got, &oracle, 1e-4, "kernel vs CPU oracle");
}

/// Checked against the CPU oracle rather than a closed form, covering per-pixel variation the uniform
/// test cannot reach.
#[test]
fn kernel_gradient_diff_exact_sums() {
    let width = 48;
    let height = 32;
    let mut previous = vec![0.0f32; (width * height) as usize];
    let mut new = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            new[(y * width + x) as usize] = x as f32;
        }
    }

    // `previous` stays zero so the residual equals `new`.
    previous.fill(0.0);

    let got = run_temporal_stats(width, height, 1, &previous, &new);
    let oracle = reference_temporal_stats(width, height, 1, &previous, &new);
    assert_close(&got, &oracle, 1e-2, "kernel vs CPU oracle (gradient diff)");
}

/// A 33x17 frame leaves a last column one pixel wide and a last row one pixel tall.
///
/// A uniform difference still has a closed form per block, using each block's truncated counts.
#[test]
fn kernel_ragged_block_dims() {
    let width = 33;
    let height = 17;
    let difference = 0.2f32;
    let previous = vec![0.0f32; (width * height) as usize];
    let new = vec![difference; (width * height) as usize];

    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    assert_eq!((blocks_x, blocks_y), (3, 2));

    let got = run_temporal_stats(width, height, 1, &previous, &new);
    let oracle = reference_temporal_stats(width, height, 1, &previous, &new);
    assert_close(&got, &oracle, 1e-4, "kernel vs CPU oracle (ragged)");

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let block_width = TEMPORAL_NOISE_BLOCK.min(width - block_x * TEMPORAL_NOISE_BLOCK);
            let block_height = TEMPORAL_NOISE_BLOCK.min(height - block_y * TEMPORAL_NOISE_BLOCK);
            let block_pixels = (block_width * block_height) as f32;
            let lag_pairs = (block_height * block_width.saturating_sub(1)) as f32;
            let expected = [
                block_pixels * difference,
                block_pixels * difference * difference,
                lag_pairs * difference * difference,
            ];

            let block = (block_y * blocks_x + block_x) as usize;
            let record_len = temporal_stats_record_len(1) as usize;
            let record = &got[block * record_len..block * record_len + 3];
            // Looser than the oracle comparison, because the kernel accumulates up to 256 copies of a
            // value f32 cannot hold exactly while the closed form multiplies once.
            let label = format!("ragged block ({block_x},{block_y}), dims {block_width}x{block_height}");
            assert_close(record, &expected, 5e-3, &label);
        }
    }
}

/// A textured frame with a small, pixel-varying residual.
fn textured_pair(width: u32, height: u32) -> (Vec<f32>, Vec<f32>) {
    let mut new = vec![0.0f32; (width * height) as usize];
    let mut previous = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let value = 0.2 + 0.6 * ((x * 7 + y * 13) % 17) as f32 / 17.0;
            new[idx] = value;
            let offset = 0.02 * (((x + y) % 3) as f32 - 1.0);
            previous[idx] = (value + offset).clamp(0.0, 1.0);
        }
    }

    (previous, new)
}

/// A 45x29 frame leaves the last column 13 pixels wide and the last row 13 pixels tall.
#[test]
fn textured_records_match_the_oracle_on_ragged_edges() {
    let width = 45u32;
    let height = 29u32;
    let (previous, new) = textured_pair(width, height);

    let got = run_temporal_stats(width, height, 1, &previous, &new);
    let oracle = reference_temporal_stats(width, height, 1, &previous, &new);

    assert_close(&got, &oracle, 1e-4, "kernel vs CPU oracle (textured)");
}

#[test]
fn white_noise_pair_recovers_known_sigma() {
    let size = 256;
    let true_sigma = 8.0 / 255.0;

    let previous = noisy_copy(size, 0.5, true_sigma, 1);
    let new = noisy_copy(size, 0.5, true_sigma, 2);

    let records = run_temporal_stats(size, size, 1, &previous, &new);
    let sample = aggregate_temporal_noise_stats(&records, 1, size, size)
        .expect("a static white-noise pair should clear the static-block floor");

    let rel_err = (sample.sigma[0] - true_sigma).abs() / true_sigma;
    assert!(
        rel_err <= 0.10,
        "estimated sigma {} vs true {true_sigma} (rel err {rel_err:.3})",
        sample.sigma[0]
    );
}

/// The temporal measurement ignores spatial correlation, so the sigma stays within 10%.
///
/// The correlation reading must still register the blur, which Immerkær reads low.
#[test]
fn correlated_noise_pair_recovers_marginal_sigma_and_rho() {
    let width = 256;
    let height = 256;
    let sigma_marginal = 8.0 / 255.0;
    // The blur scales the variance by 0.375, the sum of its squared taps, so the sigma before the
    // blur is raised to land the blurred field on the target.
    let sigma_pre = sigma_marginal / 0.375f32.sqrt();

    let previous = correlated_noisy_frame(width, height, 0.5, sigma_pre, 11);
    let new = correlated_noisy_frame(width, height, 0.5, sigma_pre, 12);

    let records = run_temporal_stats(width, height, 1, &previous, &new);
    let sample = aggregate_temporal_noise_stats(&records, 1, width, height)
        .expect("a static correlated-noise pair should clear the static-block floor");

    let rel_err = (sample.sigma[0] - sigma_marginal).abs() / sigma_marginal;
    assert!(
        rel_err <= 0.10,
        "estimated sigma {} vs marginal truth {sigma_marginal} (rel err {rel_err:.3})",
        sample.sigma[0]
    );
    assert!(
        sample.rho > 0.4,
        "expected rho > 0.4 for horizontally-blurred grain, got {}",
        sample.rho
    );
}

/// A ramp shifted by a few pixels stands in for motion, and its steady per-pixel offset fails the
/// static check almost everywhere.
#[test]
fn moving_content_pair_mostly_non_static() {
    let width = 64;
    let height = 64;
    let shift = 4u32;

    let mut previous = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            previous[(y * width + x) as usize] = x as f32 / width as f32;
        }
    }

    let mut new = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + shift).min(width - 1);
            new[(y * width + x) as usize] = previous[(y * width + source_x) as usize];
        }
    }

    let records = run_temporal_stats(width, height, 1, &previous, &new);
    let sample = aggregate_temporal_noise_stats(&records, 1, width, height);
    let static_fraction = sample.map(|sample| sample.static_fraction).unwrap_or(0.0);

    assert!(
        static_fraction < 0.5,
        "expected mostly non-static blocks under a content shift, got static_fraction={static_fraction}"
    );
}

/// The top half is static flat content and the bottom half is fine texture panning a few pixels, both
/// under the same noise.
///
/// The panning residual averages near zero over a block, so the mean check alone lets nearly the
/// whole frame through. Only the top half is really noise, so the aggregation must reject most of
/// the bottom half.
#[test]
fn moving_texture_pair_near_zero_mean_residual_recovers_true_sigma() {
    let width = 128;
    let height = 128;
    let true_sigma = 2.0 / 255.0;
    let texture_sigma_pre = 24.0 / 255.0 / 0.375f32.sqrt();
    let shift = 3u32;
    let base = 0.5f32;

    // One texture field for the bottom half, independent of the measurement noise added below.
    let raw_texture = correlated_noisy_frame(width, height / 2, base, texture_sigma_pre, 1);

    let mut clean_previous = vec![base; (width * height) as usize];
    let mut clean_new = vec![base; (width * height) as usize];
    for y in 0..(height / 2) {
        for x in 0..width {
            let previous_value = raw_texture[(y * width + x) as usize];
            let source_x = (x + shift).min(width - 1);
            let new_value = raw_texture[(y * width + source_x) as usize];
            let out_y = height / 2 + y;
            clean_previous[(out_y * width + x) as usize] = previous_value;
            clean_new[(out_y * width + x) as usize] = new_value;
        }
    }

    let previous = noisy_field_over(&clean_previous, width, height, true_sigma, 11);
    let new = noisy_field_over(&clean_new, width, height, true_sigma, 12);

    let records = run_temporal_stats(width, height, 1, &previous, &new);
    let sample = aggregate_temporal_noise_stats(&records, 1, width, height)
        .expect("the static top half should clear STATIC_FRACTION_MIN on its own");

    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let total_blocks = blocks_x * blocks_y;
    let top_half_blocks = total_blocks / 2;
    assert!(
        (sample.static_fraction * total_blocks as f32) <= top_half_blocks as f32 * 1.5,
        "expected static_fraction to stay close to the true static top half ({} of {total_blocks} \
         blocks), got {}",
        top_half_blocks,
        sample.static_fraction
    );

    let rel_err = (sample.sigma[0] - true_sigma).abs() / true_sigma;
    assert!(
        rel_err <= 0.25,
        "estimated sigma {} vs true static-half sigma {true_sigma} (rel err {rel_err:.3})",
        sample.sigma[0]
    );
}
