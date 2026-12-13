use super::models::{PanShape, pan_clip};
use super::test_gpu_client;
use crate::gpu::WORD_BYTES;
use crate::noise::temporal::{MotionFieldShape, StatsSlots, run_temporal_noise_stats};
use crate::noise::{FrameGeometry, NOISE_CHANNELS, aggregate_temporal_noise_stats, temporal_stats_slot_len};
use crate::options::ChannelMode;
pub(crate) use crate::tune::tests::fixtures::{noisy_copy, noisy_field_over, seeded_unit_gaussian};

/// The sigma of the texture [panning_frames] slides.
const PAN_TEXTURE_SIGMA: f32 = 24.0 / 255.0;

/// Builds a frame of grain correlated between horizontal neighbours by a `[0.25, 0.5, 0.25]` blur.
///
/// The blur gives a lag-1 correlation of two thirds for any input distribution and scales the
/// variance by 0.375, the sum of the taps squared.
pub(crate) fn correlated_noisy_frame(
    width: u32,
    height: u32,
    base: f32,
    sigma_pre: f32,
    seed: u32,
) -> Vec<f32> {
    correlated_noisy_frame_with_tap(width, height, base, sigma_pre, seed, 0.25)
}

/// Builds grain correlated by a horizontal `[tap, 1 - 2 * tap, tap]` blur, clamped at the edges.
///
/// For taps `(tap, 1 - 2 * tap, tap)` over unit-variance white noise, the lag-1 correlation along x
/// is `2 * tap * (1 - 2 * tap) / (2 * tap^2 + (1 - 2 * tap)^2)`. A tap of `0.125` gives a
/// correlation of about `0.316`.
pub(crate) fn correlated_noisy_frame_with_tap(
    width: u32,
    height: u32,
    base: f32,
    sigma_pre: f32,
    seed: u32,
    tap: f32,
) -> Vec<f32> {
    let centre_tap = 1.0 - 2.0 * tap;

    let mut raw = vec![0.0f32; (width * height) as usize];
    for idx in 0..(width * height) {
        let sample = seeded_unit_gaussian(idx, seed);
        raw[idx as usize] = sample * sigma_pre;
    }

    let mut out = vec![0.0f32; raw.len()];
    for y in 0..height {
        for x in 0..width {
            let left_x = x.saturating_sub(1);
            let right_x = (x + 1).min(width - 1);
            let left = raw[(y * width + left_x) as usize];
            let centre = raw[(y * width + x) as usize];
            let right = raw[(y * width + right_x) as usize];
            let blurred = tap * left + centre_tap * centre + tap * right;
            out[(y * width + x) as usize] = (base + blurred).clamp(0.0, 1.0);
        }
    }

    out
}

/// The f32 bias an engine applies to a frame of `channel_count` channels.
fn boundary_bias(channel_count: usize) -> f32 {
    match channel_count {
        2 => ChannelMode::Chroma.float_bias(),
        _ => ChannelMode::Luma.float_bias(),
    }
}

/// Moves fixture samples between 0 and 1 into the f32 input range.
pub(crate) fn centre(frame: &[f32], channel_count: usize) -> Vec<f32> {
    let bias = boundary_bias(channel_count);
    frame.iter().map(|sample| sample - bias).collect()
}

/// Moves f32 output samples back to between 0 and 1.
pub(crate) fn uncentre(frame: &mut [f32], channel_count: usize) {
    let bias = boundary_bias(channel_count);
    for sample in frame {
        *sample += bias;
    }
}

/// `count` frames of one seeded fine texture sliding `shift` pixels per frame, each with fresh
/// white noise of `sigma`.
///
/// Pixel x of frame t shows texture column `x + shift * t`, so each frame is its predecessor moved
/// `shift` pixels to the left.
pub(crate) fn panning_frames(
    width: u32,
    height: u32,
    shift: u32,
    count: usize,
    sigma: f32,
    seed: u32,
) -> Vec<Vec<f32>> {
    let texture_width = width + shift * count as u32;
    // The blur scales the variance by 0.375, as [correlated_noisy_frame] documents.
    let texture_sigma_pre = PAN_TEXTURE_SIGMA / 0.375f32.sqrt();
    let texture = correlated_noisy_frame(texture_width, height, 0.5, texture_sigma_pre, seed);

    let mut frames = Vec::with_capacity(count);
    for index in 0..count {
        let start_x = shift * index as u32;
        let mut clean = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            let row_start = (row * texture_width + start_x) as usize;
            let row_end = row_start + width as usize;
            clean.extend_from_slice(&texture[row_start..row_end]);
        }

        let noise_seed = seed * 1000 + index as u32;
        let frame = noisy_field_over(&clean, width, height, sigma, noise_seed);
        frames.push(frame);
    }

    frames
}

/// Interleaves equal-length planes into one frame, pixel by pixel.
pub(crate) fn interleave_planes(planes: &[&[f32]]) -> Vec<f32> {
    let pixels = planes[0].len();
    let mut frame = Vec::with_capacity(pixels * planes.len());
    for pixel in 0..pixels {
        for plane in planes {
            frame.push(plane[pixel]);
        }
    }

    frame
}

/// The host reading's sigma over the uncompensated records of `new` against `previous`.
///
/// Both frames are interleaved with `channels` lanes per pixel. It is `None` when the reading has
/// no sample.
pub(crate) fn raw_reading_sigma(
    previous: &[f32],
    new: &[f32],
    width: u32,
    height: u32,
    channels: u32,
) -> Option<[f32; NOISE_CHANNELS as usize]> {
    let client = test_gpu_client();
    let mut ring = previous.to_vec();
    ring.extend_from_slice(new);
    let input_buf = client.upload(&ring).expect("upload ring");

    let slot_words = temporal_stats_slot_len(width, height, channels);
    let slot_bytes = slot_words as u64 * WORD_BYTES;
    let stats_buf = client.alloc(slot_bytes).expect("alloc stats");
    let mv_field = client.upload(&[0i32; 2]).expect("upload still mv field");

    let geometry = FrameGeometry { width, height };
    let slots = StatsSlots { new: 1, prev: 0 };
    run_temporal_noise_stats(
        &client,
        &input_buf,
        &mv_field,
        stats_buf.range(0, slot_bytes),
        geometry,
        channels,
        MotionFieldShape::STILL,
        slots,
    )
    .expect("temporal noise stats dispatch failed");

    let records: Vec<f32> = client.read(&stats_buf).expect("the records read back");
    let sample = aggregate_temporal_noise_stats(&records, channels, width, height);

    sample.map(|sample| sample.sigma)
}

/// Interleaved chroma frames of flat grey plus grain, so no chroma search can find a pan.
pub(crate) fn flat_chroma(width: u32, height: u32, sigma: f32, count: usize) -> Vec<Vec<f32>> {
    let flat = vec![0.5f32; (width * height) as usize];

    (0..count as u32)
        .map(|index| {
            let u_plane = noisy_field_over(&flat, width, height, sigma, 2 * index + 1);
            let v_plane = noisy_field_over(&flat, width, height, sigma, 2 * index + 2);

            u_plane
                .iter()
                .zip(&v_plane)
                .flat_map(|(&u_value, &v_value)| [u_value, v_value])
                .collect()
        })
        .collect()
}

/// The luma planes of a 4:2:0 textured clip panning left by `pan` luma pixels a frame.
pub(crate) fn panning_luma(width: u32, height: u32, pan: u32, sigma: f32, count: usize) -> Vec<Vec<f32>> {
    let shape = PanShape {
        width,
        height,
        chroma_scale: (2, 2),
        shift: (pan, 0),
        sigma,
    };
    let frames = pan_clip(shape, count, 11);

    frames.into_iter().map(|frame| frame.luma).collect()
}

/// A non-flat luma field built from two out-of-phase sine waves.
///
/// It carries real spatial structure rather than noise, which a denoiser can either preserve or
/// destroy.
pub(crate) fn textured_base(width: u32, height: u32) -> Vec<f32> {
    let mut frame = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let x_fraction = x as f32 / width as f32;
            let y_fraction = y as f32 / height as f32;
            let value = 0.5
                + 0.15
                    * (x_fraction * 6.0 * std::f32::consts::PI).sin()
                    * (y_fraction * 4.0 * std::f32::consts::PI).cos();
            frame[(y * width + x) as usize] = value.clamp(0.05, 0.95);
        }
    }

    frame
}

/// `count` interleaved frames of a drifting texture with independent noise per frame and channel.
pub(crate) fn noisy_frames(width: u32, height: u32, channels: u32, count: usize) -> Vec<Vec<f32>> {
    let base = textured_base(width + count as u32, height);
    let mut frames = Vec::with_capacity(count);

    for index in 0..count {
        let mut frame = vec![0.0f32; (width * height * channels) as usize];

        for channel in 0..channels {
            let mut clean = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                let start = (row * (width + count as u32) + index as u32) as usize;
                clean.extend_from_slice(&base[start..start + width as usize]);
            }

            let seed = (index as u32) * 3 + channel;
            let noisy = noisy_field_over(&clean, width, height, 0.03, seed);
            for pixel in 0..(width * height) as usize {
                frame[pixel * channels as usize + channel as usize] = noisy[pixel];
            }
        }

        frames.push(frame);
    }

    frames
}
