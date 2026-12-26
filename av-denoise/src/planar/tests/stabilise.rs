use super::pan_reseed::stream;
use super::reseed::test_plane_options;
use super::*;
use crate::{Nl4dOptions, StabilizeStrength};

const STATIC_WIDTH: u32 = 96;
const STATIC_HEIGHT: u32 = 96;
const STATIC_FRAMES: usize = 16;

const PAN_WIDTH: u32 = 160;
const PAN_HEIGHT: u32 = 128;
const PAN_FRAMES: usize = 16;
const PAN_DX: f32 = 1.0;
const PAN_DY: f32 = 0.5;

fn yuv420_layout(width: u32, height: u32) -> FrameLayout {
    FrameLayout {
        width,
        height,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

fn nl4d_stabilise_options(
    stabilize: Option<StabilizeStrength>,
    intent: ChannelIntent,
    deterministic: bool,
) -> PlaneOptions {
    let nl4d = Nl4dOptions {
        sigma: Some(1.0 / 255.0),
        stabilize,
        ..Nl4dOptions::default()
    };

    PlaneOptions {
        intent,
        algorithm: Algorithm::Nl4d(nl4d),
        deterministic,
        ..test_plane_options(2)
    }
}

fn hash_lattice(cell_x: i32, cell_y: i32, seed: u32) -> f32 {
    let mut hash = (cell_x as u32).wrapping_mul(0x8DA6_B343) ^ (cell_y as u32).wrapping_mul(0xD816_3841);
    hash ^= seed.wrapping_mul(0x9E37_79B9);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    hash as f32 / u32::MAX as f32
}

fn value_noise(world_x: f32, world_y: f32, spacing: f32, seed: u32) -> f32 {
    let scaled_x = world_x / spacing;
    let scaled_y = world_y / spacing;
    let cell_x = scaled_x.floor();
    let cell_y = scaled_y.floor();
    let blend_x = scaled_x - cell_x;
    let blend_y = scaled_y - cell_y;
    let left = cell_x as i32;
    let top_row = cell_y as i32;
    let top_left = hash_lattice(left, top_row, seed);
    let top_right = hash_lattice(left + 1, top_row, seed);
    let bottom_left = hash_lattice(left, top_row + 1, seed);
    let bottom_right = hash_lattice(left + 1, top_row + 1, seed);
    let top = top_left + (top_right - top_left) * blend_x;
    let bottom = bottom_left + (bottom_right - bottom_left) * blend_x;

    top + (bottom - top) * blend_y
}

fn static_dither_plane(width: u32, height: u32, frame_index: usize, seed: u32) -> Vec<u8> {
    let sign = if frame_index.is_multiple_of(2) { 2.0 } else { -2.0 };
    let mut samples = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        for column in 0..width {
            let gradient = (column as f32 / width as f32) * 80.0 + (row as f32 / height as f32) * 50.0;
            let texture = value_noise(column as f32, row as f32, 8.0, seed) * 40.0;
            let value = (40.0 + gradient + texture + sign).clamp(16.0, 235.0);
            samples.push(value.round() as u8);
        }
    }

    samples
}

fn static_dither_clip(layout: &FrameLayout, frame_count: usize) -> Vec<Planes> {
    let (chroma_width, chroma_height) = layout.chroma_dims();

    (0..frame_count)
        .map(|frame_index| Planes {
            y: static_dither_plane(layout.width, layout.height, frame_index, 11),
            u: static_dither_plane(chroma_width, chroma_height, frame_index, 22),
            v: static_dither_plane(chroma_width, chroma_height, frame_index, 33),
        })
        .collect()
}

/// Textured background with sharp step-edge rectangles so both motion tracking and edge sharpness
/// are well defined.
fn pan_scene_value(world_x: f32, world_y: f32, seed: u32) -> f32 {
    let background = value_noise(world_x, world_y, 6.0, seed) * 70.0;
    let cell_x = world_x.rem_euclid(32.0);
    let cell_y = world_y.rem_euclid(32.0);
    let inside_box = (8.0..22.0).contains(&cell_x) && (8.0..22.0).contains(&cell_y);
    let edge_boost = if inside_box { 80.0 } else { 0.0 };

    45.0 + background + edge_boost
}

fn pan_flicker_plane(width: u32, height: u32, scale: u32, frame_index: usize, seed: u32) -> Vec<u8> {
    let shift_x = frame_index as f32 * PAN_DX;
    let shift_y = frame_index as f32 * PAN_DY;
    let flicker = if frame_index.is_multiple_of(2) { 2.0 } else { -2.0 };
    let mut samples = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        for column in 0..width {
            let world_x = (column * scale) as f32 + shift_x;
            let world_y = (row * scale) as f32 + shift_y;
            let clean = pan_scene_value(world_x, world_y, seed);
            let value = (clean + flicker).clamp(16.0, 235.0);
            samples.push(value.round() as u8);
        }
    }

    samples
}

fn pan_flicker_clip(layout: &FrameLayout, frame_count: usize) -> Vec<Planes> {
    let (chroma_width, chroma_height) = layout.chroma_dims();

    (0..frame_count)
        .map(|frame_index| Planes {
            y: pan_flicker_plane(layout.width, layout.height, 1, frame_index, 101),
            u: pan_flicker_plane(chroma_width, chroma_height, 2, frame_index, 202),
            v: pan_flicker_plane(chroma_width, chroma_height, 2, frame_index, 303),
        })
        .collect()
}

fn plane_temporal_mse(frames: &[&[u8]], start: usize, end: usize) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;

    for index in start..end {
        let prev = frames[index - 1];
        let curr = frames[index];
        for (&prev_sample, &curr_sample) in prev.iter().zip(curr.iter()) {
            let delta = i32::from(prev_sample) - i32::from(curr_sample);
            let diff = f64::from(delta);
            sum_sq += diff * diff;
            count += 1;
        }
    }

    sum_sq / count as f64
}

fn sample_bilinear(plane: &[u8], width: usize, height: usize, sample_x: f32, sample_y: f32) -> f64 {
    let clamped_x = sample_x.clamp(0.0, (width - 1) as f32);
    let clamped_y = sample_y.clamp(0.0, (height - 1) as f32);
    let x0 = clamped_x.floor() as usize;
    let y0 = clamped_y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let frac_x = f64::from(clamped_x - x0 as f32);
    let frac_y = f64::from(clamped_y - y0 as f32);

    let top_left = f64::from(plane[y0 * width + x0]);
    let top_right = f64::from(plane[y0 * width + x1]);
    let bottom_left = f64::from(plane[y1 * width + x0]);
    let bottom_right = f64::from(plane[y1 * width + x1]);
    let top = top_left + (top_right - top_left) * frac_x;
    let bottom = bottom_left + (bottom_right - bottom_left) * frac_x;

    top + (bottom - top) * frac_y
}

/// Mean temporal variance along the true motion trajectory over interior frames and pixels.
fn trajectory_temporal_variance(
    planes: &[&[u8]],
    width: usize,
    height: usize,
    step_x: f32,
    step_y: f32,
    start_frame: usize,
    end_frame: usize,
) -> f64 {
    let margin_x = (end_frame as f32 * step_x).ceil() as usize + 8;
    let margin_y = (end_frame as f32 * step_y).ceil() as usize + 8;
    let frame_count = (end_frame - start_frame) as f64;
    let mut total_variance = 0.0f64;
    let mut point_count = 0usize;

    for base_y in margin_y..(height - margin_y) {
        for base_x in margin_x..(width - margin_x) {
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;

            for (frame_offset, plane) in planes[start_frame..end_frame].iter().enumerate() {
                let frame_index = start_frame + frame_offset;
                let sample_x = base_x as f32 - frame_index as f32 * step_x;
                let sample_y = base_y as f32 - frame_index as f32 * step_y;
                let sample = sample_bilinear(plane, width, height, sample_x, sample_y);
                sum += sample;
                sum_sq += sample * sample;
            }

            let mean = sum / frame_count;
            let variance = (sum_sq / frame_count - mean * mean).max(0.0);
            total_variance += variance;
            point_count += 1;
        }
    }

    total_variance / point_count as f64
}

/// Mean interior L1 gradient magnitude, measuring preserved edge sharpness.
fn interior_edge_sharpness(plane: &[u8], width: usize, height: usize, margin: usize) -> f64 {
    let mut gradient_sum = 0.0f64;
    let mut count = 0usize;

    for row in margin..(height - margin) {
        for column in margin..(width - margin) {
            let center = i32::from(plane[row * width + column]);
            let right = i32::from(plane[row * width + column + 1]);
            let down = i32::from(plane[(row + 1) * width + column]);
            let grad = (right - center).abs() + (down - center).abs();
            gradient_sum += f64::from(grad);
            count += 1;
        }
    }

    gradient_sum / count as f64
}

#[test]
fn stabilise_reduces_static_dither_monotonically() {
    let layout = yuv420_layout(STATIC_WIDTH, STATIC_HEIGHT);
    let frames = static_dither_clip(&layout, STATIC_FRAMES);
    let levels = [
        None,
        Some(StabilizeStrength::VeryLow),
        Some(StabilizeStrength::Low),
        Some(StabilizeStrength::Medium),
        Some(StabilizeStrength::High),
        Some(StabilizeStrength::VeryHigh),
    ];

    let mut luma_mses = Vec::with_capacity(levels.len());
    for strength in levels {
        let options = nl4d_stabilise_options(strength, ChannelIntent::LumaChroma, true);
        let mut denoiser = PlanarDenoiser::create(&options, layout).unwrap();
        let output = stream(&mut denoiser, &frames);
        assert_eq!(output.len(), STATIC_FRAMES);

        let y_planes: Vec<&[u8]> = output.iter().map(|planes| planes.y.as_slice()).collect();
        let mse = plane_temporal_mse(&y_planes, 4, STATIC_FRAMES - 3);
        luma_mses.push((strength, mse));
    }

    for pair in luma_mses.windows(2) {
        let (prev_strength, prev_mse) = pair[0];
        let (next_strength, next_mse) = pair[1];
        assert!(
            prev_mse > next_mse,
            "expected monotonic temporal MSE drop: {prev_strength:?} ({prev_mse:.6}) > {next_strength:?} ({next_mse:.6}), all={luma_mses:?}"
        );
    }
}

#[test]
fn stabilise_tracks_subpixel_camera_pan_luma_and_chroma() {
    let layout = yuv420_layout(PAN_WIDTH, PAN_HEIGHT);
    let frames = pan_flicker_clip(&layout, PAN_FRAMES);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let baseline_options = nl4d_stabilise_options(None, ChannelIntent::LumaChroma, true);
    let mut baseline_denoiser = PlanarDenoiser::create(&baseline_options, layout).unwrap();
    let baseline = stream(&mut baseline_denoiser, &frames);

    let stabilised_options =
        nl4d_stabilise_options(Some(StabilizeStrength::Medium), ChannelIntent::LumaChroma, true);
    let mut stabilised_denoiser = PlanarDenoiser::create(&stabilised_options, layout).unwrap();
    let stabilised = stream(&mut stabilised_denoiser, &frames);
    assert_eq!(baseline.len(), PAN_FRAMES);
    assert_eq!(stabilised.len(), PAN_FRAMES);

    let start_frame = 4;
    let end_frame = PAN_FRAMES - 3;

    let base_y: Vec<&[u8]> = baseline.iter().map(|planes| planes.y.as_slice()).collect();
    let stab_y: Vec<&[u8]> = stabilised.iter().map(|planes| planes.y.as_slice()).collect();
    let base_u: Vec<&[u8]> = baseline.iter().map(|planes| planes.u.as_slice()).collect();
    let stab_u: Vec<&[u8]> = stabilised.iter().map(|planes| planes.u.as_slice()).collect();
    let base_v: Vec<&[u8]> = baseline.iter().map(|planes| planes.v.as_slice()).collect();
    let stab_v: Vec<&[u8]> = stabilised.iter().map(|planes| planes.v.as_slice()).collect();

    let base_y_var = trajectory_temporal_variance(
        &base_y,
        PAN_WIDTH as usize,
        PAN_HEIGHT as usize,
        PAN_DX,
        PAN_DY,
        start_frame,
        end_frame,
    );
    let stab_y_var = trajectory_temporal_variance(
        &stab_y,
        PAN_WIDTH as usize,
        PAN_HEIGHT as usize,
        PAN_DX,
        PAN_DY,
        start_frame,
        end_frame,
    );
    let base_u_var = trajectory_temporal_variance(
        &base_u,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );
    let stab_u_var = trajectory_temporal_variance(
        &stab_u,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );
    let base_v_var = trajectory_temporal_variance(
        &base_v,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );
    let stab_v_var = trajectory_temporal_variance(
        &stab_v,
        chroma_width as usize,
        chroma_height as usize,
        PAN_DX * 0.5,
        PAN_DY * 0.5,
        start_frame,
        end_frame,
    );

    assert!(
        stab_y_var < base_y_var,
        "expected luma trajectory variance to drop: stabilised={stab_y_var:.6}, baseline={base_y_var:.6}"
    );
    assert!(
        stab_u_var < base_u_var,
        "expected U trajectory variance to drop: stabilised={stab_u_var:.6}, baseline={base_u_var:.6}"
    );
    assert!(
        stab_v_var < base_v_var,
        "expected V trajectory variance to drop: stabilised={stab_v_var:.6}, baseline={base_v_var:.6}"
    );

    let mid = PAN_FRAMES / 2;
    let base_sharpness =
        interior_edge_sharpness(&baseline[mid].y, PAN_WIDTH as usize, PAN_HEIGHT as usize, 24);
    let stab_sharpness =
        interior_edge_sharpness(&stabilised[mid].y, PAN_WIDTH as usize, PAN_HEIGHT as usize, 24);

    assert!(
        stab_sharpness >= base_sharpness * 0.90,
        "expected edge sharpness to be preserved on pan: stabilised={stab_sharpness:.4}, baseline={base_sharpness:.4}"
    );
}

#[test]
fn stabilise_chroma_only_channel_mode_succeeds() {
    let layout = yuv420_layout(STATIC_WIDTH, STATIC_HEIGHT);
    let frames = static_dither_clip(&layout, STATIC_FRAMES);

    let chroma_options = nl4d_stabilise_options(Some(StabilizeStrength::Medium), ChannelIntent::Chroma, true);
    let mut chroma_denoiser = PlanarDenoiser::create(&chroma_options, layout).unwrap();
    let chroma_output = stream(&mut chroma_denoiser, &frames);
    assert_eq!(chroma_output.len(), STATIC_FRAMES);

    let both_options =
        nl4d_stabilise_options(Some(StabilizeStrength::Medium), ChannelIntent::LumaChroma, true);
    let mut both_denoiser = PlanarDenoiser::create(&both_options, layout).unwrap();
    let both_output = stream(&mut both_denoiser, &frames);
    assert_eq!(both_output.len(), STATIC_FRAMES);

    for (index, planes) in chroma_output.iter().enumerate() {
        assert_eq!(
            planes.y, frames[index].y,
            "frame {index}: luma passthrough must stay bit-identical"
        );
        assert_eq!(
            planes.u, both_output[index].u,
            "frame {index}: U must match LumaChroma output"
        );
        assert_eq!(
            planes.v, both_output[index].v,
            "frame {index}: V must match LumaChroma output"
        );
    }
}

#[test]
fn stabilise_is_deterministic_bit_exact() {
    let layout = yuv420_layout(PAN_WIDTH, PAN_HEIGHT);
    let frames = pan_flicker_clip(&layout, 12);
    let options = nl4d_stabilise_options(Some(StabilizeStrength::Medium), ChannelIntent::LumaChroma, true);

    let mut first_denoiser = PlanarDenoiser::create(&options, layout).unwrap();
    let first = stream(&mut first_denoiser, &frames);

    let mut second_denoiser = PlanarDenoiser::create(&options, layout).unwrap();
    let second = stream(&mut second_denoiser, &frames);
    assert_eq!(first.len(), second.len());

    for (index, (left, right)) in first.iter().zip(second.iter()).enumerate() {
        assert_eq!(
            left.y, right.y,
            "frame {index}: Y diverged between deterministic runs"
        );
        assert_eq!(
            left.u, right.u,
            "frame {index}: U diverged between deterministic runs"
        );
        assert_eq!(
            left.v, right.v,
            "frame {index}: V diverged between deterministic runs"
        );
    }
}

#[test]
fn stabilise_preserves_moving_fine_detail_at_medium_and_high() {
    let width = 160_u32;
    let height = 128_u32;
    let frame_count = 16_usize;
    let step_x = 0.5_f32;
    let step_y = 0.25_f32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let shift_x = frame_index as f32 * step_x;
            let shift_y = frame_index as f32 * step_y;
            let flicker = if frame_index.is_multiple_of(2) { 1.0 } else { -1.0 };

            let mut y_plane = Vec::with_capacity((width * height) as usize);
            for row in 0..height {
                for col in 0..width {
                    let world_x = col as f32 + shift_x;
                    let world_y = row as f32 + shift_y;
                    // Left half: flat region with subtle flicker; right half: 1-px high-frequency lines.
                    let clean = if col < width / 2 {
                        90.0 + value_noise(world_x, world_y, 16.0, 401) * 8.0
                    } else {
                        let line_x = (world_x.rem_euclid(6.0) - 3.0).abs();
                        let line_y = (world_y.rem_euclid(6.0) - 3.0).abs();
                        let strand = if line_x < 0.75 || line_y < 0.75 {
                            170.0
                        } else {
                            60.0
                        };
                        strand + value_noise(world_x, world_y, 4.0, 402) * 20.0
                    };
                    y_plane.push((clean + flicker).clamp(16.0, 235.0).round() as u8);
                }
            }

            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let base_options = nl4d_stabilise_options(None, ChannelIntent::Luma, true);
    let mut base_denoiser = PlanarDenoiser::create(&base_options, layout).expect("create baseline");
    let baseline = stream(&mut base_denoiser, &frames);

    let mid = frame_count / 2;
    let base_sharpness = interior_edge_sharpness(&baseline[mid].y, width as usize, height as usize, 24);
    let flat_mse = |clip: &[Planes]| -> f64 {
        let mut sum_sq = 0.0_f64;
        let mut count = 0_usize;
        for idx in 4..(frame_count - 3) {
            for row in 24..(height as usize - 24) {
                for col in 24..(width as usize / 2 - 8) {
                    let prev = i32::from(clip[idx - 1].y[row * width as usize + col]);
                    let curr = i32::from(clip[idx].y[row * width as usize + col]);
                    let diff = f64::from(curr - prev);
                    sum_sq += diff * diff;
                    count += 1;
                }
            }
        }
        sum_sq / count as f64
    };
    let base_flat_mse = flat_mse(&baseline);

    for strength in [
        StabilizeStrength::VeryLow,
        StabilizeStrength::Medium,
        StabilizeStrength::High,
    ] {
        let stab_options = nl4d_stabilise_options(Some(strength), ChannelIntent::Luma, true);
        let mut stab_denoiser = PlanarDenoiser::create(&stab_options, layout).expect("create stabilised");
        let stabilised = stream(&mut stab_denoiser, &frames);

        let stab_sharpness = interior_edge_sharpness(&stabilised[mid].y, width as usize, height as usize, 24);
        let stab_flat_mse = flat_mse(&stabilised);

        assert!(
            stab_sharpness >= base_sharpness * 0.92,
            "{strength:?}: moving detail sharpness {stab_sharpness:.4} < 92% of baseline {base_sharpness:.4}"
        );
        assert!(
            stab_flat_mse < base_flat_mse,
            "{strength:?}: expected flat-region temporal MSE to drop: stabilised={stab_flat_mse:.6}, baseline={base_flat_mse:.6}"
        );
    }
}

#[test]
fn stabilise_prevents_disocclusion_ghosting() {
    let width = 160_u32;
    let height = 96_u32;
    let frame_count = 14_usize;
    let step_x = 6_u32;
    let box_w = 28_u32;
    let box_top = 24_u32;
    let box_bottom = 72_u32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let box_left = 16 + frame_index as u32 * step_x;
            let box_right = box_left + box_w;
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let bg = 50.0 + value_noise(col as f32, row as f32, 6.0, 501) * 18.0;
                    let inside = (box_left..box_right).contains(&col) && (box_top..box_bottom).contains(&row);
                    let value = if inside { bg + 120.0 } else { bg };
                    y_plane.push(value.clamp(16.0, 235.0).round() as u8);
                }
            }

            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let base_options = nl4d_stabilise_options(None, ChannelIntent::Luma, true);
    let mut base_denoiser = PlanarDenoiser::create(&base_options, layout).expect("create baseline");
    let baseline = stream(&mut base_denoiser, &frames);

    let stab_options = nl4d_stabilise_options(Some(StabilizeStrength::High), ChannelIntent::Luma, true);
    let mut stab_denoiser = PlanarDenoiser::create(&stab_options, layout).expect("create stabilised");
    let stabilised = stream(&mut stab_denoiser, &frames);

    let mut max_disoccluded_err = 0_i32;
    for frame_index in 4..(frame_count - 2) {
        let box_left = 16 + frame_index as u32 * step_x;
        let strip_start = box_left - step_x;
        let strip_end = box_left;

        for row in (box_top + 2)..(box_bottom - 2) {
            for col in strip_start..strip_end {
                let idx = (row * width + col) as usize;
                let err = (i32::from(stabilised[frame_index].y[idx])
                    - i32::from(baseline[frame_index].y[idx]))
                .abs();
                max_disoccluded_err = max_disoccluded_err.max(err);
            }
        }
    }

    assert!(
        max_disoccluded_err <= 3,
        "disoccluded strip behind fast foreground had ghosting residual {max_disoccluded_err} > 3"
    );
}

#[test]
fn stabilise_tracks_brightness_fade_without_lag() {
    let width = 96_u32;
    let height = 96_u32;
    let frame_count = 16_usize;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let fade_offset = frame_index as f32 * 2.5;
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let texture = value_noise(col as f32, row as f32, 8.0, 601) * 30.0;
                    let value = (50.0 + texture + fade_offset).clamp(16.0, 235.0);
                    y_plane.push(value.round() as u8);
                }
            }

            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let base_options = nl4d_stabilise_options(None, ChannelIntent::Luma, true);
    let mut base_denoiser = PlanarDenoiser::create(&base_options, layout).expect("create baseline");
    let baseline = stream(&mut base_denoiser, &frames);

    let stab_options = nl4d_stabilise_options(Some(StabilizeStrength::High), ChannelIntent::Luma, true);
    let mut stab_denoiser = PlanarDenoiser::create(&stab_options, layout).expect("create stabilised");
    let stabilised = stream(&mut stab_denoiser, &frames);

    for frame_index in 6..14 {
        let base_mean = baseline[frame_index]
            .y
            .iter()
            .map(|&sample| f64::from(sample))
            .sum::<f64>()
            / baseline[frame_index].y.len() as f64;
        let stab_mean = stabilised[frame_index]
            .y
            .iter()
            .map(|&sample| f64::from(sample))
            .sum::<f64>()
            / stabilised[frame_index].y.len() as f64;
        let lag = (base_mean - stab_mean).abs();

        assert!(
            lag <= 1.5,
            "frame {frame_index}: fade tracking lag {lag:.4} > 1.5 codes (base={base_mean:.2}, stab={stab_mean:.2})"
        );
    }
}

fn synthetic_grain_sample(col: u32, row: u32, frame_index: usize, seed: u32, sigma: f32) -> f32 {
    let base_seed = seed.wrapping_add((frame_index as u32 + 1).wrapping_mul(131));
    let u0 = hash_lattice(col as i32, row as i32, base_seed);
    let u1 = hash_lattice(col as i32, row as i32, base_seed + 1);
    let u2 = hash_lattice(col as i32, row as i32, base_seed + 2);
    2.0 * (u0 + u1 + u2 - 1.5) * sigma
}

fn nl4d_measured_stabilise_options(
    stabilize: Option<StabilizeStrength>,
    intent: ChannelIntent,
) -> PlaneOptions {
    let nl4d = Nl4dOptions {
        sigma: None,
        stabilize,
        ..Nl4dOptions::default()
    };

    PlaneOptions {
        intent,
        algorithm: Algorithm::Nl4d(nl4d),
        deterministic: true,
        ..test_plane_options(2)
    }
}

#[test]
fn stabilise_hardens_live_action_grain_monotonically_under_measured_sigma() {
    let width = 160_u32;
    let height = 128_u32;
    let frame_count = 24_usize;
    let step_x = 0.5_f32;
    let step_y = 0.25_f32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    let frames: Vec<Planes> = (0..frame_count)
        .map(|frame_index| {
            let shift_x = frame_index as f32 * step_x;
            let shift_y = frame_index as f32 * step_y;
            let swim = if frame_index.is_multiple_of(2) { 1.6 } else { -1.6 };
            let mut y_plane = Vec::with_capacity((width * height) as usize);

            for row in 0..height {
                for col in 0..width {
                    let world_x = col as f32 + shift_x;
                    let world_y = row as f32 + shift_y;
                    let clean = if col < width / 2 {
                        let wave_x = (world_x * std::f32::consts::TAU / 48.0).sin();
                        let wave_y = (world_y * std::f32::consts::TAU / 48.0).cos();
                        120.0 + 35.0 * wave_x + 35.0 * wave_y
                    } else {
                        let line_x = (world_x.rem_euclid(8.0) - 4.0).abs();
                        let line_y = (world_y.rem_euclid(8.0) - 4.0).abs();
                        let strand = if line_x < 0.75 || line_y < 0.75 {
                            175.0
                        } else {
                            65.0
                        };
                        strand + value_noise(world_x, world_y, 8.0, 702) * 35.0
                    };
                    let fine_grain = synthetic_grain_sample(col, row, frame_index, 701, 6.0);
                    y_plane.push((clean + fine_grain + swim).clamp(16.0, 235.0).round() as u8);
                }
            }

            let neutral_chroma = vec![128_u8; (chroma_width * chroma_height) as usize];
            Planes {
                y: y_plane,
                u: neutral_chroma.clone(),
                v: neutral_chroma,
            }
        })
        .collect();

    let levels = [
        None,
        Some(StabilizeStrength::VeryLow),
        Some(StabilizeStrength::Low),
        Some(StabilizeStrength::Medium),
        Some(StabilizeStrength::High),
        Some(StabilizeStrength::VeryHigh),
    ];

    let smooth_trajectory_variance = |clip: &[Planes]| -> f64 {
        let start_frame = 6_usize;
        let end_frame = 21_usize;
        let span_frames = (end_frame - start_frame) as f64;
        let mut total_var = 0.0_f64;
        let mut count = 0_usize;

        for base_y in 24..104_usize {
            for base_x in 24..72_usize {
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                for (offset, planes) in clip[start_frame..end_frame].iter().enumerate() {
                    let frame_index = start_frame + offset;
                    let sample_x = base_x as f32 - (frame_index - start_frame) as f32 * step_x;
                    let sample_y = base_y as f32 - (frame_index - start_frame) as f32 * step_y;
                    let sample =
                        sample_bilinear(&planes.y, width as usize, height as usize, sample_x, sample_y);
                    sum += sample;
                    sum_sq += sample * sample;
                }
                let mean = sum / span_frames;
                total_var += (sum_sq / span_frames - mean * mean).max(0.0);
                count += 1;
            }
        }

        total_var / count as f64
    };

    let right_half_sharpness = |plane: &[u8]| -> f64 {
        let mut grad_sum = 0.0_f64;
        let mut count = 0_usize;
        for row in 24..104_usize {
            for col in 88..136_usize {
                let center = i32::from(plane[row * width as usize + col]);
                let right = i32::from(plane[row * width as usize + col + 1]);
                let down = i32::from(plane[(row + 1) * width as usize + col]);
                grad_sum += f64::from((right - center).abs() + (down - center).abs());
                count += 1;
            }
        }
        grad_sum / count as f64
    };

    let mut variances = Vec::with_capacity(levels.len());
    let mut baseline_sharpness = 0.0_f64;
    let mut very_high_output = Vec::new();

    for strength in levels {
        let options = nl4d_measured_stabilise_options(strength, ChannelIntent::Luma);
        let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
        let output = stream(&mut denoiser, &frames);
        assert_eq!(output.len(), frame_count);

        let var = smooth_trajectory_variance(&output);
        variances.push((strength, var));

        if strength.is_none() {
            baseline_sharpness = right_half_sharpness(&output[12].y);
        } else if strength == Some(StabilizeStrength::VeryHigh) {
            let vh_sharpness = right_half_sharpness(&output[12].y);
            assert!(
                vh_sharpness >= baseline_sharpness * 0.92,
                "VeryHigh moving edge sharpness ({vh_sharpness:.4}) < 92% of baseline ({baseline_sharpness:.4})"
            );
            very_high_output = output;
        }
    }

    for pair in variances.windows(2) {
        let (prev_strength, prev_var) = pair[0];
        let (next_strength, next_var) = pair[1];
        assert!(
            prev_var > next_var,
            "expected monotonic smooth-region temporal variance drop: {prev_strength:?} ({prev_var:.6}) > {next_strength:?} ({next_var:.6}), all={variances:?}"
        );
    }

    let (_, base_var) = variances[0];
    let (_, vh_var) = *variances.last().expect("variances non-empty");
    assert!(
        vh_var <= base_var * 0.70,
        "expected >= 30% smooth-region temporal variance reduction at VeryHigh: vh={vh_var:.6}, base={base_var:.6}"
    );

    // Deterministic bit-exact repeatability at VeryHigh.
    let repeat_options =
        nl4d_measured_stabilise_options(Some(StabilizeStrength::VeryHigh), ChannelIntent::Luma);
    let mut repeat_denoiser = PlanarDenoiser::create(&repeat_options, layout).expect("create repeat");
    let repeat_output = stream(&mut repeat_denoiser, &frames);
    for (idx, (first, second)) in very_high_output.iter().zip(repeat_output.iter()).enumerate() {
        assert_eq!(first.y, second.y, "frame {idx}: VeryHigh Y diverged");
    }
}

#[test]
fn stabilise_measured_reseed_after_cut_matches_streaming_bit_exact() {
    let width = 96_u32;
    let height = 96_u32;
    let layout = yuv420_layout(width, height);
    let (chroma_width, chroma_height) = layout.chroma_dims();

    for intent in [ChannelIntent::LumaChroma, ChannelIntent::Chroma] {
        let options = nl4d_measured_stabilise_options(Some(StabilizeStrength::High), intent);
        let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
        let span = denoiser.window_span();
        let cut_frame = span.behind + 2;
        let target_frame = cut_frame + 2;
        let total_frames = target_frame + span.ahead + 1;

        let frames: Vec<Planes> = (0..total_frames)
            .map(|frame_index| {
                let mut y_plane = Vec::with_capacity((width * height) as usize);
                for row in 0..height {
                    for col in 0..width {
                        let value = if frame_index < cut_frame {
                            45.0 + 25.0 * (col as f32 / width as f32)
                        } else {
                            let base = 165.0 + 30.0 * (row as f32 / height as f32);
                            base + synthetic_grain_sample(col, row, frame_index, 801, 8.0)
                        };
                        y_plane.push(value.clamp(16.0, 235.0).round() as u8);
                    }
                }

                let mut u_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
                let mut v_plane = Vec::with_capacity((chroma_width * chroma_height) as usize);
                for row in 0..chroma_height {
                    for col in 0..chroma_width {
                        let (u_val, v_val) = if frame_index < cut_frame {
                            (115.0_f32, 115.0_f32)
                        } else {
                            let u_grain = synthetic_grain_sample(col, row, frame_index, 802, 5.0);
                            let v_grain = synthetic_grain_sample(col, row, frame_index, 803, 5.0);
                            (145.0 + u_grain, 145.0 + v_grain)
                        };
                        u_plane.push(u_val.clamp(16.0, 240.0).round() as u8);
                        v_plane.push(v_val.clamp(16.0, 240.0).round() as u8);
                    }
                }

                Planes {
                    y: y_plane,
                    u: u_plane,
                    v: v_plane,
                }
            })
            .collect();

        let streamed = stream(&mut denoiser, &frames);
        let window = &frames[(target_frame - span.behind)..=(target_frame + span.ahead)];
        let reseeded = denoiser.reseed(window).expect("reseed after cut");

        assert_eq!(
            reseeded.y, streamed[target_frame].y,
            "{intent:?}: Y diverged between reseed and streaming"
        );
        assert_eq!(
            reseeded.u, streamed[target_frame].u,
            "{intent:?}: U diverged between reseed and streaming"
        );
        assert_eq!(
            reseeded.v, streamed[target_frame].v,
            "{intent:?}: V diverged between reseed and streaming"
        );
    }
}
