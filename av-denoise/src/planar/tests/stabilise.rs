use super::pan_reseed::stream;
use super::reseed::test_plane_options;
use super::*;
use crate::{Nl4dOptions, StabiliseStrength};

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
    stabilise: Option<StabiliseStrength>,
    intent: ChannelIntent,
    deterministic: bool,
) -> PlaneOptions {
    let nl4d = Nl4dOptions {
        sigma: Some(1.0 / 255.0),
        stabilise,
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
        Some(StabiliseStrength::VeryLow),
        Some(StabiliseStrength::Low),
        Some(StabiliseStrength::Medium),
        Some(StabiliseStrength::High),
        Some(StabiliseStrength::VeryHigh),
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
        nl4d_stabilise_options(Some(StabiliseStrength::Medium), ChannelIntent::LumaChroma, true);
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

    let chroma_options = nl4d_stabilise_options(Some(StabiliseStrength::Medium), ChannelIntent::Chroma, true);
    let mut chroma_denoiser = PlanarDenoiser::create(&chroma_options, layout).unwrap();
    let chroma_output = stream(&mut chroma_denoiser, &frames);
    assert_eq!(chroma_output.len(), STATIC_FRAMES);

    let both_options =
        nl4d_stabilise_options(Some(StabiliseStrength::Medium), ChannelIntent::LumaChroma, true);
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
    let options = nl4d_stabilise_options(Some(StabiliseStrength::Medium), ChannelIntent::LumaChroma, true);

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
