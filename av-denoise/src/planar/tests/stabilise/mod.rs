mod flat_wall;
mod per_plane;
mod quality;
mod reseed;
mod smoothing;

use crate::planar::tests::reseed::test_plane_options;
use crate::{
    Algorithm,
    ChannelIntent,
    ChromaSiting,
    Depth,
    FrameLayout,
    Nl4dOptions,
    PlaneOptions,
    Planes,
    StabilizeSmoothing,
    StabilizeStrength,
    Subsampling,
};

pub(super) const STATIC_WIDTH: u32 = 96;
pub(super) const STATIC_HEIGHT: u32 = 96;
pub(super) const STATIC_FRAMES: usize = 16;

pub(super) const PAN_WIDTH: u32 = 160;
pub(super) const PAN_HEIGHT: u32 = 128;
pub(super) const PAN_FRAMES: usize = 16;
pub(super) const PAN_DX: f32 = 1.0;
pub(super) const PAN_DY: f32 = 0.5;

pub(super) fn yuv420_layout(width: u32, height: u32) -> FrameLayout {
    FrameLayout {
        width,
        height,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

pub(super) fn nl4d_stabilise_options(
    stabilize: Option<StabilizeStrength>,
    intent: ChannelIntent,
    deterministic: bool,
) -> PlaneOptions {
    nl4d_stabilise_smoothing_options(stabilize, StabilizeSmoothing::OFF, intent, deterministic)
}

pub(super) fn nl4d_stabilise_smoothing_options(
    stabilize: Option<StabilizeStrength>,
    stabilize_smoothing: StabilizeSmoothing,
    intent: ChannelIntent,
    deterministic: bool,
) -> PlaneOptions {
    let nl4d = Nl4dOptions {
        sigma: Some(1.0 / 255.0),
        stabilize,
        stabilize_smoothing,
        ..Nl4dOptions::default()
    };

    PlaneOptions {
        intent,
        algorithm: Algorithm::Nl4d(nl4d),
        deterministic,
        ..test_plane_options(2)
    }
}

pub(super) fn nl4d_measured_stabilise_options(
    stabilize: Option<StabilizeStrength>,
    intent: ChannelIntent,
) -> PlaneOptions {
    nl4d_measured_stabilise_smoothing_options(stabilize, StabilizeSmoothing::OFF, intent)
}

pub(super) fn nl4d_measured_stabilise_smoothing_options(
    stabilize: Option<StabilizeStrength>,
    stabilize_smoothing: StabilizeSmoothing,
    intent: ChannelIntent,
) -> PlaneOptions {
    let nl4d = Nl4dOptions {
        sigma: None,
        stabilize,
        stabilize_smoothing,
        ..Nl4dOptions::default()
    };

    PlaneOptions {
        intent,
        algorithm: Algorithm::Nl4d(nl4d),
        deterministic: true,
        ..test_plane_options(2)
    }
}

pub(super) fn hash_lattice(cell_x: i32, cell_y: i32, seed: u32) -> f32 {
    let mut hash = (cell_x as u32).wrapping_mul(0x8DA6_B343) ^ (cell_y as u32).wrapping_mul(0xD816_3841);
    hash ^= seed.wrapping_mul(0x9E37_79B9);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    hash as f32 / u32::MAX as f32
}

pub(super) fn value_noise(world_x: f32, world_y: f32, spacing: f32, seed: u32) -> f32 {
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

pub(super) fn synthetic_grain_sample(col: u32, row: u32, frame_index: usize, seed: u32, sigma: f32) -> f32 {
    let base_seed = seed.wrapping_add((frame_index as u32 + 1).wrapping_mul(131));
    let u0 = hash_lattice(col as i32, row as i32, base_seed);
    let u1 = hash_lattice(col as i32, row as i32, base_seed + 1);
    let u2 = hash_lattice(col as i32, row as i32, base_seed + 2);
    2.0 * (u0 + u1 + u2 - 1.5) * sigma
}

fn static_dither_plane(width: u32, height: u32, frame_index: usize, seed: u32) -> Vec<u8> {
    let frame_seed = seed.wrapping_add((frame_index as u32 + 1).wrapping_mul(131));
    let mut samples = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        for column in 0..width {
            let gradient = (column as f32 / width as f32) * 80.0 + (row as f32 / height as f32) * 50.0;
            let texture = value_noise(column as f32, row as f32, 8.0, seed) * 40.0;
            let amp = 1.0 + 5.0 * (column as f32 / width as f32);
            let dither = if hash_lattice(column as i32, row as i32, frame_seed) < 0.5 {
                -amp
            } else {
                amp
            };
            let value = (40.0 + gradient + texture + dither).clamp(16.0, 235.0);
            samples.push(value.round() as u8);
        }
    }

    samples
}

pub(super) fn static_dither_clip(layout: &FrameLayout, frame_count: usize) -> Vec<Planes> {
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

pub(super) fn pan_flicker_clip(layout: &FrameLayout, frame_count: usize) -> Vec<Planes> {
    let (chroma_width, chroma_height) = layout.chroma_dims();

    (0..frame_count)
        .map(|frame_index| Planes {
            y: pan_flicker_plane(layout.width, layout.height, 1, frame_index, 101),
            u: pan_flicker_plane(chroma_width, chroma_height, 2, frame_index, 202),
            v: pan_flicker_plane(chroma_width, chroma_height, 2, frame_index, 303),
        })
        .collect()
}

pub(super) fn plane_temporal_mse(frames: &[&[u8]], start: usize, end: usize) -> f64 {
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

pub(super) fn sample_bilinear(
    plane: &[u8],
    width: usize,
    height: usize,
    sample_x: f32,
    sample_y: f32,
) -> f64 {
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
pub(super) fn trajectory_temporal_variance(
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
pub(super) fn interior_edge_sharpness(plane: &[u8], width: usize, height: usize, margin: usize) -> f64 {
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
