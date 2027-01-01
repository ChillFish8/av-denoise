mod compose;
mod consistency;
mod guide;
mod patchmatch;
mod regularization;
mod repeat;
mod run;
mod run_tune;
mod smooth;
mod subpixel;

use crate::motion::flow::run::FlowPass;
use crate::nl4d::harness::Still;

pub(super) fn active_trit_count(descriptor: u32) -> u32 {
    let active_mask = (descriptor | (descriptor >> 1)) & 0x5555_5555;
    active_mask.count_ones()
}

fn hash_unit(sample_idx: u32, seed: u32) -> f32 {
    let mut state = sample_idx
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(0x9E37_79B9));
    state ^= state >> 15;
    state = state.wrapping_mul(0x85EB_CA6B);
    state ^= state >> 13;
    (state as f32 + 1.0) / (u32::MAX as f32 + 2.0)
}

pub(super) fn gaussian_noise(len: usize, sigma: f32, seed: u32) -> Vec<f32> {
    let mut output = Vec::with_capacity(len);
    for idx in 0..len as u32 {
        let u1 = hash_unit(idx * 2, seed);
        let u2 = hash_unit(idx * 2 + 1, seed);
        let gaussian = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        output.push(sigma * gaussian);
    }

    output
}

fn hash2(gx: i32, gy: i32, seed: u32) -> f32 {
    let mut state = (gx as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((gy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    state = (state ^ (state >> 13)).wrapping_mul(1_274_126_177);
    state ^= state >> 16;
    (state & 0xFFFF) as f32 / 65535.0
}

fn smoothstep(offset: f32) -> f32 {
    offset * offset * (3.0 - 2.0 * offset)
}

fn sample_octave(x: f32, y: f32, cell: f32, seed: u32) -> f32 {
    let fx = x / cell;
    let fy = y / cell;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = smoothstep(fx - x0 as f32);
    let ty = smoothstep(fy - y0 as f32);
    let v00 = hash2(x0, y0, seed);
    let v10 = hash2(x0 + 1, y0, seed);
    let v01 = hash2(x0, y0 + 1, seed);
    let v11 = hash2(x0 + 1, y0 + 1, seed);
    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}

/// Multi-scale non-periodic value noise (octaves at 32, 16, 8, 4 px) so every coarse and fine
/// pyramid level carries unique, non-aliasing structure.
pub(super) fn rich_still(width: u32, height: u32) -> Still {
    let mut luma = vec![0.0_f32; (width * height) as usize];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for y in 0..height {
        for x in 0..width {
            let xf = x as f32;
            let yf = y as f32;
            let val = 0.40 * sample_octave(xf, yf, 32.0, 1)
                + 0.30 * sample_octave(xf, yf, 16.0, 2)
                + 0.20 * sample_octave(xf, yf, 8.0, 3)
                + 0.10 * sample_octave(xf, yf, 4.0, 4);
            min_v = min_v.min(val);
            max_v = max_v.max(val);
            luma[(y * width + x) as usize] = val;
        }
    }
    let span = (max_v - min_v).max(1e-6);
    for sample in &mut luma {
        *sample = ((*sample - min_v) / span).clamp(0.0, 1.0);
    }

    Still { width, height, luma }
}

pub(super) fn ar1_noise(width: u32, height: u32, sigma: f32, rho: f32, seed: u32) -> Vec<f32> {
    let width_usize = width as usize;
    let height_usize = height as usize;
    let eps = gaussian_noise(width_usize * height_usize, 1.0, seed);
    let scale = (1.0 - rho * rho).sqrt();
    let mut horiz = vec![0.0_f32; width_usize * height_usize];

    for row in 0..height_usize {
        let base = row * width_usize;
        horiz[base] = eps[base];
        for col in 1..width_usize {
            horiz[base + col] = rho * horiz[base + col - 1] + scale * eps[base + col];
        }
    }

    let mut output = vec![0.0_f32; width_usize * height_usize];
    for col in 0..width_usize {
        output[col] = horiz[col];
        for row in 1..height_usize {
            let idx = row * width_usize + col;
            let prev_idx = (row - 1) * width_usize + col;
            output[idx] = rho * output[prev_idx] + scale * horiz[idx];
        }
    }

    for sample in &mut output {
        *sample *= sigma;
    }

    output
}

pub(super) fn pack_native_chroma(samples: &[f32], format: crate::SampleFormat) -> Vec<u32> {
    use crate::SampleFormat;

    let words = (format.plane_bytes(samples.len() as u64) / 4) as usize;
    let mut packed = vec![0_u32; words];
    match format {
        SampleFormat::U8 => {
            for (idx, &val) in samples.iter().enumerate() {
                let quantized = (val.clamp(0.0, 1.0) * 255.0).round() as u32;
                packed[idx >> 2] |= (quantized & 0xFF) << ((idx & 3) * 8);
            }
        },
        SampleFormat::U16 { depth } => {
            let max_val = ((1_u32 << depth) - 1) as f32;
            for (idx, &val) in samples.iter().enumerate() {
                let quantized = (val.clamp(0.0, 1.0) * max_val).round() as u32;
                packed[idx >> 1] |= (quantized & 0xFFFF) << ((idx & 1) * 16);
            }
        },
        SampleFormat::F32 => {
            for (idx, &val) in samples.iter().enumerate() {
                packed[idx] = (val - 0.5).to_bits();
            }
        },
    }

    packed
}

pub(super) fn bilinear_shift(plane: &[f32], width: u32, height: u32, dx: f32, dy: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let sx = (col as f32 - dx).clamp(0.0, (width - 1) as f32);
            let sy = (row as f32 - dy).clamp(0.0, (height - 1) as f32);
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let frac_x = sx - x0 as f32;
            let frac_y = sy - y0 as f32;
            let top_left = plane[(y0 * width + x0) as usize];
            let top_right = plane[(y0 * width + x1) as usize];
            let bottom_left = plane[(y1 * width + x0) as usize];
            let bottom_right = plane[(y1 * width + x1) as usize];
            let top = top_left + (top_right - top_left) * frac_x;
            let bottom = bottom_left + (bottom_right - bottom_left) * frac_x;
            out[(row * width + col) as usize] = top + (bottom - top) * frac_y;
        }
    }

    out
}

pub(super) fn gently_shaded_wall(width: u32, height: u32) -> Vec<f32> {
    let mut wall = vec![0.0_f32; (width * height) as usize];
    let inv_w = 1.0 / (width - 1) as f32;
    let inv_h = 1.0 / (height - 1) as f32;
    for row in 0..height {
        for col in 0..width {
            let value = 0.45 + 0.06 * (col as f32 * inv_w) + 0.04 * (row as f32 * inv_h);
            wall[(row * width + col) as usize] = value.clamp(0.0, 1.0);
        }
    }

    wall
}

pub(super) fn interior_median_conf(pass: &FlowPass, conf: &[f32], pair_frame: u64) -> f32 {
    let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
    let conf_stride = pass.pair_ring().layout.conf_stride_words() as usize;
    let l1_w = pass.guide_layout().l1().width as usize;
    let l1_h = pass.guide_layout().l1().height as usize;
    let slice = &conf[slot * conf_stride..(slot + 1) * conf_stride];

    let mut interior = Vec::new();
    for row in 3..(l1_h - 3) {
        for col in 3..(l1_w - 3) {
            interior.push(slice[row * l1_w + col]);
        }
    }
    interior.sort_by(f32::total_cmp);

    interior[interior.len() / 2]
}
