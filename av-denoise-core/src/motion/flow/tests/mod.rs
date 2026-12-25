mod compose;
mod consistency;
mod guide;
mod patchmatch;
mod repeat;
mod run;
mod smooth;
mod subpixel;

pub(super) fn active_trit_count(descriptor: u32) -> u32 {
    let active_mask = (descriptor | (descriptor >> 1)) & 0x5555_5555;
    active_mask.count_ones()
}

pub(super) fn gaussian_noise(len: usize, sigma: f32, seed: u32) -> Vec<f32> {
    let mut output = Vec::with_capacity(len);
    for idx in 0..len as u32 {
        let hash = |sample_idx: u32| -> f32 {
            let mut state = sample_idx
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(0x9E37_79B9));
            state ^= state >> 15;
            state = state.wrapping_mul(0x85EB_CA6B);
            state ^= state >> 13;
            (state as f32 + 1.0) / (u32::MAX as f32 + 2.0)
        };
        let u1 = hash(idx * 2);
        let u2 = hash(idx * 2 + 1);
        let gaussian = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        output.push(sigma * gaussian);
    }

    output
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
