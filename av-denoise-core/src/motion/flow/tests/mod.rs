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
