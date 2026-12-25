use std::f64::consts::PI;

use av_denoise::Planes;

pub(super) const WIDTH: usize = 384;
pub(super) const HEIGHT: usize = 256;
pub(super) const CW: usize = WIDTH / 2;
pub(super) const CH: usize = HEIGHT / 2;

/// Deterministic SplitMix64 PRNG with Box-Muller standard normal sampling.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(super) fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }

    pub(super) fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Unit-variance 2D separable AR(1) field (white Gaussian when `rho == 0.0`).
pub(super) fn ar1_2d_field(width: usize, height: usize, rho: f64, rng: &mut Rng) -> Vec<f64> {
    if rho <= 0.0 {
        return (0..width * height).map(|_| rng.normal()).collect();
    }
    let burn = 24;
    let bw = width + burn;
    let bh = height + burn;
    let scale = 1.0 - rho * rho;
    let mut buf = vec![0.0_f64; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            let eps = scale * rng.normal();
            let left = if x > 0 { buf[y * bw + (x - 1)] } else { 0.0 };
            let up = if y > 0 { buf[(y - 1) * bw + x] } else { 0.0 };
            let diag = if x > 0 && y > 0 {
                buf[(y - 1) * bw + (x - 1)]
            } else {
                0.0
            };
            buf[y * bw + x] = eps + rho * left + rho * up - rho * rho * diag;
        }
    }
    let mut out = Vec::with_capacity(width * height);
    for y in burn..bh {
        out.extend_from_slice(&buf[y * bw + burn..y * bw + bw]);
    }
    out
}

/// Unit-variance temporal AR(1) sequence of 2D fields (`rho_t == 1.0` for `StaticFrozen`).
pub(super) fn temporal_ar1_sequence(
    frames: usize,
    width: usize,
    height: usize,
    rho_s: f64,
    rho_t: f64,
    rng: &mut Rng,
) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(frames);
    let mut prev = ar1_2d_field(width, height, rho_s, rng);
    out.push(prev.clone());
    let innov_scale = (1.0 - rho_t * rho_t).max(0.0).sqrt();
    for _ in 1..frames {
        if rho_t >= 1.0 {
            out.push(prev.clone());
        } else {
            let fresh = ar1_2d_field(width, height, rho_s, rng);
            let next: Vec<f64> = prev
                .iter()
                .zip(fresh.iter())
                .map(|(&p, &f)| rho_t * p + innov_scale * f)
                .collect();
            prev = next.clone();
            out.push(next);
        }
    }
    out
}

/// Sequence where each unit-variance field is held for `hold_n` consecutive frames.
pub(super) fn held_sequence(
    frames: usize,
    width: usize,
    height: usize,
    rho_s: f64,
    hold_n: usize,
    rng: &mut Rng,
) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(frames);
    let mut current = Vec::new();
    for frame in 0..frames {
        if frame % hold_n == 0 {
            current = ar1_2d_field(width, height, rho_s, rng);
        }
        out.push(current.clone());
    }
    out
}

pub(super) fn flat_plate(width: usize, height: usize, value: f64) -> Vec<f64> {
    vec![value; width * height]
}

/// Smooth linear horizontal ramp spanning `Y = 16..=235` (`~0.57 codes/px`).
pub(super) fn wide_ramp_plate() -> Vec<f64> {
    let mut out = vec![0.0_f64; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            out[y * WIDTH + x] = 16.0 + (219.0 * x as f64) / (WIDTH - 1) as f64;
        }
    }
    out
}

/// Cel-shaded anime plate with flat fills and crisp 2-px ink edges shifted by `(dx, dy)`.
pub(super) fn cel_plate(dx: f64, dy: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let sx = (x as f64 + dx).rem_euclid(WIDTH as f64);
            let sy = (y as f64 + dy).rem_euclid(HEIGHT as f64);
            let in_circle = (sx - 192.0).hypot(sy - 128.0);
            let val = if (in_circle - 70.0).abs() < 1.5 || (sx - 96.0).abs() < 1.5 || (sy - 180.0).abs() < 1.5
            {
                24.0
            } else if in_circle < 70.0 {
                185.0
            } else if sx < 96.0 {
                135.0
            } else if sy > 180.0 {
                88.0
            } else {
                156.0
            };
            out[y * WIDTH + x] = val;
        }
    }
    out
}

/// Multi-octave deterministic procedural natural texture shifted by `(dx, dy)`.
///
/// Uses a smooth spatial envelope so both smooth regions and rich high-frequency detail coexist,
/// matching natural footage where lower-envelope estimators separate grain from texture.
pub(super) fn richtex_plate(dx: f64, dy: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let sx = x as f64 + dx;
            let sy = y as f64 + dy;
            let base = 128.0 + 28.0 * (sx * 0.025).sin() * (sy * 0.025).cos();
            let env = (0.5 + 0.5 * (sx * 0.03 + sy * 0.02).sin()).powi(2);
            let detail = 18.0 * (sx * 0.13 + sy * 0.09).sin()
                + 12.0 * (sx * 0.27 - sy * 0.21).cos()
                + 7.0 * (sx * 0.53 + sy * 0.41).sin();
            out[y * WIDTH + x] = (base + env * detail).clamp(24.0, 230.0);
        }
    }
    out
}

pub(super) fn quantize_planes(y: &[f64], u: &[f64], v: &[f64], full_range: bool) -> Planes {
    let (y_lo, y_hi) = if full_range { (0.0, 255.0) } else { (16.0, 235.0) };
    let (c_lo, c_hi) = if full_range { (0.0, 255.0) } else { (16.0, 240.0) };
    Planes {
        y: y.iter().map(|&val| val.round().clamp(y_lo, y_hi) as u8).collect(),
        u: u.iter().map(|&val| val.round().clamp(c_lo, c_hi) as u8).collect(),
        v: v.iter().map(|&val| val.round().clamp(c_lo, c_hi) as u8).collect(),
    }
}
