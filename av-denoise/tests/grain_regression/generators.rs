use std::f64::consts::{PI, TAU};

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

/// Multi-octave procedural chroma texture shifted by `(dx, dy)` with smooth spatial envelope.
pub(super) fn richtex_chroma_plate(dx: f64, dy: f64, phase: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; CW * CH];
    for row in 0..CH {
        for col in 0..CW {
            let sx = col as f64 + dx;
            let sy = row as f64 + dy;
            let base = 128.0 + 24.0 * (sx * 0.04 + phase).sin() * (sy * 0.04 - phase).cos();
            let env = (0.5 + 0.5 * (sx * 0.05 + sy * 0.04 + phase).sin()).powi(2);
            let detail = 16.0 * (sx * 0.19 + sy * 0.13 + phase).sin()
                + 10.0 * (sx * 0.37 - sy * 0.29 - phase).cos()
                + 6.0 * (sx * 0.61 + sy * 0.47 + phase).sin();
            out[row * CW + col] = (base + env * detail).clamp(68.0, 188.0);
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

#[expect(clippy::too_many_arguments, reason = "block-aligned overlay painter helper")]
fn paint_overlay_cells(
    y_plane: &mut [f64],
    u_plane: &mut [f64],
    v_plane: &mut [f64],
    cell_row: usize,
    cell_col_start: usize,
    cell_count: usize,
    luma: f64,
    cb: f64,
    cr: f64,
    dither_sigma: f64,
    rng: &mut Rng,
) {
    let y0 = cell_row * 8;
    let x0 = cell_col_start * 8;
    let x1 = (cell_col_start + cell_count) * 8;
    for row in y0..(y0 + 8) {
        for col in x0..x1 {
            let jitter = if dither_sigma > 0.0 {
                dither_sigma * rng.normal()
            } else {
                0.0
            };
            y_plane[row * WIDTH + col] = luma + jitter;
        }
    }

    let cy0 = cell_row * 4;
    let cx0 = cell_col_start * 4;
    let cx1 = (cell_col_start + cell_count) * 4;
    for row in cy0..(cy0 + 4) {
        for col in cx0..cx1 {
            u_plane[row * CW + col] = cb;
            v_plane[row * CW + col] = cr;
        }
    }
}

/// Builds a 40-frame panning noisy clip with a static clean digital title overlay on frames
/// `overlay_start..total_frames`, returning `(noisy_clip, clean_y_frames)`.
pub(super) fn build_clean_text_overlay_clip(
    total_frames: usize,
    overlay_start: usize,
    seed: u64,
) -> (Vec<Planes>, Vec<Vec<f64>>) {
    let mut rng = Rng::new(seed);
    let mut clip = Vec::with_capacity(total_frames);
    let mut clean_y_frames = Vec::with_capacity(total_frames);

    for frame in 0..total_frames {
        let shift = 2.0 * frame as f64;
        let mut clean_y = vec![0.0_f64; WIDTH * HEIGHT];
        let mut noisy_y = vec![0.0_f64; WIDTH * HEIGHT];
        let mut u_plane = vec![128.0_f64; CW * CH];
        let mut v_plane = vec![128.0_f64; CW * CH];
        let grain = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);

        // Top blue-sky band (y in 0..80): Bin 18 luma + Q3 blue sky + sigma 7.0 grain.
        for row in 0..80 {
            for col in 0..WIDTH {
                let phase = (col as f64 + shift) * TAU / WIDTH as f64;
                let base = 196.0 + 3.0 * phase.sin();
                let idx = row * WIDTH + col;
                clean_y[idx] = base;
                noisy_y[idx] = base + 7.0 * grain[idx];
            }
        }

        for row in 0..40 {
            for col in 0..CW {
                let idx = row * CW + col;
                u_plane[idx] = 202.0;
                v_plane[idx] = 80.0;
            }
        }

        // Lower body (y in 80..256): seamless triangle ramp Y=36..=224 with midtone-peaked grain.
        for row in 80..HEIGHT {
            for col in 0..WIDTH {
                let phase = (col as f64 + shift).rem_euclid(WIDTH as f64) / WIDTH as f64;
                let tri = if phase < 0.5 {
                    2.0 * phase
                } else {
                    2.0 * (1.0 - phase)
                };
                let base = 36.0 + 188.0 * tri;
                let norm = (base - 36.0) / 188.0;
                let sigma = 3.5 + 4.0 * (4.0 * norm * (1.0 - norm));
                let idx = row * WIDTH + col;
                clean_y[idx] = base;
                noisy_y[idx] = base + sigma * grain[idx];
            }
        }

        for row in 40..CH {
            for col in 0..CW {
                let phase = (col as f64 * 2.0 + shift) * TAU / WIDTH as f64;
                let idx = row * CW + col;
                u_plane[idx] = 128.0 + 24.0 * phase.sin();
                v_plane[idx] = 128.0 + 24.0 * phase.cos();
            }
        }

        if frame >= overlay_start {
            // Neutral-chroma glyph strips targeting Bins 14, 16 (lossless) and 20 (dithered).
            paint_overlay_cells(
                &mut noisy_y,
                &mut u_plane,
                &mut v_plane,
                14,
                4,
                16,
                154.0,
                128.0,
                128.0,
                0.0,
                &mut rng,
            );
            paint_overlay_cells(
                &mut noisy_y,
                &mut u_plane,
                &mut v_plane,
                16,
                4,
                16,
                175.0,
                128.0,
                128.0,
                0.0,
                &mut rng,
            );
            paint_overlay_cells(
                &mut noisy_y,
                &mut u_plane,
                &mut v_plane,
                18,
                4,
                14,
                218.0,
                128.0,
                128.0,
                0.15,
                &mut rng,
            );

            // Two codec-dithered high-sat patches (20 cells each, 4 cells across 5 non-targeted bins).
            for (group, &luma) in [58.4, 79.7, 100.9, 122.2, 143.4].iter().enumerate() {
                paint_overlay_cells(
                    &mut noisy_y,
                    &mut u_plane,
                    &mut v_plane,
                    20,
                    4 + group * 4,
                    4,
                    luma,
                    58.0,
                    196.0,
                    0.15,
                    &mut rng,
                );
            }

            for (group, &luma) in [69.1, 90.3, 111.6, 132.8, 164.7].iter().enumerate() {
                paint_overlay_cells(
                    &mut noisy_y,
                    &mut u_plane,
                    &mut v_plane,
                    22,
                    4 + group * 4,
                    4,
                    luma,
                    192.0,
                    196.0,
                    0.15,
                    &mut rng,
                );
            }

            if frame == overlay_start {
                assert_overlay_bin_occupancies(&noisy_y);
            }
        }

        clip.push(quantize_planes(&noisy_y, &u_plane, &v_plane, false));
        clean_y_frames.push(clean_y);
    }

    (clip, clean_y_frames)
}

fn assert_overlay_bin_occupancies(noisy_y: &[f64]) {
    let mut total_per_bin = [0usize; 24];
    let mut overlay_per_bin = [0usize; 24];
    for cell_row in 0..(HEIGHT / 8) {
        for cell_col in 0..(WIDTH / 8) {
            let mut sum = 0.0_f64;
            for dy in 0..8 {
                for dx in 0..8 {
                    sum += noisy_y[(cell_row * 8 + dy) * WIDTH + (cell_col * 8 + dx)];
                }
            }
            let mean_y = sum / 64.0;
            let bin = (((mean_y / 255.0).clamp(0.0, 1.0) * 24.0).floor() as usize).min(23);
            total_per_bin[bin] += 1;
            let is_overlay = (matches!(cell_row, 14 | 16) && (4..20).contains(&cell_col))
                || (cell_row == 18 && (4..18).contains(&cell_col))
                || (matches!(cell_row, 20 | 22) && (4..24).contains(&cell_col));
            if is_overlay {
                overlay_per_bin[bin] += 1;
            }
        }
    }

    for target_bin in [14usize, 16, 20] {
        let frac = overlay_per_bin[target_bin] as f64 / total_per_bin[target_bin] as f64;
        assert!(
            (0.18..=0.22).contains(&frac),
            "target bin {target_bin} overlay occupancy {frac:.3} must be in 0.18..=0.22"
        );
    }

    for bin in 0..24 {
        if !matches!(bin, 14 | 16 | 20) && total_per_bin[bin] > 0 {
            let frac = overlay_per_bin[bin] as f64 / total_per_bin[bin] as f64;
            assert!(
                frac <= 0.10,
                "non-target bin {bin} overlay occupancy {frac:.3} exceeded 0.10"
            );
        }
    }
}
