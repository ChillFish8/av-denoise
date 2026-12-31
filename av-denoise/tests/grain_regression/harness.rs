use std::f64::consts::PI;

use av_denoise::{
    Algorithm,
    ChannelIntent,
    ChromaSiting,
    DenoisingMode,
    Depth,
    FitOptions,
    FrameGrain,
    FrameLayout,
    GrainMode,
    GrainTable,
    Nl4dOptions,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    SceneGrain,
    Subsampling,
    TuningMode,
    build_table,
    frame_rows,
    push_needs_retry,
};

pub(super) use super::generators::{
    CH,
    CW,
    HEIGHT,
    Rng,
    WIDTH,
    ar1_2d_field,
    build_clean_text_overlay_clip,
    cel_plate,
    flat_plate,
    held_sequence,
    quantize_planes,
    richtex_chroma_plate,
    richtex_plate,
    temporal_ar1_sequence,
    wide_ramp_plate,
};

pub(super) const AR_COEFFS: usize = 24;

const AR_OFFSETS: [(i32, i32); AR_COEFFS] = [
    (-3, -3),
    (-3, -2),
    (-3, -1),
    (-3, 0),
    (-3, 1),
    (-3, 2),
    (-3, 3),
    (-2, -3),
    (-2, -2),
    (-2, -1),
    (-2, 0),
    (-2, 1),
    (-2, 2),
    (-2, 3),
    (-1, -3),
    (-1, -2),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (-1, 2),
    (-1, 3),
    (0, -3),
    (0, -2),
    (0, -1),
];

#[derive(Debug, Clone)]
pub(super) struct ParsedEntry {
    pub(super) first_tick: u64,
    pub(super) last_tick: u64,
    pub(super) seed: u16,
    pub(super) ar_shift: u32,
    pub(super) grain_scale_shift: u32,
    pub(super) scaling_shift: u32,
    pub(super) sy_active: bool,
    pub(super) scb_active: bool,
    pub(super) scr_active: bool,
    pub(super) sy_points: Vec<(u8, u8)>,
    pub(super) cy: [i32; AR_COEFFS],
    pub(super) ccb: [i32; AR_COEFFS],
    pub(super) ccr: [i32; AR_COEFFS],
}

pub(super) struct RunResult {
    pub(super) scene: SceneGrain,
    pub(super) rows: Vec<FrameGrain>,
    pub(super) luma_curves: Vec<[f64; 5]>,
    pub(super) calm_weights: Vec<f64>,
    pub(super) table: GrainTable,
    pub(super) entries: Vec<ParsedEntry>,
}

impl RunResult {
    pub(super) fn settled_luma_sigma(&self, skip: usize) -> f64 {
        let vals: Vec<f64> = self
            .rows
            .iter()
            .skip(skip)
            .map(|row| row.strength.unwrap_or(0.0))
            .collect();
        median(&vals)
    }

    pub(super) fn settled_cb_sigma(&self, skip: usize) -> f64 {
        let vals: Vec<f64> = self
            .rows
            .iter()
            .skip(skip)
            .map(|row| row.strength_cb.unwrap_or(0.0))
            .collect();
        median(&vals)
    }

    pub(super) fn settled_cr_sigma(&self, skip: usize) -> f64 {
        let vals: Vec<f64> = self
            .rows
            .iter()
            .skip(skip)
            .map(|row| row.strength_cr.unwrap_or(0.0))
            .collect();
        median(&vals)
    }

    pub(super) fn settled_calm(&self, skip: usize) -> f64 {
        let vals: Vec<f64> = self.calm_weights.iter().skip(skip).copied().collect();
        median(&vals)
    }

    pub(super) fn settled_knot(&self, skip: usize, knot: usize) -> f64 {
        let vals: Vec<f64> = self.luma_curves.iter().skip(skip).map(|c| c[knot]).collect();
        median(&vals)
    }

    pub(super) fn settled_persistence(&self, skip: usize, lag_idx: usize) -> f64 {
        let vals: Vec<f64> = self
            .rows
            .iter()
            .skip(skip)
            .filter_map(|row| row.persistence[lag_idx])
            .collect();
        if vals.is_empty() {
            return 0.0;
        }

        vals.iter().sum::<f64>() / vals.len() as f64
    }

    pub(super) fn dominant_mode(&self) -> GrainMode {
        self.table
            .runs
            .iter()
            .max_by_key(|run| run.last_frame - run.first_frame + 1)
            .map_or(GrainMode::Fresh, |run| run.mode)
    }
}

/// Runs `frames` through production `PlanarDenoiser` (`Nl4d`, `temporal_radius = 2`, `grain_data = true`).
pub(super) fn run_scene(frames: &[Planes], full_range: bool) -> RunResult {
    run_scene_inner(frames, full_range, false).0
}

/// Runs `frames` through production `PlanarDenoiser` and captures every denoised output frame.
pub(super) fn run_scene_with_outputs(frames: &[Planes], full_range: bool) -> (RunResult, Vec<Planes>) {
    run_scene_inner(frames, full_range, true)
}

fn run_scene_inner(frames: &[Planes], full_range: bool, capture_outputs: bool) -> (RunResult, Vec<Planes>) {
    let layout = FrameLayout {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range,
    };
    let nl4d = Nl4dOptions {
        grain_data: true,
        ..Nl4dOptions::default()
    };
    let options = PlaneOptions {
        accelerators: vec![av_denoise::testing::test_accelerator()],
        device: av_denoise::testing::test_device(),
        intent: ChannelIntent::LumaChroma,
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(nl4d),
        luma_strength: None,
        chroma_strength: None,
        luma_lambda_ht: None,
        chroma_lambda_ht: None,
        luma_sigma_scale: None,
        chroma_sigma_scale: None,
        luma_lambda_ht_scale: None,
        chroma_lambda_ht_scale: None,
        luma_wiener: None,
        chroma_wiener: None,
        luma_stabilize: None,
        chroma_stabilize: None,
        luma_stabilize_smoothing: None,
        chroma_stabilize_smoothing: None,
        tuning: TuningMode::Off,
        deterministic: true,
    };

    let mut outputs = if capture_outputs {
        Vec::with_capacity(frames.len())
    } else {
        Vec::new()
    };

    let mut denoiser = PlanarDenoiser::create(&options, layout).expect("denoiser builds");
    for frame in frames {
        let pushed = denoiser.push(frame);
        if push_needs_retry(pushed).expect("push ok") {
            if let Some(out) = denoiser.recv().expect("recv ok")
                && capture_outputs
            {
                outputs.push(out);
            }
            denoiser.push(frame).expect("retry push ok");
        }
    }
    denoiser
        .flush(|out| {
            if capture_outputs {
                outputs.push(out);
            }
        })
        .expect("flush ok");
    let drained = denoiser.drain_grain_chunks().expect("drain grain chunks");

    let mut luma_curves = Vec::new();
    let mut calm_weights = Vec::new();
    for chunk in &drained.luma {
        for frame_vals in chunk.frame_sigma.as_chunks::<6>().0 {
            luma_curves.push([
                f64::from(frame_vals[1]) * 255.0,
                f64::from(frame_vals[2]) * 255.0,
                f64::from(frame_vals[3]) * 255.0,
                f64::from(frame_vals[4]) * 255.0,
                f64::from(frame_vals[5]) * 255.0,
            ]);
        }

        for &calm in &chunk.frame_calm {
            calm_weights.push(f64::from(calm));
        }
    }

    let scene = SceneGrain {
        first_frame: 0,
        chunks: drained.luma,
        chroma_chunks: drained.chroma,
    };
    let rows = frame_rows(std::slice::from_ref(&scene));
    let fit_opts = FitOptions::default().with_chroma(true).with_bit_depth(8);
    let table = build_table(std::slice::from_ref(&scene), (24000, 1001), &fit_opts).expect("table builds");
    let entries = parse_filmgrn1(&table.text);

    (
        RunResult {
            scene,
            rows,
            luma_curves,
            calm_weights,
            table,
            entries,
        },
        outputs,
    )
}

pub(super) fn parse_filmgrn1(text: &str) -> Vec<ParsedEntry> {
    let mut entries = Vec::new();
    let mut cur: Option<ParsedEntry> = None;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.starts_with("E ") {
            if let Some(prev) = cur.take() {
                entries.push(prev);
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            let first_tick = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            let last_tick = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            let seed = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            cur = Some(ParsedEntry {
                first_tick,
                last_tick,
                seed,
                ar_shift: 7,
                grain_scale_shift: 0,
                scaling_shift: 8,
                sy_active: false,
                scb_active: false,
                scr_active: false,
                sy_points: Vec::new(),
                cy: [0; AR_COEFFS],
                ccb: [0; AR_COEFFS],
                ccr: [0; AR_COEFFS],
            });
        } else if let Some(entry) = cur.as_mut() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.first().copied() {
                Some("p") if parts.len() >= 5 => {
                    entry.ar_shift = parts[2].parse().unwrap_or(7);
                    entry.grain_scale_shift = parts[3].parse().unwrap_or(0);
                    entry.scaling_shift = parts[4].parse().unwrap_or(8);
                },
                Some("sY") => {
                    entry.sy_points = parse_scaling_points(&parts);
                    entry.sy_active = entry.sy_points.iter().any(|&(_, y)| y > 0);
                },
                Some("sCb") => entry.scb_active = has_nonzero_scaling(&parts),
                Some("sCr") => entry.scr_active = has_nonzero_scaling(&parts),
                Some("cY") => parse_coeffs(&parts[1..], &mut entry.cy),
                Some("cCb") => parse_coeffs(&parts[1..], &mut entry.ccb),
                Some("cCr") => parse_coeffs(&parts[1..], &mut entry.ccr),
                _ => {},
            }
        }
    }

    if let Some(last) = cur {
        entries.push(last);
    }

    entries
}

fn parse_scaling_points(parts: &[&str]) -> Vec<(u8, u8)> {
    if parts.len() < 4 {
        return Vec::new();
    }

    parts[2..]
        .as_chunks::<2>()
        .0
        .iter()
        .filter_map(|[x_str, y_str]| Some((x_str.parse().ok()?, y_str.parse().ok()?)))
        .collect()
}

/// Decoded effective luma grain standard deviations (in 8-bit codes) at each `sY` knot.
pub(super) fn decoded_sy_knot_sigmas(entry: &ParsedEntry) -> Vec<(u8, f64)> {
    let template_sigma =
        av_denoise::testing::luma_seed_sigma(&entry.cy, entry.ar_shift, entry.grain_scale_shift, entry.seed);
    let denom = f64::from(1_u32 << entry.scaling_shift);
    entry
        .sy_points
        .iter()
        .map(|&(luma, scaled)| (luma, f64::from(scaled) * template_sigma / denom))
        .collect()
}

/// Piecewise-linear interpolation over decoded `(luma, sigma_codes)` scaling points.
pub(super) fn interp_sy_sigma(points: &[(u8, f64)], luma: u8) -> f64 {
    if points.is_empty() {
        return 0.0;
    }

    if luma <= points[0].0 {
        return points[0].1;
    }

    for pair in points.windows(2) {
        let (x0, y0) = pair[0];
        let (x1, y1) = pair[1];
        if luma <= x1 && x1 > x0 {
            let frac = f64::from(luma - x0) / f64::from(x1 - x0);
            return y0 + frac * (y1 - y0);
        }
    }

    points.last().map_or(0.0, |&(_, sigma)| sigma)
}

fn has_nonzero_scaling(parts: &[&str]) -> bool {
    if parts.len() < 4 {
        return false;
    }

    parts[2..]
        .as_chunks::<2>()
        .0
        .iter()
        .any(|[_, y_str]| y_str.parse::<u32>().unwrap_or(0) > 0)
}

fn parse_coeffs(tokens: &[&str], out: &mut [i32; AR_COEFFS]) {
    for (slot, token) in out.iter_mut().zip(tokens.iter()) {
        *slot = token.parse().unwrap_or(0);
    }
}

/// Isotropic lag-1 autocorrelation `0.5 * (R(0,1) + R(1,0)) / R(0,0)` from AR power spectrum.
pub(super) fn ar_rho_lag1(coeffs: &[i32; AR_COEFFS], ar_shift: u32) -> f64 {
    let scale = (1u32 << ar_shift) as f64;
    let weights: Vec<f64> = coeffs.iter().map(|&c| c as f64 / scale).collect();
    let grid = 32usize;
    let mut r0 = 0.0_f64;
    let mut rx = 0.0_f64;
    let mut ry = 0.0_f64;
    for ky in 0..grid {
        let wy = 2.0 * PI * ky as f64 / grid as f64;
        for kx in 0..grid {
            let wx = 2.0 * PI * kx as f64 / grid as f64;
            let mut re = 1.0_f64;
            let mut im = 0.0_f64;
            for (&(dy, dx), &w) in AR_OFFSETS.iter().zip(&weights) {
                let angle = wy * dy as f64 + wx * dx as f64;
                re -= w * angle.cos();
                im -= w * angle.sin();
            }
            let power = 1.0 / (re * re + im * im).max(1e-12);
            r0 += power;
            rx += power * wx.cos();
            ry += power * wy.cos();
        }
    }

    0.5 * (rx + ry) / r0.max(1e-12)
}

/// Spectral resonance peak ratio `max(S(omega)) / mean(S(omega))` on a 64x64 frequency grid.
pub(super) fn ar_peak_ratio(coeffs: &[i32; AR_COEFFS], ar_shift: u32) -> f64 {
    let scale = (1u32 << ar_shift) as f64;
    let weights: Vec<f64> = coeffs.iter().map(|&coeff| coeff as f64 / scale).collect();
    let grid = 64usize;
    let mut sum_power = 0.0_f64;
    let mut max_power = 0.0_f64;
    for ky in 0..grid {
        let wy = 2.0 * PI * ky as f64 / grid as f64;
        for kx in 0..grid {
            let wx = 2.0 * PI * kx as f64 / grid as f64;
            let mut real_part = 1.0_f64;
            let mut imag_part = 0.0_f64;
            for (&(dy, dx), &weight) in AR_OFFSETS.iter().zip(&weights) {
                let angle = wy * dy as f64 + wx * dx as f64;
                real_part -= weight * angle.cos();
                imag_part -= weight * angle.sin();
            }
            let power = 1.0 / (real_part * real_part + imag_part * imag_part).max(1e-12);
            sum_power += power;
            if power > max_power {
                max_power = power;
            }
        }
    }
    let mean_power = sum_power / (grid * grid) as f64;
    max_power / mean_power.max(1e-12)
}

pub(super) fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut copy = values.to_vec();
    copy.sort_by(f64::total_cmp);
    let mid = copy.len() / 2;
    if copy.len() % 2 == 1 {
        copy[mid]
    } else {
        0.5 * (copy[mid - 1] + copy[mid])
    }
}

pub(super) fn rel_err(est: f64, truth: f64) -> f64 {
    (est - truth) / truth
}

/// Mean squared error of an 8-bit plane against a `f64` reference over `x0..x1`, `y0..y1`.
pub(super) fn plane_mse_rect(
    actual: &[u8],
    reference: &[f64],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
) -> f64 {
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for row in y0..y1 {
        for col in x0..x1 {
            let idx = row * width + col;
            let diff = f64::from(actual[idx]) - reference[idx];
            sum_sq += diff * diff;
            count += 1;
        }
    }

    sum_sq / count.max(1) as f64
}

/// Gradient RMS of `(actual, clean)` over interior pixels whose clean gradient exceeds `grad_thresh`.
pub(super) fn high_texture_grad_rms(
    actual: &[u8],
    clean: &[f64],
    width: usize,
    height: usize,
    border: usize,
    grad_thresh: f64,
) -> (f64, f64) {
    let mut actual_sq = 0.0_f64;
    let mut clean_sq = 0.0_f64;
    let mut count = 0usize;

    for row in border..(height - border - 1) {
        for col in border..(width - border - 1) {
            let idx = row * width + col;
            let clean_dx = clean[idx + 1] - clean[idx];
            let clean_dy = clean[idx + width] - clean[idx];
            if clean_dx.abs() + clean_dy.abs() < grad_thresh {
                continue;
            }

            let actual_dx = f64::from(actual[idx + 1]) - f64::from(actual[idx]);
            let actual_dy = f64::from(actual[idx + width]) - f64::from(actual[idx]);
            actual_sq += actual_dx * actual_dx + actual_dy * actual_dy;
            clean_sq += clean_dx * clean_dx + clean_dy * clean_dy;
            count += 1;
        }
    }

    assert!(
        count >= 100,
        "high_texture_grad_rms found only {count} qualifying pixels (threshold {grad_thresh})"
    );

    let inv = 1.0 / count as f64;
    ((actual_sq * inv).sqrt(), (clean_sq * inv).sqrt())
}
