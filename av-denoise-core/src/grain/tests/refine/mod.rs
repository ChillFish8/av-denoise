mod diff;
mod guards;
mod nl4d;
mod pass0_base;
mod stagnation;

use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{
    AR_COEFFS,
    AUTOCOV_LEN,
    BUCKETS_PER_GROUP,
    CHROMA_SIGMA_LEN,
    CURVE_KNOTS,
    FRAME_TABLE_LEN,
    LAG_COUNT,
    LAGS,
    LUMA_SIGMA_LEN,
};
use crate::grain::diff_measure::{DiffPlaneMeasurement, DiffUnitMeasurement};
use crate::grain::fit::{SPECTRUM_STEPS, ar_spectrum, bucket_edges, bucket_of};
use crate::grain::refine::UnitMeasurement;
use crate::grain::repeat::{SeedScore, SeedScorer};
use crate::grain::seeds::SeedSigmas;
use crate::grain::segment::FittedEntry;
use crate::grain::template::{ChromaPlane, TemplatePlane};

/// Fast deterministic stub scorer for pure-CPU closed-loop state machine tests.
pub(super) struct FastMockScorer;

impl SeedScorer for FastMockScorer {
    fn score_seeds(
        &mut self,
        _coeffs: &[i32; AR_COEFFS],
        _ar_shift: u32,
        _grain_scale_shift: u32,
        seeds: &[u16],
    ) -> Result<Vec<SeedScore>, anyhow::Error> {
        Ok(seeds
            .iter()
            .enumerate()
            .map(|(i, &seed)| SeedScore {
                seed,
                tiling_score: 0.05 + i as f64 * 0.001,
                axis_streak_score: 0.01,
                block_grid_score: 0.01,
                marginal_banding_score: 0.01,
                clump_excess: 0.0,
                score: 0.08 + i as f64 * 0.001,
                passed: true,
            })
            .collect())
    }
}

/// Computes the 46 half-plane autocovariance lags from a 64x64 spectrum via direct inverse DFT.
pub(super) fn lags_from_spectrum(spectrum: &[f64]) -> [f64; LAG_COUNT] {
    let n = SPECTRUM_STEPS as f64;
    let inv_n2 = 1.0 / (n * n);
    let step = std::f64::consts::TAU / n;
    let mut lags = [0.0f64; LAG_COUNT];

    for (idx, &(dy, dx)) in LAGS.iter().enumerate() {
        let mut sum = 0.0;
        for row in 0..SPECTRUM_STEPS {
            let wy = row as f64 * step;
            for col in 0..SPECTRUM_STEPS {
                let wx = col as f64 * step;
                let phase = wy * dy as f64 + wx * dx as f64;
                sum += spectrum[row * SPECTRUM_STEPS + col] * phase.cos();
            }
        }
        lags[idx] = sum * inv_n2;
    }

    lags
}

/// Builds a one-frame luma table with `pixels` flat pixels in the strength group matching `sigma`.
pub(super) fn luma_frame_table(sigma: f64, pixels: f64, lags: &[f64; LAG_COUNT]) -> Vec<f32> {
    let edges = bucket_edges();
    let bucket = bucket_of(sigma as f32, &edges);
    let group = bucket / BUCKETS_PER_GROUP;
    let start = group * AUTOCOV_LEN;
    let mut table = vec![0.0f32; FRAME_TABLE_LEN];
    let var = sigma * sigma;
    let lag0 = lags[0].max(1e-12);
    for lag in 0..LAG_COUNT {
        table[start + lag] = (var * (lags[lag] / lag0) * pixels) as f32;
    }
    table[start + LAG_COUNT] = pixels as f32;
    table
}

/// Builds a white-noise lag vector (`R(0) = 1`, all other lags `0`).
pub(super) fn white_lags() -> [f64; LAG_COUNT] {
    let mut lags = [0.0f64; LAG_COUNT];
    lags[0] = 1.0;
    lags
}

/// Builds a synthetic luma `GrainChunk` of `frames` frames with per-frame `pixels` and `curve`.
pub(super) fn synthetic_luma_chunk(
    frames: u32,
    curve: [f64; CURVE_KNOTS],
    pixels_per_frame: &[f64],
    lags: &[f64; LAG_COUNT],
) -> GrainChunk {
    let mut frame_tables = Vec::with_capacity(frames as usize * FRAME_TABLE_LEN);
    let mut frame_sigma = Vec::with_capacity(frames as usize * LUMA_SIGMA_LEN);
    let mid_sigma = curve[2];
    for f in 0..frames as usize {
        let px = pixels_per_frame.get(f).copied().unwrap_or(10_000.0);
        frame_tables.extend(luma_frame_table(mid_sigma, px, lags));
        frame_sigma.push(mid_sigma as f32);
        for &k in &curve {
            frame_sigma.push(k as f32);
        }
    }

    GrainChunk {
        frames,
        frame_tables,
        frame_records: Vec::new(),
        frame_sigma,
        ..GrainChunk::empty()
    }
}

/// Builds a synthetic chroma `GrainChunk` of `frames` frames for Cb and Cr.
pub(super) fn synthetic_chroma_chunk(
    frames: u32,
    cb_curve: [f64; CURVE_KNOTS],
    cr_curve: [f64; CURVE_KNOTS],
    pixels_per_frame: f64,
    cb_lags: &[f64; LAG_COUNT],
    cr_lags: &[f64; LAG_COUNT],
) -> GrainChunk {
    let mut frame_tables = Vec::with_capacity(frames as usize * 2 * FRAME_TABLE_LEN);
    let mut frame_sigma = Vec::with_capacity(frames as usize * CHROMA_SIGMA_LEN);
    for _ in 0..frames {
        frame_tables.extend(luma_frame_table(cb_curve[2], pixels_per_frame, cb_lags));
        frame_tables.extend(luma_frame_table(cr_curve[2], pixels_per_frame, cr_lags));
        frame_sigma.push(cb_curve[2] as f32);
        frame_sigma.push(cr_curve[2] as f32);
        for &k in &cb_curve {
            frame_sigma.push(k as f32);
        }

        for &k in &cr_curve {
            frame_sigma.push(k as f32);
        }
    }

    GrainChunk {
        frames,
        frame_tables,
        frame_records: Vec::new(),
        frame_sigma,
        ..GrainChunk::empty()
    }
}

pub(super) fn synthetic_luma_chunk_with_sigma(
    frames: u32,
    frame_sigma_val: f64,
    curve: [f64; CURVE_KNOTS],
    pixels_per_frame: f64,
    lags: &[f64; LAG_COUNT],
) -> GrainChunk {
    let mut frame_tables = Vec::with_capacity(frames as usize * FRAME_TABLE_LEN);
    let mut frame_sigma = Vec::with_capacity(frames as usize * LUMA_SIGMA_LEN);
    for _ in 0..frames {
        frame_tables.extend(luma_frame_table(frame_sigma_val, pixels_per_frame, lags));
        frame_sigma.push(frame_sigma_val as f32);
        for &k in &curve {
            frame_sigma.push(k as f32);
        }
    }

    GrainChunk {
        frames,
        frame_tables,
        frame_records: Vec::new(),
        frame_sigma,
        ..GrainChunk::empty()
    }
}

pub(super) fn synthetic_chroma_chunk_with_sigma(
    frames: u32,
    plane_sigmas: [f64; 2],
    curves: [[f64; CURVE_KNOTS]; 2],
    pixels_per_frame: f64,
    lags: &[f64; LAG_COUNT],
) -> GrainChunk {
    let mut frame_tables = Vec::with_capacity(frames as usize * 2 * FRAME_TABLE_LEN);
    let mut frame_sigma = Vec::with_capacity(frames as usize * CHROMA_SIGMA_LEN);
    for _ in 0..frames {
        frame_tables.extend(luma_frame_table(plane_sigmas[0], pixels_per_frame, lags));
        frame_tables.extend(luma_frame_table(plane_sigmas[1], pixels_per_frame, lags));
        frame_sigma.push(plane_sigmas[0] as f32);
        frame_sigma.push(plane_sigmas[1] as f32);
        for &k in &curves[0] {
            frame_sigma.push(k as f32);
        }

        for &k in &curves[1] {
            frame_sigma.push(k as f32);
        }
    }

    GrainChunk {
        frames,
        frame_tables,
        frame_records: Vec::new(),
        frame_sigma,
        ..GrainChunk::empty()
    }
}

/// Uniform histogram populating all 5 luma knots equally.
pub(super) fn uniform_histogram() -> [u64; 256] {
    [100u64; 256]
}

/// Effective delivered sigma for a `FittedEntry` on luma.
pub(super) fn entry_eff_luma(entry: &FittedEntry, sigmas: &mut SeedSigmas) -> [f64; CURVE_KNOTS] {
    let tmpl = sigmas.sigma(
        &entry.ar_coeffs,
        entry.ar_shift,
        entry.grain_scale_shift,
        TemplatePlane::Luma,
        entry.seed,
    );
    let denom = 255.0 * (1u32 << entry.scaling_shift) as f64;
    let mut out = [0.0f64; CURVE_KNOTS];
    for (k, &(_, s)) in entry.points.iter().enumerate() {
        out[k] = f64::from(s) * tmpl / denom;
    }

    out
}

/// Effective delivered sigma for a `FittedEntry` on chroma plane `plane_idx` (0=Cb, 1=Cr).
pub(super) fn entry_eff_chroma(
    entry: &FittedEntry,
    plane_idx: usize,
    sigmas: &mut SeedSigmas,
) -> [f64; CURVE_KNOTS] {
    let plane = if plane_idx == 0 {
        ChromaPlane::Cb
    } else {
        ChromaPlane::Cr
    };
    let chroma = entry.chroma.as_ref().expect("chroma present");
    let tmpl = sigmas.sigma(
        &chroma[plane_idx].ar_coeffs,
        entry.ar_shift,
        entry.grain_scale_shift,
        TemplatePlane::Chroma(plane),
        entry.seed,
    );
    let denom = 255.0 * (1u32 << entry.scaling_shift) as f64;
    let mut out = [0.0f64; CURVE_KNOTS];
    for (k, &(_, s)) in chroma[plane_idx].points.iter().enumerate() {
        out[k] = f64::from(s) * tmpl / denom;
    }

    out
}

/// Synthesizes a mock measurement for a unit from the current `FittedEntry`s.
#[expect(
    clippy::too_many_arguments,
    reason = "mock renderer test helper with explicit gain, base noise, filter, and anomaly knobs"
)]
pub(super) fn mock_measure_unit(
    unit_id: usize,
    window_first: u64,
    window_last: u64,
    entries: &[FittedEntry],
    gain: f64,
    base_luma: [f64; CURVE_KNOTS],
    base_chroma: Option<[[f64; CURVE_KNOTS]; 2]>,
    spectral_filter: Option<&[f64]>,
    hv_anomaly_factor: f64,
    histogram: [u64; 256],
    sigmas: &mut SeedSigmas,
) -> UnitMeasurement {
    let entry = entries
        .iter()
        .find(|e| e.first_frame <= window_first && e.last_frame >= window_first)
        .expect("entry covers window_first");
    let eff_luma = entry_eff_luma(entry, sigmas);
    let mut meas_luma = [0.0f64; CURVE_KNOTS];
    for k in 0..CURVE_KNOTS {
        meas_luma[k] = (base_luma[k] * base_luma[k] + (gain * eff_luma[k]).powi(2)).sqrt();
    }

    let ar_f64 = entry
        .ar_coeffs
        .map(|c| c as f64 / (1u32 << entry.ar_shift) as f64);
    let mut spec = ar_spectrum(&ar_f64);
    if let Some(filt) = spectral_filter {
        for (s, &f) in spec.iter_mut().zip(filt.iter()) {
            *s *= f;
        }
    }
    let mut lags = lags_from_spectrum(&spec);
    if (hv_anomaly_factor - 1.0).abs() > 1e-6 {
        // Amplify horizontal lag-3 / lag-6 to trigger directional anomaly blacklisting.
        for (i, &(dy, dx)) in LAGS.iter().enumerate() {
            if dy == 0 && (dx == 3 || dx == 6) {
                lags[i] = lags[0] * 0.25 * hv_anomaly_factor;
            }

            if dy == 3 && dx == 0 {
                lags[i] = lags[0] * 0.02;
            }
        }
    }

    let frames = (window_last - window_first + 1) as u32;
    let luma_chunk = synthetic_luma_chunk(frames, meas_luma, &vec![5_000.0; frames as usize], &lags);
    let chroma_chunks =
        build_synthetic_chroma_chunks(entry, frames, base_chroma, gain, spectral_filter, sigmas);

    UnitMeasurement {
        unit_id,
        luma_chunks: vec![luma_chunk],
        chroma_chunks,
        luma_histogram: histogram,
    }
}

fn build_synthetic_chroma_chunks(
    entry: &FittedEntry,
    frames: u32,
    base_chroma: Option<[[f64; CURVE_KNOTS]; 2]>,
    gain: f64,
    spectral_filter: Option<&[f64]>,
    sigmas: &mut SeedSigmas,
) -> Vec<GrainChunk> {
    let Some(chroma) = &entry.chroma else {
        return Vec::new();
    };

    let base_c = base_chroma.unwrap_or([[0.0; CURVE_KNOTS]; 2]);
    let eff_cb = entry_eff_chroma(entry, 0, sigmas);
    let eff_cr = entry_eff_chroma(entry, 1, sigmas);
    let mut meas_cb = [0.0f64; CURVE_KNOTS];
    let mut meas_cr = [0.0f64; CURVE_KNOTS];
    for k in 0..CURVE_KNOTS {
        meas_cb[k] = (base_c[0][k].powi(2) + (gain * eff_cb[k]).powi(2)).sqrt();
        meas_cr[k] = (base_c[1][k].powi(2) + (gain * eff_cr[k]).powi(2)).sqrt();
    }
    let cb_f64 = chroma[0]
        .ar_coeffs
        .map(|coeff| coeff as f64 / (1u32 << entry.ar_shift) as f64);
    let cr_f64 = chroma[1]
        .ar_coeffs
        .map(|coeff| coeff as f64 / (1u32 << entry.ar_shift) as f64);
    let mut cb_spec = ar_spectrum(&cb_f64);
    let mut cr_spec = ar_spectrum(&cr_f64);
    if let Some(filt) = spectral_filter {
        for (spec, &weight) in cb_spec.iter_mut().zip(filt.iter()) {
            *spec *= weight;
        }

        for (spec, &weight) in cr_spec.iter_mut().zip(filt.iter()) {
            *spec *= weight;
        }
    }
    let cb_lags = lags_from_spectrum(&cb_spec);
    let cr_lags = lags_from_spectrum(&cr_spec);
    vec![synthetic_chroma_chunk(
        frames, meas_cb, meas_cr, 5_000.0, &cb_lags, &cr_lags,
    )]
}

/// Synthesizes a mock direct-diff measurement (`r_fgs` only, independent of `sigma_base`).
pub(super) fn mock_diff_measure_unit(
    unit_id: usize,
    window_first: u64,
    entries: &[FittedEntry],
    gain: f64,
    spectral_filter: Option<&[f64]>,
    hv_anomaly_factor: f64,
    sigmas: &mut SeedSigmas,
) -> DiffUnitMeasurement {
    let entry = entries
        .iter()
        .find(|e| e.first_frame <= window_first && e.last_frame >= window_first)
        .expect("entry covers window_first");

    let eff_luma = entry_eff_luma(entry, sigmas);
    let sigma_curve_y = eff_luma.map(|e| gain * e);
    let ar_f64 = entry
        .ar_coeffs
        .map(|c| c as f64 / (1u32 << entry.ar_shift) as f64);
    let mut spec = ar_spectrum(&ar_f64);
    if let Some(filt) = spectral_filter {
        for (s, &f) in spec.iter_mut().zip(filt.iter()) {
            *s *= f;
        }
    }
    let mut lags = lags_from_spectrum(&spec);
    let lag0 = lags[0].max(1e-12);
    let var_y = sigma_curve_y[2] * sigma_curve_y[2];
    for l in &mut lags {
        *l = (*l / lag0) * var_y;
    }

    if (hv_anomaly_factor - 1.0).abs() > 1e-6 {
        for (i, &(dy, dx)) in LAGS.iter().enumerate() {
            if dy == 0 && (dx == 3 || dx == 6) {
                lags[i] = lags[0] * 0.25 * hv_anomaly_factor;
            }

            if dy == 3 && dx == 0 {
                lags[i] = lags[0] * 0.02;
            }
        }
    }

    let luma = DiffPlaneMeasurement {
        frame_sigma: sigma_curve_y[2],
        sigma_curve: sigma_curve_y,
        populated: [true; CURVE_KNOTS],
        autocov: lags,
        autocov_pixels: 120_000.0,
    };

    let chroma = entry.chroma.as_ref().map(|c| {
        let mut planes = Vec::with_capacity(2);
        for (p, plane_entry) in c.iter().enumerate() {
            let eff_c = entry_eff_chroma(entry, p, sigmas);
            let curve_c = eff_c.map(|e| gain * e);
            let c_ar = plane_entry
                .ar_coeffs
                .map(|v| v as f64 / (1u32 << entry.ar_shift) as f64);
            let mut c_spec = ar_spectrum(&c_ar);
            if let Some(filt) = spectral_filter {
                for (s, &f) in c_spec.iter_mut().zip(filt.iter()) {
                    *s *= f;
                }
            }
            let mut c_lags = lags_from_spectrum(&c_spec);
            let c_lag0 = c_lags[0].max(1e-12);
            let var_c = curve_c[2] * curve_c[2];
            for l in &mut c_lags {
                *l = (*l / c_lag0) * var_c;
            }

            planes.push(DiffPlaneMeasurement {
                frame_sigma: curve_c[2],
                sigma_curve: curve_c,
                populated: [true; CURVE_KNOTS],
                autocov: c_lags,
                autocov_pixels: 80_000.0,
            });
        }

        [planes.remove(0), planes.remove(0)]
    });

    DiffUnitMeasurement {
        unit_id,
        luma,
        chroma,
        luma_histogram: uniform_histogram(),
    }
}

/// 3x3 gentle low-pass frequency response `|H(omega)|^2` on the 64x64 grid.
pub(super) fn lowpass_3x3_filter() -> Vec<f64> {
    let step = std::f64::consts::TAU / SPECTRUM_STEPS as f64;
    let mut out = Vec::with_capacity(SPECTRUM_STEPS * SPECTRUM_STEPS);
    for row in 0..SPECTRUM_STEPS {
        let wy = row as f64 * step;
        let hy = 0.70 + 0.30 * wy.cos();
        for col in 0..SPECTRUM_STEPS {
            let wx = col as f64 * step;
            let hx = 0.70 + 0.30 * wx.cos();
            let h = hy * hx;
            out.push((h * h).max(0.25));
        }
    }

    out
}

#[test]
fn current_entries_and_finalize_reuse_seed_sigmas_cache() {
    use crate::grain::modes::StaticGrain;
    use crate::grain::refine::{ClosedLoopFitter, RefineOptions};
    use crate::grain::segment::SceneGrain;
    use crate::grain::table::FitOptions;

    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;
    let fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    assert_eq!(
        fitter.sigmas_cache_len(),
        0,
        "cache starts empty before entry build"
    );
    let first = fitter.current_entries();
    let after_first = fitter.sigmas_cache_len();
    assert!(
        after_first > 0,
        "first current_entries() must populate sigmas cache"
    );

    let second = fitter.current_entries();
    assert_eq!(
        fitter.sigmas_cache_len(),
        after_first,
        "repeated current_entries() must reuse cached seed sigmas without recomputing"
    );
    assert_eq!(first, second);

    let (final_entries, _) = fitter.finalize();
    assert_eq!(
        fitter.sigmas_cache_len(),
        after_first,
        "finalize() must reuse cached seed sigmas without recomputing"
    );
    assert_eq!(final_entries, first);
}
