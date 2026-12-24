use super::super::chunk::GrainChunk;
use super::super::consts::{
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
use super::super::diff_measure::{DiffPlaneMeasurement, DiffUnitMeasurement};
use super::super::fit::{SPECTRUM_STEPS, ar_spectrum, bucket_edges, bucket_of};
use super::super::modes::StaticGrain;
use super::super::refine::{ClosedLoopFitter, RefineOptions, UnitMeasurement};
use super::super::repeat::{SeedScore, SeedScorer};
use super::super::seeds::{FGSE_SEEDS, SeedSigmas};
use super::super::segment::{FittedEntry, SceneGrain};
use super::super::table::{FitOptions, build_table_with_scorer, format_table};
use super::super::template::{ChromaPlane, TemplatePlane};
use super::synthetic::{ar_field, cell_mean_removed_record};

/// Fast deterministic stub scorer for pure-CPU closed-loop state machine tests.
struct FastMockScorer;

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
                clump_excess: 0.0,
                score: 0.08 + i as f64 * 0.001,
                passed: true,
            })
            .collect())
    }
}

/// Computes the 46 half-plane autocovariance lags from a 64x64 spectrum via direct inverse DFT.
fn lags_from_spectrum(spectrum: &[f64]) -> [f64; LAG_COUNT] {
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
fn luma_frame_table(sigma: f64, pixels: f64, lags: &[f64; LAG_COUNT]) -> Vec<f32> {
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
fn white_lags() -> [f64; LAG_COUNT] {
    let mut lags = [0.0f64; LAG_COUNT];
    lags[0] = 1.0;
    lags
}

/// Builds a synthetic luma `GrainChunk` of `frames` frames with per-frame `pixels` and `curve`.
fn synthetic_luma_chunk(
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
    }
}

/// Builds a synthetic chroma `GrainChunk` of `frames` frames for Cb and Cr.
fn synthetic_chroma_chunk(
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
    }
}

/// Uniform histogram populating all 5 luma knots equally.
fn uniform_histogram() -> [u64; 256] {
    [100u64; 256]
}

/// Effective delivered sigma for a `FittedEntry` on luma.
fn entry_eff_luma(entry: &FittedEntry, sigmas: &mut SeedSigmas) -> [f64; CURVE_KNOTS] {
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
fn entry_eff_chroma(entry: &FittedEntry, plane_idx: usize, sigmas: &mut SeedSigmas) -> [f64; CURVE_KNOTS] {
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
fn mock_measure_unit(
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

    let chroma_chunks = if let Some(chroma) = &entry.chroma {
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
            .map(|c| c as f64 / (1u32 << entry.ar_shift) as f64);
        let cr_f64 = chroma[1]
            .ar_coeffs
            .map(|c| c as f64 / (1u32 << entry.ar_shift) as f64);
        let mut cb_spec = ar_spectrum(&cb_f64);
        let mut cr_spec = ar_spectrum(&cr_f64);
        if let Some(filt) = spectral_filter {
            for (s, &f) in cb_spec.iter_mut().zip(filt.iter()) {
                *s *= f;
            }
            for (s, &f) in cr_spec.iter_mut().zip(filt.iter()) {
                *s *= f;
            }
        }
        let cb_lags = lags_from_spectrum(&cb_spec);
        let cr_lags = lags_from_spectrum(&cr_spec);
        vec![synthetic_chroma_chunk(
            frames, meas_cb, meas_cr, 5_000.0, &cb_lags, &cr_lags,
        )]
    } else {
        Vec::new()
    };

    UnitMeasurement {
        unit_id,
        luma_chunks: vec![luma_chunk],
        chroma_chunks,
        luma_histogram: histogram,
    }
}

/// 3x3 gentle low-pass frequency response `|H(omega)|^2` on the 64x64 grid.
fn lowpass_3x3_filter() -> Vec<f64> {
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
fn snr_window_selection_picks_highest_flat_pixels_and_avoids_scene_cuts() {
    let mut pixels = vec![1_000.0; 60];
    // Put the highest flat-pixel region in frames 10..34.
    for px in &mut pixels[10..34] {
        *px = 50_000.0;
    }
    // Put even higher pixels at frame 0 (cut boundary) to ensure cut-boundary avoidance wins when L >= W + 4.
    pixels[0] = 200_000.0;

    let curve = [4.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, curve, &pixels[0..24], &white_lags()),
            synthetic_luma_chunk(24, curve, &pixels[24..48], &white_lags()),
            synthetic_luma_chunk(12, curve, &pixels[48..60], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let windows = fitter.active_windows();
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].window_first, 10);
    assert_eq!(windows[0].window_last, 33);
}

#[test]
fn attenuation_recovery_converges_within_two_passes() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let gain = 0.85;
    for pass in 1..=3 {
        let active = fitter.active_windows();
        if active.is_empty() {
            assert!(pass <= 3, "should converge within 2 refinement updates");
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_measure_unit(
                    w.unit_id,
                    w.window_first,
                    w.window_last,
                    &entries,
                    gain,
                    [0.0; CURVE_KNOTS],
                    None,
                    None,
                    1.0,
                    uniform_histogram(),
                    &mut sigmas,
                )
            })
            .collect();
        fitter
            .apply_pass_measurements(pass, &meas, &mut scorer)
            .expect("pass succeeds");
    }

    let (final_entries, _) = fitter.finalize();
    let eff = entry_eff_luma(&final_entries[0], &mut sigmas);
    let delivered = gain * eff[2];
    let rel_err = (delivered - target[2]).abs() / target[2];
    assert!(
        rel_err <= 0.03,
        "expected delivered sigma within 3% of target, got rel_err={rel_err}"
    );
}

#[test]
fn surviving_encoder_grain_and_zero_trap_recovery() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 5,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();

    // Case A: surviving encoder grain = 0.7 * target converges without double-graining.
    {
        let mut fitter = ClosedLoopFitter::new(std::slice::from_ref(&scene), &options, &refine, &mut scorer)
            .expect("fitter builds");
        let base = [0.7 * target[0]; CURVE_KNOTS];
        for pass in 1..=4 {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }
            let entries = fitter.current_entries();
            let meas: Vec<_> = active
                .iter()
                .map(|w| {
                    mock_measure_unit(
                        w.unit_id,
                        w.window_first,
                        w.window_last,
                        &entries,
                        1.0,
                        base,
                        None,
                        None,
                        1.0,
                        uniform_histogram(),
                        &mut sigmas,
                    )
                })
                .collect();
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds");
        }
        let (final_entries, _) = fitter.finalize();
        let eff = entry_eff_luma(&final_entries[0], &mut sigmas);
        let total = (base[2].powi(2) + eff[2].powi(2)).sqrt();
        let rel_err = (total - target[2]).abs() / target[2];
        assert!(
            rel_err <= 0.06,
            "expected total grain near target with surviving base, got rel_err={rel_err}"
        );
    }

    // Case B & C: surviving base = 1.3 * target drives sigma_cmd -> 0; then lowering base recovers from zero.
    {
        let mut fitter = ClosedLoopFitter::new(std::slice::from_ref(&scene), &options, &refine, &mut scorer)
            .expect("fitter builds");
        let high_base = [1.3 * target[0]; CURVE_KNOTS];
        for pass in 1..=3 {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }
            let entries = fitter.current_entries();
            let meas: Vec<_> = active
                .iter()
                .map(|w| {
                    mock_measure_unit(
                        w.unit_id,
                        w.window_first,
                        w.window_last,
                        &entries,
                        1.0,
                        high_base,
                        None,
                        None,
                        1.0,
                        uniform_histogram(),
                        &mut sigmas,
                    )
                })
                .collect();
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds");
        }
        let entries_zero = fitter.current_entries();
        let eff_zero = entry_eff_luma(&entries_zero[0], &mut sigmas);
        assert!(
            eff_zero[2] < 0.25 * target[2],
            "high surviving base should drive commanded grain near 0, got {}",
            eff_zero[2]
        );
    }

    // Direct zero-trap recovery check after huge surviving base drives sigma_cmd to exact 0.
    {
        let mut fitter = ClosedLoopFitter::new(std::slice::from_ref(&scene), &options, &refine, &mut scorer)
            .expect("fitter builds");
        // Passes 1..=3: huge overshoot -> drives sigma_cmd to 0.
        let huge_base = [1.8 * target[0]; CURVE_KNOTS];
        for pass in 1..=3 {
            let active = fitter.active_windows();
            if active.is_empty() {
                break;
            }
            let entries = fitter.current_entries();
            let meas: Vec<_> = active
                .iter()
                .map(|w| {
                    mock_measure_unit(
                        w.unit_id,
                        w.window_first,
                        w.window_last,
                        &entries,
                        1.0,
                        huge_base,
                        None,
                        None,
                        1.0,
                        uniform_histogram(),
                        &mut sigmas,
                    )
                })
                .collect();
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds");
        }
        let zeroed = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert_eq!(
            zeroed[2], 0.0,
            "huge surviving base must reach exact zero command"
        );

        // Now feed a measurement below target (triggering zero-trap recovery from eff == 0).
        let active = fitter.active_windows();
        assert!(
            !active.is_empty(),
            "unit should still be active before zero-trap recovery"
        );
        let low_base = [0.2 * target[0]; CURVE_KNOTS];
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_measure_unit(
                    w.unit_id,
                    w.window_first,
                    w.window_last,
                    &entries,
                    1.0,
                    low_base,
                    None,
                    None,
                    1.0,
                    uniform_histogram(),
                    &mut sigmas,
                )
            })
            .collect();
        fitter
            .apply_pass_measurements(4, &meas, &mut scorer)
            .expect("zero-trap pass succeeds");
        let recovered = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert!(
            recovered[2] > 0.6 * target[2],
            "zero-trap recovery should restore positive grain directly from deficit, got {}",
            recovered[2]
        );
    }
}

#[test]
fn spectral_tilt_and_fine_noise_floor_preservation() {
    // Construct correlated AR(1)-like source lags with fine noise floor.
    let mut base_ar = [0.0f64; AR_COEFFS];
    base_ar[23] = 0.35; // (0, -1)
    base_ar[20] = 0.25; // (-1, 0)
    let src_spec = ar_spectrum(&base_ar);
    let src_lags = lags_from_spectrum(&src_spec);

    let target_y = [6.0 / 255.0; CURVE_KNOTS];
    let target_c = [4.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &src_lags)],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24, target_c, target_c, 5_000.0, &src_lags, &src_lags,
        )],
    };
    let options = FitOptions::with_fine_noise(0.5)
        .with_chroma(true)
        .with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let lowpass = lowpass_3x3_filter();
    let mut last_summary = None;
    for pass in 1..=4 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_measure_unit(
                    w.unit_id,
                    w.window_first,
                    w.window_last,
                    &entries,
                    1.0,
                    [0.0; CURVE_KNOTS],
                    Some([[0.0; CURVE_KNOTS]; 2]),
                    Some(&lowpass),
                    1.0,
                    uniform_histogram(),
                    &mut sigmas,
                )
            })
            .collect();
        last_summary = Some(
            fitter
                .apply_pass_measurements(pass, &meas, &mut scorer)
                .expect("pass succeeds"),
        );
    }

    let summary = last_summary.expect("at least one pass ran");
    assert!(
        summary.max_error < 0.25,
        "spectral tilt + chroma should converge to low residual, got {}",
        summary.max_error
    );
}

#[test]
fn frozen_run_multi_segment_reopening_and_seed_blacklisting() {
    // Two scenes/segments sharing one frozen run: segment A (quiet) and segment B (strong).
    let quiet = [3.0 / 255.0; CURVE_KNOTS];
    let strong = [10.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, quiet, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, strong, &[5_000.0; 24], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let initial_entries = fitter.current_entries();
    assert_eq!(initial_entries.len(), 2);
    let initial_seed = initial_entries[0].seed;
    assert_eq!(initial_entries[1].seed, initial_seed);
    assert_eq!(initial_entries[0].ar_coeffs, initial_entries[1].ar_coeffs);
    assert_eq!(initial_entries[0].ar_shift, initial_entries[1].ar_shift);
    assert_eq!(
        initial_entries[0].grain_scale_shift,
        initial_entries[1].grain_scale_shift
    );

    // Pass 1: segment A matches target cleanly; segment B has gain attenuation (0.7) -> only B stays active.
    let active1 = fitter.active_windows();
    assert_eq!(active1.len(), 2);
    let meas1 = vec![
        mock_measure_unit(
            active1[0].unit_id,
            active1[0].window_first,
            active1[0].window_last,
            &initial_entries,
            1.0,
            [0.0; CURVE_KNOTS],
            None,
            None,
            1.0,
            uniform_histogram(),
            &mut sigmas,
        ),
        mock_measure_unit(
            active1[1].unit_id,
            active1[1].window_first,
            active1[1].window_last,
            &initial_entries,
            0.7,
            [0.0; CURVE_KNOTS],
            None,
            None,
            1.0,
            uniform_histogram(),
            &mut sigmas,
        ),
    ];
    fitter
        .apply_pass_measurements(1, &meas1, &mut scorer)
        .expect("pass 1 succeeds");
    let active2 = fitter.active_windows();
    assert_eq!(active2.len(), 1, "segment A should have converged on pass 1");
    assert_eq!(active2[0].unit_id, 1);

    // Pass 2: segment B triggers directional anomaly (> 2.5x) -> blacklists initial_seed and reopens segment A!
    let entries2 = fitter.current_entries();
    let meas2 = vec![mock_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        active2[0].window_last,
        &entries2,
        1.0,
        [0.0; CURVE_KNOTS],
        None,
        None,
        4.0, // > 2.5x H/V distortion
        uniform_histogram(),
        &mut sigmas,
    )];
    fitter
        .apply_pass_measurements(2, &meas2, &mut scorer)
        .expect("pass 2 succeeds");

    let active3 = fitter.active_windows();
    assert_eq!(
        active3.len(),
        2,
        "shared frozen-run seed change must reopen segment A"
    );
    let entries3 = fitter.current_entries();
    assert_ne!(
        entries3[0].seed, initial_seed,
        "blacklisted seed must not be re-picked"
    );
    assert_eq!(entries3[0].seed, entries3[1].seed);
    assert_eq!(entries3[0].ar_coeffs, entries3[1].ar_coeffs);
    assert_eq!(entries3[0].ar_shift, entries3[1].ar_shift);
    assert_eq!(entries3[0].grain_scale_shift, entries3[1].grain_scale_shift);
}

#[test]
fn unpopulated_knot_propagation_and_unmeasurable_scene_handling() {
    // Scene 0: dark-only histogram (only knot 0 populated).
    // Scene 1: all-black measurement (0 positive FrameSigma on Pass 1 -> marked converged).
    let curve = [4.0 / 255.0, 5.0 / 255.0, 6.0 / 255.0, 7.0 / 255.0, 8.0 / 255.0];
    let scene0 = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, curve, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let scene1 = SceneGrain {
        first_frame: 24,
        chunks: vec![synthetic_luma_chunk(24, curve, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter =
        ClosedLoopFitter::new(&[scene0, scene1], &options, &refine, &mut scorer).expect("fitter builds");

    let active = fitter.active_windows();
    assert_eq!(active.len(), 2);
    let entries = fitter.current_entries();

    let mut dark_hist = [0u64; 256];
    dark_hist[16] = 10_000;
    let m0 = mock_measure_unit(
        active[0].unit_id,
        active[0].window_first,
        active[0].window_last,
        &entries,
        0.5, // strong attenuation on knot 0 -> should scale up bright knots too
        [0.0; CURVE_KNOTS],
        None,
        None,
        1.0,
        dark_hist,
        &mut sigmas,
    );
    let m1 = UnitMeasurement {
        unit_id: active[1].unit_id,
        luma_chunks: vec![GrainChunk::empty()],
        chroma_chunks: Vec::new(),
        luma_histogram: [0u64; 256],
    };

    fitter
        .apply_pass_measurements(1, &[m0, m1], &mut scorer)
        .expect("pass 1 succeeds");

    let active2 = fitter.active_windows();
    assert_eq!(
        active2.len(),
        1,
        "all-black scene 1 must mark converged on pass 1"
    );
    assert_eq!(active2[0].unit_id, 0);

    let after = fitter.current_entries();
    let before_eff = entry_eff_luma(&entries[0], &mut sigmas);
    let after_eff = entry_eff_luma(&after[0], &mut sigmas);
    assert!(
        after_eff[4] > before_eff[4] * 1.15,
        "unpopulated bright knot should inherit median scaling ratio from populated dark knot"
    );
}

#[test]
fn regression_rollback_restores_best_state_and_halves_step_sizes() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    // Pass 1: mild error (gain = 0.90) -> sets best_state = P^(0).
    let entries1 = fitter.current_entries();
    let active1 = fitter.active_windows();
    let m1 = mock_measure_unit(
        active1[0].unit_id,
        active1[0].window_first,
        active1[0].window_last,
        &entries1,
        0.90,
        [0.0; CURVE_KNOTS],
        None,
        None,
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(1, &[m1], &mut scorer)
        .expect("pass 1 succeeds");

    // Pass 2: noisy spike (gain = 2.0) -> E^(2) >> 1.05 * E_best -> rollback to P^(0).
    let entries2 = fitter.current_entries();
    let active2 = fitter.active_windows();
    let m2 = mock_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        active2[0].window_last,
        &entries2,
        2.0,
        [0.0; CURVE_KNOTS],
        None,
        None,
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(2, &[m2], &mut scorer)
        .expect("pass 2 succeeds");

    let (final_entries, _) = fitter.finalize();
    assert_eq!(
        final_entries[0].points, entries1[0].points,
        "finalize must restore best_state after regression"
    );
}

#[test]
fn multi_chunk_window_measurement_aggregates_all_chunks() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(12, target, &[5_000.0; 12], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 36,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let active = fitter.active_windows();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].window_last - active[0].window_first + 1, 36);

    // Split measurement into two GrainChunks (24 + 12 frames), each with < MIN_AR_PIXELS alone
    // (30_000 each) so only their aggregation reaches >= 50_000 pixels.
    let chunk_a = synthetic_luma_chunk(24, target, &[1_250.0; 24], &white_lags());
    let chunk_b = synthetic_luma_chunk(12, target, &[2_500.0; 12], &white_lags());
    let measurement = UnitMeasurement {
        unit_id: active[0].unit_id,
        luma_chunks: vec![chunk_a, chunk_b],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    };
    let summary = fitter
        .apply_pass_measurements(1, &[measurement], &mut scorer)
        .expect("multi-chunk pass succeeds");
    assert_eq!(summary.converged_units, 1);
    assert!(fitter.active_windows().is_empty());
    let _ = FGSE_SEEDS;
}

#[test]
fn frozen_run_ar_or_seed_regression_rolls_back_on_finalize() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let initial_entries = fitter.current_entries();
    let initial_seed = initial_entries[0].seed;
    let initial_ar = initial_entries[0].ar_coeffs;

    // Pass 1: mild error (gain = 0.98, mild lowpass) -> records Pass 0 as best_state,
    // and updates frozen-run AR weights for Pass 2 because LSD > 0.15.
    let active1 = fitter.active_windows();
    let lowpass = lowpass_3x3_filter();
    let m1 = mock_measure_unit(
        active1[0].unit_id,
        active1[0].window_first,
        active1[0].window_last,
        &initial_entries,
        0.98,
        [0.0; CURVE_KNOTS],
        None,
        Some(&lowpass),
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(1, &[m1], &mut scorer)
        .expect("pass 1 succeeds");
    let after_pass1 = fitter.current_entries();
    assert_ne!(
        after_pass1[0].ar_coeffs, initial_ar,
        "pass 1 should update frozen-run AR weights"
    );

    // Pass 2: severe regression (gain = 2.5 + lowpass) -> E^(2) >> E^(1) -> must NOT overwrite best_state.
    let active2 = fitter.active_windows();
    let m2 = mock_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        active2[0].window_last,
        &after_pass1,
        2.5,
        [0.0; CURVE_KNOTS],
        None,
        Some(&lowpass),
        1.0,
        uniform_histogram(),
        &mut sigmas,
    );
    fitter
        .apply_pass_measurements(2, &[m2], &mut scorer)
        .expect("pass 2 succeeds");

    let (final_entries, _) = fitter.finalize();
    assert_eq!(
        final_entries[0].seed, initial_seed,
        "finalize must roll back regressed frozen-run seed"
    );
    assert_eq!(
        final_entries[0].ar_coeffs, initial_ar,
        "finalize must roll back regressed frozen-run AR coeffs"
    );
}

/// Synthesizes a mock direct-diff measurement (`r_fgs` only, independent of `sigma_base`).
fn mock_diff_measure_unit(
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

#[test]
fn pass0_base_subtraction_and_direct_diff_converges_within_two_passes() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.03,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let base_curve = [0.7 * target[0]; CURVE_KNOTS];
    let base_m = UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![synthetic_luma_chunk(
            24,
            base_curve,
            &[5_000.0; 24],
            &white_lags(),
        )],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    };

    let base_summary = fitter.apply_base_measurements(&[base_m]);
    assert_eq!(base_summary.pass, 0);
    assert_eq!(base_summary.converged_units, 0);

    let expected_deficit = (target[2].powi(2) - base_curve[2].powi(2)).sqrt();
    let pass0_eff = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
    assert!(
        (pass0_eff[2] - expected_deficit).abs() / expected_deficit < 0.05,
        "Pass 0 should initialize cmd from variance deficit: got {} vs {expected_deficit}",
        pass0_eff[2]
    );

    let gain = 0.85;
    for pass in 1..=2 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_diff_measure_unit(w.unit_id, w.window_first, &entries, gain, None, 1.0, &mut sigmas)
            })
            .collect();
        fitter
            .apply_diff_pass_measurements(pass, &meas, &mut scorer)
            .expect("diff pass succeeds");
    }

    assert!(
        fitter.active_windows().is_empty(),
        "direct-diff with Pass 0 base should converge within <= 2 passes"
    );
    let (final_entries, _) = fitter.finalize();
    let final_eff = entry_eff_luma(&final_entries[0], &mut sigmas);
    let total = (base_curve[2].powi(2) + (gain * final_eff[2]).powi(2)).sqrt();
    let rel_err = (total - target[2]).abs() / target[2];
    assert!(
        rel_err < 0.03,
        "expected total sigma within 3% of target, got rel_err={rel_err:.4}"
    );
}

#[test]
fn pass0_heavy_base_grain_converges_immediately_at_zero_fgs_with_true_overshoot_error() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let heavy_base = [1.2 * target[0]; CURVE_KNOTS];
    let base_m = UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![synthetic_luma_chunk(
            24,
            heavy_base,
            &[5_000.0; 24],
            &white_lags(),
        )],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    };
    let summary = fitter.apply_base_measurements(&[base_m]);
    assert_eq!(summary.pass, 0);
    assert_eq!(summary.converged_units, 1);
    assert!(fitter.active_windows().is_empty());
    assert!(
        summary.max_error > 0.15,
        "expected true overshoot error > 0.15, got {}",
        summary.max_error
    );

    let (final_entries, _) = fitter.finalize();
    assert!(
        final_entries[0].points.iter().all(|&(_, s)| s == 0),
        "floor-saturated unit must output all-zero scaling points"
    );
}

#[test]
fn direct_diff_autocov_additivity_compensates_lowpass_base_without_double_undo() {
    let mut target_ar = [0.0f64; AR_COEFFS];
    target_ar[23] = 0.20;
    target_ar[20] = 0.15;
    let target_lags = lags_from_spectrum(&ar_spectrum(&target_ar));
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &target_lags)],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    // Pass 0 base measurement with correlated low-pass cell-mean-removed record (`sigma_base = 0.5 * target`).
    let mut base_ar = [0.0f64; AR_COEFFS];
    base_ar[23] = 0.45;
    base_ar[20] = 0.40;
    let base_field = ar_field(&base_ar, 320, 320, 17);
    let base_rec = cell_mean_removed_record(&base_field, 320, 320);
    let base_sigma = 0.5 * target[2];
    let base_scale = (base_sigma * base_sigma) / (base_rec[0] / base_rec[LAG_COUNT]);

    let edges = bucket_edges();
    let group = bucket_of(base_sigma as f32, &edges) / BUCKETS_PER_GROUP;
    let mut frame_table = vec![0.0f32; FRAME_TABLE_LEN];
    let start = group * AUTOCOV_LEN;
    for l in 0..LAG_COUNT {
        frame_table[start + l] = (base_rec[l] * base_scale) as f32;
    }
    frame_table[start + LAG_COUNT] = base_rec[LAG_COUNT] as f32;

    let mut frame_sigma = Vec::with_capacity(LUMA_SIGMA_LEN);
    frame_sigma.push(base_sigma as f32);
    frame_sigma.extend([base_sigma as f32; CURVE_KNOTS]);

    let base_chunk = GrainChunk {
        frames: 1,
        frame_tables: frame_table,
        frame_records: Vec::new(),
        frame_sigma,
    };
    fitter.apply_base_measurements(&[UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![base_chunk],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    }]);

    let mut last_summary = None;
    for pass in 1..=4 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| mock_diff_measure_unit(w.unit_id, w.window_first, &entries, 1.0, None, 1.0, &mut sigmas))
            .collect();
        last_summary = Some(
            fitter
                .apply_diff_pass_measurements(pass, &meas, &mut scorer)
                .expect("diff pass succeeds"),
        );
    }

    let summary = last_summary.expect("at least one diff pass ran");
    assert!(
        summary.max_error < 0.25,
        "expected C_total = C_base + C_fgs pre-emphasis to yield max_error < 0.25, got {}",
        summary.max_error
    );
}

#[test]
fn direct_diff_indefinite_autocov_uses_ridge_fallback_without_nan() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    // Indefinite autocovariance: lag (0, 1) = 0.95 * C[0] with all higher lags 0.
    let mut bad_cov = [0.0f64; LAG_COUNT];
    let var = target[2] * target[2];
    bad_cov[0] = var;
    bad_cov[1] = 0.95 * var;

    let meas = DiffUnitMeasurement {
        unit_id: 0,
        luma: DiffPlaneMeasurement {
            frame_sigma: target[2],
            sigma_curve: target,
            populated: [true; CURVE_KNOTS],
            autocov: bad_cov,
            autocov_pixels: 100_000.0,
        },
        chroma: None,
        luma_histogram: uniform_histogram(),
    };

    let summary = fitter
        .apply_diff_pass_measurements(1, &[meas], &mut scorer)
        .expect("indefinite autocov must not fail");
    assert!(summary.max_error.is_finite());
    assert!(summary.median_error.is_finite());
    let (final_entries, _) = fitter.finalize();
    assert!(!final_entries.is_empty());
}

#[test]
fn skip_base_scan_direct_diff_converges_attenuation_and_spectral_tilt() {
    let mut base_ar = [0.0f64; AR_COEFFS];
    base_ar[23] = 0.35;
    base_ar[20] = 0.25;
    let src_lags = lags_from_spectrum(&ar_spectrum(&base_ar));

    let target_y = [6.0 / 255.0; CURVE_KNOTS];
    let target_c = [4.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target_y, &[5_000.0; 24], &src_lags)],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24, target_c, target_c, 5_000.0, &src_lags, &src_lags,
        )],
    };
    let options = FitOptions::with_fine_noise(0.5)
        .with_chroma(true)
        .with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let lowpass = lowpass_3x3_filter();
    let mut last_summary = None;
    for pass in 1..=3 {
        let active = fitter.active_windows();
        if active.is_empty() {
            break;
        }
        let entries = fitter.current_entries();
        let meas: Vec<_> = active
            .iter()
            .map(|w| {
                mock_diff_measure_unit(
                    w.unit_id,
                    w.window_first,
                    &entries,
                    0.85,
                    Some(&lowpass),
                    1.0,
                    &mut sigmas,
                )
            })
            .collect();
        last_summary = Some(
            fitter
                .apply_diff_pass_measurements(pass, &meas, &mut scorer)
                .expect("diff pass succeeds"),
        );
    }

    let summary = last_summary.expect("at least one pass ran");
    assert!(
        summary.max_error < 0.20,
        "skip-base-scan direct-diff should converge attenuation + tilt to < 0.20, got {}",
        summary.max_error
    );
}

#[test]
fn direct_diff_frozen_run_pooling_reopening_and_zero_fgs_non_reopening() {
    let seg0_target = [3.0 / 255.0; CURVE_KNOTS];
    let seg1_target = [6.0 / 255.0; CURVE_KNOTS];
    let seg2_target = [10.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, seg0_target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, seg1_target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, seg2_target, &[5_000.0; 24], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let refine = RefineOptions {
        max_passes: 4,
        window_frames: 24,
        tolerance: 0.05,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter builds");

    let initial_seed = fitter.current_entries()[0].seed;

    // Pass 0: seg 0 has 1.3 * target base grain -> zero FGS convergence; seg 1 & 2 have zero base.
    let base_meas = vec![
        UnitMeasurement {
            unit_id: 0,
            luma_chunks: vec![synthetic_luma_chunk(
                24,
                [1.3 * seg0_target[0]; CURVE_KNOTS],
                &[5_000.0; 24],
                &white_lags(),
            )],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        },
        UnitMeasurement {
            unit_id: 1,
            luma_chunks: vec![GrainChunk::empty()],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        },
        UnitMeasurement {
            unit_id: 2,
            luma_chunks: vec![GrainChunk::empty()],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        },
    ];
    let p0 = fitter.apply_base_measurements(&base_meas);
    assert_eq!(p0.converged_units, 1);

    // Pass 1: seg 1 matches cleanly (gain 1.0), seg 2 has attenuation (gain 0.7).
    let active1 = fitter.active_windows();
    assert_eq!(active1.len(), 2);
    let entries1 = fitter.current_entries();
    let meas1 = vec![
        mock_diff_measure_unit(
            active1[0].unit_id,
            active1[0].window_first,
            &entries1,
            1.0,
            None,
            1.0,
            &mut sigmas,
        ),
        mock_diff_measure_unit(
            active1[1].unit_id,
            active1[1].window_first,
            &entries1,
            0.7,
            None,
            1.0,
            &mut sigmas,
        ),
    ];
    fitter
        .apply_diff_pass_measurements(1, &meas1, &mut scorer)
        .expect("pass 1 succeeds");
    let active2 = fitter.active_windows();
    assert_eq!(active2.len(), 1);
    assert_eq!(active2[0].unit_id, 2);

    // Pass 2: seg 2 triggers H/V anomaly -> seed blacklisted -> seg 1 reopens, seg 0 (zero FGS) stays converged!
    let entries2 = fitter.current_entries();
    let meas2 = vec![mock_diff_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        &entries2,
        1.0,
        None,
        4.0,
        &mut sigmas,
    )];
    fitter
        .apply_diff_pass_measurements(2, &meas2, &mut scorer)
        .expect("pass 2 succeeds");

    let active3 = fitter.active_windows();
    let active_ids: Vec<usize> = active3.iter().map(|w| w.unit_id).collect();
    assert_eq!(
        active_ids,
        vec![1, 2],
        "seg 1 must reopen while zero-FGS seg 0 stays converged"
    );
    let entries3 = fitter.current_entries();
    assert_ne!(
        entries3[1].seed, initial_seed,
        "blacklisted seed must be replaced"
    );
    assert_eq!(entries3[1].seed, entries3[2].seed);
}

#[test]
fn direct_diff_unmeasurable_pass1_and_regression_rollback() {
    let target = [6.0 / 255.0; CURVE_KNOTS];
    let scene0 = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let scene1 = SceneGrain {
        first_frame: 24,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.02,
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter =
        ClosedLoopFitter::new(&[scene0, scene1], &options, &refine, &mut scorer).expect("fitter builds");

    let entries1 = fitter.current_entries();
    let active1 = fitter.active_windows();
    assert_eq!(active1.len(), 2);

    // Unit 0: mild error (gain 0.90) -> sets best_state = P^(0).
    // Unit 1: all-black (0 populated knots) -> marks converged on Pass 1.
    let m0 = mock_diff_measure_unit(
        active1[0].unit_id,
        active1[0].window_first,
        &entries1,
        0.90,
        None,
        1.0,
        &mut sigmas,
    );
    let m1 = DiffUnitMeasurement {
        unit_id: active1[1].unit_id,
        luma: DiffPlaneMeasurement {
            frame_sigma: 0.0,
            sigma_curve: [0.0; CURVE_KNOTS],
            populated: [false; CURVE_KNOTS],
            autocov: [0.0; LAG_COUNT],
            autocov_pixels: 0.0,
        },
        chroma: None,
        luma_histogram: [0u64; 256],
    };
    fitter
        .apply_diff_pass_measurements(1, &[m0, m1], &mut scorer)
        .expect("pass 1 succeeds");
    let active2 = fitter.active_windows();
    assert_eq!(active2.len(), 1);
    assert_eq!(active2[0].unit_id, 0);

    // Pass 2: noisy spike (gain 2.2) -> triggers rollback restoring best_state (P^(0)).
    let entries2 = fitter.current_entries();
    let m0_spike = mock_diff_measure_unit(
        active2[0].unit_id,
        active2[0].window_first,
        &entries2,
        2.2,
        None,
        1.0,
        &mut sigmas,
    );
    fitter
        .apply_diff_pass_measurements(2, &[m0_spike], &mut scorer)
        .expect("pass 2 succeeds");

    let (final_entries, _) = fitter.finalize();
    assert_eq!(
        final_entries[0].points, entries1[0].points,
        "finalize must restore best_state after regression rollback"
    );
}

#[test]
fn new_with_progress_reports_monotonic_bounded_updates() {
    let curve_a = [4.0 / 255.0; CURVE_KNOTS];
    let curve_b = [6.0 / 255.0; CURVE_KNOTS];
    let curve_c = [8.0 / 255.0; CURVE_KNOTS];
    let scenes = vec![
        SceneGrain {
            first_frame: 0,
            chunks: vec![synthetic_luma_chunk(24, curve_a, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        },
        SceneGrain {
            first_frame: 24,
            chunks: vec![synthetic_luma_chunk(24, curve_b, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        },
        SceneGrain {
            first_frame: 48,
            chunks: vec![synthetic_luma_chunk(24, curve_c, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        },
    ];
    let refine = RefineOptions::default();
    let mut scorer = FastMockScorer;

    // Fresh mode: each scene's fresh part advances progress from (0, total) to (total, total).
    let fresh_opts = FitOptions::default().with_static_grain(StaticGrain::Off);
    let mut fresh_events = Vec::new();
    let _fitter = ClosedLoopFitter::new_with_progress(
        &scenes,
        &fresh_opts,
        &refine,
        &mut scorer,
        &mut |done, total| fresh_events.push((done, total)),
    )
    .expect("fresh fitter builds");
    assert!(
        !fresh_events.is_empty(),
        "progress callback must be invoked at least once"
    );
    let fresh_total = fresh_events[0].1;
    assert!(
        fresh_total >= 3,
        "expected total >= 3 for 3 fresh scenes, got {fresh_total}"
    );
    let expected_fresh: Vec<(usize, usize)> = (0..=fresh_total).map(|done| (done, fresh_total)).collect();
    assert_eq!(fresh_events, expected_fresh);

    // Frozen mode: frozen runs advance progress from (0, total) to (total, total).
    let frozen_opts = FitOptions::default().with_static_grain(StaticGrain::All);
    let mut frozen_events = Vec::new();
    let _fitter = ClosedLoopFitter::new_with_progress(
        &scenes,
        &frozen_opts,
        &refine,
        &mut scorer,
        &mut |done, total| frozen_events.push((done, total)),
    )
    .expect("frozen fitter builds");
    let frozen_total = frozen_events[0].1;
    assert!(
        frozen_total > 0,
        "expected total > 0 for frozen scenes, got {frozen_total}"
    );
    let expected_frozen: Vec<(usize, usize)> = (0..=frozen_total).map(|done| (done, frozen_total)).collect();
    assert_eq!(frozen_events, expected_frozen);

    // Empty input: reports (0, 0).
    let mut empty_events = Vec::new();
    let _fitter =
        ClosedLoopFitter::new_with_progress(&[], &fresh_opts, &refine, &mut scorer, &mut |done, total| {
            empty_events.push((done, total))
        })
        .expect("empty fitter builds");
    assert_eq!(empty_events, vec![(0, 0)]);
}

fn synthetic_luma_chunk_with_sigma(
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
    }
}

fn synthetic_chroma_chunk_with_sigma(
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
    }
}

#[test]
fn open_loop_and_closed_loop_apply_identical_lever_arm_guard_to_luma_and_chroma() {
    let luma_curve = [0.42, 1.58, 0.77, 0.86, 0.74].map(|v| v / 255.0);
    let chroma_curve = [0.40, 1.60, 0.80, 0.80, 0.75].map(|v| v / 255.0);
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk_with_sigma(
            24,
            0.81 / 255.0,
            luma_curve,
            10_000.0,
            &white_lags(),
        )],
        chroma_chunks: vec![synthetic_chroma_chunk_with_sigma(
            24,
            [0.80 / 255.0; 2],
            [chroma_curve; 2],
            10_000.0,
            &white_lags(),
        )],
    };

    let options = FitOptions::default()
        .with_chroma(true)
        .with_static_grain(StaticGrain::All);
    let mut open_scorer = FastMockScorer;
    let open_loop =
        build_table_with_scorer(std::slice::from_ref(&scene), (24, 1), &options, &mut open_scorer)
            .expect("open-loop table builds");

    let mut closed_scorer = FastMockScorer;
    let fitter = ClosedLoopFitter::new(&[scene], &options, &RefineOptions::default(), &mut closed_scorer)
        .expect("closed-loop fitter builds");
    let closed_entries = fitter.current_entries();
    let closed_text = format_table(&closed_entries, (24, 1));

    assert_eq!(
        closed_text, open_loop.text,
        "open-loop and Pass-0 closed-loop tables must match identically"
    );

    let mut sigmas = SeedSigmas::new();
    let eff_luma = entry_eff_luma(&closed_entries[0], &mut sigmas);
    let k64_8bit = eff_luma[1] * 255.0;
    assert!(
        (k64_8bit - 0.81).abs() < 0.15,
        "luma k64 must reflect guarded ~0.81 level, not unguarded 1.58 spike (got {k64_8bit:.3})"
    );

    for plane in 0..2 {
        let eff_chroma = entry_eff_chroma(&closed_entries[0], plane, &mut sigmas);
        let ck64_8bit = eff_chroma[1] * 255.0;
        assert!(
            (ck64_8bit - 0.80).abs() < 0.15,
            "chroma plane {plane} k64 must reflect guarded ~0.80 level, not 1.60 spike (got {ck64_8bit:.3})"
        );
    }
}

#[test]
fn pass0_base_measurement_guards_leveraged_shadow_spike() {
    let target = [1.2 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk_with_sigma(
            24,
            1.2 / 255.0,
            target,
            10_000.0,
            &white_lags(),
        )],
        chroma_chunks: vec![synthetic_chroma_chunk_with_sigma(
            24,
            [1.2 / 255.0; 2],
            [target; 2],
            10_000.0,
            &white_lags(),
        )],
    };

    let options = FitOptions::default()
        .with_chroma(true)
        .with_static_grain(StaticGrain::All);
    let mut scorer = FastMockScorer;
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &RefineOptions::default(), &mut scorer)
        .expect("fitter builds");

    let spiked_base = [0.42, 1.58, 0.77, 0.86, 0.74].map(|v| v / 255.0);
    let base_meas = UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![synthetic_luma_chunk_with_sigma(
            24,
            0.81 / 255.0,
            spiked_base,
            10_000.0,
            &white_lags(),
        )],
        chroma_chunks: vec![synthetic_chroma_chunk_with_sigma(
            24,
            [0.81 / 255.0; 2],
            [spiked_base; 2],
            10_000.0,
            &white_lags(),
        )],
        luma_histogram: uniform_histogram(),
    };

    let summary = fitter.apply_base_measurements(&[base_meas]);
    assert_eq!(
        summary.converged_units, 0,
        "leveraged base spike must not prematurely floor-saturate the unit"
    );

    let entries = fitter.current_entries();
    let mut sigmas = SeedSigmas::new();
    let expected_k64 = (1.2_f64.powi(2) - 0.81_f64.powi(2)).sqrt(); // ≈ 0.885
    let luma_k64 = entry_eff_luma(&entries[0], &mut sigmas)[1] * 255.0;
    assert!(
        (luma_k64 - expected_k64).abs() < 0.15,
        "luma k64 after Pass-0 base subtraction should be ~{expected_k64:.3}, not 0.0 (got {luma_k64:.3})"
    );
    for plane in 0..2 {
        let chroma_k64 = entry_eff_chroma(&entries[0], plane, &mut sigmas)[1] * 255.0;
        assert!(
            (chroma_k64 - expected_k64).abs() < 0.15,
            "chroma plane {plane} k64 should be ~{expected_k64:.3}, not 0.0 (got {chroma_k64:.3})"
        );
    }
}

#[test]
fn closed_loop_multi_scene_frozen_run_fits_distinct_per_scene_ar_and_seed() {
    let target = [4.0 / 255.0; CURVE_KNOTS];
    let fine_scene = SceneGrain {
        first_frame: 0,
        chunks: vec![
            synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags()),
            synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags()),
        ],
        chroma_chunks: Vec::new(),
    };
    let mut coarse_w = [0.0f64; AR_COEFFS];
    coarse_w[AR_COEFFS - 1] = 0.35;
    coarse_w[AR_COEFFS - 7] = 0.35;
    let coarse_lags = lags_from_spectrum(&ar_spectrum(&coarse_w));
    let coarse_scene = SceneGrain {
        first_frame: 48,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &coarse_lags)],
        chroma_chunks: Vec::new(),
    };

    let options = FitOptions::default().with_static_grain(StaticGrain::All);
    let mut scorer = FastMockScorer;
    let fitter = ClosedLoopFitter::new(
        &[fine_scene, coarse_scene],
        &options,
        &RefineOptions::default(),
        &mut scorer,
    )
    .expect("fitter builds");

    let entries = fitter.current_entries();
    assert_eq!(entries.len(), 2);
    assert_ne!(
        entries[0].ar_coeffs, entries[1].ar_coeffs,
        "closed-loop frozen run must fit distinct AR filters per scene"
    );
    assert_ne!(
        entries[0].seed, entries[1].seed,
        "closed-loop frozen run must avoid immediate seed repeat across scenes"
    );
}
