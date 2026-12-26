use std::f64::consts::PI;

use av_denoise::grain::CpuSeedScorer;
use av_denoise::{
    ClosedLoopFitter,
    FitOptions,
    GrainChunk,
    GrainMode,
    Planes,
    RefineOptions,
    SceneGrain,
    StaticGrain,
    UnitMeasurement,
    build_table,
    format_table,
};

use super::harness::{
    CH,
    CW,
    HEIGHT,
    Rng,
    WIDTH,
    ar_peak_ratio,
    ar_rho_lag1,
    ar1_2d_field,
    decoded_sy_knot_sigmas,
    flat_plate,
    interp_sy_sigma,
    median,
    parse_filmgrn1,
    quantize_planes,
    rel_err,
    run_scene,
    temporal_ar1_sequence,
};

fn build_letterbox_shadow_clip(frames: usize, shadow_sigma: f64, seed: u64) -> Vec<Planes> {
    let mut rng = Rng::new(seed);
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];
    let mut out = Vec::with_capacity(frames);

    for _ in 0..frames {
        let mut y = vec![16.0_f64; WIDTH * HEIGHT];
        for row in 80..176 {
            for col in 0..WIDTH {
                y[row * WIDTH + col] = 26.0 + shadow_sigma * rng.normal();
            }
        }
        out.push(quantize_planes(&y, &cb, &cr, false));
    }

    out
}

#[test]
fn tv_black_letterbox_bars_do_not_slash_shadow_knot0() {
    let clip = build_letterbox_shadow_clip(28, 2.5, 0xF001);
    let res = run_scene(&clip, false);

    assert!(!res.entries.is_empty(), "expected non-empty grain table");
    let knots = decoded_sy_knot_sigmas(&res.entries[0]);
    let s0 = interp_sy_sigma(&knots, 0);
    let err = rel_err(s0, 2.5);
    assert!(
        err.abs() <= 0.20,
        "TV-black letterbox bars slashed shadow knot 0: got {s0:.3}c vs 2.5c (err={:+.1}%)",
        err * 100.0
    );
}

#[test]
fn fresh_run_spat16_preserves_coarse_ar_and_avoids_frozen_fresh_whiplash() {
    // Part (a): fresh coarse ar1(0.58) at sigma = 8.0c must preserve coarse lag-1 rho >= 0.48.
    let mut rng_a = Rng::new(0xF002);
    let base_y = flat_plate(WIDTH, HEIGHT, 128.0);
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];
    let mut clip_a = Vec::with_capacity(28);
    for _ in 0..28 {
        let grain = ar1_2d_field(WIDTH, HEIGHT, 0.58, &mut rng_a);
        let y: Vec<f64> = base_y.iter().zip(&grain).map(|(&b, &g)| b + 8.0 * g).collect();
        clip_a.push(quantize_planes(&y, &cb, &cr, false));
    }

    let res_a = run_scene(&clip_a, false);
    assert!(
        !res_a.entries.is_empty(),
        "expected entries for coarse fresh clip"
    );
    let rho_coarse = ar_rho_lag1(&res_a.entries[0].cy, res_a.entries[0].ar_shift);
    assert!(
        rho_coarse >= 0.48,
        "fresh SPAT(16x16) coarse ar1(0.58) should preserve rho >= 0.48, got {rho_coarse:.4}"
    );

    // Part (b): partially persistent (rho_t = 0.55) coarse ar1(0.45) must have consistent AR
    // between StaticGrain::Off (fresh) and StaticGrain::All (frozen).
    let mut rng_b = Rng::new(0xF003);
    let seq = temporal_ar1_sequence(48, WIDTH, HEIGHT, 0.45, 0.55, &mut rng_b);
    let clip_b: Vec<Planes> = seq
        .into_iter()
        .map(|grain| {
            let y: Vec<f64> = base_y.iter().zip(&grain).map(|(&b, &g)| b + 6.0 * g).collect();
            quantize_planes(&y, &cb, &cr, false)
        })
        .collect();

    let res_b = run_scene(&clip_b, false);
    let fresh_opts = FitOptions::default()
        .with_chroma(true)
        .with_bit_depth(8)
        .with_static_grain(StaticGrain::Off);
    let frozen_opts = FitOptions::default()
        .with_chroma(true)
        .with_bit_depth(8)
        .with_static_grain(StaticGrain::All);

    let fresh_table = build_table(std::slice::from_ref(&res_b.scene), (24000, 1001), &fresh_opts)
        .expect("fresh table builds");
    let frozen_table = build_table(std::slice::from_ref(&res_b.scene), (24000, 1001), &frozen_opts)
        .expect("frozen table builds");

    let fresh_entries = parse_filmgrn1(&fresh_table.text);
    let frozen_entries = parse_filmgrn1(&frozen_table.text);
    assert!(!fresh_entries.is_empty() && !frozen_entries.is_empty());

    let rho_fresh = ar_rho_lag1(&fresh_entries[0].cy, fresh_entries[0].ar_shift);
    let rho_frozen = ar_rho_lag1(&frozen_entries[0].cy, frozen_entries[0].ar_shift);
    let diff = (rho_fresh - rho_frozen).abs();
    assert!(
        diff <= 0.08,
        "fresh/frozen AR whiplash too large: rho_fresh={rho_fresh:.4}, rho_frozen={rho_frozen:.4} (diff={diff:.4})"
    );
}

#[test]
fn midtone_peaked_dark_scene_preserves_unpopulated_highlight_knot() {
    let mut rng = Rng::new(0xF004);
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];
    let mut clip = Vec::with_capacity(28);

    let sigma_at_luma = |luma: f64| -> f64 {
        if luma <= 110.0 {
            let frac = ((luma - 32.0) / (110.0 - 32.0)).clamp(0.0, 1.0);
            2.0 + frac * (5.0 - 2.0)
        } else {
            let frac = ((luma - 110.0) / (178.0 - 110.0)).clamp(0.0, 1.0);
            5.0 + frac * (2.0 - 5.0)
        }
    };

    for _ in 0..28 {
        let mut y = vec![0.0_f64; WIDTH * HEIGHT];
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let frac = col as f64 / (WIDTH - 1) as f64;
                let base = 30.0 + frac * (180.0 - 30.0);
                let sigma = sigma_at_luma(base);
                y[row * WIDTH + col] = base + sigma * rng.normal();
            }
        }
        clip.push(quantize_planes(&y, &cb, &cr, false));
    }

    let res = run_scene(&clip, false);
    let k0 = res.settled_knot(6, 0);
    let k4 = res.settled_knot(6, 4);
    assert!(
        k4 >= 0.9,
        "unpopulated highlight knot 4 collapsed: got {k4:.3}c (expected >= 0.9c)"
    );
    assert!(
        k0 >= 0.9,
        "shadow knot 0 collapsed: got {k0:.3}c (expected >= 0.9c)"
    );
}

#[test]
fn fade_in_followed_by_panning_high_grain_shot_splits_cleanly() {
    let mut rng = Rng::new(0xF005);
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];
    let mut clip = Vec::with_capacity(96);

    for frame in 0..96 {
        let mut y = vec![0.0_f64; WIDTH * HEIGHT];
        let f = frame as f64;
        if frame < 48 {
            for row in 0..HEIGHT {
                let cy = (2.0 * PI * row as f64 / 64.0).cos();
                for col in 0..WIDTH {
                    let sx = (2.0 * PI * (col as f64 + 1.8 * f) / 64.0).sin();
                    y[row * WIDTH + col] = 40.0 + 6.0 * sx * cy + 0.6 * rng.normal();
                }
            }
        } else {
            let p = (frame - 48) as f64;
            for row in 0..HEIGHT {
                let cy = (2.0 * PI * (row as f64 - 4.0 * p) / 128.0).cos();
                for col in 0..WIDTH {
                    let sx = (2.0 * PI * (col as f64 + 8.0 * p) / 128.0).sin();
                    y[row * WIDTH + col] = 128.0 + 20.0 * sx * cy + 6.0 * rng.normal();
                }
            }
        }
        clip.push(quantize_planes(&y, &cb, &cr, false));
    }

    let res = run_scene(&clip, false);
    assert!(!res.entries.is_empty(), "expected non-empty table");

    // Frame 48 boundary tick at 24000/1001 fps: (2*48 - 1) * 1001 * 10_000_000 / (2 * 24000).
    let fade_end_tick: u64 = ((2 * 48_u128 - 1) * 1001 * 10_000_000 / (2 * 24_000)) as u64;

    let fade_sigmas: Vec<f64> = res
        .entries
        .iter()
        .filter(|entry| entry.last_tick <= fade_end_tick)
        .map(|entry| interp_sy_sigma(&decoded_sy_knot_sigmas(entry), 128))
        .collect();
    let pan_sigmas: Vec<f64> = res
        .entries
        .iter()
        .filter(|entry| entry.first_tick >= fade_end_tick)
        .map(|entry| interp_sy_sigma(&decoded_sy_knot_sigmas(entry), 128))
        .collect();

    assert!(
        !fade_sigmas.is_empty() && !pan_sigmas.is_empty(),
        "expected entries on both sides of frame 48 (fade={}, pan={})",
        fade_sigmas.len(),
        pan_sigmas.len()
    );

    let fade_med = median(&fade_sigmas);
    let pan_med = median(&pan_sigmas);
    assert!(
        pan_med >= 2.5 * fade_med,
        "panning shot must split from dim fade-in: pan={pan_med:.3}c vs fade={fade_med:.3}c"
    );
    let pan_err = rel_err(pan_med, 6.0);
    assert!(
        pan_err.abs() <= 0.25,
        "panning shot strength dragged by fade-in: got {pan_med:.3}c vs 6.0c (err={:+.1}%)",
        pan_err * 100.0
    );
}

#[test]
fn mixed_frozen_and_fresh_dual_layer_grain_recovers_total_strength() {
    let mut rng = Rng::new(0xF006);
    let base_y = flat_plate(WIDTH, HEIGHT, 128.0);
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];
    let frozen_field: Vec<f64> = (0..WIDTH * HEIGHT).map(|_| 4.0 * rng.normal()).collect();

    let mut clip = Vec::with_capacity(36);
    for _ in 0..36 {
        let y: Vec<f64> = base_y
            .iter()
            .zip(&frozen_field)
            .map(|(&b, &fg)| b + fg + 2.0 * rng.normal())
            .collect();
        clip.push(quantize_planes(&y, &cb, &cr, false));
    }

    let res = run_scene(&clip, false);
    let p1 = res.settled_persistence(6, 0);
    assert!(p1 >= 0.65, "dual-layer grain must read p1 >= 0.65, got {p1:.4}");
    assert_eq!(
        res.dominant_mode(),
        GrainMode::Frozen,
        "dual-layer grain should classify as GrainMode::Frozen"
    );
    assert!(!res.entries.is_empty(), "expected non-empty table");

    let expected_total = 20.0_f64.sqrt();
    let decoded = interp_sy_sigma(&decoded_sy_knot_sigmas(&res.entries[0]), 128);
    let err = rel_err(decoded, expected_total);
    assert!(
        err.abs() <= 0.15,
        "dual-layer grain strength under-read: got {decoded:.3}c vs {expected_total:.3}c (err={:+.1}%)",
        err * 100.0
    );
}

#[test]
fn fine_white_frozen_grain_over_textured_painted_bg_avoids_spat_streak_contamination() {
    let mut rng = Rng::new(0xF007);
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];

    let mut painted_bg = vec![0.0_f64; WIDTH * HEIGHT];
    for row in 0..HEIGHT {
        for col in 0..WIDTH {
            let diag_plus = 2.0 * PI * (col + row) as f64 / 40.0;
            let diag_minus = 2.0 * PI * (col as f64 - row as f64) / 64.0;
            painted_bg[row * WIDTH + col] = 120.0 + 4.5 * diag_plus.sin() + 2.5 * diag_minus.cos();
        }
    }

    let sigma_frozen = 0.7_f64;
    let sigma_fresh = 0.5_f64;
    let frozen_field: Vec<f64> = (0..WIDTH * HEIGHT).map(|_| sigma_frozen * rng.normal()).collect();

    let mut clip = Vec::with_capacity(36);
    for _ in 0..36 {
        let luma: Vec<f64> = painted_bg
            .iter()
            .zip(&frozen_field)
            .map(|(&bg, &frozen_val)| bg + frozen_val + sigma_fresh * rng.normal())
            .collect();
        clip.push(quantize_planes(&luma, &cb, &cr, false));
    }

    let res = run_scene(&clip, false);
    assert!(!res.entries.is_empty(), "expected non-empty grain table");
    let entry = &res.entries[0];

    let rho1 = ar_rho_lag1(&entry.cy, entry.ar_shift);
    assert!(
        rho1 < 0.15,
        "painted diagonal background contaminated AR lag-1 rho1={rho1:.4} (expected < 0.15)"
    );

    let peak_ratio = ar_peak_ratio(&entry.cy, entry.ar_shift);
    assert!(
        peak_ratio <= 4.0,
        "painted diagonal background produced streaky peak_ratio={peak_ratio:.3} (expected <= 4.0)"
    );

    let true_sigma = sigma_frozen.hypot(sigma_fresh);
    let decoded = interp_sy_sigma(&decoded_sy_knot_sigmas(entry), 120);
    assert!(
        decoded <= 1.6 * true_sigma,
        "painted background overboosted strength: decoded={decoded:.3}c vs 1.6 * {true_sigma:.3}c"
    );
}

#[test]
fn dark_shadow_8bit_scene_preserves_midtone_coarse_ar_clumping() {
    let mut rng = Rng::new(0xF008);
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];

    let mut clip = Vec::with_capacity(36);
    for _ in 0..36 {
        let grain = ar1_2d_field(WIDTH, HEIGHT, 0.55, &mut rng);
        let mut luma = vec![0.0_f64; WIDTH * HEIGHT];
        for row in 0..HEIGHT {
            let (base_luma, sigma) = if row < 192 { (26.0, 0.80) } else { (128.0, 2.00) };
            for col in 0..WIDTH {
                let idx = row * WIDTH + col;
                luma[idx] = base_luma + sigma * grain[idx];
            }
        }
        clip.push(quantize_planes(&luma, &cb, &cr, false));
    }

    let res = run_scene(&clip, false);
    assert!(!res.entries.is_empty(), "expected non-empty grain table");
    let rho1 = ar_rho_lag1(&res.entries[0].cy, res.entries[0].ar_shift);
    assert!(
        rho1 >= 0.44,
        "8-bit dark-shadow scene diluted midtone coarse AR: rho1={rho1:.4} (expected >= 0.44)"
    );
}

#[test]
fn clean_denoised_dark_clip_pass0_does_not_zero_shadow_knot0() {
    let cb = vec![128.0_f64; CW * CH];
    let cr = vec![128.0_f64; CW * CH];
    let mut clean_luma = vec![24.0_f64; WIDTH * HEIGHT];
    for row in 205..HEIGHT {
        for col in 0..WIDTH {
            clean_luma[row * WIDTH + col] = 96.0;
        }
    }
    let clean_frame = quantize_planes(&clean_luma, &cb, &cr, false);
    let clip: Vec<Planes> = (0..24).map(|_| clean_frame.clone()).collect();

    let mut luma_histogram = [0_u64; 256];
    for frame in &clip {
        for &sample in &frame.y {
            luma_histogram[usize::from(sample)] += 1;
        }
    }

    let res = run_scene(&clip, false);
    let frame_sigmas: [f32; 6] = [
        2.40 / 255.0,
        0.30 / 255.0,
        1.55 / 255.0,
        2.40 / 255.0,
        1.50 / 255.0,
        0.70 / 255.0,
    ];
    let mut target_chunk = GrainChunk::empty();
    target_chunk.frames = 24;
    target_chunk.frame_sigma = frame_sigmas.repeat(24);
    let target_scene = SceneGrain {
        first_frame: 0,
        chunks: vec![target_chunk],
        chroma_chunks: Vec::new(),
    };

    let fit_opts = FitOptions::default()
        .with_bit_depth(8)
        .with_static_grain(StaticGrain::Off);
    let mut scorer = CpuSeedScorer;
    let mut fitter =
        ClosedLoopFitter::new(&[target_scene], &fit_opts, &RefineOptions::default(), &mut scorer)
            .expect("closed-loop fitter builds");

    let summary = fitter.apply_base_measurements(&[UnitMeasurement {
        unit_id: 0,
        luma_chunks: res.scene.chunks,
        chroma_chunks: res.scene.chroma_chunks,
        luma_histogram,
    }]);
    assert_eq!(
        summary.converged_units, 0,
        "clean denoised FG0 must not mark target unit converged at zero FGS"
    );

    let table_text = format_table(&fitter.current_entries(), (24000, 1001));
    let entries = parse_filmgrn1(&table_text);
    assert!(!entries.is_empty(), "expected non-empty Pass-0 table");
    assert!(
        entries[0].sy_points[0].1 > 0,
        "clean denoised FG0 Pass-0 must not zero sY[0]: {:?}",
        entries[0].sy_points
    );
    let decoded_k0 = interp_sy_sigma(&decoded_sy_knot_sigmas(&entries[0]), 0);
    assert!(
        decoded_k0 >= 0.25,
        "clean denoised FG0 Pass-0 slashed shadow knot 0: got {decoded_k0:.3}c (expected >= 0.25c)"
    );
}
