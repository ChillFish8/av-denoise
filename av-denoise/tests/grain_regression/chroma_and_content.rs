use av_denoise::GrainMode;

use super::harness::{
    CH,
    CW,
    HEIGHT,
    Rng,
    WIDTH,
    ar_rho_lag1,
    ar1_2d_field,
    cel_plate,
    flat_plate,
    quantize_planes,
    rel_err,
    richtex_plate,
    run_scene,
};

fn build_channel_clip(
    frames: usize,
    y_sigma: f64,
    cb_sigma: f64,
    cr_sigma: f64,
    cb_rho: f64,
    cr_rho: f64,
    seed: u64,
) -> Vec<av_denoise::Planes> {
    let mut rng = Rng::new(seed);
    let base_y = flat_plate(WIDTH, HEIGHT, 128.0);
    let base_c = flat_plate(CW, CH, 128.0);
    (0..frames)
        .map(|_| {
            let gy = if y_sigma > 0.0 {
                ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng)
            } else {
                vec![0.0; WIDTH * HEIGHT]
            };

            let gcb = if cb_sigma > 0.0 {
                ar1_2d_field(CW, CH, cb_rho, &mut rng)
            } else {
                vec![0.0; CW * CH]
            };

            let gcr = if cr_sigma > 0.0 {
                ar1_2d_field(CW, CH, cr_rho, &mut rng)
            } else {
                vec![0.0; CW * CH]
            };
            let y: Vec<f64> = base_y.iter().zip(&gy).map(|(&b, &n)| b + y_sigma * n).collect();
            let u: Vec<f64> = base_c.iter().zip(&gcb).map(|(&b, &n)| b + cb_sigma * n).collect();
            let v: Vec<f64> = base_c.iter().zip(&gcr).map(|(&b, &n)| b + cr_sigma * n).collect();
            quantize_planes(&y, &u, &v, false)
        })
        .collect()
}

#[test]
fn chroma_only_white_keeps_clean_luma_fresh_and_emits_chroma_tables() {
    let clip = build_channel_clip(28, 0.0, 12.0, 6.0, 0.0, 0.0, 601);
    let res = run_scene(&clip, false);
    let y_est = res.settled_luma_sigma(6);
    let cb_est = res.settled_cb_sigma(6);
    let cr_est = res.settled_cr_sigma(6);

    assert!(y_est <= 0.4, "chroma-only luma={y_est:.3} > 0.4");
    assert!(
        rel_err(cb_est, 12.0).abs() <= 0.05,
        "chroma-only cb={cb_est:.3} truth=12"
    );
    assert!(
        rel_err(cr_est, 6.0).abs() <= 0.05,
        "chroma-only cr={cr_est:.3} truth=6"
    );
    assert_eq!(res.dominant_mode(), GrainMode::Fresh);
    assert!(!res.entries.is_empty(), "chroma-only must emit table");
    assert!(!res.entries[0].sy_active, "chroma-only sY must be zeroed");
    assert!(res.entries[0].scb_active, "chroma-only sCb must be active");
    assert!(res.entries[0].scr_active, "chroma-only sCr must be active");
}

#[test]
fn luma_only_keeps_clean_chroma_near_zero() {
    let clip = build_channel_clip(28, 16.0, 0.0, 0.0, 0.0, 0.0, 602);
    let res = run_scene(&clip, false);
    let cb_est = res.settled_cb_sigma(6);
    let cr_est = res.settled_cr_sigma(6);

    assert!(cb_est <= 0.2, "luma-only cb={cb_est:.3} > 0.2");
    assert!(cr_est <= 0.2, "luma-only cr={cr_est:.3} > 0.2");
}

#[test]
fn chroma_mixed_decouples_cb_and_cr_tables() {
    let clip = build_channel_clip(32, 8.0, 10.0, 10.0, 0.0, 0.50, 603);
    let res = run_scene(&clip, false);
    assert!(!res.entries.is_empty(), "mixed chroma must emit table");
    let entry = &res.entries[0];
    assert!(entry.scb_active && entry.scr_active, "both sCb and sCr active");
    let rho_cb = ar_rho_lag1(&entry.ccb, entry.ar_shift);
    let rho_cr = ar_rho_lag1(&entry.ccr, entry.ar_shift);
    assert!(rho_cb.abs() <= 0.10, "mixed Cb rho_ar={rho_cb:.3} > 0.10");
    assert!(rho_cr >= 0.32, "mixed Cr rho_ar={rho_cr:.3} < 0.32");
}

#[test]
fn chroma_coarse_ar070_recovers_sigma_and_tables() {
    let clip = build_channel_clip(32, 8.0, 12.0, 12.0, 0.70, 0.70, 604);
    let res = run_scene(&clip, false);
    let cb_est = res.settled_cb_sigma(6);
    let cr_est = res.settled_cr_sigma(6);
    assert!(
        rel_err(cb_est, 12.0).abs() <= 0.10,
        "coarse Cb est={cb_est:.3} truth=12"
    );
    assert!(
        rel_err(cr_est, 12.0).abs() <= 0.10,
        "coarse Cr est={cr_est:.3} truth=12"
    );
    assert!(!res.entries.is_empty());
    assert!(res.entries[0].scb_active && res.entries[0].scr_active);
}

#[test]
fn clean_cel_and_richtex_read_near_zero() {
    let base_c = flat_plate(CW, CH, 128.0);
    let cel_y = cel_plate(0.0, 0.0);
    let cel_clip = vec![quantize_planes(&cel_y, &base_c, &base_c, false); 28];
    let cel_res = run_scene(&cel_clip, false);
    assert!(
        cel_res.settled_luma_sigma(6) <= 0.1,
        "clean cel sigma={:.3} > 0.1",
        cel_res.settled_luma_sigma(6)
    );

    let tex_y = richtex_plate(0.0, 0.0);
    let tex_clip = vec![quantize_planes(&tex_y, &base_c, &base_c, false); 28];
    let tex_res = run_scene(&tex_clip, false);
    assert!(
        tex_res.settled_luma_sigma(6) <= 0.1,
        "clean richtex sigma={:.3} > 0.1",
        tex_res.settled_luma_sigma(6)
    );
}

#[test]
fn grainy_cel_richtex_and_dark_low_key_recover_sigma() {
    let base_c = flat_plate(CW, CH, 128.0);

    // Grainy cel and rich texture (sigma = 10c)
    for (name, plate, seed) in [
        ("grainy_cel", cel_plate(0.0, 0.0), 611_u64),
        ("grainy_richtex", richtex_plate(0.0, 0.0), 612_u64),
    ] {
        let mut rng = Rng::new(seed);
        let clip: Vec<_> = (0..28)
            .map(|_| {
                let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
                let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + 10.0 * n).collect();
                quantize_planes(&y, &base_c, &base_c, false)
            })
            .collect();
        let res = run_scene(&clip, false);
        let est = res.settled_luma_sigma(6);
        assert!(rel_err(est, 10.0).abs() <= 0.06, "{name}: est={est:.3} truth=10");
        assert!(!res.entries.is_empty(), "{name}: must emit table");
    }

    // Rich texture with 4c fresh grain must stay Fresh (never misclassified as Frozen by static texture)
    {
        let plate = richtex_plate(0.0, 0.0);
        let mut rng = Rng::new(613_u64);
        let clip: Vec<_> = (0..28)
            .map(|_| {
                let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
                let y: Vec<f64> = plate.iter().zip(&g).map(|(&b, &n)| b + 4.0 * n).collect();
                quantize_planes(&y, &base_c, &base_c, false)
            })
            .collect();
        let res = run_scene(&clip, false);
        assert_eq!(
            res.dominant_mode(),
            GrainMode::Fresh,
            "richtex + 4c fresh grain must stay Fresh, got {:?} (p1={:.3})",
            res.dominant_mode(),
            res.settled_persistence(6, 0),
        );
    }

    // Dark low-key in full and TV range (sigma = 6, 12)
    for &(full_range, base_val, seed_base) in &[(false, 48.0, 620_u64), (true, 44.0, 630_u64)] {
        let base_y = flat_plate(WIDTH, HEIGHT, base_val);
        for (idx, &sigma) in [6.0, 12.0].iter().enumerate() {
            let mut rng = Rng::new(seed_base + idx as u64);
            let clip: Vec<_> = (0..28)
                .map(|_| {
                    let g = ar1_2d_field(WIDTH, HEIGHT, 0.0, &mut rng);
                    let y: Vec<f64> = base_y.iter().zip(&g).map(|(&b, &n)| b + sigma * n).collect();
                    quantize_planes(&y, &base_c, &base_c, full_range)
                })
                .collect();
            let res = run_scene(&clip, full_range);
            let est = res.settled_luma_sigma(6);
            assert!(
                rel_err(est, sigma).abs() <= 0.04,
                "dark_low_key full={full_range} sigma={sigma}: est={est:.3}"
            );
        }
    }
}
