use super::reference::{assert_fir_gpu_cpu_parity, make_fir_geom};
use crate::nl4d::stabilise::{StabilizeSmoothing, StabilizeStrength};

#[test]
fn flat_surface_fb_drift_rescues_to_full_weight() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let preset = StabilizeStrength::MEDIUM.preset();
    let sigma_est = 2.0 / 255.0;

    // Completely flat wall (sigma_max = 0 <= 1.5/255) with 0.5/255 matching neighbour offset.
    let base = 0.45_f32;
    let nb_val = base - 0.5 / 255.0;
    let mut frames = Vec::with_capacity(5 * frame_elems);
    frames.extend(vec![nb_val; 2 * frame_elems]);
    frames.extend(vec![base; frame_elems]);
    frames.extend(vec![nb_val; 2 * frame_elems]);

    for conf_val in [-0.5_f32, 0.0, preset.conf_floor] {
        let drift_conf = vec![conf_val; (geom.neighbours * geom.conf_stride) as usize];
        let out = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            2,
            &frames,
            &zero_mv,
            &drift_conf,
            &[0, 1, 3, 4],
            "flat_fb_drift_rescue",
        );
        let expected_full = base + preset.max_blend * (nb_val - base);
        assert!(
            (out[(16 * width + 16) as usize] - expected_full).abs() < 1e-5,
            "flat wall with FB drift conf={conf_val} should rescue w_conf to 1.0: got {}, expected {expected_full}",
            out[(16 * width + 16) as usize]
        );
    }
}

#[test]
fn hard_occlusion_on_flat_wall_never_rescued() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 2.0 / 255.0;

    let base = 0.45_f32;
    let mut frames = Vec::with_capacity(3 * frame_elems);
    frames.extend(vec![base - 0.5 / 255.0; frame_elems]);
    frames.extend(vec![base; frame_elems]);
    frames.extend(vec![base - 0.5 / 255.0; frame_elems]);

    for hard_occ in [-0.99_f32, -1.0_f32] {
        let occ_conf = vec![hard_occ; (geom.neighbours * geom.conf_stride) as usize];
        let out = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            1,
            &frames,
            &zero_mv,
            &occ_conf,
            &[0, 2],
            "hard_occlusion_flat_wall",
        );
        assert!(
            out.iter().all(|&val| val.to_bits() == base.to_bits()),
            "hard occlusion conf={hard_occ} on flat wall must produce bit-exact centre"
        );
    }
}

#[test]
fn textured_edge_with_fb_drift_never_rescued() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 2.0 / 255.0;

    // Textured ramp where 3x3 sigma >= 3.77/255 >= FLAT_SIGMA_HI everywhere.
    let mut centre = vec![0.0_f32; frame_elems];
    let mut nb = vec![0.0_f32; frame_elems];
    for row in 0..height {
        for col in 0..width {
            let idx = (row * width + col) as usize;
            let val = 0.05 + col as f32 * (8.0 / 255.0);
            centre[idx] = val;
            nb[idx] = val - 0.5 / 255.0;
        }
    }
    let mut frames = Vec::with_capacity(3 * frame_elems);
    frames.extend_from_slice(&nb);
    frames.extend_from_slice(&centre);
    frames.extend_from_slice(&nb);

    let drift_conf = vec![0.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &frames,
        &zero_mv,
        &drift_conf,
        &[0, 2],
        "textured_edge_fb_drift",
    );
    for (idx, (&act, &exp)) in out.iter().zip(centre.iter()).enumerate() {
        assert_eq!(
            act.to_bits(),
            exp.to_bits(),
            "textured patch with FB drift must never rescue at pixel {idx}"
        );
    }
}

#[test]
fn same_class_5x5_mad_isolates_drift_high_and_none_classes() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let preset = StabilizeStrength::MEDIUM.preset();
    let sigma_est = 0.0;

    // Tile (0..16, 0..16) with smooth MV (0, 0), so each block (bx, by) covers pixels
    // [4*bx - 2 ..= 4*bx + 5] via 4-block min_conf:
    // - Block (1, 1) has conf == conf_floor (exact VALID_DRIFT boundary) -> pixels (2..=9, 2..=9) are VALID_DRIFT.
    // - Block (3, 0) has conf == -1.0 (VALID_NONE), disjoint from (1, 1) -> pixels (10..=15, 0..=5) are VALID_NONE.
    // - Remaining pixels in tile (0..16, 0..16) are VALID_HIGH (conf = 0.95).
    let base = 0.40_f32;
    let centre = vec![base; frame_elems];
    let mut conf = vec![0.95_f32; (geom.neighbours * geom.conf_stride) as usize];
    for nb_k in 0..geom.neighbours as usize {
        let conf_base = nb_k * geom.conf_stride as usize;
        conf[conf_base + (geom.blocks_x + 1) as usize] = preset.conf_floor;
        conf[conf_base + 3] = -1.0;
    }

    // Sub-case 1: Moderate +5.5c mismatch on VALID_DRIFT (0.45 * 5.5 = 2.475c < 1.5 * th_mad = 4.425c,
    // so center_diff alone cannot reject it; only undiluted 5x5 same-class MAD = 5.5c > 4.425c rejects it).
    let mut nb_moderate = vec![base - 0.4 / 255.0; frame_elems];
    for row in 2..=9 {
        for col in 2..=9 {
            nb_moderate[(row * width + col) as usize] = base + 5.5 / 255.0;
        }
    }

    for row in 0..=5 {
        for col in 10..=15 {
            nb_moderate[(row * width + col) as usize] = base + 80.0 / 255.0;
        }
    }
    let mut frames_moderate = Vec::with_capacity(3 * frame_elems);
    frames_moderate.extend_from_slice(&nb_moderate);
    frames_moderate.extend_from_slice(&centre);
    frames_moderate.extend_from_slice(&nb_moderate);

    let out_moderate = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &frames_moderate,
        &zero_mv,
        &conf,
        &[0, 2],
        "same_class_5x5_mad_moderate_drift",
    );

    // Border VALID_DRIFT pixel (9, 9) has 9 VALID_DRIFT + 16 VALID_HIGH pixels in its 5x5 window.
    // Diluted MAD would be 2.236c (< 4.425c), so bit-exact centre proves undiluted same-class MAD.
    let drift_border_px = (9 * width + 9) as usize;
    assert_eq!(
        out_moderate[drift_border_px].to_bits(),
        base.to_bits(),
        "border VALID_DRIFT pixel (9, 9) must reject +5.5c via undiluted same-class 5x5 MAD"
    );

    // Adjacent VALID_HIGH pixel (10, 10) has 4 VALID_DRIFT pixels in its 5x5 window and shares the tile
    // with both VALID_DRIFT and VALID_NONE; it must still blend cleanly at full R=1 natural blend.
    let high_border_px = (10 * width + 10) as usize;
    let expected_high = base + (2.0_f32 / 3.0_f32).min(preset.max_blend) * (-0.4 / 255.0);
    assert!(
        (out_moderate[high_border_px] - expected_high).abs() < 1e-5,
        "adjacent VALID_HIGH pixel (10, 10) must exclude VALID_DRIFT/VALID_NONE from 5x5 MAD: got {}, expected {expected_high}",
        out_moderate[high_border_px]
    );

    // Sub-case 2: Large +30c offset on the 64 VALID_DRIFT (conf == conf_floor) pixels inside the same
    // 16x16 tile would pull delta_mu past FADE_DEADZONE if included in valid_fade; VALID_HIGH pixel (10, 10)
    // must remain completely unaffected.
    let mut nb_large_drift = nb_moderate;
    for row in 2..=9 {
        for col in 2..=9 {
            nb_large_drift[(row * width + col) as usize] = base + 30.0 / 255.0;
        }
    }
    let mut frames_large_drift = Vec::with_capacity(3 * frame_elems);
    frames_large_drift.extend_from_slice(&nb_large_drift);
    frames_large_drift.extend_from_slice(&centre);
    frames_large_drift.extend_from_slice(&nb_large_drift);

    let out_large_drift = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &frames_large_drift,
        &zero_mv,
        &conf,
        &[0, 2],
        "same_class_fade_excludes_drift",
    );
    assert!(
        (out_large_drift[high_border_px] - expected_high).abs() < 1e-5,
        "large +30c VALID_DRIFT (conf == conf_floor) block must not poison VALID_HIGH fade delta_mu: got {}, expected {expected_high}",
        out_large_drift[high_border_px]
    );
}

#[test]
fn flat_rescue_rejects_large_mv_outlier_jump_on_luma_and_chroma() {
    let width = 64_u32;
    let height = 64_u32;
    let sigma_est = 2.0 / 255.0;
    let configs = [
        (
            StabilizeStrength::VERY_HIGH.preset(),
            StabilizeSmoothing::VERY_HIGH,
            "very_high",
        ),
        (
            StabilizeStrength::MEDIUM.preset(),
            StabilizeSmoothing::OFF,
            "medium",
        ),
    ];

    // Chroma (channels = 2): smooth gradient with 3x3 sigma_max ~ 0.286/255 <= FLAT_SIGMA_LO.
    let chroma_geom = make_fir_geom(width, height, 2, 2);
    let chroma_frame_elems = (width * height * 2) as usize;
    let mut chroma_centre = vec![0.0_f32; chroma_frame_elems];
    for row in 0..height {
        for col in 0..width {
            let base_idx = (row * width + col) as usize * 2;
            chroma_centre[base_idx] = 0.45 + col as f32 * (0.35 / 255.0);
            chroma_centre[base_idx + 1] = 0.55 - col as f32 * (0.35 / 255.0);
        }
    }

    let mut chroma_frames = Vec::with_capacity(5 * chroma_frame_elems);
    for _ in 0..5 {
        chroma_frames.extend_from_slice(&chroma_centre);
    }

    for (preset, smoothing, cfg_name) in configs {
        for (mv_x, mv_y) in [(12.0_f32, 0.0_f32), (-12.0_f32, -4.0_f32)] {
            let mut mv = vec![0.0_f32; (chroma_geom.neighbours * chroma_geom.mv_stride) as usize];
            let mut conf = vec![0.95_f32; (chroma_geom.neighbours * chroma_geom.conf_stride) as usize];
            for nb_k in 0..chroma_geom.neighbours as usize {
                let mv_base = nb_k * chroma_geom.mv_stride as usize;
                let conf_base = nb_k * chroma_geom.conf_stride as usize;
                for by in 6..8 {
                    for bx in 6..8 {
                        let block = (by * chroma_geom.blocks_x + bx) as usize;
                        mv[mv_base + block * 2] = mv_x;
                        mv[mv_base + block * 2 + 1] = mv_y;
                        conf[conf_base + block] = -0.98;
                    }
                }
            }

            let out = assert_fir_gpu_cpu_parity(
                &chroma_geom,
                preset,
                smoothing,
                sigma_est,
                2,
                &chroma_frames,
                &mv,
                &conf,
                &[0, 1, 3, 4],
                &format!("flat_rescue_reject_chroma_{cfg_name}_{mv_x}_{mv_y}"),
            );

            for row in 24..32 {
                for col in 24..32 {
                    let base_idx = (row * width + col) as usize * 2;
                    for lane in 0..2 {
                        assert_eq!(
                            out[base_idx + lane].to_bits(),
                            chroma_centre[base_idx + lane].to_bits(),
                            "chroma outlier ({col},{row}) lane {lane} must stay bit-exact centre for {cfg_name} mv=({mv_x},{mv_y})"
                        );
                    }
                }
            }
        }
    }

    // Luma (channels = 1): flat centre with +4/255 target rectangle at the warped destination.
    let luma_geom = make_fir_geom(width, height, 1, 2);
    let luma_frame_elems = (width * height) as usize;
    let base = 0.45_f32;
    let luma_centre = vec![base; luma_frame_elems];

    for (preset, smoothing, cfg_name) in configs {
        for (mv_x, mv_y) in [(20.0_f32, 4.0_f32), (4.0_f32, 0.0_f32)] {
            let mut luma_nb = vec![base; luma_frame_elems];
            let dst_x0 = (24 + mv_x as i32) as u32;
            let dst_y0 = (24 + mv_y as i32) as u32;
            for row in dst_y0..dst_y0 + 8 {
                for col in dst_x0..dst_x0 + 8 {
                    luma_nb[(row * width + col) as usize] = base + 4.0 / 255.0;
                }
            }

            let mut luma_frames = Vec::with_capacity(5 * luma_frame_elems);
            luma_frames.extend_from_slice(&luma_nb);
            luma_frames.extend_from_slice(&luma_nb);
            luma_frames.extend_from_slice(&luma_centre);
            luma_frames.extend_from_slice(&luma_nb);
            luma_frames.extend_from_slice(&luma_nb);

            let mut mv = vec![0.0_f32; (luma_geom.neighbours * luma_geom.mv_stride) as usize];
            let mut conf = vec![0.95_f32; (luma_geom.neighbours * luma_geom.conf_stride) as usize];
            for nb_k in 0..luma_geom.neighbours as usize {
                let mv_base = nb_k * luma_geom.mv_stride as usize;
                let conf_base = nb_k * luma_geom.conf_stride as usize;
                for by in 6..8 {
                    for bx in 6..8 {
                        let block = (by * luma_geom.blocks_x + bx) as usize;
                        mv[mv_base + block * 2] = mv_x;
                        mv[mv_base + block * 2 + 1] = mv_y;
                        conf[conf_base + block] = -0.98;
                    }
                }
            }

            let out = assert_fir_gpu_cpu_parity(
                &luma_geom,
                preset,
                smoothing,
                sigma_est,
                2,
                &luma_frames,
                &mv,
                &conf,
                &[0, 1, 3, 4],
                &format!("flat_rescue_reject_luma_{cfg_name}_{mv_x}_{mv_y}"),
            );

            for row in 24..32 {
                for col in 24..32 {
                    let idx = (row * width + col) as usize;
                    assert_eq!(
                        out[idx].to_bits(),
                        base.to_bits(),
                        "luma outlier ({col},{row}) must stay bit-exact centre for {cfg_name} mv=({mv_x},{mv_y})"
                    );
                }
            }
        }
    }
}

#[test]
fn flat_rescue_preserves_small_mv_drift_tapers_mid_mv_and_preserves_verified_large_motion() {
    let width = 64_u32;
    let height = 64_u32;
    let geom = make_fir_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let preset = StabilizeStrength::MEDIUM.preset();
    let sigma_est = 2.0 / 255.0;
    let base = 0.45_f32;
    let nb_val = base - 0.5 / 255.0;
    let probe = (32 * width + 32) as usize;
    let expected_full = base + preset.max_blend * (nb_val - base);

    let mut frames = Vec::with_capacity(5 * frame_elems);
    frames.extend(vec![nb_val; 2 * frame_elems]);
    frames.extend(vec![base; frame_elems]);
    frames.extend(vec![nb_val; 2 * frame_elems]);

    let make_uniform_mv = |mv_x: f32, mv_y: f32| {
        let mut mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
        let blocks = (geom.blocks_x * geom.blocks_y) as usize;
        for nb_k in 0..geom.neighbours as usize {
            let mv_base = nb_k * geom.mv_stride as usize;
            for block in 0..blocks {
                mv[mv_base + block * 2] = mv_x;
                mv[mv_base + block * 2 + 1] = mv_y;
            }
        }

        mv
    };

    let drift_conf = vec![-0.5_f32; (geom.neighbours * geom.conf_stride) as usize];
    for (mv_x, mv_y, label) in [
        (1.0_f32, 1.0_f32, "small_mv_1_1"),
        (2.0_f32, 0.0_f32, "small_mv_boundary_2_0"),
    ] {
        let mv = make_uniform_mv(mv_x, mv_y);
        let out = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            2,
            &frames,
            &mv,
            &drift_conf,
            &[0, 1, 3, 4],
            label,
        );
        assert!(
            (out[probe] - expected_full).abs() < 1e-5,
            "{label}: expected full blend {expected_full}, got {}",
            out[probe]
        );
    }

    // Mid-band taper at mv = (3.0, 0.0): flat_mv_w = 0.5 -> raw_w_sum = 2.0 -> blend = 2/3 < max_blend.
    let mid_mv = make_uniform_mv(3.0, 0.0);
    let out_mid = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &frames,
        &mid_mv,
        &drift_conf,
        &[0, 1, 3, 4],
        "mid_mv_taper_3_0",
    );
    let expected_mid = base + (2.0_f32 / 3.0_f32) * (nb_val - base);
    assert!(
        (out_mid[probe] - expected_mid).abs() < 1e-5,
        "mid-MV taper must match 2/3 blend {expected_mid}, got {}",
        out_mid[probe]
    );
    assert!(
        expected_full < out_mid[probe] && out_mid[probe] < base,
        "mid-MV output {} must lie strictly between full blend {expected_full} and base {base}",
        out_mid[probe]
    );

    // Verified large motion (conf = 0.85 > conf_full_weight) remains completely ungated.
    let high_conf = vec![0.85_f32; (geom.neighbours * geom.conf_stride) as usize];
    let large_mv = make_uniform_mv(16.0, 0.0);
    let out_large = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &frames,
        &large_mv,
        &high_conf,
        &[0, 1, 3, 4],
        "verified_large_motion_16_0",
    );
    assert!(
        (out_large[probe] - expected_full).abs() < 1e-5,
        "verified large motion must blend at full weight {expected_full}, got {}",
        out_large[probe]
    );
}

#[test]
fn rejected_large_mv_outlier_classified_valid_none_does_not_pollute_drift_mad() {
    let width = 64_u32;
    let height = 64_u32;
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let preset = StabilizeStrength::MEDIUM.preset();
    let sigma_est = 0.0;
    let base = 0.40_f32;
    let nb_bg = base - 0.5 / 255.0;

    let centre = vec![base; frame_elems];
    let mut nb = vec![nb_bg; frame_elems];
    for row in 40..48 {
        for col in 0..width {
            nb[(row * width + col) as usize] = base + 40.0 / 255.0;
        }
    }

    let mut frames = Vec::with_capacity(3 * frame_elems);
    frames.extend_from_slice(&nb);
    frames.extend_from_slice(&centre);
    frames.extend_from_slice(&nb);

    let mut mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let mut conf = vec![-0.5_f32; (geom.neighbours * geom.conf_stride) as usize];
    let outlier_blocks = [(3_u32, 4_u32), (6_u32, 4_u32)];
    for nb_k in 0..geom.neighbours as usize {
        let mv_base = nb_k * geom.mv_stride as usize;
        let conf_base = nb_k * geom.conf_stride as usize;
        for (bx, by) in outlier_blocks {
            let block = (by * geom.blocks_x + bx) as usize;
            mv[mv_base + block * 2] = 0.0;
            mv[mv_base + block * 2 + 1] = 24.0;
            conf[conf_base + block] = -0.98;
        }
    }

    let out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &frames,
        &mv,
        &conf,
        &[0, 2],
        "rejected_outlier_valid_none_mad_isolation",
    );

    for (bx, by) in outlier_blocks {
        for row in (by * 4)..((by + 1) * 4) {
            for col in (bx * 4)..((bx + 1) * 4) {
                let idx = (row * width + col) as usize;
                assert_eq!(
                    out[idx].to_bits(),
                    base.to_bits(),
                    "outlier block ({bx},{by}) pixel ({col},{row}) must stay bit-exact centre"
                );
            }
        }
    }

    let expected_probe = base + (2.0_f32 / 3.0_f32).min(preset.max_blend) * (-0.5 / 255.0);
    for (probe_x, probe_y, desc) in [
        (16_u32, 18_u32, "tile-seam halo probe (16, 18)"),
        (28_u32, 18_u32, "intra-tile probe (28, 18)"),
    ] {
        let probe_idx = (probe_y * width + probe_x) as usize;
        assert!(
            (out[probe_idx] - expected_probe).abs() < 1e-5,
            "{desc} must exclude rejected outlier from 5x5 VALID_DRIFT MAD: got {}, expected {expected_probe}",
            out[probe_idx]
        );
    }
}
