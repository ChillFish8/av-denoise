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
