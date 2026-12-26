use super::reference::{assert_fir_gpu_cpu_parity, make_fir_geom};
use crate::nl4d::stabilise::{StabilizeSmoothing, StabilizeStrength};

#[test]
fn parallax_discontinuity_snaps_mv_without_smearing() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;

    // Left half static (0.20); right half sharp foreground (0.80) moving by +6 px in neighbours.
    // In neighbour, static left (0..16) matches 0.20 + 0.4c, disoccluded wake (16..22) holds 0.50,
    // and shifted foreground (22..32) matches 0.80 + 0.4c.
    let mut centre = vec![0.20_f32; frame_elems];
    let mut nb_matched_fg = vec![0.20_f32; frame_elems];
    let mut nb_mismatched_fg = vec![0.20_f32; frame_elems];
    for row in 0..height {
        for col in 16..width {
            centre[(row * width + col) as usize] = 0.80;
        }

        for col in 0..16 {
            nb_matched_fg[(row * width + col) as usize] = 0.20 + 0.4 / 255.0;
            nb_mismatched_fg[(row * width + col) as usize] = 0.20 + 0.4 / 255.0;
        }

        for col in 16..22 {
            nb_matched_fg[(row * width + col) as usize] = 0.50;
            nb_mismatched_fg[(row * width + col) as usize] = 0.50;
        }

        for col in 22..width {
            nb_matched_fg[(row * width + col) as usize] = 0.80 + 0.4 / 255.0;
            nb_mismatched_fg[(row * width + col) as usize] = 0.50;
        }
    }

    let mut subpixel_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let mid_bx = geom.blocks_x / 2;
    for nb_k in 0..geom.neighbours as usize {
        for by in 0..geom.blocks_y {
            for bx in mid_bx..geom.blocks_x {
                let idx = (by * geom.blocks_x + bx) as usize;
                subpixel_mv[nb_k * geom.mv_stride as usize + idx * 2] = 6.0;
            }
        }
    }
    let confidence = vec![0.95_f32; (geom.neighbours * geom.conf_stride) as usize];
    let preset = StabilizeStrength::HIGH.preset();
    let sigma_est = 1.0 / 255.0;

    // Matched moving foreground: MV-discontinuity snap skips the 0.50 wake so BOTH border pixels
    //    (col=15 static and col=16 moving) blend cleanly without smearing across the parallax edge.
    let mut matched_frames = Vec::with_capacity(3 * frame_elems);
    matched_frames.extend_from_slice(&nb_matched_fg);
    matched_frames.extend_from_slice(&centre);
    matched_frames.extend_from_slice(&nb_matched_fg);
    let matched_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &matched_frames,
        &subpixel_mv,
        &confidence,
        &[0, 2],
        "parallax_matched_snap",
    );
    let left_border = matched_out[(16 * width + 15) as usize];
    assert!(
        left_border > 0.20 && left_border < 0.20 + 0.4 / 255.0,
        "left parallax border (col=15) should blend cleanly under MV snap, got {left_border}"
    );
    let right_border = matched_out[(16 * width + 16) as usize];
    assert!(
        right_border > 0.80 && right_border < 0.80 + 0.4 / 255.0,
        "right parallax border (col=16) should snap to +6 and blend cleanly, got {right_border}"
    );

    // Mismatched foreground: col=16 stays bit-exact centre (0.80) with zero cross-boundary smear.
    let mut mismatched_frames = Vec::with_capacity(3 * frame_elems);
    mismatched_frames.extend_from_slice(&nb_mismatched_fg);
    mismatched_frames.extend_from_slice(&centre);
    mismatched_frames.extend_from_slice(&nb_mismatched_fg);
    let mismatched_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &mismatched_frames,
        &subpixel_mv,
        &confidence,
        &[0, 2],
        "parallax_mismatched_fg",
    );
    assert_eq!(
        mismatched_out[(16 * width + 16) as usize].to_bits(),
        0.80_f32.to_bits(),
        "right parallax border with mismatched foreground must have zero smearing"
    );
}

#[test]
fn one_px_moving_hair_specular_dot_and_step_edge_rejected() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];

    // 24/255 1-px moving specular dot -> bit-exact centre across all 10 levels at sigma=0 and 10/255.
    let dot_idx = (16 * width + 16) as usize;
    let mut dot24_centre = vec![0.35_f32; frame_elems];
    let mut dot24_nb = vec![0.35_f32; frame_elems];
    dot24_centre[dot_idx] = 0.35 + 24.0 / 255.0;
    dot24_nb[(16 * width + 18) as usize] = 0.35 + 24.0 / 255.0;
    let mut dot24_frames = Vec::with_capacity(3 * frame_elems);
    dot24_frames.extend_from_slice(&dot24_nb);
    dot24_frames.extend_from_slice(&dot24_centre);
    dot24_frames.extend_from_slice(&dot24_nb);

    for strength in StabilizeStrength::ALL {
        let preset = strength.preset();
        for sigma_est in [0.0_f32, 10.0 / 255.0] {
            let out = assert_fir_gpu_cpu_parity(
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                1,
                &dot24_frames,
                &zero_mv,
                &high_conf,
                &[0, 2],
                "specular_dot_24",
            );
            assert_eq!(
                out[dot_idx].to_bits(),
                dot24_centre[dot_idx].to_bits(),
                "24/255 1-px dot must be bit-exact centre for {strength:?} sigma={sigma_est}"
            );
        }
    }

    // 40/255 1-px moving hair strand -> bit-exact centre across all 10 levels at sigma=0 and 10/255.
    let mut hair40_centre = vec![0.35_f32; frame_elems];
    let mut hair40_nb = vec![0.35_f32; frame_elems];
    for row in 6..26 {
        hair40_centre[(row * width + 16) as usize] = 0.35 + 40.0 / 255.0;
        hair40_nb[(row * width + 18) as usize] = 0.35 + 40.0 / 255.0;
    }
    let mut hair40_frames = Vec::with_capacity(3 * frame_elems);
    hair40_frames.extend_from_slice(&hair40_nb);
    hair40_frames.extend_from_slice(&hair40_centre);
    hair40_frames.extend_from_slice(&hair40_nb);

    let strand_px = (16 * width + 16) as usize;
    for strength in StabilizeStrength::ALL {
        let preset = strength.preset();
        for sigma_est in [0.0_f32, 10.0 / 255.0] {
            let out = assert_fir_gpu_cpu_parity(
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                1,
                &hair40_frames,
                &zero_mv,
                &high_conf,
                &[0, 2],
                "hair_strand_40",
            );
            assert_eq!(
                out[strand_px].to_bits(),
                hair40_centre[strand_px].to_bits(),
                "40/255 1-px hair must be bit-exact centre for {strength:?} sigma={sigma_est}"
            );
        }
    }

    // 20/255 1-px moving specular dot -> bit-exact centre across 1..=8 at sigma=0 and 10/255,
    // and across 9..=10 at Blu-ray 1.9/255.
    let mut dot_centre = vec![0.35_f32; frame_elems];
    let mut dot_nb = vec![0.35_f32; frame_elems];
    dot_centre[dot_idx] = 0.35 + 20.0 / 255.0;
    dot_nb[(16 * width + 18) as usize] = 0.35 + 20.0 / 255.0;
    let mut dot_frames = Vec::with_capacity(3 * frame_elems);
    dot_frames.extend_from_slice(&dot_nb);
    dot_frames.extend_from_slice(&dot_centre);
    dot_frames.extend_from_slice(&dot_nb);

    for strength in &StabilizeStrength::ALL[..8] {
        let preset = strength.preset();
        for sigma_est in [0.0_f32, 10.0 / 255.0] {
            let out = assert_fir_gpu_cpu_parity(
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                1,
                &dot_frames,
                &zero_mv,
                &high_conf,
                &[0, 2],
                "specular_dot_20",
            );
            assert_eq!(
                out[dot_idx].to_bits(),
                dot_centre[dot_idx].to_bits(),
                "20/255 1-px dot must be bit-exact centre for {strength:?} sigma={sigma_est}"
            );
        }
    }

    for strength in &StabilizeStrength::ALL[8..] {
        let sigma_est = 1.9 / 255.0;
        let out = assert_fir_gpu_cpu_parity(
            &geom,
            strength.preset(),
            StabilizeSmoothing::OFF,
            sigma_est,
            1,
            &dot_frames,
            &zero_mv,
            &high_conf,
            &[0, 2],
            "specular_dot_20_high_levels",
        );
        assert_eq!(
            out[dot_idx].to_bits(),
            dot_centre[dot_idx].to_bits(),
            "20/255 1-px dot must be bit-exact centre for {strength:?} sigma={sigma_est}"
        );
    }

    // 15/255 1-px moving hair strand -> bit-exact centre across 1..=5 at max sigma,
    // level 6 (MEDIUM) at 2.9c, level 7 at 1.9c, and level 8 (HIGH) at 1.1c.
    let mut hair_centre = vec![0.35_f32; frame_elems];
    let mut hair_nb = vec![0.35_f32; frame_elems];
    for row in 6..26 {
        hair_centre[(row * width + 16) as usize] = 0.35 + 15.0 / 255.0;
        hair_nb[(row * width + 18) as usize] = 0.35 + 15.0 / 255.0;
    }
    let mut hair_frames = Vec::with_capacity(3 * frame_elems);
    hair_frames.extend_from_slice(&hair_nb);
    hair_frames.extend_from_slice(&hair_centre);
    hair_frames.extend_from_slice(&hair_nb);

    let hair_cases = [
        (StabilizeStrength::ALL[0], 10.0 / 255.0),
        (StabilizeStrength::ALL[1], 10.0 / 255.0),
        (StabilizeStrength::ALL[2], 10.0 / 255.0),
        (StabilizeStrength::ALL[3], 10.0 / 255.0),
        (StabilizeStrength::ALL[4], 10.0 / 255.0),
        (StabilizeStrength::MEDIUM, 2.9 / 255.0),
        (StabilizeStrength::ALL[6], 1.9 / 255.0),
        (StabilizeStrength::HIGH, 1.1 / 255.0),
    ];

    for (strength, sigma_est) in hair_cases {
        let out = assert_fir_gpu_cpu_parity(
            &geom,
            strength.preset(),
            StabilizeSmoothing::OFF,
            sigma_est,
            1,
            &hair_frames,
            &zero_mv,
            &high_conf,
            &[0, 2],
            "hair_strand",
        );
        assert_eq!(
            out[strand_px].to_bits(),
            hair_centre[strand_px].to_bits(),
            "15/255 1-px hair must be bit-exact centre for {strength:?} sigma={sigma_est}"
        );
    }

    // 10/255 1-px moving step edge -> bit-exact centre across 1..=3 at max sigma,
    // level 4 (LOW) at 2.5c, and level 5 at 1.1c.
    let mut edge_centre = vec![0.35_f32; frame_elems];
    let mut edge_nb = vec![0.35_f32; frame_elems];
    for row in 0..height {
        for col in 16..width {
            edge_centre[(row * width + col) as usize] = 0.35 + 10.0 / 255.0;
        }

        for col in 17..width {
            edge_nb[(row * width + col) as usize] = 0.35 + 10.0 / 255.0;
        }
    }
    let mut edge_frames = Vec::with_capacity(3 * frame_elems);
    edge_frames.extend_from_slice(&edge_nb);
    edge_frames.extend_from_slice(&edge_centre);
    edge_frames.extend_from_slice(&edge_nb);

    let edge_cases = [
        (StabilizeStrength::ALL[0], 10.0 / 255.0),
        (StabilizeStrength::ALL[1], 10.0 / 255.0),
        (StabilizeStrength::ALL[2], 10.0 / 255.0),
        (StabilizeStrength::LOW, 2.5 / 255.0),
        (StabilizeStrength::ALL[4], 1.1 / 255.0),
    ];

    for (strength, sigma_est) in edge_cases {
        let out = assert_fir_gpu_cpu_parity(
            &geom,
            strength.preset(),
            StabilizeSmoothing::OFF,
            sigma_est,
            1,
            &edge_frames,
            &zero_mv,
            &high_conf,
            &[0, 2],
            "step_edge",
        );
        let edge_px = (16 * width + 16) as usize;
        assert_eq!(
            out[edge_px].to_bits(),
            edge_centre[edge_px].to_bits(),
            "10/255 1-px moving step edge must be bit-exact centre for {strength:?} sigma={sigma_est}"
        );
    }
}

#[test]
fn hard_cut_and_hard_occlusion_zero_bleed() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];

    // Slots 0,1 = cut scene (0.90); slot 2 = centre (0.10); slots 3,4 = same scene (0.10 + 0.6/255).
    let mut frames = Vec::with_capacity(5 * frame_elems);
    frames.extend(vec![0.90_f32; 2 * frame_elems]);
    frames.extend(vec![0.10_f32; frame_elems]);
    frames.extend(vec![0.10_f32 + 0.6 / 255.0; 2 * frame_elems]);

    let mut partial_cut_conf = vec![0.9_f32; (geom.neighbours * geom.conf_stride) as usize];
    for nb_k in 0..2_usize {
        let start = nb_k * geom.conf_stride as usize;
        partial_cut_conf[start..start + geom.conf_stride as usize].fill(-1.0);
    }
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 2.0 / 255.0;

    let out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &frames,
        &zero_mv,
        &partial_cut_conf,
        &[0, 1, 3, 4],
        "partial_hard_cut",
    );
    let expected_same_scene_val = 0.10_f32 + (2.0 / 3.0) * (0.6 / 255.0);
    assert!(
        (out[0] - expected_same_scene_val).abs() < 1e-5,
        "cut lags must contribute zero bleed while +1/+2 blend cleanly: got {}, expected {expected_same_scene_val}",
        out[0]
    );

    // All 4 lags carrying conf == -1.0 -> bit-exact centre.
    let all_cut_conf = vec![-1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let all_cut_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &frames,
        &zero_mv,
        &all_cut_conf,
        &[0, 1, 3, 4],
        "all_hard_cut",
    );
    for (idx, &val) in all_cut_out.iter().enumerate() {
        assert_eq!(
            val.to_bits(),
            0.10_f32.to_bits(),
            "all-cut output must be bit-exact centre at pixel {idx}"
        );
    }
}

#[test]
fn nan_confidence_and_oob_warp_zero_weight() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 2.0 / 255.0;

    let mut frames = Vec::with_capacity(3 * frame_elems);
    frames.extend(vec![0.40_f32 + 0.5 / 255.0; frame_elems]);
    frames.extend(vec![0.40_f32; frame_elems]);
    frames.extend(vec![0.40_f32 + 0.5 / 255.0; frame_elems]);

    // NaN confidence under smooth MV (span <= 0.5) and snapped MV (span > 0.5).
    let smooth_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let mut snapped_mv = smooth_mv.clone();
    for nb_k in 0..geom.neighbours as usize {
        for by in 0..geom.blocks_y {
            for bx in (geom.blocks_x / 2)..geom.blocks_x {
                let idx = (by * geom.blocks_x + bx) as usize;
                snapped_mv[nb_k * geom.mv_stride as usize + idx * 2] = 2.0;
            }
        }
    }
    let nan_conf = vec![f32::NAN; (geom.neighbours * geom.conf_stride) as usize];

    for (label, mv) in [("nan_smooth", &smooth_mv), ("nan_snapped", &snapped_mv)] {
        let out = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            1,
            &frames,
            mv,
            &nan_conf,
            &[0, 2],
            label,
        );
        assert!(
            out.iter().all(|val| val.is_finite()),
            "{label} must produce finite output"
        );
        assert!(
            out.iter().all(|&val| val.to_bits() == 0.40_f32.to_bits()),
            "{label} must give exact 0.0 weight"
        );
    }

    // OOB warps (sx < -0.5 and sx > width - 0.5) -> zero weight even with conf = 1.0.
    let mut oob_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    for block_idx in 0..blocks {
        oob_mv[block_idx * 2] = -64.0;
        oob_mv[geom.mv_stride as usize + block_idx * 2] = 64.0;
    }
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let oob_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &frames,
        &oob_mv,
        &high_conf,
        &[0, 2],
        "oob_warp",
    );
    assert!(
        oob_out.iter().all(|&val| val.to_bits() == 0.40_f32.to_bits()),
        "OOB warps must have exact 0.0 weight everywhere"
    );
}

#[test]
fn coarse_5x5_grain_averaging_and_no_variance_clamp_pinch() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;

    // 4x4 coarse grain blobs (±1.2/255) on a flat base; centre slot 2 has +1.2c in blob (12..16, 12..16)
    // while neighbours alternate -1.2c, so 5-frame mean is strictly below centre with no 3x3 clamp pinch.
    let base = 0.50_f32;
    let amp = 1.2 / 255.0;
    let mut frames = vec![base; 5 * frame_elems];
    let slot_signs = [-1.0_f32, -1.0, 1.0, -1.0, -1.0];
    for (slot, &sign) in slot_signs.iter().enumerate() {
        let start = slot * frame_elems;
        for row in 0..height {
            for col in 0..width {
                let blob_sign = if ((row / 4) + (col / 4)) % 2 == 0 {
                    sign
                } else {
                    -sign
                };
                frames[start + (row * width + col) as usize] = base + blob_sign * amp;
            }
        }
    }

    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 2.0 / 255.0;

    let out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &frames,
        &zero_mv,
        &high_conf,
        &[0, 1, 3, 4],
        "coarse_5x5_grain",
    );

    // Inside a 4x4 blob (px=14, py=14), a 3x3 variance clamp around centre (+1.2c, sigma=0) would
    // pinch; FIR without variance clamp moves cleanly all the way to the 5-frame MVUE (80% toward -1.2c).
    let blob_center = (14 * width + 14) as usize;
    let centre_val = frames[2 * frame_elems + blob_center];
    let expected_mvue = centre_val + 0.80 * ((base - amp) - centre_val);
    assert!(
        (out[blob_center] - expected_mvue).abs() < 1e-4,
        "coarse 4x4 blob interior should reach clean 5-frame mean without variance-clamp pinch: got {}, expected {expected_mvue}",
        out[blob_center]
    );
}

#[test]
fn detail_cap_invariant_across_radius_r1_to_r8_and_half_pixel_pan() {
    let width = 32_u32;
    let height = 32_u32;
    let frame_elems = (width * height) as usize;
    let center_px = (16 * width + 16) as usize;

    // Horizontal stripe texture (sigma_max >= 9.5/255) constant along x, all neighbours at f_frac = 0.5.
    for (strength, expected_cap) in [
        (StabilizeStrength::MEDIUM, 0.48_f32),
        (StabilizeStrength::HIGH, 0.64_f32),
        (StabilizeStrength::VERY_HIGH, 0.76_f32),
    ] {
        let preset = strength.preset();
        let sigma_est = 2.0 / 255.0;
        for radius in [2_u32, 8_u32] {
            let geom = make_fir_geom(width, height, 1, radius);
            let ring_frames = geom.ring_frames as usize;
            let centre_slot = radius;
            let mut frames = vec![0.0_f32; ring_frames * frame_elems];
            for slot in 0..ring_frames {
                let offset = if slot as u32 == centre_slot {
                    0.0
                } else {
                    -0.5 / 255.0
                };

                for row in 0..height {
                    let stripe = if row % 2 == 0 { 0.40 } else { 0.60 };
                    for col in 0..width {
                        frames[slot * frame_elems + (row * width + col) as usize] = stripe + offset;
                    }
                }
            }

            let mut frac_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
            let blocks = (geom.blocks_x * geom.blocks_y) as usize;
            for nb_k in 0..geom.neighbours as usize {
                for block_idx in 0..blocks {
                    frac_mv[nb_k * geom.mv_stride as usize + block_idx * 2] = 0.5;
                }
            }
            let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
            let slots: Vec<u32> = (0..geom.ring_frames).filter(|&s| s != centre_slot).collect();

            let out = assert_fir_gpu_cpu_parity(
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                centre_slot,
                &frames,
                &frac_mv,
                &high_conf,
                &slots,
                "detail_cap_r_invariance",
            );
            let centre_val = frames[centre_slot as usize * frame_elems + center_px];
            let blend = (out[center_px] - centre_val) / (-0.5 / 255.0);
            assert!(
                blend <= expected_cap + 1e-4,
                "{strength:?} R={radius} achieved blend {blend} exceeded detail_cap {expected_cap}"
            );
        }
    }

    // Half-pixel pan (R=2): lags ±1 at f_frac=0.5 (offset -0.4c), lags ±2 at f_frac=0.0 (offset +0.4c).
    // Exact integer lags ±2 keep w_detail=1.0 and must dominate nb_mean (> centre).
    let geom = make_fir_geom(width, height, 1, 2);
    let mut frames = vec![0.0_f32; 5 * frame_elems];
    let slot_offsets = [0.4 / 255.0, -0.4 / 255.0, 0.0, -0.4 / 255.0, 0.4 / 255.0];
    for (slot, &offset) in slot_offsets.iter().enumerate() {
        for row in 0..height {
            let stripe = if row % 2 == 0 { 0.40 } else { 0.60 };
            for col in 0..width {
                frames[slot * frame_elems + (row * width + col) as usize] = stripe + offset;
            }
        }
    }
    let mut pan_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let lag_mvs = [-1.0_f32, -0.5, 0.5, 1.0];
    for (nb_k, &mv_x) in lag_mvs.iter().enumerate() {
        for block_idx in 0..blocks {
            pan_mv[nb_k * geom.mv_stride as usize + block_idx * 2] = mv_x;
        }
    }
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let sigma_est = 2.0 / 255.0;
    let centre_val = frames[2 * frame_elems + center_px];

    for (strength, min_shift_codes) in [
        (StabilizeStrength::MEDIUM, 0.05_f32),
        (StabilizeStrength::HIGH, 0.03_f32),
    ] {
        let pan_out = assert_fir_gpu_cpu_parity(
            &geom,
            strength.preset(),
            StabilizeSmoothing::OFF,
            sigma_est,
            2,
            &frames,
            &pan_mv,
            &high_conf,
            &[0, 1, 3, 4],
            "half_pixel_pan",
        );
        assert!(
            pan_out[center_px] > centre_val + min_shift_codes / 255.0,
            "{strength:?}: integer lags ±2 (w_detail=1.0) must dominate nb_mean over fractional lags ±1: out={}, centre={centre_val}",
            pan_out[center_px]
        );
    }
}

#[test]
fn c0_fade_compensation_symmetric_zero_lag_and_flash_rejection() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 1, 2);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let preset = StabilizeStrength::HIGH.preset();
    let sigma_est = 2.0 / 255.0;

    // Symmetric 2.5/255 per-frame linear fade: ±1 = ∓2.5c, ±2 = ∓5.0c -> residual lag < 1e-4,
    // and adding symmetric grain noise confirms stabilisation remains active (total_blend > 0.4).
    let base = 0.45_f32;
    let step = 2.5 / 255.0;
    let mut fade_frames = Vec::with_capacity(5 * frame_elems);
    for lag in [-2_i32, -1, 0, 1, 2] {
        fade_frames.extend(vec![base + lag as f32 * step; frame_elems]);
    }
    let sym_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &fade_frames,
        &zero_mv,
        &high_conf,
        &[0, 1, 3, 4],
        "symmetric_linear_fade",
    );
    assert!(
        (sym_out[0] - base).abs() < 1e-4,
        "symmetric linear fade must cancel residual lag to ~0, got {}",
        (sym_out[0] - base).abs()
    );

    // Verify active blending during the fade by perturbing a single pixel in centre by +0.5/255.
    let probe_px = (16 * width + 16) as usize;
    let mut probe_frames = fade_frames.clone();
    probe_frames[2 * frame_elems + probe_px] = base + 0.5 / 255.0;
    let probe_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &probe_frames,
        &zero_mv,
        &high_conf,
        &[0, 1, 3, 4],
        "symmetric_fade_active_blend",
    );
    let achieved_blend = ((base + 0.5 / 255.0) - probe_out[probe_px]) / (0.5 / 255.0);
    assert!(
        achieved_blend > 0.4,
        "blending must stay active during 2.5c/frame fade, got total_blend={achieved_blend}"
    );

    // Asymmetric single-sided fade (lags +1, +2 only) stays bounded <= max_blend * 1.75 / 255.0.
    let asym_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &fade_frames,
        &zero_mv,
        &high_conf,
        &[u32::MAX, u32::MAX, 3, 4],
        "asymmetric_fade",
    );
    let asym_lag = (asym_out[0] - base).abs();
    let max_asym_lag = preset.max_blend * (1.75 / 255.0) + 1e-4;
    assert!(
        asym_lag <= max_asym_lag,
        "asymmetric fade lag {asym_lag} exceeded bound {max_asym_lag}"
    );

    // 1.5/255 (<= FADE_DEADZONE) tile grain swimming -> fade_shift == 0.0 (exact zero-shift pull).
    let mut swim_frames = Vec::with_capacity(5 * frame_elems);
    swim_frames.extend(vec![base - 1.5 / 255.0; 2 * frame_elems]);
    swim_frames.extend(vec![base; frame_elems]);
    swim_frames.extend(vec![base - 1.5 / 255.0; 2 * frame_elems]);
    let swim_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &swim_frames,
        &zero_mv,
        &high_conf,
        &[0, 1, 3, 4],
        "deadzone_swim",
    );
    let expected_blend = (4.0_f32 / 5.0_f32).min(preset.max_blend);
    let expected_swim = base - expected_blend * (1.5 / 255.0);
    assert!(
        (swim_out[0] - expected_swim).abs() < 1e-5,
        "1.5c swimming below FADE_DEADZONE should have fade_shift=0: got {}, expected {expected_swim}",
        swim_out[0]
    );

    // >= 9.0/255 exposure flash -> exact w_fade == 0.0 (bit-exact centre).
    let mut flash_frames = Vec::with_capacity(5 * frame_elems);
    flash_frames.extend(vec![base + 10.0 / 255.0; 2 * frame_elems]);
    flash_frames.extend(vec![base; frame_elems]);
    flash_frames.extend(vec![base + 10.0 / 255.0; 2 * frame_elems]);
    let flash_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &flash_frames,
        &zero_mv,
        &high_conf,
        &[0, 1, 3, 4],
        "exposure_flash",
    );
    assert!(
        flash_out.iter().all(|&val| val.to_bits() == base.to_bits()),
        "exposure flash >= 9/255 must produce exact w_fade == 0.0 (bit-exact centre)"
    );
}

#[test]
fn chroma_two_channel_couples_d_eff_w_fade_and_sigma_max_across_lanes() {
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_fir_geom(width, height, 2, 1);
    let frame_elems = (width * height * 2) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let preset = StabilizeStrength::HIGH.preset();
    let sigma_est = 2.0 / 255.0;
    let target_px = (16 * width + 16) as usize;

    // (a) Lane 0 (Cb) flat & matching (-0.5c in nb); Lane 1 (Cr) has a 20/255 1-px moving dot -> Cb gated to 0.
    let mut centre = vec![0.50_f32; frame_elems];
    let mut nb = vec![0.50_f32; frame_elems];
    for idx in 0..(width * height) as usize {
        nb[idx * 2] = 0.50 - 0.5 / 255.0;
    }
    centre[target_px * 2 + 1] = 0.50 + 20.0 / 255.0;
    nb[(16 * width + 18) as usize * 2 + 1] = 0.50 + 20.0 / 255.0;
    let mut dot_frames = Vec::with_capacity(3 * frame_elems);
    dot_frames.extend_from_slice(&nb);
    dot_frames.extend_from_slice(&centre);
    dot_frames.extend_from_slice(&nb);

    let dot_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &dot_frames,
        &zero_mv,
        &high_conf,
        &[0, 2],
        "chroma_cross_lane_d_eff",
    );
    assert_eq!(
        dot_out[target_px * 2].to_bits(),
        0.50_f32.to_bits(),
        "lane 1 20c moving dot must couple d_eff and gate lane 0 to bit-exact centre"
    );

    // (b) Lane 0 (Cb) flat & matching (-0.5c in nb); Lane 1 (Cr) has a 10/255 tile flash -> Cb gated to 0.
    let flash_centre = vec![0.50_f32; frame_elems];
    let mut flash_nb = vec![0.50_f32; frame_elems];
    for idx in 0..(width * height) as usize {
        flash_nb[idx * 2] = 0.50 - 0.5 / 255.0;
        flash_nb[idx * 2 + 1] = 0.50 + 10.0 / 255.0;
    }
    let mut flash_frames = Vec::with_capacity(3 * frame_elems);
    flash_frames.extend_from_slice(&flash_nb);
    flash_frames.extend_from_slice(&flash_centre);
    flash_frames.extend_from_slice(&flash_nb);

    let flash_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &flash_frames,
        &zero_mv,
        &high_conf,
        &[0, 2],
        "chroma_cross_lane_w_fade",
    );
    assert_eq!(
        flash_out[target_px * 2].to_bits(),
        0.50_f32.to_bits(),
        "lane 1 10c flash must couple w_fade and gate lane 0 to bit-exact centre"
    );

    // (c) Lane 0 (Cb) flat & matching (-0.5c in nb); Lane 1 (Cr) has high-contrast stripe texture (sigma >= 9.5c)
    // under FB drift (conf = 0.0 <= conf_floor) -> sigma_max disables flat_w rescue for BOTH lanes!
    let mut tex_centre = vec![0.50_f32; frame_elems];
    let mut tex_nb = vec![0.50_f32; frame_elems];
    for row in 0..height {
        let cr_stripe = if row % 2 == 0 { 0.40 } else { 0.60 };
        for col in 0..width {
            let idx = (row * width + col) as usize;
            tex_centre[idx * 2 + 1] = cr_stripe;
            tex_nb[idx * 2] = 0.50 - 0.5 / 255.0;
            tex_nb[idx * 2 + 1] = cr_stripe;
        }
    }
    let mut tex_frames = Vec::with_capacity(3 * frame_elems);
    tex_frames.extend_from_slice(&tex_nb);
    tex_frames.extend_from_slice(&tex_centre);
    tex_frames.extend_from_slice(&tex_nb);
    let drift_conf = vec![0.0_f32; (geom.neighbours * geom.conf_stride) as usize];

    let tex_out = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &tex_frames,
        &zero_mv,
        &drift_conf,
        &[0, 2],
        "chroma_cross_lane_sigma_max",
    );
    assert_eq!(
        tex_out[target_px * 2].to_bits(),
        0.50_f32.to_bits(),
        "lane 1 fine texture must couple sigma_max and disable flat_w rescue for lane 0 under FB drift"
    );
}
