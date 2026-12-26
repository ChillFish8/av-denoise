use super::reference::{assert_fir_gpu_cpu_parity, cpu_stabilise_fir, make_fir_geom, run_fir_gpu};
use crate::nl4d::stabilise::{StabilizeSmoothing, StabilizeStrength};
use crate::testing::test_gpu_client;

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Builds a `32x32` textured ring with horizontal high-contrast stripes (`sigma_3x3 > 9.5/255`)
/// and balanced `±delta` tile halves so tile-wide `delta_mu == 0.0` (`fade_shift == 0.0`).
fn build_balanced_moving_texture_ring(
    width: u32,
    height: u32,
    radius: u32,
    delta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let frame_elems = (width * height) as usize;
    let ring_frames = (2 * radius + 1) as usize;
    let centre_slot = radius as usize;

    let mut centre = vec![0.0_f32; frame_elems];
    let mut nb = vec![0.0_f32; frame_elems];
    for row in 0..height {
        let stripe = if (row & 1) == 0 { 0.35_f32 } else { 0.65_f32 };
        let sign = if (row % 16) < 8 { 1.0_f32 } else { -1.0_f32 };
        for col in 0..width {
            let idx = (row * width + col) as usize;
            centre[idx] = stripe;
            nb[idx] = (stripe + sign * delta).clamp(0.0, 1.0);
        }
    }

    let mut frames = Vec::with_capacity(ring_frames * frame_elems);
    for slot in 0..ring_frames {
        if slot == centre_slot {
            frames.extend_from_slice(&centre);
        } else {
            frames.extend_from_slice(&nb);
        }
    }

    (frames, centre)
}

#[test]
fn smoothing_off_is_bit_exact_with_baseline_across_all_strengths() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let radius = 2_u32;
    let geom = make_fir_geom(width, height, 1, radius);
    let delta = 3.0 / 255.0;
    let (frames, centre) = build_balanced_moving_texture_ring(width, height, radius, delta);

    let mut subpixel_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    for nb_k in 0..geom.neighbours as usize {
        let base = nb_k * geom.mv_stride as usize;
        for block in 0..(geom.blocks_x * geom.blocks_y) as usize {
            subpixel_mv[base + block * 2] = 0.4;
        }
    }

    let confidence = vec![0.45_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 1, 3, 4];
    let sigma_est = 1.12 / 255.0;
    let probe = (4 * width + 8) as usize;

    for strength in StabilizeStrength::ALL {
        let preset = strength.preset();
        let cpu_off = cpu_stabilise_fir(
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            radius,
            &frames,
            &subpixel_mv,
            &confidence,
            &slots,
        );
        let gpu_first = run_fir_gpu(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            radius,
            &frames,
            &subpixel_mv,
            &confidence,
            &slots,
        );
        let gpu_second = run_fir_gpu(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            radius,
            &frames,
            &subpixel_mv,
            &confidence,
            &slots,
        );

        let max_diff = cpu_off
            .iter()
            .zip(gpu_first.iter())
            .map(|(exp, act)| (exp - act).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "{strength:?} OFF GPU/CPU parity failed: max_diff={max_diff}"
        );

        assert_eq!(
            gpu_first.iter().map(|val| val.to_bits()).collect::<Vec<_>>(),
            gpu_second.iter().map(|val| val.to_bits()).collect::<Vec<_>>(),
            "{strength:?} OFF GPU output must be bit-identical across dispatches"
        );

        // Independent hardcoded pre-PR baseline (W_PIXEL_HI_RATIO = 1.5, CONF_FULL_WEIGHT = 0.78).
        let th = preset.resolve_th_mad(sigma_est).max(f32::MIN_POSITIVE);
        let w_pixel = 1.0 - smoothstep(0.5 * th, 1.5 * th, delta);
        let w_conf = if 0.45_f32 > preset.conf_floor {
            ((0.45_f32 - preset.conf_floor) / (0.78_f32 - preset.conf_floor).max(0.05)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w_detail = preset.detail_min_weight;
        let w_no_detail = w_conf * w_pixel;
        let raw_w = w_no_detail * w_detail;
        let baseline_probe = if raw_w > 0.0 {
            let mut acc = 0.0_f32;
            let mut raw_sum = 0.0_f32;
            let mut no_detail_sum = 0.0_f32;
            let nb_val = (centre[probe] + delta).clamp(0.0, 1.0);
            for _ in 0..4 {
                no_detail_sum += w_no_detail;
                raw_sum += raw_w;
                acc = raw_w.mul_add(nb_val, acc);
            }

            let eff_max = preset.max_blend * (raw_sum / no_detail_sum);
            let natural = raw_sum / (1.0 + raw_sum);
            let total_blend = natural.min(eff_max);
            let nb_mean = acc / raw_sum;
            total_blend.mul_add(nb_mean - centre[probe], centre[probe])
        } else {
            centre[probe]
        };

        assert_eq!(
            cpu_off[probe].to_bits(),
            baseline_probe.to_bits(),
            "{strength:?} OFF CPU must match hardcoded 1.5/0.78 baseline bit-identically: got {}, want {baseline_probe}",
            cpu_off[probe]
        );
    }
}

#[test]
fn smoothing_lifts_moving_texture_monotonically_and_reaches_full_detail_weight() {
    let width = 32_u32;
    let height = 32_u32;
    let radius = 2_u32;
    let geom = make_fir_geom(width, height, 1, radius);
    let mut subpixel_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    for nb_k in 0..geom.neighbours as usize {
        let base = nb_k * geom.mv_stride as usize;
        for block in 0..(geom.blocks_x * geom.blocks_y) as usize {
            subpixel_mv[base + block * 2] = 0.5;
        }
    }

    let slots = [0_u32, 1, 3, 4];
    let sigma_est = 1.12 / 255.0;
    let probe = (4 * width + 8) as usize;
    let levels = [0_u8, 2, 5, 8, 10];

    // Moderate delta=3.0/255 inside LOW..=VERY_HIGH w_pixel band at conf=0.45.
    let delta_low = 3.0 / 255.0;
    let (frames_low, centre_low) = build_balanced_moving_texture_ring(width, height, radius, delta_low);
    let conf_mid = vec![0.45_f32; (geom.neighbours * geom.conf_stride) as usize];

    for strength in [
        StabilizeStrength::LOW,
        StabilizeStrength::MEDIUM,
        StabilizeStrength::HIGH,
        StabilizeStrength::VERY_HIGH,
    ] {
        let preset = strength.preset();
        let mut prev_shift = -1.0_f32;
        for level in levels {
            let smoothing = StabilizeSmoothing::new(level).expect("valid smoothing");
            let out = assert_fir_gpu_cpu_parity(
                &geom,
                preset,
                smoothing,
                sigma_est,
                radius,
                &frames_low,
                &subpixel_mv,
                &conf_mid,
                &slots,
                "moving_texture_monotonic_3c",
            );
            let shift = out[probe] - centre_low[probe];
            assert!(
                shift > prev_shift,
                "{strength:?} delta=3.0c shift not strictly increasing at s={level}: {shift} <= {prev_shift}"
            );
            prev_shift = shift;
        }
    }

    // Spec worked-example delta=4.95/255 across MEDIUM, HIGH, VERY_HIGH at conf=0.45.
    let delta_spec = 4.95 / 255.0;
    let (frames_spec, centre_spec) = build_balanced_moving_texture_ring(width, height, radius, delta_spec);

    for strength in [
        StabilizeStrength::MEDIUM,
        StabilizeStrength::HIGH,
        StabilizeStrength::VERY_HIGH,
    ] {
        let preset = strength.preset();
        let mut prev_shift = -1.0_f32;
        for level in levels {
            let smoothing = StabilizeSmoothing::new(level).expect("valid smoothing");
            let out = assert_fir_gpu_cpu_parity(
                &geom,
                preset,
                smoothing,
                sigma_est,
                radius,
                &frames_spec,
                &subpixel_mv,
                &conf_mid,
                &slots,
                "moving_texture_monotonic_4_95c",
            );
            let shift = out[probe] - centre_spec[probe];
            assert!(
                shift > prev_shift,
                "{strength:?} delta=4.95c shift not strictly increasing at s={level}: {shift} <= {prev_shift}"
            );
            prev_shift = shift;
        }
    }

    // Balanced small offset (< w_pixel_lo = 1.22/255) and conf=0.95: smoothing=10 reaches w_detail == 1.0.
    let delta_small = 1.0 / 255.0;
    let (frames_small, centre_small) = build_balanced_moving_texture_ring(width, height, radius, delta_small);
    let conf_high = vec![0.95_f32; (geom.neighbours * geom.conf_stride) as usize];
    let smoothing_max = StabilizeSmoothing::new(10).expect("level 10");

    for strength in [
        StabilizeStrength::LOW,
        StabilizeStrength::MEDIUM,
        StabilizeStrength::HIGH,
        StabilizeStrength::VERY_HIGH,
    ] {
        let preset = strength.preset();
        let out_off = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            radius,
            &frames_small,
            &subpixel_mv,
            &conf_high,
            &slots,
            "full_detail_weight_off",
        );
        let out_max = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            smoothing_max,
            sigma_est,
            radius,
            &frames_small,
            &subpixel_mv,
            &conf_high,
            &slots,
            "full_detail_weight_s10",
        );

        let blend_off = (out_off[probe] - centre_small[probe]) / delta_small;
        let blend_max = (out_max[probe] - centre_small[probe]) / delta_small;
        let expected_max = 0.80_f32.min(preset.max_blend);
        let detail_cap_off = preset.max_blend * preset.detail_min_weight;

        assert!(
            (blend_max - expected_max).abs() < 1e-4,
            "{strength:?} s=10 must reach full w_detail=1.0 blend {expected_max}: got {blend_max}"
        );
        assert!(
            blend_max > detail_cap_off + 1e-3 && blend_max > blend_off + 1e-3,
            "{strength:?} s=10 blend ({blend_max}) must strictly exceed OFF detail_cap ({detail_cap_off}) and OFF blend ({blend_off})"
        );
    }
}

#[test]
fn max_smoothing_preserves_zero_ghosting_on_hair_edges_cuts_drift_and_chroma() {
    let width = 32_u32;
    let height = 32_u32;
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let smoothing = StabilizeSmoothing::new(10).expect("level 10");
    let geom = make_fir_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];

    // 40/255 1-px moving hair strand and worst-case single-sided 16x16 step edge at sigma 0 and 10/255.
    for sigma_est in [0.0_f32, 10.0 / 255.0] {
        let base = 0.40_f32;
        let mut centre_hair = vec![base; frame_elems];
        let nb_hair = vec![base; frame_elems];
        for row in 0..height {
            centre_hair[(row * width + 8) as usize] = base + 40.0 / 255.0;
        }

        let mut frames_hair = Vec::with_capacity(3 * frame_elems);
        frames_hair.extend_from_slice(&nb_hair);
        frames_hair.extend_from_slice(&centre_hair);
        frames_hair.extend_from_slice(&nb_hair);

        let out_hair = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            smoothing,
            sigma_est,
            1,
            &frames_hair,
            &zero_mv,
            &high_conf,
            &[0, 2],
            "max_smoothing_40c_hair",
        );
        let hair_px = (8 * width + 8) as usize;
        assert_eq!(
            out_hair[hair_px].to_bits(),
            centre_hair[hair_px].to_bits(),
            "sigma={sigma_est} 40/255 1-px hair must be bit-exact centre"
        );

        // Single-sided 16x16 step edge: one column inside tile (0..16, 0..16) shifted by +40/255.
        let mut centre_edge = vec![base; frame_elems];
        let nb_edge = vec![base; frame_elems];
        for row in 0..16 {
            centre_edge[(row * width + 15) as usize] = base + 40.0 / 255.0;
        }

        let mut frames_edge = Vec::with_capacity(3 * frame_elems);
        frames_edge.extend_from_slice(&nb_edge);
        frames_edge.extend_from_slice(&centre_edge);
        frames_edge.extend_from_slice(&nb_edge);

        let out_edge = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            smoothing,
            sigma_est,
            1,
            &frames_edge,
            &zero_mv,
            &high_conf,
            &[0, 2],
            "max_smoothing_40c_step_edge",
        );
        let edge_px = (8 * width + 15) as usize;
        assert_eq!(
            out_edge[edge_px].to_bits(),
            centre_edge[edge_px].to_bits(),
            "sigma={sigma_est} 40/255 single-sided step edge must be bit-exact centre"
        );
    }

    // Blu-ray sigma=1.12/255: 32/255 single-sided step edge and 30/255 in-tile 1-px hair strand.
    let bluray_sigma = 1.12 / 255.0;
    let base = 0.40_f32;
    let mut centre_edge_32 = vec![base; frame_elems];
    let nb_flat = vec![base; frame_elems];
    for row in 0..16 {
        centre_edge_32[(row * width + 15) as usize] = base + 32.0 / 255.0;
    }

    let mut frames_edge_32 = Vec::with_capacity(3 * frame_elems);
    frames_edge_32.extend_from_slice(&nb_flat);
    frames_edge_32.extend_from_slice(&centre_edge_32);
    frames_edge_32.extend_from_slice(&nb_flat);

    let out_edge_32 = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        smoothing,
        bluray_sigma,
        1,
        &frames_edge_32,
        &zero_mv,
        &high_conf,
        &[0, 2],
        "max_smoothing_bluray_32c_edge",
    );
    let edge_32_px = (8 * width + 15) as usize;
    assert_eq!(
        out_edge_32[edge_32_px].to_bits(),
        centre_edge_32[edge_32_px].to_bits(),
        "Blu-ray 32/255 single-sided step edge must be bit-exact centre"
    );

    let mut centre_hair_30 = vec![base; frame_elems];
    for row in 4..12 {
        centre_hair_30[(row * width + 8) as usize] = base + 30.0 / 255.0;
    }

    let mut frames_hair_30 = Vec::with_capacity(3 * frame_elems);
    frames_hair_30.extend_from_slice(&nb_flat);
    frames_hair_30.extend_from_slice(&centre_hair_30);
    frames_hair_30.extend_from_slice(&nb_flat);

    let out_hair_30 = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        smoothing,
        bluray_sigma,
        1,
        &frames_hair_30,
        &zero_mv,
        &high_conf,
        &[0, 2],
        "max_smoothing_bluray_30c_hair",
    );
    let hair_30_px = (8 * width + 8) as usize;
    assert_eq!(
        out_hair_30[hair_30_px].to_bits(),
        centre_hair_30[hair_30_px].to_bits(),
        "Blu-ray 30/255 in-tile 1-px hair must be bit-exact centre"
    );

    // Hard occlusions & cuts (-0.99, -1.0) and NaN confidence on a completely flat wall.
    let mut frames_flat_shift = Vec::with_capacity(3 * frame_elems);
    frames_flat_shift.extend(vec![base - 0.5 / 255.0; frame_elems]);
    frames_flat_shift.extend(vec![base; frame_elems]);
    frames_flat_shift.extend(vec![base - 0.5 / 255.0; frame_elems]);

    for hard_occ in [-0.99_f32, -1.0_f32, f32::NAN] {
        let occ_conf = vec![hard_occ; (geom.neighbours * geom.conf_stride) as usize];
        let out_occ = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            smoothing,
            bluray_sigma,
            1,
            &frames_flat_shift,
            &zero_mv,
            &occ_conf,
            &[0, 2],
            "max_smoothing_hard_occ_or_nan",
        );
        assert!(
            out_occ.iter().all(|&val| val.to_bits() == base.to_bits()),
            "conf={hard_occ:?} on flat wall must produce bit-exact centre"
        );
    }

    // Textured ramp with FB drift (conf = 0.0, -0.5).
    let mut centre_ramp = vec![0.0_f32; frame_elems];
    let mut nb_ramp = vec![0.0_f32; frame_elems];
    for row in 0..height {
        for col in 0..width {
            let idx = (row * width + col) as usize;
            let val = 0.05 + col as f32 * (8.0 / 255.0);
            centre_ramp[idx] = val;
            nb_ramp[idx] = val - 0.5 / 255.0;
        }
    }

    let mut frames_ramp = Vec::with_capacity(3 * frame_elems);
    frames_ramp.extend_from_slice(&nb_ramp);
    frames_ramp.extend_from_slice(&centre_ramp);
    frames_ramp.extend_from_slice(&nb_ramp);

    for drift_val in [0.0_f32, -0.5_f32] {
        let drift_conf = vec![drift_val; (geom.neighbours * geom.conf_stride) as usize];
        let out_drift = assert_fir_gpu_cpu_parity(
            &geom,
            preset,
            smoothing,
            bluray_sigma,
            1,
            &frames_ramp,
            &zero_mv,
            &drift_conf,
            &[0, 2],
            "max_smoothing_textured_fb_drift",
        );
        for (idx, (&act, &exp)) in out_drift.iter().zip(centre_ramp.iter()).enumerate() {
            assert_eq!(
                act.to_bits(),
                exp.to_bits(),
                "textured ramp with FB drift conf={drift_val} must be bit-exact centre at pixel {idx}"
            );
        }
    }

    // Out-of-bounds warps.
    let oob_mv = vec![-100.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let out_oob = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        smoothing,
        bluray_sigma,
        1,
        &frames_flat_shift,
        &oob_mv,
        &high_conf,
        &[0, 2],
        "max_smoothing_oob_warp",
    );
    assert!(
        out_oob.iter().all(|&val| val.to_bits() == base.to_bits()),
        "OOB warps must produce bit-exact centre"
    );

    // Parallax discontinuity mismatched foreground.
    let mut centre_para = vec![0.20_f32; frame_elems];
    let mut nb_para = vec![0.20_f32; frame_elems];
    for row in 0..height {
        for col in 16..width {
            centre_para[(row * width + col) as usize] = 0.80;
        }

        for col in 0..16 {
            nb_para[(row * width + col) as usize] = 0.20 + 0.4 / 255.0;
        }

        for col in 16..22 {
            nb_para[(row * width + col) as usize] = 0.50;
        }

        for col in 22..width {
            nb_para[(row * width + col) as usize] = 0.20;
        }
    }

    let mut mv_para = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    for nb_k in 0..geom.neighbours as usize {
        let mv_base = nb_k * geom.mv_stride as usize;
        for by in 0..geom.blocks_y {
            for bx in (geom.blocks_x / 2)..geom.blocks_x {
                let bidx = (by * geom.blocks_x + bx) as usize;
                mv_para[mv_base + bidx * 2] = 6.0;
            }
        }
    }

    let mut frames_para = Vec::with_capacity(3 * frame_elems);
    frames_para.extend_from_slice(&nb_para);
    frames_para.extend_from_slice(&centre_para);
    frames_para.extend_from_slice(&nb_para);

    let out_para = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        smoothing,
        bluray_sigma,
        1,
        &frames_para,
        &mv_para,
        &high_conf,
        &[0, 2],
        "max_smoothing_parallax_mismatch",
    );
    let fg_edge_px = (16 * width + 16) as usize;
    assert_eq!(
        out_para[fg_edge_px].to_bits(),
        centre_para[fg_edge_px].to_bits(),
        "parallax discontinuity mismatched foreground must be bit-exact centre"
    );

    // Exposure flash (10/255 >= FADE_DAMP_END = 9/255).
    let mut frames_flash = Vec::with_capacity(3 * frame_elems);
    frames_flash.extend(vec![base + 10.0 / 255.0; frame_elems]);
    frames_flash.extend(vec![base; frame_elems]);
    frames_flash.extend(vec![base + 10.0 / 255.0; frame_elems]);

    let out_flash = assert_fir_gpu_cpu_parity(
        &geom,
        preset,
        smoothing,
        bluray_sigma,
        1,
        &frames_flash,
        &zero_mv,
        &high_conf,
        &[0, 2],
        "max_smoothing_exposure_flash",
    );
    assert!(
        out_flash.iter().all(|&val| val.to_bits() == base.to_bits()),
        "10/255 exposure flash must produce bit-exact centre"
    );

    // Chroma cross-lane coupling (channels = 2): 40/255 Cr dot and 10/255 Cr flash gate Cb too.
    let geom_c2 = make_fir_geom(width, height, 2, 1);
    let frame_elems_c2 = (width * height * 2) as usize;
    let zero_mv_c2 = vec![0.0_f32; (geom_c2.neighbours * geom_c2.mv_stride) as usize];
    let high_conf_c2 = vec![1.0_f32; (geom_c2.neighbours * geom_c2.conf_stride) as usize];

    let mut centre_c2 = vec![0.50_f32; frame_elems_c2];
    let mut nb_c2_dot = vec![0.50_f32; frame_elems_c2];
    for idx in 0..(width * height) as usize {
        nb_c2_dot[idx * 2] = 0.50 + 0.5 / 255.0;
    }

    let dot_idx = (8 * width + 8) as usize;
    centre_c2[dot_idx * 2 + 1] = 0.50 + 40.0 / 255.0;

    let mut frames_c2_dot = Vec::with_capacity(3 * frame_elems_c2);
    frames_c2_dot.extend_from_slice(&nb_c2_dot);
    frames_c2_dot.extend_from_slice(&centre_c2);
    frames_c2_dot.extend_from_slice(&nb_c2_dot);

    let out_c2_dot = assert_fir_gpu_cpu_parity(
        &geom_c2,
        preset,
        smoothing,
        bluray_sigma,
        1,
        &frames_c2_dot,
        &zero_mv_c2,
        &high_conf_c2,
        &[0, 2],
        "max_smoothing_chroma_dot_coupling",
    );
    assert_eq!(
        out_c2_dot[dot_idx * 2].to_bits(),
        centre_c2[dot_idx * 2].to_bits(),
        "Cr 40/255 dot must gate Cb to bit-exact centre"
    );
    assert_eq!(
        out_c2_dot[dot_idx * 2 + 1].to_bits(),
        centre_c2[dot_idx * 2 + 1].to_bits(),
        "Cr 40/255 dot must stay bit-exact centre"
    );

    let centre_c2_flash = vec![0.50_f32; frame_elems_c2];
    let mut nb_c2_flash = vec![0.50_f32; frame_elems_c2];
    for idx in 0..(width * height) as usize {
        nb_c2_flash[idx * 2] = 0.50 + 0.5 / 255.0;
        nb_c2_flash[idx * 2 + 1] = 0.50 + 10.0 / 255.0;
    }

    let mut frames_c2_flash = Vec::with_capacity(3 * frame_elems_c2);
    frames_c2_flash.extend_from_slice(&nb_c2_flash);
    frames_c2_flash.extend_from_slice(&centre_c2_flash);
    frames_c2_flash.extend_from_slice(&nb_c2_flash);

    let out_c2_flash = assert_fir_gpu_cpu_parity(
        &geom_c2,
        preset,
        smoothing,
        bluray_sigma,
        1,
        &frames_c2_flash,
        &zero_mv_c2,
        &high_conf_c2,
        &[0, 2],
        "max_smoothing_chroma_flash_coupling",
    );
    assert_eq!(
        out_c2_flash[dot_idx * 2].to_bits(),
        centre_c2_flash[dot_idx * 2].to_bits(),
        "Cr 10/255 flash must gate Cb to bit-exact centre"
    );
}
