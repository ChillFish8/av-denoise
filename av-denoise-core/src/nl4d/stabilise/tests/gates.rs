use super::kernel::run_gpu_iir;
use super::reference::{cpu_stabilise_iir, synthetic_frame};
use crate::engine::align::StorageAlign;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::StabilizeStrength;
use crate::nl4d::stabilise::kernels::StabiliseIirGeometry;
use crate::testing::test_gpu_client;

fn block_count(width: u32, height: u32) -> (u32, u32, usize) {
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    (grid.blocks_x, grid.blocks_y, blocks)
}

#[test]
fn patch_mad_and_flat_top_stabilize_grain_while_rejecting_1px_dot_and_strand() {
    let width = 32_u32;
    let height = 32_u32;
    let (_, _, blocks) = block_count(width, height);
    let zero_flow = vec![0.0_f32; blocks * 2];
    let high_conf = vec![1.0_f32; blocks];
    let center = (16 * width + 16) as usize;

    // Residual grain patch with a 2.4/255 center peak: variance clamp floor (th_mad),
    // 3x3 patch MAD, and flat-top w_pixel must pass and strongly stabilize the peak.
    let mut grain_denoised = vec![0.5_f32; (width * height) as usize];
    let mut grain_history = vec![0.5_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let sign = if (row + col) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let idx = (row * width + col) as usize;
            grain_denoised[idx] = 0.5 + sign * (0.8 / 255.0);
            grain_history[idx] = 0.5 - sign * (0.8 / 255.0);
        }
    }
    grain_denoised[center] = 0.5 + 2.4 / 255.0;
    grain_history[center] = 0.5;

    let high_preset = StabilizeStrength::High.preset();
    let grain_out = run_gpu_iir(
        width,
        height,
        1,
        high_preset,
        6.0 / 255.0,
        true,
        &grain_denoised,
        &grain_history,
        &zero_flow,
        &high_conf,
        0,
    );
    let center_pull = grain_denoised[center] - grain_out[center];
    assert!(
        center_pull > 0.60 * (2.4 / 255.0),
        "residual grain center peak should pull > 60% toward history, pull={center_pull}"
    );

    // Isolated 1-px moving specular dot (24/255): CENTER_SPIKE_SCALE = 0.40 must force
    // exact zero ghosting and smearing across all 5 presets even at sigma = 12/255.
    let all_strengths = [
        StabilizeStrength::VeryLow,
        StabilizeStrength::Low,
        StabilizeStrength::Medium,
        StabilizeStrength::High,
        StabilizeStrength::VeryHigh,
    ];
    let mut dot_history = vec![0.5_f32; (width * height) as usize];
    let mut dot_denoised = vec![0.5_f32; (width * height) as usize];
    let old_dot = (16 * width + 15) as usize;
    let new_dot = (16 * width + 16) as usize;
    dot_history[old_dot] = 0.5 + 24.0 / 255.0;
    dot_denoised[new_dot] = 0.5 + 24.0 / 255.0;

    for strength in all_strengths {
        let out = run_gpu_iir(
            width,
            height,
            1,
            strength.preset(),
            12.0 / 255.0,
            true,
            &dot_denoised,
            &dot_history,
            &zero_flow,
            &high_conf,
            0,
        );
        assert_eq!(
            out[old_dot], dot_denoised[old_dot],
            "{strength:?} must not ghost isolated 1-px moving dot"
        );
        assert_eq!(
            out[new_dot], dot_denoised[new_dot],
            "{strength:?} must not smear isolated 1-px moving dot"
        );
    }

    // Low-contrast 1-px moving hair strand (+15/255, shifted 2 px from col 13 to col 15).
    let mut strand_history = vec![0.4_f32; (width * height) as usize];
    let mut strand_denoised = vec![0.4_f32; (width * height) as usize];
    for row in 8..24 {
        strand_history[(row * width + 13) as usize] = 0.4 + 15.0 / 255.0;
        strand_denoised[(row * width + 15) as usize] = 0.4 + 15.0 / 255.0;
    }

    for strength in [
        StabilizeStrength::VeryLow,
        StabilizeStrength::Low,
        StabilizeStrength::Medium,
        StabilizeStrength::High,
    ] {
        let out = run_gpu_iir(
            width,
            height,
            1,
            strength.preset(),
            12.0 / 255.0,
            true,
            &strand_denoised,
            &strand_history,
            &zero_flow,
            &high_conf,
            0,
        );
        let old_idx = (16 * width + 13) as usize;
        let new_idx = (16 * width + 15) as usize;
        assert_eq!(
            out[old_idx], strand_denoised[old_idx],
            "{strength:?} at 12/255 must not ghost 15/255 1-px strand"
        );
        assert_eq!(
            out[new_idx], strand_denoised[new_idx],
            "{strength:?} at 12/255 must not smear 15/255 1-px strand"
        );
    }

    let vh_strand_2c = run_gpu_iir(
        width,
        height,
        1,
        StabilizeStrength::VeryHigh.preset(),
        2.0 / 255.0,
        true,
        &strand_denoised,
        &strand_history,
        &zero_flow,
        &high_conf,
        0,
    );
    let old_strand = (16 * width + 13) as usize;
    let new_strand = (16 * width + 15) as usize;
    assert_eq!(
        vh_strand_2c[old_strand], strand_denoised[old_strand],
        "VeryHigh at 2/255 must not ghost 15/255 1-px strand"
    );
    assert_eq!(
        vh_strand_2c[new_strand], strand_denoised[new_strand],
        "VeryHigh at 2/255 must not smear 15/255 1-px strand"
    );

    let vh_strand_12c = run_gpu_iir(
        width,
        height,
        1,
        StabilizeStrength::VeryHigh.preset(),
        12.0 / 255.0,
        true,
        &strand_denoised,
        &strand_history,
        &zero_flow,
        &high_conf,
        0,
    );
    let old_residual = (vh_strand_12c[old_strand] - strand_denoised[old_strand]).abs();
    let new_residual = (vh_strand_12c[new_strand] - strand_denoised[new_strand]).abs();
    assert!(
        old_residual <= 0.3 / 255.0,
        "VeryHigh at 12/255 old strand residual ({old_residual}) exceeded 0.3/255"
    );
    assert!(
        new_residual <= 1.0 / 255.0,
        "VeryHigh at 12/255 new strand residual ({new_residual}) exceeded 1.0/255"
    );

    // Low-contrast moving step edge (+10/255, shifted 1 px).
    let mut edge_denoised = vec![0.4_f32; (width * height) as usize];
    let mut edge_history = vec![0.4_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let idx = (row * width + col) as usize;
            if col >= 17 {
                edge_denoised[idx] = 0.4 + 10.0 / 255.0;
            }
            if col >= 16 {
                edge_history[idx] = 0.4 + 10.0 / 255.0;
            }
        }
    }

    for strength in [
        StabilizeStrength::VeryLow,
        StabilizeStrength::Low,
        StabilizeStrength::Medium,
        StabilizeStrength::High,
    ] {
        let out = run_gpu_iir(
            width,
            height,
            1,
            strength.preset(),
            0.0,
            true,
            &edge_denoised,
            &edge_history,
            &zero_flow,
            &high_conf,
            0,
        );
        assert_eq!(
            out[center], edge_denoised[center],
            "{strength:?} at 0/255 must not ghost 10/255 moving step edge"
        );
    }

    for strength in [
        StabilizeStrength::VeryLow,
        StabilizeStrength::Low,
        StabilizeStrength::Medium,
    ] {
        let out = run_gpu_iir(
            width,
            height,
            1,
            strength.preset(),
            1.5 / 255.0,
            true,
            &edge_denoised,
            &edge_history,
            &zero_flow,
            &high_conf,
            0,
        );
        assert_eq!(
            out[center], edge_denoised[center],
            "{strength:?} at 1.5/255 must not ghost 10/255 moving step edge"
        );
    }

    let edge_high = run_gpu_iir(
        width,
        height,
        1,
        StabilizeStrength::High.preset(),
        1.5 / 255.0,
        true,
        &edge_denoised,
        &edge_history,
        &zero_flow,
        &high_conf,
        0,
    );
    assert!(
        (edge_high[center] - edge_denoised[center]).abs() <= 0.1 / 255.0,
        "High at 1.5/255 moving step edge residual exceeded 0.1/255"
    );

    let edge_vh = run_gpu_iir(
        width,
        height,
        1,
        StabilizeStrength::VeryHigh.preset(),
        1.12 / 255.0,
        true,
        &edge_denoised,
        &edge_history,
        &zero_flow,
        &high_conf,
        0,
    );
    assert!(
        (edge_vh[center] - edge_denoised[center]).abs() <= 1.5 / 255.0,
        "VeryHigh at 1.12/255 moving step edge residual exceeded 1.5/255"
    );
}

#[test]
fn detail_gate_preserves_grainy_pan_and_damps_sharp_moving_texture() {
    let width = 32_u32;
    let height = 32_u32;
    let (_, _, blocks) = block_count(width, height);
    let preset = StabilizeStrength::High.preset();
    let detail_cap = preset.alpha_max * preset.detail_min_weight;
    let confidence = vec![1.0_f32; blocks];
    let mut frac_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        frac_flow[block_idx * 2] = 0.5;
    }

    let center = (16 * width + 16) as usize;
    let run_wave = |amp: f32| -> f32 {
        let mut denoised = vec![0.5_f32; (width * height) as usize];
        let mut history = vec![0.5_f32; (width * height) as usize];
        for row in 0..height {
            let val = match row % 4 {
                0 => 0.5,
                1 => 0.5 + amp,
                2 => 0.5,
                _ => 0.5 - amp,
            };
            for col in 0..width {
                let idx = (row * width + col) as usize;
                denoised[idx] = val;
                history[idx] = val - 0.5 / 255.0;
            }
        }
        let out = run_gpu_iir(
            width,
            height,
            1,
            preset,
            6.0 / 255.0,
            true,
            &denoised,
            &history,
            &frac_flow,
            &confidence,
            0,
        );
        (out[center] - denoised[center]) / (-0.5 / 255.0)
    };

    // Residual grain amplitude (sigma_3x3 ~ 2.45/255 < SIGMA_TEX_LO = 2.75/255): w_detail == 1.0.
    let alpha_grain = run_wave(3.0 / 255.0);
    assert!(
        (alpha_grain - preset.alpha_max).abs() < 1e-4,
        "residual grain pan should keep full alpha_max ({}), got {alpha_grain}",
        preset.alpha_max
    );

    // Mid fine texture (sigma_3x3 ~ 8.00/255): active partial detail damping.
    let alpha_mid = run_wave(9.8 / 255.0);
    assert!(
        alpha_mid > detail_cap && alpha_mid < preset.alpha_max - 0.10,
        "mid fine texture should be partially damped between {detail_cap} and {}, got {alpha_mid}",
        preset.alpha_max - 0.10
    );

    // Sharp texture (sigma_3x3 ~ 24.00/255): full detail damping down to detail_cap.
    let alpha_sharp = run_wave(29.4 / 255.0);
    assert!(
        alpha_sharp <= detail_cap + 1e-4,
        "sharp moving texture alpha ({alpha_sharp}) must be damped to <= detail_cap ({detail_cap})"
    );
}

#[test]
fn confidence_saturates_at_0_78_and_zeroes_at_floor() {
    let width = 32_u32;
    let height = 32_u32;
    let (_, _, blocks) = block_count(width, height);
    let preset = StabilizeStrength::High.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    // Horizontal ramp gives sigma_3x3 >= 3.77/255 >= FLAT_SIGMA_HI everywhere (disabling
    // flat rescue) while keeping mean == c at interior center = (16, 16) (zero variance clamping).
    let mut denoised = vec![0.0_f32; (width * height) as usize];
    let mut history = vec![0.0_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let idx = (row * width + col) as usize;
            let val = 0.02 + col as f32 * (8.0 / 255.0);
            denoised[idx] = val;
            history[idx] = val - 0.5 / 255.0;
        }
    }
    let center = (16 * width + 16) as usize;

    let run_conf = |conf_val: f32| -> Vec<f32> {
        let confidence = vec![conf_val; blocks];
        run_gpu_iir(
            width,
            height,
            1,
            preset,
            0.0,
            true,
            &denoised,
            &history,
            &zero_flow,
            &confidence,
            0,
        )
    };

    let out_floor = run_conf(preset.conf_floor);
    assert_eq!(out_floor, denoised, "conf == conf_floor must yield w_conf == 0");

    let out_mid = run_conf(0.54);
    let alpha_mid = (out_mid[center] - denoised[center]) / (-0.5 / 255.0);
    assert!(
        (alpha_mid - 0.5 * preset.alpha_max).abs() < 1e-4,
        "conf == 0.54 (midpoint of 0.30..0.78) should yield 0.5 * alpha_max, got {alpha_mid}"
    );

    let out_sat = run_conf(0.78);
    let out_full = run_conf(1.0);
    let alpha_sat = (out_sat[center] - denoised[center]) / (-0.5 / 255.0);
    let alpha_full = (out_full[center] - denoised[center]) / (-0.5 / 255.0);
    assert!(
        (alpha_sat - preset.alpha_max).abs() < 1e-4,
        "conf == 0.78 must saturate to alpha_max ({}), got {alpha_sat}",
        preset.alpha_max
    );
    assert!(
        (alpha_full - preset.alpha_max).abs() < 1e-4,
        "conf == 1.00 must stay at alpha_max ({}), got {alpha_full}",
        preset.alpha_max
    );
    let max_diff = out_sat
        .iter()
        .zip(out_full.iter())
        .map(|(sat, full)| (sat - full).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "conf == 0.78 and conf == 1.00 must match, max_diff={max_diff}"
    );
}

#[test]
fn masked_3x3_mad_ignores_occluded_and_oob_neighbors() {
    let width = 32_u32;
    let height = 32_u32;
    let (blocks_x, _, blocks) = block_count(width, height);
    let preset = StabilizeStrength::High.preset();

    // Smooth zero flow uses 4-block min_conf, so setting block (4, 4) conf=0 invalidates
    // pixels 14..22 in both axes. Place garbage history across that entire occluded footprint
    // and check valid neighbor (13, 17) directly adjacent to occluded pixel (14, 17).
    let denoised = vec![0.4_f32; (width * height) as usize];
    let mut occ_history = vec![0.4_f32 - 0.5 / 255.0; (width * height) as usize];
    for row in 14..22 {
        for col in 14..22 {
            occ_history[(row * width + col) as usize] = 0.85;
        }
    }

    let zero_flow = vec![0.0_f32; blocks * 2];
    let mut occ_conf = vec![1.0_f32; blocks];
    let occ_block = (4 * blocks_x + 4) as usize;
    occ_conf[occ_block] = 0.0;

    let occ_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &denoised,
        &occ_history,
        &zero_flow,
        &occ_conf,
        0,
    );
    let occ_border_px = (17 * width + 13) as usize;
    let far_px = (8 * width + 8) as usize;
    let occ_px = (17 * width + 14) as usize;

    let alpha_border = (occ_out[occ_border_px] - denoised[occ_border_px]) / (-0.5 / 255.0);
    let alpha_far = (occ_out[far_px] - denoised[far_px]) / (-0.5 / 255.0);
    assert!(
        (alpha_border - preset.alpha_max).abs() < 1e-4,
        "valid pixel adjacent to occluded region must keep alpha_max, got {alpha_border} (far={alpha_far})"
    );
    assert_eq!(
        occ_out[occ_px], denoised[occ_px],
        "occluded pixel must output exact denoised"
    );

    // OOB flow in block (4, 4) triggers MV discontinuity nearest-block snap, so exact
    // block pixels 16..20 are OOB while adjacent pixel (15, 17) stays valid.
    let mut oob_history = vec![0.4_f32 - 0.5 / 255.0; (width * height) as usize];
    for row in 16..20 {
        for col in 16..20 {
            oob_history[(row * width + col) as usize] = 0.85;
        }
    }
    let mut oob_flow = vec![0.0_f32; blocks * 2];
    oob_flow[occ_block * 2] = -64.0;
    let full_conf = vec![1.0_f32; blocks];

    let oob_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &denoised,
        &oob_history,
        &oob_flow,
        &full_conf,
        0,
    );
    let oob_border_px = (17 * width + 15) as usize;
    let oob_px = (17 * width + 16) as usize;
    let alpha_oob_border = (oob_out[oob_border_px] - denoised[oob_border_px]) / (-0.5 / 255.0);
    assert!(
        (alpha_oob_border - preset.alpha_max).abs() < 1e-4,
        "valid pixel adjacent to OOB warp block must keep alpha_max, got {alpha_oob_border}"
    );
    assert_eq!(
        oob_out[oob_px], denoised[oob_px],
        "OOB warp pixel must output exact denoised"
    );
}

#[test]
fn noise_adaptive_th_mad_relaxes_on_noisy_frame_and_stays_tight_on_clean() {
    let width = 32_u32;
    let height = 32_u32;
    let (blocks_x, blocks_y, blocks) = block_count(width, height);
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels: 1,
        blocks_x,
        blocks_y,
    };
    let preset = StabilizeStrength::Medium.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let high_conf = vec![1.0_f32; blocks];

    let mut denoised = vec![0.5_f32; (width * height) as usize];
    let mut history = vec![0.5_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let sign = if (row + col) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let idx = (row * width + col) as usize;
            denoised[idx] = 0.5 + sign * (1.5 / 255.0);
            history[idx] = 0.5 - sign * (1.5 / 255.0);
        }
    }

    for clean_sigma in [0.0_f32, f32::NAN, -0.1] {
        let out = run_gpu_iir(
            width,
            height,
            1,
            preset,
            clean_sigma,
            true,
            &denoised,
            &history,
            &zero_flow,
            &high_conf,
            0,
        );
        assert_eq!(
            out, denoised,
            "sigma={clean_sigma} must clamp to th_mad_min and reject 3.0/255 diff"
        );
    }

    let center = (16 * width + 16) as usize;
    let out_2c = run_gpu_iir(
        width,
        height,
        1,
        preset,
        2.0 / 255.0,
        true,
        &denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let cpu_2c = cpu_stabilise_iir(
        &geom,
        preset,
        2.0 / 255.0,
        true,
        &denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let pull_2c = (out_2c[center] - denoised[center]).abs();
    assert!(
        pull_2c > 0.1 / 255.0,
        "sigma=2/255 should relax th_mad and stabilize 3.0/255 pattern, pull={pull_2c}"
    );
    let diff_2c = out_2c
        .iter()
        .zip(cpu_2c.iter())
        .map(|(gpu, cpu)| (gpu - cpu).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_2c < 1e-5, "sigma=2/255 GPU/CPU diff={diff_2c}");

    let out_4c = run_gpu_iir(
        width,
        height,
        1,
        preset,
        4.0 / 255.0,
        true,
        &denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let cpu_4c = cpu_stabilise_iir(
        &geom,
        preset,
        4.0 / 255.0,
        true,
        &denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let pull_4c = (out_4c[center] - denoised[center]).abs();
    assert!(
        pull_4c > 0.5 / 255.0 && pull_4c > pull_2c,
        "sigma=4/255 should pull more strongly than 2/255, pull_4c={pull_4c}, pull_2c={pull_2c}"
    );
    let diff_4c = out_4c
        .iter()
        .zip(cpu_4c.iter())
        .map(|(gpu, cpu)| (gpu - cpu).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_4c < 1e-5, "sigma=4/255 GPU/CPU diff={diff_4c}");
}

#[test]
fn partial_workgroup_right_bottom_border_and_chroma_joint_alpha() {
    // Partial workgroup borders (37x29, c=1) with high-contrast bottom-right corner feature.
    let border_w = 37_u32;
    let border_h = 29_u32;
    let (border_bx, border_by, border_blocks) = block_count(border_w, border_h);
    let border_geom = StabiliseIirGeometry {
        width: border_w,
        height: border_h,
        channels: 1,
        blocks_x: border_bx,
        blocks_y: border_by,
    };
    let mut border_denoised = synthetic_frame(border_w, border_h, 1, 0.2, 0.003);
    let mut border_history = synthetic_frame(border_w, border_h, 1, 0.2, -0.003);
    let corner_idx = ((border_h - 1) * border_w + (border_w - 1)) as usize;
    border_denoised[corner_idx] = 0.92;
    border_history[corner_idx] = 0.12;

    let mut border_flow = vec![0.0_f32; border_blocks * 2];
    let mut border_conf = vec![0.0_f32; border_blocks];
    for block_idx in 0..border_blocks {
        border_flow[block_idx * 2] = 0.5;
        border_flow[block_idx * 2 + 1] = 0.25;
        border_conf[block_idx] = if block_idx % 3 == 0 { 0.2 } else { 0.85 };
    }

    let preset = StabilizeStrength::High.preset();
    let expected_border = cpu_stabilise_iir(
        &border_geom,
        preset,
        6.0 / 255.0,
        true,
        &border_denoised,
        &border_history,
        &border_flow,
        &border_conf,
        0,
    );
    let actual_border = run_gpu_iir(
        border_w,
        border_h,
        1,
        preset,
        6.0 / 255.0,
        true,
        &border_denoised,
        &border_history,
        &border_flow,
        &border_conf,
        0,
    );
    let max_border_diff = expected_border
        .iter()
        .zip(actual_border.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_border_diff < 1e-5,
        "37x29 partial workgroup border parity failed: max_diff={max_border_diff}"
    );
    assert!(
        (expected_border[corner_idx] - actual_border[corner_idx]).abs() < 1e-5,
        "bottom-right corner (36, 28) parity mismatch"
    );

    // 2-channel chroma joint alpha (32x32, c=2).
    let chroma_w = 32_u32;
    let chroma_h = 32_u32;
    let (_, _, chroma_blocks) = block_count(chroma_w, chroma_h);
    let zero_flow = vec![0.0_f32; chroma_blocks * 2];
    let high_conf = vec![1.0_f32; chroma_blocks];
    let center_px = (16 * chroma_w + 16) as usize;

    // Case A: single-lane edge spike on Cr forces joint w_pixel == 0 on both Cb and Cr.
    let mut edge_denoised = vec![0.5_f32; (chroma_w * chroma_h * 2) as usize];
    let mut edge_history = vec![0.5_f32; (chroma_w * chroma_h * 2) as usize];
    for px in 0..(chroma_w * chroma_h) as usize {
        edge_history[px * 2] = 0.5 - 0.5 / 255.0;
        edge_history[px * 2 + 1] = 0.5;
    }
    edge_denoised[center_px * 2 + 1] = 0.5 + 20.0 / 255.0;

    let edge_out = run_gpu_iir(
        chroma_w,
        chroma_h,
        2,
        preset,
        6.0 / 255.0,
        true,
        &edge_denoised,
        &edge_history,
        &zero_flow,
        &high_conf,
        0,
    );
    assert_eq!(
        edge_out[center_px * 2],
        edge_denoised[center_px * 2],
        "Cr spike must force Cb to exact denoised via joint d_eff"
    );
    assert_eq!(
        edge_out[center_px * 2 + 1],
        edge_denoised[center_px * 2 + 1],
        "Cr spike must output exact denoised on Cr"
    );

    // Case B: single-lane exposure flash on Cr forces joint w_fade == 0 on both Cb and Cr.
    let mut flash_denoised = vec![0.5_f32; (chroma_w * chroma_h * 2) as usize];
    let mut flash_history = vec![0.5_f32; (chroma_w * chroma_h * 2) as usize];
    for px in 0..(chroma_w * chroma_h) as usize {
        flash_denoised[px * 2] = 0.5 + 0.5 / 255.0;
        flash_history[px * 2] = 0.5;
        flash_denoised[px * 2 + 1] = 0.5 + 10.0 / 255.0;
        flash_history[px * 2 + 1] = 0.5;
    }

    let flash_out = run_gpu_iir(
        chroma_w,
        chroma_h,
        2,
        preset,
        6.0 / 255.0,
        true,
        &flash_denoised,
        &flash_history,
        &zero_flow,
        &high_conf,
        0,
    );
    assert_eq!(
        flash_out, flash_denoised,
        "single-lane Cr flash >= FADE_DAMP_END must zero joint w_fade on both Cb and Cr"
    );
}
