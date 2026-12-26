use super::reference::{cpu_sample_bilinear, cpu_sample_catmull_rom, cpu_stabilise_iir, synthetic_frame};
use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::kernels::{StabiliseIirBindings, StabiliseIirGeometry, launch_stabilise_iir};
use crate::nl4d::stabilise::{StabilisePreset, StabilizeStrength};
use crate::testing::test_gpu_client;

#[expect(
    clippy::too_many_arguments,
    reason = "test helper dispatches the single IIR kernel and reads back output"
)]
pub(super) fn run_gpu_iir(
    width: u32,
    height: u32,
    channels: u32,
    preset: StabilisePreset,
    sigma_est: f32,
    has_history: bool,
    denoised: &[f32],
    history: &[f32],
    backward_flow: &[f32],
    confidence: &[f32],
    pair_flags: u32,
) -> Vec<f32> {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };

    let denoised_gpu = client.upload(denoised).expect("upload denoised");
    let history_gpu = client.upload(history).expect("upload history");
    let flow_gpu = client.upload(backward_flow).expect("upload backward flow");
    let conf_gpu = client.upload(confidence).expect("upload confidence");
    let flags_gpu = client.upload(&[pair_flags]).expect("upload pair flags");
    let out_gpu = client
        .alloc(u64::from(width * height * channels) * WORD_BYTES)
        .expect("alloc output");

    launch_stabilise_iir(
        &client,
        &geom,
        preset,
        sigma_est,
        has_history,
        StabiliseIirBindings {
            denoised: denoised_gpu.whole(),
            history: history_gpu.whole(),
            backward_flow: flow_gpu.whole(),
            confidence: conf_gpu.whole(),
            pair_flags: flags_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .expect("launch_stabilise_iir");

    client.read(&out_gpu).expect("read output")
}

fn assert_iir_parity(width: u32, height: u32, channels: u32) {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };
    let preset = StabilizeStrength::Medium.preset();

    let denoised = synthetic_frame(width, height, channels, 0.25, 0.004);
    let history = synthetic_frame(width, height, channels, 0.25, -0.004);

    let mut backward_flow = vec![0.0_f32; blocks * 2];
    let mut confidence = vec![0.0_f32; blocks];
    for block_idx in 0..blocks {
        let tweak = ((block_idx % 5) as f32 - 2.0) * 0.125;
        backward_flow[block_idx * 2] = 0.35 + tweak;
        backward_flow[block_idx * 2 + 1] = -0.25 - tweak * 0.5;
        confidence[block_idx] = match block_idx % 5 {
            0 => -1.0,
            1 => -0.5,
            2 => 0.15,
            3 => 0.55,
            _ => 0.95,
        };
    }

    for sigma_est in [0.0_f32, 2.0 / 255.0, 6.0 / 255.0] {
        let expected = cpu_stabilise_iir(
            &geom,
            preset,
            sigma_est,
            true,
            &denoised,
            &history,
            &backward_flow,
            &confidence,
            0,
        );
        let actual = run_gpu_iir(
            width,
            height,
            channels,
            preset,
            sigma_est,
            true,
            &denoised,
            &history,
            &backward_flow,
            &confidence,
            0,
        );

        let max_diff = expected
            .iter()
            .zip(actual.iter())
            .map(|(expected_val, actual_val)| (expected_val - actual_val).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "{width}x{height} c={channels} sigma={sigma_est} IIR parity max_abs_diff={max_diff}"
        );
    }
}

#[test]
fn luma_and_chroma_iir_parity_64x48() {
    assert_iir_parity(64, 48, 1);
    assert_iir_parity(64, 48, 2);
}

#[test]
fn non_multiple_borders_37x29_and_min_8x8_parity() {
    assert_iir_parity(37, 29, 1);
    assert_iir_parity(37, 29, 2);
    assert_iir_parity(8, 8, 1);
    assert_iir_parity(8, 8, 2);
}

#[test]
fn static_fast_path_preserves_exact_1_tap_copy() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;

    let mut checkerboard = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        for col in 0..width {
            checkerboard.push(if (row + col) % 2 == 0 { 0.2 } else { 0.8 });
        }
    }

    let mut flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        flow[block_idx * 2] = 0.03;
        flow[block_idx * 2 + 1] = -0.02;
    }
    let confidence = vec![1.0_f32; blocks];
    let preset = StabilizeStrength::VeryHigh.preset();

    let output = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &checkerboard,
        &checkerboard,
        &flow,
        &confidence,
        0,
    );

    let max_diff = output
        .iter()
        .zip(checkerboard.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_diff, 0.0,
        "1-tap fast path should have zero interpolation blur on identical checkerboard"
    );
}

#[test]
fn catmull_rom_sharpness_beats_bilinear_without_ringing() {
    let width = 32_u32;
    let height = 16_u32;
    let mut history = vec![0.2_f32; (width * height) as usize];
    for row in 0..height {
        for col in 16..width {
            history[(row * width + col) as usize] = 0.8;
        }
    }

    let mut bilinear_slope = 0.0_f32;
    let mut catmull_slope = 0.0_f32;
    for col in 14..17_u32 {
        let sx0 = col as f32 + 0.5;
        let sx1 = (col + 1) as f32 + 0.5;
        let b0 = cpu_sample_bilinear(&history, width, height, 1, 0, sx0, 8.0);
        let b1 = cpu_sample_bilinear(&history, width, height, 1, 0, sx1, 8.0);
        let c0 = cpu_sample_catmull_rom(&history, width, height, 1, 0, sx0, 8.0);
        let c1 = cpu_sample_catmull_rom(&history, width, height, 1, 0, sx1, 8.0);

        assert!(
            (0.2..=0.8).contains(&c0) && (0.2..=0.8).contains(&c1),
            "Catmull-Rom sample must stay within 2x2 anti-ringing hull 0.2..=0.8, got {c0}, {c1}"
        );
        bilinear_slope = bilinear_slope.max((b1 - b0).abs());
        catmull_slope = catmull_slope.max((c1 - c0).abs());
    }

    let mut line_history = vec![0.2_f32; (width * height) as usize];
    for row in 0..height {
        line_history[(row * width + 16) as usize] = 0.8;
        line_history[(row * width + 17) as usize] = 0.8;
    }
    let bil_center = cpu_sample_bilinear(&line_history, width, height, 1, 0, 15.75, 8.0);
    let cat_center = cpu_sample_catmull_rom(&line_history, width, height, 1, 0, 15.75, 8.0);
    assert!(
        cat_center > bil_center,
        "Catmull-Rom ({cat_center}) should preserve steeper edge contrast than bilinear ({bil_center})"
    );
    assert!(
        (0.2..=0.8).contains(&cat_center),
        "Catmull-Rom ({cat_center}) must stay inside 2x2 hull 0.2..=0.8"
    );
    assert!(
        catmull_slope >= bilinear_slope - 1e-6,
        "Catmull-Rom slope ({catmull_slope}) should not be softer than bilinear ({bilinear_slope})"
    );

    // Dispatch the compiled GPU kernel on the half-pixel shifted step edge and verify parity and bounds.
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };
    let mut flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        flow[block_idx * 2] = 0.5;
    }
    let confidence = vec![1.0_f32; blocks];
    let preset = StabilizeStrength::VeryHigh.preset();

    let mut denoised = vec![0.2_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let warped = cpu_sample_catmull_rom(&history, width, height, 1, 0, col as f32 + 0.5, row as f32);
            denoised[(row * width + col) as usize] = (warped - 0.5 / 255.0).clamp(0.2, 0.8);
        }
    }

    let expected = cpu_stabilise_iir(
        &geom,
        preset,
        0.0,
        true,
        &denoised,
        &history,
        &flow,
        &confidence,
        0,
    );
    let actual = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &denoised,
        &history,
        &flow,
        &confidence,
        0,
    );

    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "GPU Catmull-Rom step-edge parity failed: max_abs_diff={max_diff}"
    );
    assert!(
        actual.iter().all(|&val| (0.2 - 1e-6..=0.8 + 1e-6).contains(&val)),
        "GPU Catmull-Rom output must stay within anti-ringing 0.2..=0.8 bounds"
    );
}

#[test]
fn sub_block_single_pixel_detail_is_not_smeared_or_ghosted() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;

    let mut history = vec![0.25_f32; (width * height) as usize];
    let mut denoised = vec![0.25_f32; (width * height) as usize];
    for row in 8..24 {
        history[(row * width + 12) as usize] = 0.85;
        denoised[(row * width + 14) as usize] = 0.85;
    }

    let flow = vec![0.0_f32; blocks * 2];
    let confidence = vec![1.0_f32; blocks];
    let preset = StabilizeStrength::VeryHigh.preset();

    let output = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &denoised,
        &history,
        &flow,
        &confidence,
        0,
    );

    for row in 8..24 {
        let old_idx = (row * width + 12) as usize;
        let new_idx = (row * width + 14) as usize;
        assert_eq!(
            output[old_idx], denoised[old_idx],
            "old strand pixel at row {row} should have zero ghosting"
        );
        assert_eq!(
            output[new_idx], denoised[new_idx],
            "new strand pixel at row {row} should have zero smearing"
        );
    }
}

#[test]
fn motion_discontinuity_snaps_to_nearest_block() {
    let width = 32_u32;
    let height = 16_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };

    let denoised = synthetic_frame(width, height, 1, 0.1, 0.002);
    let history = synthetic_frame(width, height, 1, 0.1, -0.002);
    let mut flow = vec![0.0_f32; blocks * 2];
    let mut confidence = vec![0.95_f32; blocks];
    let mid_bx = grid.blocks_x / 2;
    for by in 0..grid.blocks_y {
        for bx in 0..grid.blocks_x {
            let idx = (by * grid.blocks_x + bx) as usize;
            if bx >= mid_bx {
                flow[idx * 2] = 4.0;
                confidence[idx] = 0.85;
            }
        }
    }

    let preset = StabilizeStrength::High.preset();
    let expected = cpu_stabilise_iir(
        &geom,
        preset,
        0.0,
        true,
        &denoised,
        &history,
        &flow,
        &confidence,
        0,
    );
    let actual = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &denoised,
        &history,
        &flow,
        &confidence,
        0,
    );

    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "motion discontinuity snap parity failed: max_abs_diff={max_diff}"
    );
}

#[test]
fn structure_and_motion_adaptive_alpha_damps_moving_texture_only() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::High.preset();
    let confidence = vec![1.0_f32; blocks];

    // Flat region with fractional MV (0.5, 0.0) and small uniform shift (< FADE_DEADZONE).
    let flat_denoised = vec![0.5_f32; (width * height) as usize];
    let flat_history = vec![0.5_f32 - 0.5 / 255.0; (width * height) as usize];
    let mut frac_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        frac_flow[block_idx * 2] = 0.5;
    }
    let flat_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &flat_denoised,
        &flat_history,
        &frac_flow,
        &confidence,
        0,
    );
    let center = (16 * width + 16) as usize;
    let alpha_flat_frac =
        (flat_out[center] - flat_denoised[center]) / (flat_history[center] - flat_denoised[center]);

    // Textured region with integer MV (1.0, 0.0).
    let mut tex_denoised = vec![0.5_f32; (width * height) as usize];
    let mut tex_history = vec![0.5_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let pattern = if (row + col) % 2 == 0 { 0.45 } else { 0.55 };
            tex_denoised[(row * width + col) as usize] = pattern;
            let shifted_col = (col + 1).min(width - 1);
            tex_history[(row * width + shifted_col) as usize] = pattern - 0.5 / 255.0;
        }
    }
    let mut int_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        int_flow[block_idx * 2] = 1.0;
    }
    let tex_int_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &tex_denoised,
        &tex_history,
        &int_flow,
        &confidence,
        0,
    );
    let alpha_tex_int = (tex_int_out[center] - tex_denoised[center]) / (-0.5 / 255.0);

    // Textured region with fractional MV (0.5, 0.0): high sigma_3x3 along y, constant along x.
    let mut ramp_denoised = vec![0.5_f32; (width * height) as usize];
    let mut ramp_history = vec![0.5_f32; (width * height) as usize];
    for row in 0..height {
        let base = if row % 2 == 0 { 0.40 } else { 0.60 };
        for col in 0..width {
            ramp_denoised[(row * width + col) as usize] = base;
            ramp_history[(row * width + col) as usize] = base - 0.5 / 255.0;
        }
    }
    let tex_frac_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &ramp_denoised,
        &ramp_history,
        &frac_flow,
        &confidence,
        0,
    );
    let alpha_tex_frac = (tex_frac_out[center] - ramp_denoised[center]) / (-0.5 / 255.0);

    let detail_cap = preset.alpha_max * preset.detail_min_weight;
    assert!(
        alpha_flat_frac > detail_cap + 0.2,
        "flat region with fractional MV should keep high alpha, got {alpha_flat_frac}"
    );
    assert!(
        alpha_tex_int > detail_cap + 0.2,
        "textured region with integer MV should keep high alpha, got {alpha_tex_int}"
    );
    assert!(
        alpha_tex_frac <= detail_cap + 1e-4,
        "moving fractional texture alpha ({alpha_tex_frac}) must be damped to <= detail_cap ({detail_cap})"
    );
}

#[test]
fn resets_and_repeat_flags_behave_as_specified() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::High.preset();

    let denoised = synthetic_frame(width, height, 1, 0.3, 0.002);
    let history = synthetic_frame(width, height, 1, 0.3, -0.002);
    let zero_flow = vec![0.0_f32; blocks * 2];
    let high_conf = vec![1.0_f32; blocks];

    let no_hist = run_gpu_iir(
        width, height, 1, preset, 0.0, false, &denoised, &history, &zero_flow, &high_conf, 0,
    );
    assert_eq!(
        no_hist, denoised,
        "has_history=false must copy denoised bit-identically"
    );

    let cut_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &denoised,
        &history,
        &zero_flow,
        &high_conf,
        PAIR_FLAG_CUT,
    );
    assert_eq!(
        cut_out, denoised,
        "PAIR_FLAG_CUT must copy denoised bit-identically"
    );

    for hard_occ in [-1.0_f32, -0.99] {
        let occ_conf = vec![hard_occ; blocks];
        let occ_out = run_gpu_iir(
            width, height, 1, preset, 0.0, true, &denoised, &history, &zero_flow, &occ_conf, 0,
        );
        assert_eq!(
            occ_out, denoised,
            "hard occlusion conf={hard_occ} must copy denoised bit-identically"
        );
    }

    // Textured ramp (sigma_3x3 >= 3.77/255 >= FLAT_SIGMA_HI everywhere) disables flat rescue,
    // so conf <= conf_floor must copy denoised bit-identically everywhere.
    let mut tex_denoised = vec![0.0_f32; (width * height) as usize];
    let mut tex_history = vec![0.0_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let idx = (row * width + col) as usize;
            let val = 0.02 + col as f32 * (8.0 / 255.0);
            tex_denoised[idx] = val;
            tex_history[idx] = val - 0.5 / 255.0;
        }
    }
    let low_conf = vec![preset.conf_floor; blocks];
    let low_conf_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &tex_denoised,
        &tex_history,
        &zero_flow,
        &low_conf,
        0,
    );
    assert_eq!(
        low_conf_out, tex_denoised,
        "conf <= conf_floor on textured pixels must copy denoised bit-identically"
    );

    let mut oob_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        oob_flow[block_idx * 2] = -20.0;
    }
    let oob_out = run_gpu_iir(
        width, height, 1, preset, 0.0, true, &denoised, &history, &oob_flow, &high_conf, 0,
    );
    assert_eq!(
        oob_out[(16 * width + 2) as usize],
        denoised[(16 * width + 2) as usize],
        "out-of-bounds warp must reset alpha to 0"
    );

    let zero_conf = vec![0.0_f32; blocks];
    let repeat_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        0.0,
        true,
        &denoised,
        &history,
        &oob_flow,
        &zero_conf,
        PAIR_FLAG_REPEAT,
    );
    let expected_repeat = run_gpu_iir(
        width, height, 1, preset, 0.0, true, &denoised, &history, &zero_flow, &high_conf, 0,
    );
    let max_repeat_diff = repeat_out
        .iter()
        .zip(expected_repeat.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_repeat_diff < 1e-6,
        "PAIR_FLAG_REPEAT must override MV and conf to 1-tap (0, 0) blend, diff={max_repeat_diff}"
    );
}

#[test]
fn fade_compensation_tracks_slow_ramp_and_damps_large_flash() {
    let width = 32_u32;
    let height = 32_u32;
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::High.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let high_conf = vec![1.0_f32; blocks];

    let history = vec![0.4_f32; (width * height) as usize];
    let ramp_denoised = vec![0.4_f32 + 2.5 / 255.0; (width * height) as usize];
    let ramp_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        6.0 / 255.0,
        true,
        &ramp_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let ramp_lag = (ramp_denoised[0] - ramp_out[0]).abs();
    assert!(
        ramp_lag > 0.0 && ramp_lag <= 1.75 / 255.0 + 1e-6,
        "slow fade lag ({ramp_lag}) must be positive and capped <= FADE_DEADZONE (1.75/255)"
    );

    let flicker_denoised = vec![0.4_f32 + 1.5 / 255.0; (width * height) as usize];
    let flicker_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        6.0 / 255.0,
        true,
        &flicker_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let flicker_pull = flicker_denoised[0] - flicker_out[0];
    assert!(
        flicker_pull > 0.5 * (1.5 / 255.0),
        "coarse tile flicker below FADE_DEADZONE should be stabilized, pull={flicker_pull}"
    );

    let near_lo_denoised = vec![0.4_f32 + 4.95 / 255.0; (width * height) as usize];
    let near_hi_denoised = vec![0.4_f32 + 5.05 / 255.0; (width * height) as usize];
    let near_lo_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        6.0 / 255.0,
        true,
        &near_lo_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let near_hi_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        6.0 / 255.0,
        true,
        &near_hi_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let lag_lo = (near_lo_denoised[0] - near_lo_out[0]).abs();
    let lag_hi = (near_hi_denoised[0] - near_hi_out[0]).abs();
    assert!(
        (lag_hi - lag_lo).abs() < 0.1 / 255.0,
        "C0 fade continuity broken across FADE_MAX: lag_495={lag_lo}, lag_505={lag_hi}"
    );
    let out_step = (near_hi_out[0] - near_lo_out[0]).abs();
    assert!(
        out_step < 0.15 / 255.0,
        "output jumped across FADE_MAX (4.95 vs 5.05): out_step={out_step}"
    );

    let flash_denoised = vec![0.4_f32 + 10.0 / 255.0; (width * height) as usize];
    let flash_out = run_gpu_iir(
        width,
        height,
        1,
        preset,
        6.0 / 255.0,
        true,
        &flash_denoised,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    assert_eq!(
        flash_out, flash_denoised,
        "large exposure flash >= FADE_DAMP_END must reset w_fade to 0"
    );

    // VeryLow at clean sigma (th_mad = 1.0/255) caps fade_deadzone to th_mad so uniform
    // flicker above 1.5/255 still stabilizes instead of locking out w_pixel to 0.
    let very_low_preset = StabilizeStrength::VeryLow.preset();
    let very_low_flicker = vec![0.4_f32 + 2.0 / 255.0; (width * height) as usize];
    let very_low_out = run_gpu_iir(
        width,
        height,
        1,
        very_low_preset,
        0.0,
        true,
        &very_low_flicker,
        &history,
        &zero_flow,
        &high_conf,
        0,
    );
    let very_low_pull = very_low_flicker[0] - very_low_out[0];
    assert!(
        very_low_pull > 0.1 / 255.0,
        "VeryLow clean uniform flicker should stabilize via th_mad-capped fade_deadzone, pull={very_low_pull}"
    );
}
