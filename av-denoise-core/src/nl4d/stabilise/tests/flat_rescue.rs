use super::kernel::run_gpu_iir;
use super::reference::cpu_stabilise_iir;
use crate::engine::align::StorageAlign;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::kernels::StabiliseIirGeometry;
use crate::nl4d::stabilise::{StabilisePreset, StabilizeStrength};
use crate::testing::test_gpu_client;

fn grid_geometry(width: u32, height: u32, channels: u32) -> (StabiliseIirGeometry, usize) {
    let client = test_gpu_client();
    let grid = fine_motion_ctx(width, height, 0, StorageAlign::from_gpu_client(&client));
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    (geom, blocks)
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper runs GPU kernel and checks CPU reference parity"
)]
fn run_gpu_and_verify_parity(
    geom: &StabiliseIirGeometry,
    preset: StabilisePreset,
    sigma_est: f32,
    denoised: &[f32],
    history: &[f32],
    backward_flow: &[f32],
    confidence: &[f32],
    label: &str,
) -> Vec<f32> {
    let expected = cpu_stabilise_iir(
        geom,
        preset,
        sigma_est,
        true,
        denoised,
        history,
        backward_flow,
        confidence,
        0,
    );
    let actual = run_gpu_iir(
        geom.width,
        geom.height,
        geom.channels,
        preset,
        sigma_est,
        true,
        denoised,
        history,
        backward_flow,
        confidence,
        0,
    );
    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "{label}: GPU/CPU parity max_abs_diff={max_diff}");
    actual
}

#[test]
fn flat_surface_fb_drift_rescues_confidence_and_uses_full_3x3_mad() {
    let width = 32_u32;
    let height = 32_u32;
    let (geom, blocks) = grid_geometry(width, height, 1);
    let preset = StabilizeStrength::High.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let center = (16 * width + 16) as usize;

    let denoised = vec![0.5_f32; (width * height) as usize];
    let history = vec![0.5_f32 - 0.5 / 255.0; (width * height) as usize];

    for drift_conf in [-0.5_f32, 0.0] {
        let confidence = vec![drift_conf; blocks];
        let out = run_gpu_and_verify_parity(
            &geom,
            preset,
            0.0,
            &denoised,
            &history,
            &zero_flow,
            &confidence,
            &format!("flat rescue conf={drift_conf}"),
        );
        let alpha = (out[center] - denoised[center]) / (-0.5 / 255.0);
        assert!(
            (alpha - preset.alpha_max).abs() < 1e-4,
            "flat FB drift conf={drift_conf} must rescue to alpha_max ({}), got {alpha}",
            preset.alpha_max
        );
    }

    // Flat residual-grain patch (sigma_3x3 = 1.07/255 <= FLAT_SIGMA_LO): 9-tap VALID_DRIFT
    // 3x3 MAD (1.69/255) must stabilize the 2.4/255 center peak strongly (> 55% pull).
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

    let drift_conf = vec![-0.5_f32; blocks];
    let grain_out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &grain_denoised,
        &grain_history,
        &zero_flow,
        &drift_conf,
        "flat rescue 9-tap 3x3 MAD",
    );
    let center_pull = grain_denoised[center] - grain_out[center];
    assert!(
        center_pull > 0.55 * (2.4 / 255.0),
        "rescued flat grain peak should pull > 55% via 9-tap VALID_DRIFT MAD, pull={center_pull}"
    );
}

#[test]
fn flat_surface_hard_occlusion_oob_and_nan_never_rescue() {
    let width = 32_u32;
    let height = 32_u32;
    let (geom, blocks) = grid_geometry(width, height, 1);
    let preset = StabilizeStrength::High.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let denoised = vec![0.5_f32; (width * height) as usize];
    let history = vec![0.5_f32 - 0.5 / 255.0; (width * height) as usize];

    for hard_occ in [-1.0_f32, -0.99] {
        let confidence = vec![hard_occ; blocks];
        let out = run_gpu_and_verify_parity(
            &geom,
            preset,
            0.0,
            &denoised,
            &history,
            &zero_flow,
            &confidence,
            &format!("hard occlusion conf={hard_occ}"),
        );
        assert_eq!(
            out, denoised,
            "hard occlusion conf={hard_occ} must never rescue on flat surface"
        );
    }

    let mut oob_flow = vec![0.0_f32; blocks * 2];
    for block_idx in 0..blocks {
        oob_flow[block_idx * 2] = -64.0;
    }
    let zero_conf = vec![0.0_f32; blocks];
    let oob_out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &denoised,
        &history,
        &oob_flow,
        &zero_conf,
        "oob warp with conf=0",
    );
    assert_eq!(
        oob_out, denoised,
        "OOB warp with conf=0.0 must never rescue on flat surface"
    );

    let all_nan_conf = vec![f32::NAN; blocks];
    let all_nan_out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &denoised,
        &history,
        &zero_flow,
        &all_nan_conf,
        "all NaN confidence",
    );
    assert_eq!(
        all_nan_out, denoised,
        "all-NaN confidence must never rescue on flat surface"
    );

    // Single NaN block (4, 4) surrounded by 0.0 (VALID_DRIFT) blocks under smooth zero flow:
    // exercises the 4-block all_valid guard across pixels 14..22 x 14..22.
    let target_block = (4 * geom.blocks_x + 4) as usize;
    let mut smooth_nan_conf = vec![0.0_f32; blocks];
    smooth_nan_conf[target_block] = f32::NAN;
    let smooth_nan_out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &denoised,
        &history,
        &zero_flow,
        &smooth_nan_conf,
        "single NaN block smooth 4-block guard",
    );
    for row in 14..22 {
        for col in 14..22 {
            let idx = (row * width + col) as usize;
            assert_eq!(
                smooth_nan_out[idx], denoised[idx],
                "pixel ({col}, {row}) in 4-block NaN footprint must output exact denoised"
            );
        }
    }
    let far_px = (8 * width + 8) as usize;
    let far_alpha = (smooth_nan_out[far_px] - denoised[far_px]) / (-0.5 / 255.0);
    assert!(
        (far_alpha - preset.alpha_max).abs() < 1e-4,
        "far 0.0-conf flat pixel (8, 8) must rescue to alpha_max ({}), got {far_alpha}",
        preset.alpha_max
    );

    // Single NaN block (4, 4) with MV discontinuity snap: block pixels 16..20 x 16..20
    // snap to NaN and output exact denoised, while adjacent pixel (15, 17) rescues.
    let mut snap_flow = vec![0.0_f32; blocks * 2];
    snap_flow[target_block * 2] = 4.0;
    let snap_nan_out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &denoised,
        &history,
        &snap_flow,
        &smooth_nan_conf,
        "single NaN block MV discontinuity snap",
    );
    for row in 16..20 {
        for col in 16..20 {
            let idx = (row * width + col) as usize;
            assert_eq!(
                snap_nan_out[idx], denoised[idx],
                "snapped NaN block pixel ({col}, {row}) must output exact denoised"
            );
        }
    }
    let adj_px = (17 * width + 15) as usize;
    let adj_alpha = (snap_nan_out[adj_px] - denoised[adj_px]) / (-0.5 / 255.0);
    assert!(
        (adj_alpha - preset.alpha_max).abs() < 1e-4,
        "adjacent flat drift pixel (15, 17) must rescue to alpha_max ({}), got {adj_alpha}",
        preset.alpha_max
    );
}

#[test]
fn flat_rescue_smoothstep_transition_and_texture_cutoff() {
    let width = 32_u32;
    let height = 32_u32;
    let (geom, blocks) = grid_geometry(width, height, 1);
    let preset = StabilizeStrength::High.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let center = (16 * width + 16) as usize;

    let build_ramp = |target_sigma: f32| -> (Vec<f32>, Vec<f32>) {
        // Interior 3x3 horizontal ramp has mean == c and sigma = sqrt(2/3) * slope.
        let slope = target_sigma * 1.5_f32.sqrt();
        let mut denoised = vec![0.0_f32; (width * height) as usize];
        let mut history = vec![0.0_f32; (width * height) as usize];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) as usize;
                let val = 0.2 + col as f32 * slope;
                denoised[idx] = val;
                history[idx] = val - 0.5 / 255.0;
            }
        }
        (denoised, history)
    };

    let drift_conf = vec![-0.3_f32; blocks];

    let (den_lo, hist_lo) = build_ramp(1.2 / 255.0);
    let out_lo = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &den_lo,
        &hist_lo,
        &zero_flow,
        &drift_conf,
        "flat_w below FLAT_SIGMA_LO",
    );
    let alpha_lo = (out_lo[center] - den_lo[center]) / (-0.5 / 255.0);
    assert!(
        (alpha_lo - preset.alpha_max).abs() < 1e-4,
        "sigma=1.2/255 must give full rescue alpha_max ({}), got {alpha_lo}",
        preset.alpha_max
    );

    let (den_mid, hist_mid) = build_ramp(2.5 / 255.0);
    let out_mid = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &den_mid,
        &hist_mid,
        &zero_flow,
        &drift_conf,
        "flat_w midpoint 2.5/255",
    );
    let alpha_mid = (out_mid[center] - den_mid[center]) / (-0.5 / 255.0);
    assert!(
        (alpha_mid - 0.5 * preset.alpha_max).abs() < 1e-4,
        "sigma=2.5/255 midpoint must give 0.5 * alpha_max, got {alpha_mid}"
    );

    let (den_hi, hist_hi) = build_ramp(4.0 / 255.0);
    let out_hi = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &den_hi,
        &hist_hi,
        &zero_flow,
        &drift_conf,
        "flat_w above FLAT_SIGMA_HI",
    );
    assert_eq!(
        out_hi[center], den_hi[center],
        "sigma=4.0/255 >= FLAT_SIGMA_HI must give exact zero rescue"
    );

    // Dominance of fmax(w_conf_base, flat_w) in both directions.
    let conf_half = vec![0.54_f32; blocks];
    let out_flat_wins = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &den_lo,
        &hist_lo,
        &zero_flow,
        &conf_half,
        "flat_w=1.0 dominates w_conf_base=0.5",
    );
    let alpha_flat_wins = (out_flat_wins[center] - den_lo[center]) / (-0.5 / 255.0);
    assert!(
        (alpha_flat_wins - preset.alpha_max).abs() < 1e-4,
        "flat_w=1.0 must dominate w_conf_base=0.5, got {alpha_flat_wins}"
    );

    let conf_three_quarter = vec![0.66_f32; blocks];
    let out_base_wins = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &den_mid,
        &hist_mid,
        &zero_flow,
        &conf_three_quarter,
        "w_conf_base=0.75 dominates flat_w=0.5",
    );
    let alpha_base_wins = (out_base_wins[center] - den_mid[center]) / (-0.5 / 255.0);
    assert!(
        (alpha_base_wins - 0.75 * preset.alpha_max).abs() < 1e-4,
        "w_conf_base=0.75 must dominate flat_w=0.5, got {alpha_base_wins}"
    );
}

#[test]
fn flat_disocclusion_same_class_mad_rejects_edge_and_corner_without_dilution() {
    let width = 32_u32;
    let height = 32_u32;
    let (geom, blocks) = grid_geometry(width, height, 1);
    let preset = StabilizeStrength::High.preset();
    let denoised = vec![0.4_f32; (width * height) as usize];

    // Part A: 4-workgroup-straddling block (4, 4) under smooth zero flow (VALID_DRIFT
    // footprint 14..22 x 14..22 surrounded by matching VALID_HIGH pixels).
    let zero_flow = vec![0.0_f32; blocks * 2];
    let mut conf_a = vec![1.0_f32; blocks];
    conf_a[(4 * geom.blocks_x + 4) as usize] = -0.3;

    let mut history_a = vec![0.4_f32 - 0.5 / 255.0; (width * height) as usize];
    for row in 14..22 {
        for col in 14..22 {
            history_a[(row * width + col) as usize] = 0.4 + 5.0 / 255.0;
        }
    }

    for sigma_est in [0.0_f32, 1.12 / 255.0] {
        let out = run_gpu_and_verify_parity(
            &geom,
            preset,
            sigma_est,
            &denoised,
            &history_a,
            &zero_flow,
            &conf_a,
            &format!("flat disocclusion Part A sigma={sigma_est}"),
        );
        for (label, col, row) in [
            ("VALID_DRIFT corner", 14_u32, 14_u32),
            ("VALID_DRIFT edge", 14_u32, 17_u32),
            ("VALID_DRIFT interior", 17_u32, 17_u32),
        ] {
            let idx = (row * width + col) as usize;
            assert_eq!(
                out[idx], denoised[idx],
                "{label} ({col}, {row}) at sigma={sigma_est} must reject 5/255 disocclusion"
            );
        }
        for (label, col, row) in [
            ("VALID_HIGH edge", 13_u32, 17_u32),
            ("VALID_HIGH corner", 13_u32, 13_u32),
        ] {
            let idx = (row * width + col) as usize;
            let alpha = (out[idx] - denoised[idx]) / (-0.5 / 255.0);
            assert!(
                (alpha - preset.alpha_max).abs() < 1e-4,
                "{label} ({col}, {row}) at sigma={sigma_est} must keep alpha_max, got {alpha}"
            );
        }
    }

    // Part B: 16x16 workgroup halo seam directly at x = 15 | 16 via MV discontinuity snap.
    let mut flow_b = vec![0.0_f32; blocks * 2];
    let mut conf_b = vec![1.0_f32; blocks];
    for by in 0..geom.blocks_y {
        for bx in 4..geom.blocks_x {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            flow_b[block_idx * 2] = 1.0;
            conf_b[block_idx] = -0.3;
        }
    }
    let mut history_b = vec![0.4_f32 - 0.5 / 255.0; (width * height) as usize];
    for row in 0..height {
        for col in 16..width {
            history_b[(row * width + col) as usize] = 0.4 + 5.0 / 255.0;
        }
    }

    let out_b = run_gpu_and_verify_parity(
        &geom,
        preset,
        1.12 / 255.0,
        &denoised,
        &history_b,
        &flow_b,
        &conf_b,
        "flat disocclusion Part B workgroup halo seam",
    );
    let drift_seam = (17 * width + 16) as usize;
    let high_seam = (17 * width + 15) as usize;
    assert_eq!(
        out_b[drift_seam], denoised[drift_seam],
        "VALID_DRIFT workgroup seam pixel (16, 17) must reject 5/255 disocclusion"
    );
    let alpha_high_seam = (out_b[high_seam] - denoised[high_seam]) / (-0.5 / 255.0);
    assert!(
        (alpha_high_seam - preset.alpha_max).abs() < 1e-4,
        "VALID_HIGH workgroup seam pixel (15, 17) must keep alpha_max, got {alpha_high_seam}"
    );
}

#[test]
fn disoccluded_drift_wake_does_not_corrupt_tile_fade() {
    let width = 32_u32;
    let height = 32_u32;
    let (geom, blocks) = grid_geometry(width, height, 1);
    let preset = StabilizeStrength::High.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let denoised = vec![0.4_f32; (width * height) as usize];

    let mut confidence = vec![1.0_f32; blocks];
    for by in 0..geom.blocks_y {
        for bx in 0..2 {
            confidence[(by * geom.blocks_x + bx) as usize] = -0.3;
        }
    }

    // Under smooth zero flow 4-block min_conf, x in 0..10 (160 px in WG (0, 0)) are
    // VALID_DRIFT and x in 10..16 (96 px >= FADE_MIN_PIXELS) are VALID_HIGH.
    let mut history = vec![0.4_f32 - 0.5 / 255.0; (width * height) as usize];
    for row in 0..height {
        for col in 0..10 {
            history[(row * width + col) as usize] = 0.4 + 40.0 / 255.0;
        }
    }

    let out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &denoised,
        &history,
        &zero_flow,
        &confidence,
        "disoccluded drift wake tile fade isolation",
    );
    let high_px = (8 * width + 12) as usize;
    let wake_px = (8 * width + 4) as usize;
    let alpha_high = (out[high_px] - denoised[high_px]) / (-0.5 / 255.0);
    assert!(
        (alpha_high - preset.alpha_max).abs() < 1e-4,
        "VALID_HIGH pixel (12, 8) must keep alpha_max without fade corruption, got {alpha_high}"
    );
    assert_eq!(
        out[wake_px], denoised[wake_px],
        "disoccluded 40/255 wake pixel (4, 8) must output exact denoised"
    );
}

#[test]
fn chroma_joint_flatness_blocks_rescue_on_single_lane_edge() {
    let width = 32_u32;
    let height = 32_u32;
    let (geom, blocks) = grid_geometry(width, height, 2);
    let preset = StabilizeStrength::High.preset();
    let zero_flow = vec![0.0_f32; blocks * 2];
    let drift_conf = vec![-0.3_f32; blocks];

    // Case A: flat Cb paired with textured Cr ramp (sigma_cr >= 3.77/255 >= FLAT_SIGMA_HI)
    // must keep flat_w == 0 on both channels.
    let mut edge_denoised = vec![0.0_f32; (width * height * 2) as usize];
    let mut edge_history = vec![0.0_f32; (width * height * 2) as usize];
    for row in 0..height {
        for col in 0..width {
            let px = (row * width + col) as usize;
            let cr_val = 0.02 + col as f32 * (8.0 / 255.0);
            edge_denoised[px * 2] = 0.5;
            edge_denoised[px * 2 + 1] = cr_val;
            edge_history[px * 2] = 0.5 - 0.5 / 255.0;
            edge_history[px * 2 + 1] = cr_val - 0.5 / 255.0;
        }
    }
    let edge_out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &edge_denoised,
        &edge_history,
        &zero_flow,
        &drift_conf,
        "chroma single-lane Cr edge blocks rescue",
    );
    assert_eq!(
        edge_out, edge_denoised,
        "Cr edge >= FLAT_SIGMA_HI must block flat rescue on both Cb and Cr"
    );

    // Case B: both Cb and Cr flat -> both lanes rescue to alpha_max.
    let flat_denoised = vec![0.5_f32; (width * height * 2) as usize];
    let flat_history = vec![0.5_f32 - 0.5 / 255.0; (width * height * 2) as usize];
    let flat_out = run_gpu_and_verify_parity(
        &geom,
        preset,
        0.0,
        &flat_denoised,
        &flat_history,
        &zero_flow,
        &drift_conf,
        "chroma both lanes flat rescues",
    );
    let center_px = (16 * width + 16) as usize;
    for lane in 0..2 {
        let idx = center_px * 2 + lane;
        let alpha = (flat_out[idx] - flat_denoised[idx]) / (-0.5 / 255.0);
        assert!(
            (alpha - preset.alpha_max).abs() < 1e-4,
            "flat chroma lane {lane} must rescue to alpha_max ({}), got {alpha}",
            preset.alpha_max
        );
    }
}
