use super::{active_trit_count, ar1_noise, gaussian_noise};
use crate::motion::flow::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE, FLOW_L0_ALPHA};
use crate::motion::flow::guide::{GuideLayout, GuideRing, build_guide_frame};
use crate::testing::test_gpu_client;

fn luma_perceptual_cpu(value: f32) -> f32 {
    (1.0 + FLOW_L0_ALPHA * value.max(0.0)).ln() / (1.0 + FLOW_L0_ALPHA).ln()
}

#[test]
fn guide_layout_scales_depth_for_1080p_and_4k_and_handles_odd_dims() {
    for &(width, height, expected_levels) in &[
        (16u32, 16u32, 3usize),
        (33, 17, 3),
        (70, 45, 3),
        (1920, 1080, 3),
        (3840, 2160, 4),
    ] {
        let layout = GuideLayout::new(width, height);
        assert_eq!(layout.coarse_levels().len(), expected_levels);
        assert_eq!(layout.has_l4(), expected_levels == 4);
        assert_eq!(
            (layout.l1().width, layout.l1().height),
            (width.div_ceil(4).max(1), height.div_ceil(4).max(1))
        );
    }
}

#[test]
fn perceptual_prefilter_expands_dark_edge_and_preserves_1px_ink_line() {
    let client = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let mut plane = vec![20.0_f32 / 255.0; (width * height) as usize];
    for y in 0..height {
        for x in 32..width {
            plane[(y * width + x) as usize] = 24.0_f32 / 255.0;
        }
    }

    let layout = GuideLayout::new(width, height);
    let mut ring = GuideRing::new(&client, &layout).expect("guide ring allocation");
    let input = client.upload(&plane).expect("upload dark step");
    build_guide_frame(
        &client,
        &input,
        0,
        &layout,
        &mut ring,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build guide frame");

    let l0: Vec<f32> = client.read(&ring.slot(0).l0).expect("read L0");
    let left_val = l0[(32 * width + 16) as usize];
    let right_val = l0[(32 * width + 48) as usize];
    let dark_delta = (right_val - left_val).abs();
    let midtone_delta = (luma_perceptual_cpu(132.0 / 255.0) - luma_perceptual_cpu(128.0 / 255.0)).abs();
    assert!(
        dark_delta >= 3.5 * midtone_delta,
        "dark step {dark_delta} must expand >= 3.5x relative to midtone step {midtone_delta}"
    );

    // 1-px anime ink line (0.08 on 0.75 cel).
    let mut ink_plane = vec![0.75f32; (width * height) as usize];
    for y in 0..height {
        ink_plane[(y * width + 32) as usize] = 0.08;
    }

    let ink_buf = client.upload(&ink_plane).expect("upload ink plane");
    build_guide_frame(
        &client,
        &ink_buf,
        1,
        &layout,
        &mut ring,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build ink guide");

    let ink_l0: Vec<f32> = client.read(&ring.slot(1).l0).expect("read ink L0");
    let line_l0 = ink_l0[(32 * width + 32) as usize];
    let cel_l0 = ink_l0[(32 * width + 16) as usize];
    assert!(
        cel_l0 - line_l0 > 0.45,
        "1-px ink line must survive bilateral prefilter: cel={cel_l0}, line={line_l0}"
    );

    let ink_pyr: Vec<f32> = client.read(&ring.slot(1).pyramid_luma).expect("read ink L1");
    let l1_width = layout.l1().width;
    let line_l1 = ink_pyr[(8 * l1_width + 8) as usize];
    let cel_l1 = ink_pyr[(8 * l1_width + 4) as usize];
    assert!(
        cel_l1 - line_l1 > 0.08,
        "1-px ink line must survive into L1: cel={cel_l1}, line={line_l1}"
    );
}

#[test]
fn ternary_census_is_quiet_on_heavy_flat_grain_and_active_on_dark_edge() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 128u32);
    let layout = GuideLayout::new(width, height);
    let mut ring = GuideRing::new(&client, &layout).expect("guide ring allocation");
    let l1_count = (layout.l1().width * layout.l1().height) as usize;

    for (idx, &grain) in [2.0f32, 6.0, 12.0, 20.0].iter().enumerate() {
        let noise = gaussian_noise((width * height) as usize, grain / 255.0, 100 + idx as u32);
        let plane: Vec<f32> = noise.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
        let buf = client.upload(&plane).expect("upload flat grain");
        build_guide_frame(
            &client,
            &buf,
            0,
            &layout,
            &mut ring,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("build flat grain guide");

        let census: Vec<u32> = client.read(&ring.slot(0).pyramid_census).expect("read census");
        let quiet_blocks = census[..l1_count]
            .iter()
            .filter(|&&desc| active_trit_count(desc) <= 2)
            .count();
        let quiet_ratio = quiet_blocks as f32 / l1_count as f32;
        assert!(
            quiet_ratio >= 0.92,
            "grain {grain}/255: expected >= 92% quiet Census blocks, got {:.1}%",
            quiet_ratio * 100.0
        );
    }

    // Compare dark 20->24 edge against bright 120->220 edge: identical Census descriptors on the seam.
    let make_edge = |low: f32, high: f32| -> Vec<f32> {
        let mut data = vec![low; (width * height) as usize];
        for y in 0..height {
            for x in (width / 2)..width {
                data[(y * width + x) as usize] = high;
            }
        }
        data
    };

    let dark_buf = client
        .upload(&make_edge(20.0 / 255.0, 24.0 / 255.0))
        .expect("upload dark");
    let bright_buf = client
        .upload(&make_edge(120.0 / 255.0, 220.0 / 255.0))
        .expect("upload bright");
    build_guide_frame(
        &client,
        &dark_buf,
        0,
        &layout,
        &mut ring,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build dark edge");
    build_guide_frame(
        &client,
        &bright_buf,
        1,
        &layout,
        &mut ring,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build bright edge");

    let dark_census: Vec<u32> = client
        .read(&ring.slot(0).pyramid_census)
        .expect("read dark census");
    let bright_census: Vec<u32> = client
        .read(&ring.slot(1).pyramid_census)
        .expect("read bright census");
    let l1_w = layout.l1().width;
    let l1_h = layout.l1().height;
    let seam_x = l1_w / 2;
    let mut active_seam = 0usize;
    let mut matching_seam = 0usize;
    for y in 2..(l1_h - 2) {
        let idx = (y * l1_w + seam_x) as usize;
        if active_trit_count(dark_census[idx]) >= 4 {
            active_seam += 1;
        }
        if dark_census[idx] == bright_census[idx] {
            matching_seam += 1;
        }
    }

    let seam_rows = (l1_h - 4) as usize;
    assert!(
        active_seam * 10 >= seam_rows * 9,
        "expected >= 90% active dark edge blocks, got {active_seam}/{seam_rows}"
    );
    assert!(
        matching_seam * 10 >= seam_rows * 9,
        "expected >= 90% identical dark vs bright edge Census bits, got {matching_seam}/{seam_rows}"
    );
}

#[test]
fn guide_build_handles_small_and_odd_frames_without_nans() {
    let client = test_gpu_client();
    for &(width, height) in &[(16u32, 16u32), (33, 17), (70, 45)] {
        let plane: Vec<f32> = (0..(width * height))
            .map(|i| ((i * 37) % 256) as f32 / 255.0)
            .collect();
        let layout = GuideLayout::new(width, height);
        let mut ring = GuideRing::new(&client, &layout).expect("guide ring allocation");
        let buf = client.upload(&plane).expect("upload odd plane");
        build_guide_frame(
            &client,
            &buf,
            0,
            &layout,
            &mut ring,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("build odd guide");

        let l0: Vec<f32> = client.read(&ring.slot(0).l0).expect("read odd L0");
        let pyr: Vec<f32> = client.read(&ring.slot(0).pyramid_luma).expect("read odd pyramid");
        assert!(l0.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(pyr.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}

#[test]
fn adaptive_bilateral_preserves_sigma_under_dark_and_coarse_ar1_grain() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 128u32);
    let layout = GuideLayout::new(width, height);
    let mut ring = GuideRing::new(&client, &layout).expect("guide ring allocation");
    let l1_w = layout.l1().width as usize;
    let l1_h = layout.l1().height as usize;
    let l1_count = l1_w * l1_h;

    let cases: [(&str, f32, f32, f32, u32); 8] = [
        ("dark_white_6", 26.0 / 255.0, 6.0 / 255.0, 0.0, 301),
        ("dark_white_12", 26.0 / 255.0, 12.0 / 255.0, 0.0, 302),
        ("dark_white_20", 26.0 / 255.0, 20.0 / 255.0, 0.0, 303),
        ("mid_white_0.08", 0.5, 0.08, 0.0, 304),
        ("mid_white_0.12", 0.5, 0.12, 0.0, 305),
        ("mid_ar1_0.04", 0.5, 0.04, 0.5, 306),
        ("mid_ar1_0.08", 0.5, 0.08, 0.5, 307),
        ("mid_ar1_0.12", 0.5, 0.12, 0.5, 308),
    ];

    for (label, base, sigma, rho, seed) in cases {
        let noise = if rho > 0.0 {
            ar1_noise(width, height, sigma, rho, seed)
        } else {
            gaussian_noise((width * height) as usize, sigma, seed)
        };
        let plane: Vec<f32> = noise
            .into_iter()
            .map(|sample| (base + sample).clamp(0.0, 1.0))
            .collect();
        let buf = client.upload(&plane).expect("upload grain plane");
        build_guide_frame(
            &client,
            &buf,
            0,
            &layout,
            &mut ring,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("build grain guide");

        let pyr_luma: Vec<f32> = client.read(&ring.slot(0).pyramid_luma).expect("read L1 luma");
        let pyr_sigma: Vec<f32> = client.read(&ring.slot(0).pyramid_sigma).expect("read L1 sigma");
        let pyr_census: Vec<u32> = client.read(&ring.slot(0).pyramid_census).expect("read L1 census");

        let mut interior_luma = Vec::new();
        let mut interior_sigma = Vec::new();
        for row in 2..(l1_h - 2) {
            for col in 2..(l1_w - 2) {
                let idx = row * l1_w + col;
                interior_luma.push(pyr_luma[idx]);
                interior_sigma.push(pyr_sigma[idx]);
            }
        }

        let mean = interior_luma.iter().sum::<f32>() / interior_luma.len() as f32;
        let variance = interior_luma
            .iter()
            .map(|&value| (value - mean) * (value - mean))
            .sum::<f32>()
            / interior_luma.len() as f32;
        let empirical_l1_std = variance.sqrt();

        interior_sigma.sort_by(f32::total_cmp);
        let median_sigma = interior_sigma[interior_sigma.len() / 2];

        assert!(
            median_sigma > 0.5 * empirical_l1_std && median_sigma < 2.5 * empirical_l1_std,
            "{label}: median pyramid_sigma {median_sigma:.5} out of range for empirical L1 std \
             {empirical_l1_std:.5}"
        );

        let quiet_blocks = pyr_census[..l1_count]
            .iter()
            .filter(|&&desc| active_trit_count(desc) <= 2)
            .count();
        let quiet_ratio = quiet_blocks as f32 / l1_count as f32;
        assert!(
            quiet_ratio >= 0.92,
            "{label}: expected >= 92% quiet Census blocks, got {:.1}% (median_sigma={median_sigma:.5}, \
             empirical_l1_std={empirical_l1_std:.5})",
            quiet_ratio * 100.0
        );
    }
}

#[test]
fn guide_prefilter_handles_all_black_and_extreme_noise_without_nans() {
    let client = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let layout = GuideLayout::new(width, height);
    let mut ring = GuideRing::new(&client, &layout).expect("guide ring allocation");
    let l1_count = (layout.l1().width * layout.l1().height) as usize;

    let black_plane = vec![0.0_f32; (width * height) as usize];
    let black_buf = client.upload(&black_plane).expect("upload black plane");
    build_guide_frame(
        &client,
        &black_buf,
        0,
        &layout,
        &mut ring,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build black guide");

    let black_l0: Vec<f32> = client.read(&ring.slot(0).l0).expect("read black L0");
    let black_luma: Vec<f32> = client.read(&ring.slot(0).pyramid_luma).expect("read black L1");
    let black_sigma: Vec<f32> = client
        .read(&ring.slot(0).pyramid_sigma)
        .expect("read black sigma");
    assert!(black_l0.iter().all(|value| value.is_finite()));
    assert!(black_luma.iter().all(|value| value.is_finite()));
    assert!(
        black_sigma[..l1_count].iter().all(|&value| value == 0.0),
        "all-black frame must produce exact 0.0 pyramid_sigma"
    );

    let extreme_noise = gaussian_noise((width * height) as usize, 0.25, 404);
    let extreme_plane: Vec<f32> = extreme_noise
        .into_iter()
        .map(|sample| (0.5 + sample).clamp(0.0, 1.0))
        .collect();
    let extreme_buf = client.upload(&extreme_plane).expect("upload extreme noise");
    build_guide_frame(
        &client,
        &extreme_buf,
        1,
        &layout,
        &mut ring,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build extreme noise guide");

    let ext_l0: Vec<f32> = client.read(&ring.slot(1).l0).expect("read extreme L0");
    let ext_luma: Vec<f32> = client.read(&ring.slot(1).pyramid_luma).expect("read extreme L1");
    let mut ext_sigma: Vec<f32> = client
        .read(&ring.slot(1).pyramid_sigma)
        .expect("read extreme sigma");
    assert!(ext_l0.iter().all(|value| value.is_finite()));
    assert!(ext_luma.iter().all(|value| value.is_finite()));
    assert!(ext_sigma.iter().all(|value| value.is_finite()));

    let mut l1_sigmas = ext_sigma.drain(..l1_count).collect::<Vec<_>>();
    l1_sigmas.sort_by(f32::total_cmp);
    let median_sigma = l1_sigmas[l1_sigmas.len() / 2];
    assert!(
        median_sigma > 0.02,
        "extreme noise sigma=0.25 must produce median pyramid_sigma > 0.02, got {median_sigma:.5}"
    );
}
