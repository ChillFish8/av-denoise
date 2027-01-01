use super::{active_trit_count, ar1_noise, gaussian_noise, pack_native_chroma};
use crate::SampleFormat;
use crate::gpu::WORD_BYTES;
use crate::gpu::shader_index::{
    FLOW_GUIDE_PREFILTER,
    FLOW_GUIDE_PREFILTER_WG16X8,
    FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST,
    FLOW_GUIDE_PREFILTER_WG16X16_SUBL1,
};
use crate::motion::chroma_map::Subsampling;
use crate::motion::flow::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE, FLOW_L0_ALPHA};
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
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
    let ring = GuideRing::new(&client, &layout, false).expect("guide ring allocation");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let input = client.upload(&plane).expect("upload dark step");
    build_guide_frame(
        &client,
        &input,
        0,
        None,
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build guide frame");

    let l0_packed: Vec<u32> = client.read(&ring.slot(0).l0).expect("read L0");
    let l0 = crate::motion::flow::guide::unpack_l0_unorm16x2_host(&l0_packed, width, height);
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
        Some(0),
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build ink guide");

    let ink_l0_packed: Vec<u32> = client.read(&ring.slot(1).l0).expect("read ink L0");
    let ink_l0 = crate::motion::flow::guide::unpack_l0_unorm16x2_host(&ink_l0_packed, width, height);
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
    let ring = GuideRing::new(&client, &layout, false).expect("guide ring allocation");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let l1_count = (layout.l1().width * layout.l1().height) as usize;

    for (idx, &grain) in [2.0f32, 6.0, 12.0, 20.0].iter().enumerate() {
        let noise = gaussian_noise((width * height) as usize, grain / 255.0, 100 + idx as u32);
        let plane: Vec<f32> = noise.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
        let buf = client.upload(&plane).expect("upload flat grain");
        build_guide_frame(
            &client,
            &buf,
            0,
            None,
            &layout,
            &ring,
            ChromaInput::None,
            &placeholder,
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
        None,
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build dark edge");
    build_guide_frame(
        &client,
        &bright_buf,
        1,
        Some(0),
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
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
        let ring = GuideRing::new(&client, &layout, false).expect("guide ring allocation");
        let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
        let buf = client.upload(&plane).expect("upload odd plane");
        build_guide_frame(
            &client,
            &buf,
            0,
            None,
            &layout,
            &ring,
            ChromaInput::None,
            &placeholder,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("build odd guide");

        let l0_packed: Vec<u32> = client.read(&ring.slot(0).l0).expect("read odd L0");
        let l0 = crate::motion::flow::guide::unpack_l0_unorm16x2_host(&l0_packed, width, height);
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
    let ring = GuideRing::new(&client, &layout, false).expect("guide ring allocation");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let l1_w = layout.l1().width as usize;
    let l1_h = layout.l1().height as usize;
    let l1_count = l1_w * l1_h;

    let cases: [(&str, f32, f32, f32, u32); 9] = [
        ("dark_white_6", 26.0 / 255.0, 6.0 / 255.0, 0.0, 301),
        ("dark_white_12", 26.0 / 255.0, 12.0 / 255.0, 0.0, 302),
        ("dark_white_20", 26.0 / 255.0, 20.0 / 255.0, 0.0, 303),
        ("mid_white_0.08", 0.5, 0.08, 0.0, 304),
        ("mid_white_0.12", 0.5, 0.12, 0.0, 305),
        ("mid_ar1_0.04", 0.5, 0.04, 0.5, 306),
        ("mid_ar1_0.08", 0.5, 0.08, 0.5, 307),
        ("mid_ar1_0.12", 0.5, 0.12, 0.5, 308),
        ("mid_ar1_0.75", 0.5, 10.0 / 255.0, 0.75, 309),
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
            None,
            &layout,
            &ring,
            ChromaInput::None,
            &placeholder,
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
        let n = interior_sigma.len();
        assert!(
            quiet_ratio >= 0.92,
            "{label}: expected >= 92% quiet Census blocks, got {:.1}% (p10={:.5} p25={:.5} p50={:.5} p90={:.5}, \
             empirical_l1_std={empirical_l1_std:.5})",
            quiet_ratio * 100.0,
            interior_sigma[n / 10],
            interior_sigma[n / 4],
            median_sigma,
            interior_sigma[n * 9 / 10],
        );
    }
}

#[test]
fn fbm_texture_under_light_noise_preserves_low_sigma_and_active_census() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 96u32);
    let layout = GuideLayout::new(width, height);
    let ring = GuideRing::new(&client, &layout, false).expect("guide ring allocation");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let l1_count = (layout.l1().width * layout.l1().height) as usize;

    let base = crate::testing::models::fbm_texture(width, height, 11);
    let noise = gaussian_noise((width * height) as usize, 2.0 / 255.0, 77);
    let plane: Vec<f32> = base
        .into_iter()
        .zip(noise)
        .map(|(pixel, n)| (pixel + n).clamp(0.0, 1.0))
        .collect();
    let plane_buf = client.upload(&plane).expect("upload fbm plane");
    build_guide_frame(
        &client,
        &plane_buf,
        0,
        None,
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build guide frame");

    let mut pyr_sigma: Vec<f32> = client.read(&ring.slot(0).pyramid_sigma).expect("read sigma");
    let pyr_census: Vec<u32> = client.read(&ring.slot(0).pyramid_census).expect("read census");

    let l1_sigmas = &mut pyr_sigma[..l1_count];
    l1_sigmas.sort_by(f32::total_cmp);
    let median_sigma = l1_sigmas[l1_count / 2];
    let p90_sigma = l1_sigmas[l1_count * 9 / 10];
    assert!(
        median_sigma < 0.004 && p90_sigma < 0.040,
        "fbm_texture + 2/255 noise inflated pyramid_sigma: median={median_sigma:.5} p90={p90_sigma:.5}"
    );

    let active_blocks = pyr_census[..l1_count]
        .iter()
        .filter(|&&desc| active_trit_count(desc) >= 6)
        .count();
    let active_ratio = active_blocks as f32 / l1_count as f32;
    assert!(
        active_ratio >= 0.70,
        "fbm_texture + 2/255 noise lost Census activity: active_ratio={:.1}% (median_sigma={median_sigma:.5})",
        active_ratio * 100.0
    );
}

#[test]
fn guide_prefilter_handles_all_black_and_extreme_noise_without_nans() {
    let client = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let layout = GuideLayout::new(width, height);
    let ring = GuideRing::new(&client, &layout, false).expect("guide ring allocation");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let l1_count = (layout.l1().width * layout.l1().height) as usize;

    let black_plane = vec![0.0_f32; (width * height) as usize];
    let black_buf = client.upload(&black_plane).expect("upload black plane");
    build_guide_frame(
        &client,
        &black_buf,
        0,
        None,
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build black guide");

    let black_l0_packed: Vec<u32> = client.read(&ring.slot(0).l0).expect("read black L0");
    let black_l0 = crate::motion::flow::guide::unpack_l0_unorm16x2_host(&black_l0_packed, width, height);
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
        Some(0),
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build extreme noise guide");

    let ext_l0_packed: Vec<u32> = client.read(&ring.slot(1).l0).expect("read extreme L0");
    let ext_l0 = crate::motion::flow::guide::unpack_l0_unorm16x2_host(&ext_l0_packed, width, height);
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

#[test]
fn chroma_l1_downsample_handles_420_422_444_odd_dims_and_formats() {
    let client = test_gpu_client();
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");

    let subsamplings = [
        Subsampling {
            shift_x: 1,
            shift_y: 1,
        },
        Subsampling {
            shift_x: 1,
            shift_y: 0,
        },
        Subsampling {
            shift_x: 0,
            shift_y: 0,
        },
    ];
    let dims = [(64u32, 48u32), (33, 17), (70, 45), (16, 16), (65, 65)];
    let formats = [
        SampleFormat::U8,
        SampleFormat::U16 { depth: 10 },
        SampleFormat::U16 { depth: 12 },
        SampleFormat::F32,
    ];

    for sub in subsamplings {
        for &(width, height) in &dims {
            let layout = GuideLayout::new(width, height);
            let ring = GuideRing::new(&client, &layout, true).expect("chroma guide ring");
            let luma = vec![0.5_f32; (width * height) as usize];
            let luma_buf = client.upload(&luma).expect("upload luma");
            let chroma_w = width.div_ceil(1 << sub.shift_x);
            let chroma_h = height.div_ceil(1 << sub.shift_y);

            for format in formats {
                let mut cb_norm = Vec::with_capacity((chroma_w * chroma_h) as usize);
                let mut cr_norm = Vec::with_capacity((chroma_w * chroma_h) as usize);
                let max_val = format.max_value();
                for cy in 0..chroma_h {
                    for cx in 0..chroma_w {
                        let raw_cb = 0.2 + 0.6 * (cx as f32 / chroma_w.max(1) as f32);
                        let raw_cr = 0.8 - 0.6 * (cy as f32 / chroma_h.max(1) as f32);
                        let (q_cb, q_cr) = match format {
                            SampleFormat::F32 => (raw_cb, raw_cr),
                            _ => (
                                (raw_cb * max_val).round() / max_val,
                                (raw_cr * max_val).round() / max_val,
                            ),
                        };
                        cb_norm.push(q_cb);
                        cr_norm.push(q_cr);
                    }
                }

                let cb_buf = client
                    .upload(&pack_native_chroma(&cb_norm, format))
                    .expect("upload cb");
                let cr_buf = client
                    .upload(&pack_native_chroma(&cr_norm, format))
                    .expect("upload cr");

                build_guide_frame(
                    &client,
                    &luma_buf,
                    0,
                    None,
                    &layout,
                    &ring,
                    ChromaInput::Planes {
                        cb: &cb_buf,
                        cr: &cr_buf,
                        format,
                        subsampling: sub,
                    },
                    &placeholder,
                    CENSUS_TAU_MIN,
                    CENSUS_TAU_SCALE,
                )
                .expect("build chroma guide");

                let pyr_words: Vec<u32> = client
                    .read(ring.slot(0).pyramid_chroma.as_ref().expect("chroma buf"))
                    .expect("read pyramid_chroma");

                // Verify L1 against CPU box average.
                let l1 = layout.l1();
                let step_x = 4 >> sub.shift_x;
                let step_y = 4 >> sub.shift_y;
                let mut cpu_l1 = Vec::with_capacity((l1.width * l1.height) as usize);
                for by in 0..l1.height {
                    for bx in 0..l1.width {
                        let x0 = bx * step_x;
                        let x1 = (x0 + step_x).min(chroma_w);
                        let y0 = by * step_y;
                        let y1 = (y0 + step_y).min(chroma_h);
                        let mut cb_sum = 0.0_f32;
                        let mut cr_sum = 0.0_f32;
                        let mut count = 0.0_f32;
                        for cy in y0..y1 {
                            for cx in x0..x1 {
                                let idx = (cy * chroma_w + cx) as usize;
                                cb_sum += cb_norm[idx];
                                cr_sum += cr_norm[idx];
                                count += 1.0;
                            }
                        }
                        let exp_cb = cb_sum / count;
                        let exp_cr = cr_sum / count;
                        cpu_l1.push((exp_cb, exp_cr));

                        let packed = pyr_words[(by * l1.width + bx) as usize];
                        let got_cb = (packed & 0xFFFF) as f32 / 65535.0;
                        let got_cr = (packed >> 16) as f32 / 65535.0;
                        assert!(
                            (got_cb - exp_cb).abs() <= 1.5e-4 && (got_cr - exp_cr).abs() <= 1.5e-4,
                            "sub={sub:?} {width}x{height} {format:?} L1 ({bx},{by}): \
                             got ({got_cb:.5},{got_cr:.5}) vs expected ({exp_cb:.5},{exp_cr:.5})"
                        );
                    }
                }

                // Verify L2 against 2x2 box average of L1.
                let l2 = layout.coarse_levels()[1];
                for dy in 0..l2.height {
                    for dx in 0..l2.width {
                        let x0 = (dx * 2).min(l1.width - 1);
                        let x1 = (dx * 2 + 1).min(l1.width - 1);
                        let y0 = (dy * 2).min(l1.height - 1);
                        let y1 = (dy * 2 + 1).min(l1.height - 1);
                        let p00 = cpu_l1[(y0 * l1.width + x0) as usize];
                        let p01 = cpu_l1[(y0 * l1.width + x1) as usize];
                        let p10 = cpu_l1[(y1 * l1.width + x0) as usize];
                        let p11 = cpu_l1[(y1 * l1.width + x1) as usize];
                        let exp_cb = 0.25 * (p00.0 + p01.0 + p10.0 + p11.0);
                        let exp_cr = 0.25 * (p00.1 + p01.1 + p10.1 + p11.1);
                        let packed = pyr_words[(l2.offset_words + dy * l2.width + dx) as usize];
                        let got_cb = (packed & 0xFFFF) as f32 / 65535.0;
                        let got_cr = (packed >> 16) as f32 / 65535.0;
                        assert!(
                            (got_cb - exp_cb).abs() <= 1.5e-4 && (got_cr - exp_cr).abs() <= 1.5e-4,
                            "sub={sub:?} {width}x{height} {format:?} L2 ({dx},{dy}): \
                             got ({got_cb:.5},{got_cr:.5}) vs expected ({exp_cb:.5},{exp_cr:.5})"
                        );
                    }
                }

                // Verify all tail chroma_sigma_l1 words are finite and non-negative.
                let sigma_offset = layout.chroma_sigma_offset() as usize;
                for &bits in &pyr_words[sigma_offset..] {
                    let sigma = f32::from_bits(bits);
                    assert!(
                        sigma.is_finite() && sigma >= 0.0,
                        "sub={sub:?} {width}x{height} {format:?}: invalid chroma_sigma {sigma}"
                    );
                }
            }
        }
    }

    // Verify noisy 20/255 chroma sigma_c_l1 estimate and ChromaInput::DuplicateLast bit-exact copy.
    let (width, height) = (128u32, 128u32);
    let sub420 = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let layout = GuideLayout::new(width, height);
    let ring = GuideRing::new(&client, &layout, true).expect("noisy chroma ring");
    let luma_buf = client
        .upload(&vec![0.5_f32; (width * height) as usize])
        .expect("luma");
    let chroma_len = ((width / 2) * (height / 2)) as usize;
    let cb_noisy: Vec<f32> = gaussian_noise(chroma_len, 20.0 / 255.0, 601)
        .into_iter()
        .map(|n| (0.5 + n).clamp(0.0, 1.0))
        .collect();
    let cr_noisy: Vec<f32> = gaussian_noise(chroma_len, 20.0 / 255.0, 602)
        .into_iter()
        .map(|n| (0.5 + n).clamp(0.0, 1.0))
        .collect();
    let cb_buf = client
        .upload(&pack_native_chroma(&cb_noisy, SampleFormat::U8))
        .expect("cb noisy");
    let cr_buf = client
        .upload(&pack_native_chroma(&cr_noisy, SampleFormat::U8))
        .expect("cr noisy");

    build_guide_frame(
        &client,
        &luma_buf,
        0,
        None,
        &layout,
        &ring,
        ChromaInput::Planes {
            cb: &cb_buf,
            cr: &cr_buf,
            format: SampleFormat::U8,
            subsampling: sub420,
        },
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build noisy chroma guide");

    let slot0_words: Vec<u32> = client
        .read(ring.slot(0).pyramid_chroma.as_ref().expect("slot0 chroma"))
        .expect("read slot0 chroma");
    let l1_count = (layout.l1().width * layout.l1().height) as usize;
    let l1_cb: Vec<f32> = slot0_words[..l1_count]
        .iter()
        .map(|&w| (w & 0xFFFF) as f32 / 65535.0)
        .collect();
    let mean_cb = l1_cb.iter().sum::<f32>() / l1_cb.len() as f32;
    let emp_std =
        (l1_cb.iter().map(|&v| (v - mean_cb) * (v - mean_cb)).sum::<f32>() / l1_cb.len() as f32).sqrt();

    let sigma_offset = layout.chroma_sigma_offset() as usize;
    let mut tile_sigmas: Vec<f32> = slot0_words[sigma_offset..]
        .iter()
        .map(|&b| f32::from_bits(b))
        .collect();
    tile_sigmas.sort_by(f32::total_cmp);
    let median_sigma = tile_sigmas[tile_sigmas.len() / 2];
    assert!(
        median_sigma > 0.5 * emp_std,
        "noisy 20/255 chroma median sigma_c_l1 {median_sigma:.5} must be > 0.5 * empirical std {emp_std:.5}"
    );

    build_guide_frame(
        &client,
        &luma_buf,
        1,
        Some(0),
        &layout,
        &ring,
        ChromaInput::DuplicateLast,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build duplicate last");
    let slot1_words: Vec<u32> = client
        .read(ring.slot(1).pyramid_chroma.as_ref().expect("slot1 chroma"))
        .expect("read slot1 chroma");
    assert_eq!(
        slot0_words, slot1_words,
        "ChromaInput::DuplicateLast must copy pyramid_chroma and chroma_sigma tail bit-for-bit"
    );
}

#[test]
fn guide_prefilter_shader_entries_exist_with_expected_geometry_and_bindings() {
    let entries = [
        (&FLOW_GUIDE_PREFILTER, [16, 16, 1]),
        (&FLOW_GUIDE_PREFILTER_WG16X8, [16, 8, 1]),
        (&FLOW_GUIDE_PREFILTER_WG16X16_SUBHIST, [16, 16, 1]),
        (&FLOW_GUIDE_PREFILTER_WG16X16_SUBL1, [256, 1, 1]),
    ];

    for (kernel, expected_workgroup) in entries {
        assert_eq!(
            kernel.binding_slots(),
            4,
            "{} must bind 4 storage buffers",
            kernel.name
        );
        assert_eq!(
            kernel.push_bytes, 24,
            "{} must take 24-byte push constants",
            kernel.name
        );
        assert_eq!(
            kernel.workgroup, expected_workgroup,
            "{} workgroup mismatch",
            kernel.name
        );

        #[cfg(feature = "vulkan")]
        assert_eq!(
            kernel.subgroup_size, None,
            "{} must not pin a fixed subgroup size",
            kernel.name
        );
    }
}

#[test]
fn l0_unorm16_preserves_super_white_perceptual_luma_above_one() {
    let client = test_gpu_client();
    let (width, height) = (64_u32, 64_u32);
    let layout = GuideLayout::new(width, height);
    let ring = GuideRing::new(&client, &layout, false).expect("alloc guide ring");
    let placeholder = client.alloc(4).expect("alloc placeholder");

    let mut plane = vec![0.0_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            plane[(row * width + col) as usize] = if col < 32 { 1.0 } else { 1.5 };
        }
    }

    let input = client.upload(&plane).expect("upload super-white plane");
    build_guide_frame(
        &client,
        &input,
        0,
        None,
        &layout,
        &ring,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("build super-white guide");

    let l0_packed: Vec<u32> = client.read(&ring.slot(0).l0).expect("read super-white L0");
    let l0 = crate::motion::flow::guide::unpack_l0_unorm16x2_host(&l0_packed, width, height);
    let left = l0[(32 * width + 16) as usize];
    let right = l0[(32 * width + 48) as usize];
    let expected_right = (1.0 + 16.0 * 1.5_f32).ln() / 17.0_f32.ln();

    assert!(
        (left - 1.0).abs() < 1.0e-3,
        "raw 1.0 should map to perceptual 1.0, got {left:.6}"
    );
    assert!(
        (right - expected_right).abs() < 1.0e-3,
        "raw 1.5 should map to perceptual {expected_right:.6} without clipping, got {right:.6}"
    );
    assert!(
        right > left + 0.1,
        "super-white edge must survive L0 unorm16x2 packing: left={left:.6}, right={right:.6}"
    );
}
