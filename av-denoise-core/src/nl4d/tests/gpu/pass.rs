use std::sync::Arc;

use super::cubecl_pass::CubeclCollabPass;
use super::fixture::{CONTINUATION_FRAME, CUT_FRAME, PassFixture, STREAM_FRAMES};
use crate::gpu::GpuApi;
use crate::gpu::parity::{
    CHAIN_PIXEL_BOUND,
    FieldBound,
    assert_bits_eq,
    assert_field_parity,
    assert_fma_field_parity,
    assert_pixel_parity,
    cubecl_client,
};
use crate::gpu::tests::stream::StreamTwin;
use crate::nl4d::gpu::pass::{GpuCollabPass, PassReadback};
use crate::nl4d::grain::consts::{AUTOCOV_LEN, LAG_RECORD_LEN};
use crate::testing::test_gpu_client;

/// The persist's auto sums, matching Task 4.
///
/// CubeCL leaves its pair-of-squares Fma to the driver, so a driver may round it an ulp apart.
const AUTO_BOUND: FieldBound = FieldBound::with_floor(5.0e-7, 1.0e-9);

/// The bounds of one lag's sums, the cell count then the auto and cross sums.
const LAG_BOUNDS: [FieldBound; LAG_RECORD_LEN] = [FieldBound::EXACT, AUTO_BOUND, FieldBound::EXACT];

/// Runs one 40-frame stream configuration through both twins and checks every push.
fn check_stream_case(fixture: &PassFixture, f16_search: bool, split_search: bool, case_name: &str) {
    let cubecl_dev = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let config = fixture.config_with(f16_search, split_search);
    let schedule = Arc::clone(&fixture.schedule);
    let cubecl_schedule = Arc::clone(&schedule);

    let mut cubecl = CubeclCollabPass::new(cubecl_dev, config.clone(), cubecl_schedule);
    let mut rust_gpu = GpuCollabPass::new(gpu, config, schedule).expect("create rust-gpu pass twin");

    let mut min_psnr = f64::INFINITY;
    let mut max_differing = 0usize;
    let mut completed_count = 0usize;

    for (push, frame) in fixture.frames.iter().enumerate() {
        if push == CUT_FRAME {
            cubecl.reset();
            rust_gpu.reset();
        }

        if push == CONTINUATION_FRAME {
            cubecl.reset();
            rust_gpu.reset();
            cubecl.mark_continuation();
            rust_gpu.mark_continuation();
        }

        cubecl.push(frame).expect("CubeCL push succeeds");
        rust_gpu.push(frame).expect("rust-gpu push succeeds");

        assert_eq!(
            cubecl.region_clears(),
            rust_gpu.region_clears(),
            "{case_name} push {push}: region clear counts differ",
        );

        let expected = cubecl.read_pass_output();
        let got = rust_gpu.read_pass_output().expect("read rust-gpu pass output");

        let mv_label = format!("{case_name} push {push} saved_mv");
        let expected_mv: Vec<u32> = expected.saved_mv.iter().map(|&value| value as u32).collect();
        let got_mv: Vec<u32> = got.saved_mv.iter().map(|&value| value as u32).collect();
        assert_bits_eq(&mv_label, &expected_mv, &got_mv);

        let conf_label = format!("{case_name} push {push} saved_conf");
        let expected_conf: Vec<u32> = expected.saved_conf.iter().copied().map(f32::to_bits).collect();
        let got_conf: Vec<u32> = got.saved_conf.iter().copied().map(f32::to_bits).collect();
        assert_bits_eq(&conf_label, &expected_conf, &got_conf);

        let expected_done = expected.output.is_some();
        let got_done = got.output.is_some();
        assert_eq!(
            expected_done, got_done,
            "{case_name} push {push}: completion mismatch",
        );

        let (Some(exp_plane), Some(got_plane)) = (expected.output.as_ref(), got.output.as_ref()) else {
            continue;
        };

        completed_count += 1;
        let pixel_label = format!("{case_name} push {push} output");
        let report = assert_pixel_parity(api, &pixel_label, exp_plane, got_plane, CHAIN_PIXEL_BOUND);
        min_psnr = min_psnr.min(report.psnr_db);
        max_differing = max_differing.max(report.differing);

        compare_grain_outputs(api, case_name, push, &expected, &got);
    }

    assert!(
        completed_count > 0,
        "{case_name}: expected completed regions across {STREAM_FRAMES} frames",
    );
    let clears = rust_gpu.region_clears();
    println!(
        "{case_name}: {completed_count} completed pushes, min PSNR {min_psnr:.2} dB, max differing {max_differing}, clears {clears}",
    );
}

fn compare_grain_outputs(
    api: GpuApi,
    case_name: &str,
    push: usize,
    expected: &PassReadback,
    got: &PassReadback,
) {
    let snap_label = format!("{case_name} push {push} noise_snapshot");
    let exp_snap = expected.noise_snapshot.as_ref().expect("CubeCL snapshot");
    let got_snap = got.noise_snapshot.as_ref().expect("rust-gpu snapshot");
    let exp_snap_bits: Vec<u32> = exp_snap.iter().copied().map(f32::to_bits).collect();
    let got_snap_bits: Vec<u32> = got_snap.iter().copied().map(f32::to_bits).collect();
    assert_bits_eq(&snap_label, &exp_snap_bits, &got_snap_bits);

    let hist_label = format!("{case_name} push {push} grain_hist");
    let exp_hist = expected.grain_hist.as_ref().expect("CubeCL grain_hist");
    let got_hist = got.grain_hist.as_ref().expect("rust-gpu grain_hist");
    let exp_hist_bits: Vec<u32> = exp_hist.iter().map(|&value| value as u32).collect();
    let got_hist_bits: Vec<u32> = got_hist.iter().map(|&value| value as u32).collect();
    assert_bits_eq(&hist_label, &exp_hist_bits, &got_hist_bits);

    let autocov_label = format!("{case_name} push {push} grain_autocov");
    let exp_ac = expected.grain_autocov.as_ref().expect("CubeCL grain_autocov");
    let got_ac = got.grain_autocov.as_ref().expect("rust-gpu grain_autocov");
    assert_field_parity(api, &autocov_label, exp_ac, got_ac, AUTOCOV_LEN as u32);

    let persist_label = format!("{case_name} push {push} grain_persist");
    let exp_persist = expected.grain_persist.as_ref().expect("CubeCL grain_persist");
    let got_persist = got.grain_persist.as_ref().expect("rust-gpu grain_persist");
    assert_fma_field_parity(api, &persist_label, exp_persist, got_persist, &LAG_BOUNDS);
}

#[test]
fn collab_pass_stream_matches_cubecl() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let search_modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &temporal_radius in &[1u32, 3u32] {
        for &channels in &[1u32, 2u32] {
            let fixture = PassFixture::build(temporal_radius, channels);

            for &split_search in &[false, true] {
                for &f16_search in search_modes {
                    let profile = if split_search { "split" } else { "fused" };
                    let search = if f16_search { "f16" } else { "f32" };
                    let plane = if channels == 1 { "luma" } else { "chroma" };
                    let label = format!("r{temporal_radius}_{plane}_{profile}_{search}");
                    check_stream_case(&fixture, f16_search, split_search, &label);
                }
            }
        }
    }
}

#[test]
fn stream_start_zeroes_every_region() {
    let sentinel = 0x55AA_1234_i32;

    for &temporal_radius in &[1u32, 3u32] {
        for &channels in &[1u32, 2u32] {
            let fixture = PassFixture::build(temporal_radius, channels);
            let config = fixture.config_with(false, false);
            let schedule = Arc::clone(&fixture.schedule);
            let cubecl_schedule = Arc::clone(&schedule);
            let cubecl_dev = cubecl_client();
            let gpu = test_gpu_client();

            let mut cubecl = CubeclCollabPass::new(cubecl_dev, config.clone(), cubecl_schedule);
            let mut rust_gpu = GpuCollabPass::new(gpu, config, schedule).expect("create rust-gpu pass twin");

            cubecl.fill_accum_sentinel(sentinel);
            rust_gpu
                .fill_accum_sentinel(sentinel)
                .expect("fill rust-gpu sentinel");

            cubecl.zero_whole_ring();
            rust_gpu.zero_whole_ring().expect("zero rust-gpu ring");

            let (cubecl_accum, cubecl_wsum) = cubecl.read_accum_and_wsum();
            let (gpu_accum, gpu_wsum) = rust_gpu
                .read_accum_and_wsum()
                .expect("read rust-gpu accum and wsum");

            assert!(
                cubecl_accum.iter().all(|&word| word == 0),
                "r{temporal_radius} c{channels}: CubeCL accum not zeroed",
            );
            assert!(
                cubecl_wsum.iter().all(|&word| word == 0),
                "r{temporal_radius} c{channels}: CubeCL wsum not zeroed",
            );
            assert!(
                gpu_accum.iter().all(|&word| word == 0),
                "r{temporal_radius} c{channels}: rust-gpu accum not zeroed",
            );
            assert!(
                gpu_wsum.iter().all(|&word| word == 0),
                "r{temporal_radius} c{channels}: rust-gpu wsum not zeroed",
            );
        }
    }
}

#[test]
fn collab_pass_stream_runs_on_rust_gpu() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let cases = [
        (1u32, 1u32, false, false),
        (3u32, 1u32, supports_f16, true),
        (1u32, 2u32, false, true),
    ];

    for (temporal_radius, channels, f16_search, split_search) in cases {
        let fixture = PassFixture::synthetic_for_validation(temporal_radius, channels);
        let config = fixture.config_with(f16_search, split_search);
        let schedule = Arc::clone(&fixture.schedule);
        let client = test_gpu_client();
        let mut pass = GpuCollabPass::new(client, config, schedule).expect("create pass twin");

        for (push, frame) in fixture.frames.iter().enumerate() {
            if push == CUT_FRAME {
                pass.reset();
            }

            if push == CONTINUATION_FRAME {
                pass.reset();
                pass.mark_continuation();
            }

            pass.push(frame).expect("rust-gpu push succeeds");
            let words = pass.read();
            assert!(!words.is_empty(), "StreamTwin::read returns words");
        }
    }
}

#[test]
fn stream_start_zeroes_every_region_on_rust_gpu() {
    let sentinel = 0x55AA_1234_i32;

    for &temporal_radius in &[1u32, 3u32] {
        let fixture = PassFixture::synthetic_for_validation(temporal_radius, 1);
        let config = fixture.config_with(false, false);
        let schedule = Arc::clone(&fixture.schedule);
        let client = test_gpu_client();
        let mut pass = GpuCollabPass::new(client, config, schedule).expect("create pass twin");

        pass.fill_accum_sentinel(sentinel).expect("fill sentinel");
        pass.zero_whole_ring().expect("zero whole ring");

        let (accum, wsum) = pass.read_accum_and_wsum().expect("read accum and wsum");
        assert!(accum.iter().all(|&word| word == 0));
        assert!(wsum.iter().all(|&word| word == 0));
    }
}
