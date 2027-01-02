use av_gpu_client::tune::DeviceLimits;

use super::search::{SearchCase, run_search_mode, run_split_collab_output};
use crate::collab::constants::{Centre, CollabVariant};
use crate::gpu::GpuClient;
use crate::gpu::parity::assert_bits_eq;
use crate::testing::test_gpu_client;
use crate::tune::sites::SearchVariant;

fn assert_sliding_box_exact_matches_baseline(
    gpu: &GpuClient,
    label: &str,
    case: &SearchCase,
    f16_search: bool,
) {
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let exact = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxExact,
        ..CollabVariant::BASELINE
    });

    let expected = run_search_mode(gpu, case, baseline, f16_search);
    let got = run_search_mode(gpu, case, exact, f16_search);
    let precision = if f16_search { "f16" } else { "f32" };
    let full_label = format!("{label} {precision}");

    assert_bits_eq(&full_label, &expected, &got);
}

#[test]
fn sliding_box_exact_matches_baseline_across_channels_radii_and_precision() {
    let gpu = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&gpu);
    if limits.plane_size_min < 16 {
        return;
    }

    let supports_f16 = gpu.properties().supports_f16;
    let precisions: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &f16_search in precisions {
        for channels in [1_u32, 2] {
            if channels == 2 && !f16_search {
                continue;
            }

            for spatial_radius in [1_u32, 4, 9] {
                for grain_matching in [false, true] {
                    if grain_matching && channels != 1 {
                        continue;
                    }

                    let case = SearchCase::synthetic(192, 128, channels, 2, spatial_radius, grain_matching);
                    let label = format!("c{channels}_r{spatial_radius}_grain={grain_matching}");
                    assert_sliding_box_exact_matches_baseline(&gpu, &label, &case, f16_search);
                }
            }
        }
    }
}

#[test]
fn sliding_box_exact_matches_baseline_on_odd_dimensions_and_flat_letterbox() {
    let gpu = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&gpu);
    if limits.plane_size_min < 16 {
        return;
    }

    let supports_f16 = gpu.properties().supports_f16;
    let width = 131_u32;
    let height = 97_u32;

    let odd_luma = SearchCase::synthetic(width, height, 1, 2, 9, true);
    assert_sliding_box_exact_matches_baseline(&gpu, "odd_luma", &odd_luma, false);
    if supports_f16 {
        assert_sliding_box_exact_matches_baseline(&gpu, "odd_luma", &odd_luma, true);
        let odd_chroma = SearchCase::synthetic(width, height, 2, 2, 9, false);
        assert_sliding_box_exact_matches_baseline(&gpu, "odd_chroma", &odd_chroma, true);
    }

    let mut flat = SearchCase::synthetic(width, height, 1, 1, 9, false);
    flat.ring.fill(0.5);
    flat.c_min = 2.0;
    assert_sliding_box_exact_matches_baseline(&gpu, "flat_c1", &flat, false);

    let mut letterbox = SearchCase::synthetic(width, height, 1, 1, 9, false);
    let frames = 2 * letterbox.radius + 1;
    let frame_pixels = (width * height) as usize;
    for slot in 0..frames as usize {
        let base = slot * frame_pixels;
        for row in 0..height as usize {
            if !(16..height as usize - 16).contains(&row) {
                let row_start = base + row * width as usize;
                letterbox.ring[row_start..row_start + width as usize].fill(0.0);
            }
        }
    }
    letterbox.c_min = 2.0;
    assert_sliding_box_exact_matches_baseline(&gpu, "letterbox_c1", &letterbox, false);

    if supports_f16 {
        assert_sliding_box_exact_matches_baseline(&gpu, "flat_c1", &flat, true);
        assert_sliding_box_exact_matches_baseline(&gpu, "letterbox_c1", &letterbox, true);
    }
}

#[test]
fn sliding_box_exact_end_to_end_matches_baseline() {
    let gpu = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&gpu);
    if limits.plane_size_min < 16 {
        return;
    }

    let baseline = SearchVariant(CollabVariant::BASELINE);
    let exact = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxExact,
        ..CollabVariant::BASELINE
    });

    let luma = SearchCase::synthetic(128, 96, 1, 2, 9, true);
    let want_luma = run_split_collab_output(&gpu, &luma, baseline, false);
    let got_luma = run_split_collab_output(&gpu, &luma, exact, false);
    assert_eq!(want_luma, got_luma, "luma f32 end-to-end output differs");

    if gpu.properties().supports_f16 {
        for channels in [1_u32, 2] {
            let case = SearchCase::synthetic(128, 96, channels, 2, 9, channels == 1);
            let want_f16 = run_split_collab_output(&gpu, &case, baseline, true);
            let got_f16 = run_split_collab_output(&gpu, &case, exact, true);
            assert_eq!(want_f16, got_f16, "c={channels}: f16 end-to-end output differs");
        }
    }
}
