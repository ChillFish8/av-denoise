use av_gpu_client::tune::{DeviceLimits, FidelityClass, supports_exact_subgroup};

use super::search::{SearchCase, run_search_rust_gpu};
use crate::collab::constants::{Centre, CollabVariant};
use crate::gpu::parity::assert_bits_eq;
use crate::testing::test_gpu_client;
use crate::tune::SiteCandidate;
use crate::tune::sites::{SEARCH_TIE_MARGIN, SearchVariant, SearchVerifyContext, verify_search_members};

/// Checks that every `SearchVariant` matches the baseline on rust-gpu.
fn assert_all_variants_match_baseline(label: &str, case: &SearchCase) {
    let gpu = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&gpu);
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let expected = run_search_rust_gpu(&gpu, case, baseline);

    for &variant in SearchVariant::ALL {
        if variant == baseline {
            continue;
        }

        if matches!(
            variant.0.centre,
            Centre::SlidingBoxWide
                | Centre::SlidingBoxWideW32
                | Centre::SlidingBoxWideW64
                | Centre::SlidingBoxExact
        ) && case.channels == 2
        {
            continue;
        }

        if variant.0.centre == Centre::SlidingBoxExact && limits.plane_size_min < 16 {
            continue;
        }
        if variant.0.centre == Centre::SlidingBoxWideW32 && !supports_exact_subgroup(&limits, 32) {
            continue;
        }
        if variant.0.centre == Centre::SlidingBoxWideW64 && !supports_exact_subgroup(&limits, 64) {
            continue;
        }

        let got = run_search_rust_gpu(&gpu, case, variant);
        let name = variant.name();
        let case_label = format!("{label} {name}");

        if variant.fidelity().class() == FidelityClass::Exact {
            assert_bits_eq(&case_label, &expected, &got);
        } else {
            let context = SearchVerifyContext {
                ring: &case.ring,
                neighbour_slots: &case.neighbour_slots,
                grain_autocov: case.grain_autocov.as_deref(),
                centre_slot: case.centre_slot,
                width: case.width,
                height: case.height,
                channels: case.channels,
                radius: case.radius,
                grid_frames: case.grid_frames,
                f16_search: false,
                tie_margin: SEARCH_TIE_MARGIN,
            };
            let verdict = verify_search_members(&expected, &got, &context);
            assert!(verdict.passed(), "{case_label}: {verdict:?}");
        }
    }
}

#[test]
fn every_search_variant_writes_the_baseline_members_on_rust_gpu() {
    let spatial = {
        let mut case = SearchCase::synthetic(48, 48, 1, 1, 9, false);
        case.c_min = 2.0;
        case
    };
    assert_all_variants_match_baseline("spatial", &spatial);

    let cross_frame = SearchCase::synthetic(64, 64, 1, 2, 9, false);
    assert_all_variants_match_baseline("cross_frame", &cross_frame);

    let radius_one = SearchCase::synthetic(64, 64, 1, 1, 9, false);
    assert_all_variants_match_baseline("radius_one", &radius_one);

    let mut edge_clamped = SearchCase::synthetic(64, 64, 1, 2, 9, false);
    edge_clamped.confidence.fill(1.0);
    for t in 0..(2 * edge_clamped.radius) {
        for block in 0..edge_clamped.conf_stride {
            let mv_idx = (t * edge_clamped.mv_stride + block * 2) as usize;
            edge_clamped.mv_field[mv_idx] = 40 + (block % 3) as i32;
            edge_clamped.mv_field[mv_idx + 1] = 40 + (block % 2) as i32;
        }
    }
    assert_all_variants_match_baseline("edge_clamped", &edge_clamped);

    let grain = SearchCase::synthetic(64, 64, 1, 2, 9, true);
    assert_all_variants_match_baseline("grain", &grain);

    let chroma = SearchCase::synthetic(64, 64, 2, 2, 9, false);
    assert_all_variants_match_baseline("chroma", &chroma);
}
