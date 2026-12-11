use super::search::{SearchCase, run_search_rust_gpu};
use crate::collab::kernels::fused::CollabVariant;
use crate::gpu::parity::assert_bits_eq;
use crate::testing::test_gpu_client;
use crate::tune::SiteCandidate;
use crate::tune::sites::SearchVariant;

/// Checks that every `SearchVariant` writes bit-identical members to the baseline on rust-gpu.
fn assert_all_variants_match_baseline(label: &str, case: &SearchCase) {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let expected = run_search_rust_gpu(&gpu, case, baseline);

    for &variant in SearchVariant::ALL {
        if variant == baseline {
            continue;
        }

        let got = run_search_rust_gpu(&gpu, case, variant);
        let name = variant.name();
        let case_label = format!("{label} {name}");
        assert_bits_eq(&case_label, &expected, &got);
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
