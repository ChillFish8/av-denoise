use super::engine::{nlmeans_outputs, noisy_frames, temporal_fast};
use crate::nlmeans::{
    DEFAULT_PILOT_STRENGTH_SCALE,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    PrefilterMode,
};
use crate::options::ChannelMode;
use crate::tune::sites::{
    NLM_WINDOW,
    SEPARABLE_MAX_ABS,
    SEPARABLE_MIN_PSNR,
    WindowCandidate,
    estimate_planes,
};
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    Fidelity,
    FidelityClass,
    KernelPlan,
    PlaneDiff,
    SiteCandidate,
    SiteKey,
    SiteRanking,
    TuneResult,
    diff_plane,
};

#[test]
fn window_candidate_names_round_trip() {
    for &candidate in WindowCandidate::ALL {
        let name = candidate.name();
        let parsed = WindowCandidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(WindowCandidate::baseline(), WindowCandidate::Block32x8);
}

fn assert_forced_shapes_match(algorithm: NlmeansAlgorithm, label: &str) {
    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        let planes = channels.count() as usize;
        let (width, height) = (70u32, 45u32);
        let frames = noisy_frames(width, height, planes, 6);
        let baseline_plan = KernelPlan::baseline();
        let baseline = nlmeans_outputs(algorithm, channels, width, height, &frames, baseline_plan);

        for &candidate in WindowCandidate::ALL {
            if candidate.separable() {
                continue;
            }

            let plan = KernelPlan::baseline().with_site(NLM_WINDOW, candidate.name());
            let forced = nlmeans_outputs(algorithm, channels, width, height, &frames, plan);
            assert_eq!(forced, baseline, "{label} {channels:?} {}", candidate.name());
        }
    }
}

#[test]
fn forcing_any_window_shape_leaves_temporal_nlmeans_output_unchanged() {
    let algorithm = temporal_fast();
    assert_forced_shapes_match(algorithm, "temporal fast");
}

/// The pilot runs the single-window kernel on the input, and the main pass the `_ref` kernels.
#[test]
fn forcing_any_window_shape_leaves_the_nlm_pilot_path_unchanged() {
    let NlmeansAlgorithm::Fast(fast) = temporal_fast() else {
        unreachable!("temporal_fast builds the fast variant");
    };
    let nlm = NlmeansOptions {
        prefilter: PrefilterMode::NlmSpatial {
            strength_scale: DEFAULT_PILOT_STRENGTH_SCALE,
        },
        ..fast
    };
    let hq = NlmeansHqOptions {
        nlm,
        ..NlmeansHqOptions::default()
    };
    let algorithm = NlmeansAlgorithm::Hq(hq);

    assert_forced_shapes_match(algorithm, "hq with the nlm pilot");
}

#[test]
fn separable_candidates_carry_the_rounding_bound() {
    let bound = Fidelity::Rounding {
        min_psnr: SEPARABLE_MIN_PSNR,
        max_abs: SEPARABLE_MAX_ABS,
    };

    for &candidate in WindowCandidate::ALL {
        let expected = if candidate.separable() {
            bound
        } else {
            Fidelity::Exact
        };
        assert_eq!(candidate.fidelity(), expected, "{}", candidate.name());
    }

    assert_eq!(SEPARABLE_MIN_PSNR, 80.0);
    assert_eq!(SEPARABLE_MAX_ABS, 1.0e-3);
    assert_eq!(WindowCandidate::Separable32x8.name(), "32x8_separable");
}

/// Splits every emitted frame into its planes and checks each against the separable bound.
fn assert_within_separable_bound(forced: &[Vec<f32>], baseline: &[Vec<f32>], pixels: usize, label: &str) {
    let bound = Fidelity::Rounding {
        min_psnr: SEPARABLE_MIN_PSNR,
        max_abs: SEPARABLE_MAX_ABS,
    };

    assert_eq!(
        forced.len(),
        baseline.len(),
        "{label}: the runs emitted different frame counts"
    );

    for (frame, (forced_frame, baseline_frame)) in forced.iter().zip(baseline).enumerate() {
        let forced_planes = forced_frame.chunks(pixels);
        let baseline_planes = baseline_frame.chunks(pixels);
        let diffs: Vec<PlaneDiff> = baseline_planes
            .zip(forced_planes)
            .map(|(expected, actual)| diff_plane(expected, actual))
            .collect();
        let verdict = bound.judge(&diffs);

        assert!(verdict.passed(), "{label} frame {frame}: {verdict:?}");
    }
}

fn assert_forced_separable_within_bound(algorithm: NlmeansAlgorithm, label: &str) {
    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        let planes = channels.count() as usize;
        let (width, height) = (70u32, 45u32);
        let pixels = (width * height) as usize;
        let frames = noisy_frames(width, height, planes, 6);
        let baseline_plan = KernelPlan::baseline();
        let baseline = nlmeans_outputs(algorithm, channels, width, height, &frames, baseline_plan);

        for &candidate in WindowCandidate::ALL {
            if !candidate.separable() {
                continue;
            }

            let plan = KernelPlan::baseline().with_site(NLM_WINDOW, candidate.name());
            let forced = nlmeans_outputs(algorithm, channels, width, height, &frames, plan);
            let case = format!("{label} {channels:?} {}", candidate.name());
            assert_within_separable_bound(&forced, &baseline, pixels, &case);
        }
    }
}

#[test]
fn forcing_a_separable_window_stays_within_the_bound_on_temporal_nlmeans() {
    let algorithm = temporal_fast();
    assert_forced_separable_within_bound(algorithm, "temporal fast");
}

#[test]
fn forcing_a_separable_window_stays_within_the_bound_at_patch_radius_4() {
    let NlmeansAlgorithm::Fast(fast) = temporal_fast() else {
        unreachable!("temporal_fast builds the fast variant");
    };
    let tuning = NlmTuning {
        search_radius: Some(2),
        patch_radius: Some(4),
        ..fast.tuning
    };
    let options = NlmeansOptions { tuning, ..fast };
    let algorithm = NlmeansAlgorithm::Fast(options);

    assert_forced_separable_within_bound(algorithm, "patch radius 4");
}

/// The pilot runs the single-window kernel on the input, and the main pass the `_ref` kernels.
#[test]
fn forcing_a_separable_window_stays_within_the_bound_on_the_nlm_pilot_path() {
    let NlmeansAlgorithm::Fast(fast) = temporal_fast() else {
        unreachable!("temporal_fast builds the fast variant");
    };
    let nlm = NlmeansOptions {
        prefilter: PrefilterMode::NlmSpatial {
            strength_scale: DEFAULT_PILOT_STRENGTH_SCALE,
        },
        ..fast
    };
    let hq = NlmeansHqOptions {
        nlm,
        ..NlmeansHqOptions::default()
    };
    let algorithm = NlmeansAlgorithm::Hq(hq);

    assert_forced_separable_within_bound(algorithm, "hq with the nlm pilot");
}

#[test]
fn a_deterministic_plan_never_picks_a_separable_window() {
    let key = SiteKey::builder(NLM_WINDOW, 1920, 1080)
        .param("kernel", "pair")
        .build();
    let separable = CandidateRecord {
        name: "32x8_separable".to_string(),
        fidelity: FidelityClass::Rounding,
        baseline: false,
        median_ns: 500,
        samples: 15,
    };
    let baseline = CandidateRecord {
        name: "32x8".to_string(),
        fidelity: FidelityClass::Exact,
        baseline: true,
        median_ns: 1000,
        samples: 15,
    };
    let ranking = SiteRanking {
        candidates: vec![separable, baseline],
        partial: false,
        progress: CompileProgress::default(),
        identity: String::new(),
        search: None,
    };
    let mut result = TuneResult::default();
    result.sites.insert(key.clone(), ranking);

    let fastest = result.kernel_plan(false);
    let exact = result.kernel_plan(true);

    assert_eq!(fastest.get(&key), Some("32x8_separable"));
    assert_eq!(exact.get(&key), Some("32x8"));
}

#[test]
fn a_pixel_without_weight_reads_as_zero_in_every_estimate_plane() {
    let accum = [2.0f32, 4.0, 9.0, 11.0];
    let weight_sum = [2.0f32, 0.0];
    let max_weight = [1.0f32, 0.5];

    let planes = estimate_planes(&accum, &weight_sum, &max_weight, 2);

    assert_eq!(planes, vec![vec![1.0, 0.0], vec![2.0, 0.0], vec![0.5, 0.0]]);
}

#[test]
fn a_nan_weight_sum_fails_the_separable_bound() {
    let accum = [1.0f32, 2.0];
    let baseline_weights = [1.0f32, 2.0];
    let candidate_weights = [1.0f32, f32::NAN];
    let max_weight = [0.5f32, 0.5];

    let expected = estimate_planes(&accum, &baseline_weights, &max_weight, 1);
    let actual = estimate_planes(&accum, &candidate_weights, &max_weight, 1);
    let diffs: Vec<PlaneDiff> = expected
        .iter()
        .zip(&actual)
        .map(|(expected_plane, actual_plane)| diff_plane(expected_plane, actual_plane))
        .collect();
    let verdict = WindowCandidate::Separable32x8.fidelity().judge(&diffs);

    assert!(!verdict.passed(), "{verdict:?}");
}
