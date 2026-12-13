use super::engine::{nlmeans_outputs, noisy_frames};
use crate::nlmeans::{NlmTuning, NlmeansAlgorithm, NlmeansOptions};
use crate::options::{ChannelMode, DenoisingMode};
use crate::tune::sites::{AccumulateCandidate, NLM_ACCUMULATE};
use crate::tune::{KernelPlan, SiteCandidate};

#[test]
fn accumulate_candidate_names_round_trip() {
    for &candidate in AccumulateCandidate::ALL {
        let name = candidate.name();
        let parsed = AccumulateCandidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(AccumulateCandidate::baseline(), AccumulateCandidate::Thin32x16);
}

/// A patch radius past the separable threshold sends NLMeans down the path that accumulates.
#[test]
fn forcing_any_accumulate_shape_leaves_separable_nlmeans_output_unchanged() {
    let options = NlmeansOptions {
        mode: DenoisingMode::Spacial,
        tuning: NlmTuning {
            search_radius: Some(2),
            patch_radius: Some(9),
            ..NlmTuning::default()
        },
        ..NlmeansOptions::default()
    };
    let algorithm = NlmeansAlgorithm::Fast(options);

    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        let planes = channels.count() as usize;
        let (width, height) = (70u32, 45u32);
        let frames = noisy_frames(width, height, planes, 2);
        let baseline_plan = KernelPlan::baseline();
        let baseline = nlmeans_outputs(algorithm, channels, width, height, &frames, baseline_plan);

        for &candidate in AccumulateCandidate::ALL {
            let plan = KernelPlan::baseline().with_site(NLM_ACCUMULATE, candidate.name());
            let forced = nlmeans_outputs(algorithm, channels, width, height, &frames, plan);
            assert_eq!(forced, baseline, "{channels:?} {}", candidate.name());
        }
    }
}

#[test]
fn the_narrow_accumulate_shape_is_a_candidate() {
    let parsed = AccumulateCandidate::from_name("32x8");

    assert_eq!(parsed, Some(AccumulateCandidate::Thin32x8));
}
