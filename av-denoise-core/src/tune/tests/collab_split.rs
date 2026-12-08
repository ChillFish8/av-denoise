use cubecl::prelude::*;

use super::equivalence::{assert_candidates_match_baseline, assert_listed_candidates_match_baseline};
use super::fixtures::{CollabSpec, collab_site, collab_site_f16, split_sites, with_grain_matching};
use super::runtime::test_client;
use crate::collab::kernels::fused::{GROUP_SIZE_MASK, MEMBER_WORDS};
use crate::collab::supports_f16_search;
use crate::nlmeans::ChannelMode;
use crate::tune::gpu::read_i32;
use crate::tune::sites::{
    COLLAB_FILTER,
    COLLAB_SEARCH,
    CollabSite,
    FilterCandidate,
    SearchVariant,
    candidate_known,
    compare_collab_outputs,
};
use crate::tune::{Fidelity, SiteCandidate, VariantSite};

pub(crate) fn assert_split_matches_fused<S: Float>(client: &Client, fused: &CollabSite<S>, label: &str) {
    let (search, filter) = split_sites(fused);

    let want = fused.scratch_outputs();
    fused.launch(fused.baseline(), &want);

    let members = search.real_outputs();
    search.launch(search.baseline(), &members);

    let got = filter.scratch_outputs();
    filter.launch(filter.baseline(), &got);

    let verdict = compare_collab_outputs(client, &want, &got, Fidelity::Exact).expect("outputs read back");
    assert!(verdict.passed(), "{label}: {verdict:?}");
}

#[test]
fn the_split_matches_the_fused_kernel_at_every_grid_k_max_and_channel_mode() {
    let client = test_client();
    let channel_modes = [ChannelMode::Luma, ChannelMode::Chroma];

    for channels in channel_modes {
        for radius in [0u32, 1, 2] {
            for k_max in [2u32, 4, 8] {
                for pooled in [false, true] {
                    let mut spec = CollabSpec::new(72, 40, channels, radius);
                    spec.pooled = pooled;
                    let mut fused = collab_site(&client, &spec);
                    fused.shape.k_max = k_max;
                    let label = format!("{channels:?} radius={radius} k_max={k_max} pooled={pooled}");

                    assert_split_matches_fused(&client, &fused, &label);
                }
            }
        }
    }
}

#[test]
fn the_split_matches_the_fused_kernel_with_an_f16_search() {
    let client = test_client();
    if !supports_f16_search(&client) {
        return;
    }

    let channel_modes = [ChannelMode::Luma, ChannelMode::Chroma];

    for channels in channel_modes {
        for radius in [1u32, 2] {
            for pooled in [false, true] {
                let mut spec = CollabSpec::new(72, 40, channels, radius);
                spec.pooled = pooled;
                spec.f16_search = true;
                let mut fused = collab_site_f16(&client, &spec);
                fused.shape.k_max = 8;
                let label = format!("f16 {channels:?} radius={radius} k_max=8 pooled={pooled}");

                assert_split_matches_fused(&client, &fused, &label);
            }
        }
    }
}

/// The hashed ring's own spread, so the grain share is as large as its candidate distances.
const SPLIT_GRAIN_LEVEL: f32 = 0.17;

#[test]
fn the_split_matches_the_fused_kernel_with_grain_matching() {
    let client = test_client();

    for radius in [0u32, 2] {
        for pooled in [false, true] {
            let mut spec = CollabSpec::new(72, 40, ChannelMode::Luma, radius);
            spec.pooled = pooled;
            let mut fused = collab_site(&client, &spec);
            with_grain_matching(&mut fused, SPLIT_GRAIN_LEVEL);
            let label = format!("grain radius={radius} pooled={pooled}");

            assert_split_matches_fused(&client, &fused, &label);
        }
    }

    if !supports_f16_search(&client) {
        return;
    }

    let mut spec = CollabSpec::new(72, 40, ChannelMode::Luma, 2);
    spec.f16_search = true;
    let mut fused = collab_site_f16(&client, &spec);
    with_grain_matching(&mut fused, SPLIT_GRAIN_LEVEL);

    assert_split_matches_fused(&client, &fused, "f16 grain radius=2");
}

#[test]
fn grain_matching_changes_the_split_search_groups() {
    let client = test_client();
    let spec = CollabSpec::new(64, 48, ChannelMode::Luma, 2);
    let plain_site = collab_site(&client, &spec);
    let mut grain_site = collab_site(&client, &spec);
    with_grain_matching(&mut grain_site, SPLIT_GRAIN_LEVEL);

    let (plain_search, _) = split_sites(&plain_site);
    let (grain_search, _) = split_sites(&grain_site);
    let plain_members = plain_search.real_outputs();
    let grain_members = grain_search.real_outputs();
    plain_search.launch(plain_search.baseline(), &plain_members);
    grain_search.launch(grain_search.baseline(), &grain_members);

    let plain_words = read_i32(&client, &plain_members.members, plain_members.words());
    let grain_words = read_i32(&client, &grain_members.members, grain_members.words());
    let plain_words = plain_words.expect("members read back");
    let grain_words = grain_words.expect("members read back");

    assert_ne!(plain_words, grain_words);
}

fn assert_search_variants_match_baseline(variants: &[SearchVariant], grain: bool) {
    let client = test_client();
    let spec = CollabSpec::new(64, 48, ChannelMode::Luma, 2);
    let mut fused = collab_site(&client, &spec);
    if grain {
        with_grain_matching(&mut fused, SPLIT_GRAIN_LEVEL);
    }

    let (search, _) = split_sites(&fused);

    let members = search.real_outputs();
    search.launch(search.baseline(), &members);

    assert_listed_candidates_match_baseline(&search, "search", variants);
}

#[test]
fn the_first_half_of_the_search_variants_write_the_baselines_members() {
    assert_search_variants_match_baseline(&SearchVariant::ALL[..5], false);
}

#[test]
fn the_second_half_of_the_search_variants_write_the_baselines_members() {
    assert_search_variants_match_baseline(&SearchVariant::ALL[5..], false);
}

#[test]
fn the_first_half_of_the_search_variants_write_the_baselines_members_with_grain_matching() {
    assert_search_variants_match_baseline(&SearchVariant::ALL[..5], true);
}

#[test]
fn the_second_half_of_the_search_variants_write_the_baselines_members_with_grain_matching() {
    assert_search_variants_match_baseline(&SearchVariant::ALL[5..], true);
}

#[test]
fn every_filter_candidate_matches_the_baseline() {
    let client = test_client();
    let spec = CollabSpec::new(64, 48, ChannelMode::Luma, 2);
    let fused = collab_site(&client, &spec);
    let (search, filter) = split_sites(&fused);

    let members = search.real_outputs();
    search.launch(search.baseline(), &members);

    assert_candidates_match_baseline(&filter, "filter");
}

#[test]
fn split_site_names_round_trip_and_are_known() {
    assert_eq!(SearchVariant::ALL.len(), 10);

    for &variant in SearchVariant::ALL {
        let name = variant.name();
        assert_eq!(SearchVariant::from_name(name), Some(variant));
        assert!(candidate_known(COLLAB_SEARCH, name), "{name}");
        assert_eq!(variant.0.groups, 8);
    }

    for &candidate in FilterCandidate::ALL {
        let name = candidate.name();
        assert_eq!(FilterCandidate::from_name(name), Some(candidate));
        assert!(candidate_known(COLLAB_FILTER, name), "{name}");
    }
}

#[test]
fn every_reference_gets_a_group_past_the_dead_groups() {
    let client = test_client();
    let spec = CollabSpec::new(104, 32, ChannelMode::Luma, 1);
    let fused = collab_site(&client, &spec);
    let (search, _) = split_sites(&fused);
    let outputs = search.real_outputs();

    search.launch(search.baseline(), &outputs);
    let words = read_i32(&client, &outputs.members, outputs.words()).expect("members read back");

    let group_words = words.chunks(MEMBER_WORDS as usize);
    let filled = group_words
        .clone()
        .all(|group| group[MEMBER_WORDS as usize - 1] as u32 & GROUP_SIZE_MASK != 0);
    assert_eq!(group_words.len(), outputs.refs);
    assert!(filled, "every live reference holds a group");
}
