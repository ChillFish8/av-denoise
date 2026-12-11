use std::collections::HashSet;

use crate::tune::SiteCandidate;
use crate::tune::sites::{Centre, CollabVariant, Walk};

#[test]
fn collab_variant_names_round_trip_and_are_unique() {
    let mut seen = HashSet::new();

    for &variant in CollabVariant::ALL {
        let name = variant.name();
        let parsed = CollabVariant::from_name(name);
        assert_eq!(parsed, Some(variant), "{name}");
        assert!(seen.insert(name), "{name} names two variants");
    }

    assert_eq!(CollabVariant::baseline(), CollabVariant::BASELINE);
    assert_eq!(CollabVariant::ALL[0], CollabVariant::BASELINE);
    assert_eq!(CollabVariant::BASELINE.name(), "groups8_clipped");
}

#[test]
fn the_listed_variants_cross_every_dimension() {
    assert_eq!(CollabVariant::ALL.len(), 30);

    for groups in [8u32, 4, 16] {
        for walk in [Walk::Clipped, Walk::Uniform] {
            for centre in [Centre::Global, Centre::Tiled, Centre::Sliding] {
                for batched in [false, true] {
                    let variant = CollabVariant {
                        groups,
                        walk,
                        centre,
                        batched,
                    };
                    let listed = CollabVariant::ALL.contains(&variant);
                    let builds = !(centre == Centre::Sliding && batched);
                    assert_eq!(listed, builds, "{variant:?}");
                }
            }
        }
    }

    let everything = CollabVariant {
        groups: 16,
        walk: Walk::Uniform,
        centre: Centre::Tiled,
        batched: true,
    };
    assert_eq!(everything.name(), "groups16_uniform_tiled_batched");

    let sliding = CollabVariant {
        centre: Centre::Sliding,
        ..CollabVariant::BASELINE
    };
    assert_eq!(sliding.name(), "groups8_clipped_sliding");
}

#[test]
fn a_uniform_only_runtime_is_offered_half_the_variants() {
    let uniform_only_count = CollabVariant::ALL
        .iter()
        .filter(|variant| variant.runs_where(true))
        .count();

    assert_eq!(uniform_only_count, 15);
}
