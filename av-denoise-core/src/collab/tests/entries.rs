use std::collections::HashSet;

use super::COLLAB_PARITY_SIZES;
use crate::collab::PATCH_SIZE;
use crate::collab::entries::{CollabEntryKey, CollabKind, RadiusBucket, SearchType, collab_entry_name};
use crate::gpu::GpuError;

/// The spatial radius every collab stream runs unless the user picks another.
const DEFAULT_SPATIAL_RADIUS: u32 = 9;

/// The production entries the collab kinds name between them.
const NAMED_ENTRIES: usize = 87;

const KINDS: [CollabKind; 10] = [
    CollabKind::Fused,
    CollabKind::Search,
    CollabKind::SearchStrip,
    CollabKind::SearchBox,
    CollabKind::SearchBoxWide,
    CollabKind::SearchBoxWideW32,
    CollabKind::SearchBoxWideW64,
    CollabKind::SearchBoxExact,
    CollabKind::Filter,
    CollabKind::FilterLds,
];

const SEARCH_TYPES: [SearchType; 2] = [SearchType::F32, SearchType::F16];

const BUCKETS: [Option<RadiusBucket>; 3] = [None, Some(RadiusBucket::R9), Some(RadiusBucket::R16)];

/// Every key over the axes the collab entries take, with one group count and one channel count
/// that no entry has.
fn every_key() -> Vec<CollabEntryKey> {
    let mut keys = Vec::new();

    for kind in KINDS {
        for groups in [2, 4, 8, 16] {
            for channels in [1, 2, 3] {
                for search in SEARCH_TYPES {
                    for tiled in [false, true] {
                        for bucket in BUCKETS {
                            keys.push(CollabEntryKey {
                                kind,
                                groups,
                                channels,
                                search,
                                tiled,
                                bucket,
                            });
                        }
                    }
                }
            }
        }
    }

    keys
}

/// The name the entry scheme gives `key`, whether or not the key names an entry.
fn scheme_name(key: CollabEntryKey) -> String {
    let kind = match key.kind {
        CollabKind::Fused => "collab_fused",
        CollabKind::Search => "collab_search",
        CollabKind::SearchStrip => "collab_search_strip",
        CollabKind::SearchBox => "collab_search_box",
        CollabKind::SearchBoxWide => "collab_search_box_wide",
        CollabKind::SearchBoxWideW32 => "collab_search_box_wide_w32",
        CollabKind::SearchBoxWideW64 => "collab_search_box_wide_w64",
        CollabKind::SearchBoxExact => "collab_search_box_exact",
        CollabKind::Filter => "collab_filter",
        CollabKind::FilterLds => "collab_filter_lds",
    };

    let tiled = if key.tiled { "_tiled" } else { "" };

    let groups = match key.kind {
        CollabKind::Search
        | CollabKind::SearchStrip
        | CollabKind::SearchBox
        | CollabKind::SearchBoxWide
        | CollabKind::SearchBoxWideW32
        | CollabKind::SearchBoxWideW64
        | CollabKind::SearchBoxExact => String::new(),
        _ => format!("_g{}", key.groups),
    };

    let search = match (key.kind, key.search) {
        (CollabKind::Filter | CollabKind::FilterLds, _) => "",
        (_, SearchType::F32) => "_f32",
        (_, SearchType::F16) => "_f16",
    };

    let bucket = match key.bucket {
        None => String::new(),
        Some(bucket) => format!("_r{}", bucket.max_radius()),
    };

    format!("{kind}{tiled}{groups}_c{}{search}{bucket}", key.channels)
}

fn luma_key(kind: CollabKind, groups: u32, bucket: Option<RadiusBucket>) -> CollabEntryKey {
    CollabEntryKey {
        kind,
        groups,
        channels: 1,
        search: SearchType::F32,
        tiled: false,
        bucket,
    }
}

fn assert_missing(key: CollabEntryKey) {
    let result = collab_entry_name(key);

    assert!(
        matches!(result, Err(GpuError::MissingVariant { .. })),
        "{key:?} gave {result:?}"
    );
}

#[test]
fn radius_outside_one_to_sixteen_is_an_error() {
    for spatial_radius in [0, 17] {
        let result = RadiusBucket::for_radius(spatial_radius);

        assert!(
            matches!(result, Err(GpuError::MissingVariant { .. })),
            "radius {spatial_radius} gave {result:?}"
        );
    }
}

#[test]
fn radius_picks_the_smallest_bucket() {
    let cases = [
        (1, RadiusBucket::R9),
        (9, RadiusBucket::R9),
        (10, RadiusBucket::R16),
        (16, RadiusBucket::R16),
    ];

    for (spatial_radius, expected) in cases {
        let bucket = RadiusBucket::for_radius(spatial_radius).unwrap();

        assert_eq!(bucket, expected, "radius {spatial_radius}");
        assert!(spatial_radius <= bucket.max_radius());
    }

    assert_eq!(RadiusBucket::R9.max_radius(), 9);
    assert_eq!(RadiusBucket::R16.max_radius(), 16);
}

#[test]
fn tiled_g16_chroma_f32_r16_has_no_entry() {
    let key = CollabEntryKey {
        kind: CollabKind::Fused,
        groups: 16,
        channels: 2,
        search: SearchType::F32,
        tiled: true,
        bucket: Some(RadiusBucket::R16),
    };

    assert_missing(key);

    let f16_key = CollabEntryKey {
        search: SearchType::F16,
        ..key
    };
    let r9_key = CollabEntryKey {
        bucket: Some(RadiusBucket::R9),
        ..key
    };
    let f16_name = collab_entry_name(f16_key).unwrap();
    let r9_name = collab_entry_name(r9_key).unwrap();
    assert_eq!(f16_name, "collab_fused_tiled_g16_c2_f16_r16");
    assert_eq!(r9_name, "collab_fused_tiled_g16_c2_f32_r9");
}

#[test]
fn every_entry_name_follows_the_naming_scheme() {
    let mut names = HashSet::new();

    for key in every_key() {
        let Ok(name) = collab_entry_name(key) else {
            continue;
        };

        let expected = scheme_name(key);
        assert_eq!(name, expected, "{key:?}");
        assert!(names.insert(name), "{name} is named twice");
    }

    assert_eq!(names.len(), NAMED_ENTRIES);
}

#[test]
fn keys_outside_the_menu_name_no_entry() {
    let chroma_with_bucket = CollabEntryKey {
        channels: 2,
        ..luma_key(CollabKind::Fused, 8, Some(RadiusBucket::R9))
    };
    let tiled_without_bucket = CollabEntryKey {
        tiled: true,
        ..luma_key(CollabKind::Search, 8, None)
    };
    let f16_filter = CollabEntryKey {
        search: SearchType::F16,
        ..luma_key(CollabKind::Filter, 8, None)
    };

    assert_missing(luma_key(CollabKind::Fused, 8, None));
    assert_missing(luma_key(CollabKind::Fused, 2, Some(RadiusBucket::R9)));
    assert_missing(luma_key(CollabKind::Search, 4, Some(RadiusBucket::R9)));
    assert_missing(luma_key(CollabKind::Filter, 8, Some(RadiusBucket::R9)));
    assert_missing(chroma_with_bucket);
    assert_missing(tiled_without_bucket);
    assert_missing(f16_filter);
}

#[test]
fn the_smallest_parity_size_clips_every_search_window() {
    let window = 2 * DEFAULT_SPATIAL_RADIUS + PATCH_SIZE;

    let smallest_height = COLLAB_PARITY_SIZES
        .iter()
        .map(|(_, height)| *height)
        .min()
        .unwrap();

    assert!(smallest_height < window);
}
