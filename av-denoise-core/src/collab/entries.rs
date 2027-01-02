use std::collections::HashMap;
use std::sync::LazyLock;

use super::SEARCH_GROUPS;
use super::constants::{
    SLIDING_BOX_EXACT_CAND_PIXELS,
    SLIDING_BOX_EXACT_MEMBER_WORDS,
    SLIDING_BOX_SUB_FLOATS,
    SLIDING_BOX_TILE_PIXELS,
    SLIDING_BOX_WIDE_CAND_PIXELS,
    SLIDING_BOX_WIDE_SUB_FLOATS,
    SLIDING_BOX_WIDE_W32_SUB_FLOATS,
    SLIDING_BOX_WIDE_W64_CAND_PIXELS,
    SLIDING_BOX_WIDE_W64_SUB_FLOATS,
    STRIP_SHARED_QUAD_FLOATS,
    TRANSPOSE_STRIDE9_PINGPONG_FLOATS,
    tile_height,
    tile_width,
};
use crate::gpu::{GpuError, KernelEntry, shader_index};
use crate::noise::{GRAIN_AUTOCOV_WORDS, GRAIN_LAGS};

/// The size bucket a user-sized collab workgroup array takes, by the largest spatial radius it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum RadiusBucket {
    /// Spatial radii from 1 to 9.
    R9,
    /// Spatial radii from 10 to 16.
    R16,
}

impl RadiusBucket {
    /// The smallest bucket that holds `spatial_radius`.
    pub(crate) fn for_radius(spatial_radius: u32) -> Result<RadiusBucket, GpuError> {
        match spatial_radius {
            1..=9 => Ok(RadiusBucket::R9),
            10..=16 => Ok(RadiusBucket::R16),
            _ => Err(GpuError::MissingVariant {
                name: "collab",
                variant: format!("spatial radius {spatial_radius}"),
            }),
        }
    }

    /// The largest spatial radius the bucket holds.
    pub(crate) fn max_radius(self) -> u32 {
        match self {
            RadiusBucket::R9 => 9,
            RadiusBucket::R16 => 16,
        }
    }
}

/// A collab kernel with one entry per size combination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CollabKind {
    /// The search and the filter in one dispatch.
    Fused,
    /// The search alone, writing each reference's members.
    Search,
    /// The search alone sharing 36 unique column partials across eight horizontal references.
    SearchStrip,
    /// The search alone sharing 4x4 sub-block SSDs across a 7x7 grid of references.
    SearchBox,
    /// The search alone sharing 4x4 sub-block SSDs across a 15x7 grid using an LDS candidate tile.
    SearchBoxWide,
    /// The search alone using Wave32 intra-wave row shuffles and a 3-seam LDS buffer across 15x7 refs.
    SearchBoxWideW32,
    /// The search alone using a single Wave64 subgroup across 7x7 refs with zero loop barriers.
    SearchBoxWideW64,
    /// Exact wide search sharing two-column SSDs across a 7x8 grid from an LDS tile.
    SearchBoxExact,
    /// The filter alone with subgroup-shuffle transpose, reading the members the search wrote.
    Filter,
    /// The filter alone with stride-9 LDS transpose, reading the members the search wrote.
    FilterLds,
}

/// The type the candidate search reads the frame ring as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SearchType {
    /// The f32 ring, on every device.
    F32,
    /// A half precision copy of the ring, on devices with f16 storage and arithmetic.
    F16,
}

/// The sizes that pick one collab entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CollabEntryKey {
    /// The kernel the entry runs.
    pub(crate) kind: CollabKind,
    /// The 8-lane groups of one workgroup, each filtering one reference.
    pub(crate) groups: u32,
    /// The channels of one pixel, 1 for luma and 2 for chroma.
    pub(crate) channels: u32,
    /// The type the search reads candidates as.
    pub(crate) search: SearchType,
    /// Whether the centre search reads from a shared tile.
    pub(crate) tiled: bool,
    /// The radius bucket of the tile and the grain rows, for the entries sized by one.
    pub(crate) bucket: Option<RadiusBucket>,
}

/// Non-tiled luma fused entries, by group count, search type and radius bucket.
const FUSED_LUMA: [[[&str; 2]; 2]; 3] = [
    [
        ["collab_fused_g4_c1_f32_r9", "collab_fused_g4_c1_f32_r16"],
        ["collab_fused_g4_c1_f16_r9", "collab_fused_g4_c1_f16_r16"],
    ],
    [
        ["collab_fused_g8_c1_f32_r9", "collab_fused_g8_c1_f32_r16"],
        ["collab_fused_g8_c1_f16_r9", "collab_fused_g8_c1_f16_r16"],
    ],
    [
        ["collab_fused_g16_c1_f32_r9", "collab_fused_g16_c1_f32_r16"],
        ["collab_fused_g16_c1_f16_r9", "collab_fused_g16_c1_f16_r16"],
    ],
];

/// Non-tiled chroma fused entries, by group count and search type.
const FUSED_CHROMA: [[&str; 2]; 3] = [
    ["collab_fused_g4_c2_f32", "collab_fused_g4_c2_f16"],
    ["collab_fused_g8_c2_f32", "collab_fused_g8_c2_f16"],
    ["collab_fused_g16_c2_f32", "collab_fused_g16_c2_f16"],
];

/// Tiled fused entries, by group count, channels, search type and radius bucket.
///
/// The groups-16 chroma f32 entry at R16 needs 9040 words of shared memory with its transpose
/// regions, past the 32 KB budget, so it has no entry.
const FUSED_TILED: [[[[Option<&str>; 2]; 2]; 2]; 3] = [
    [
        [
            [
                Some("collab_fused_tiled_g4_c1_f32_r9"),
                Some("collab_fused_tiled_g4_c1_f32_r16"),
            ],
            [
                Some("collab_fused_tiled_g4_c1_f16_r9"),
                Some("collab_fused_tiled_g4_c1_f16_r16"),
            ],
        ],
        [
            [
                Some("collab_fused_tiled_g4_c2_f32_r9"),
                Some("collab_fused_tiled_g4_c2_f32_r16"),
            ],
            [
                Some("collab_fused_tiled_g4_c2_f16_r9"),
                Some("collab_fused_tiled_g4_c2_f16_r16"),
            ],
        ],
    ],
    [
        [
            [
                Some("collab_fused_tiled_g8_c1_f32_r9"),
                Some("collab_fused_tiled_g8_c1_f32_r16"),
            ],
            [
                Some("collab_fused_tiled_g8_c1_f16_r9"),
                Some("collab_fused_tiled_g8_c1_f16_r16"),
            ],
        ],
        [
            [
                Some("collab_fused_tiled_g8_c2_f32_r9"),
                Some("collab_fused_tiled_g8_c2_f32_r16"),
            ],
            [
                Some("collab_fused_tiled_g8_c2_f16_r9"),
                Some("collab_fused_tiled_g8_c2_f16_r16"),
            ],
        ],
    ],
    [
        [
            [
                Some("collab_fused_tiled_g16_c1_f32_r9"),
                Some("collab_fused_tiled_g16_c1_f32_r16"),
            ],
            [
                Some("collab_fused_tiled_g16_c1_f16_r9"),
                Some("collab_fused_tiled_g16_c1_f16_r16"),
            ],
        ],
        [
            [Some("collab_fused_tiled_g16_c2_f32_r9"), None],
            [
                Some("collab_fused_tiled_g16_c2_f16_r9"),
                Some("collab_fused_tiled_g16_c2_f16_r16"),
            ],
        ],
    ],
];

/// Non-tiled luma search entries, by search type and radius bucket.
const SEARCH_LUMA: [[&str; 2]; 2] = [
    ["collab_search_c1_f32_r9", "collab_search_c1_f32_r16"],
    ["collab_search_c1_f16_r9", "collab_search_c1_f16_r16"],
];

/// Non-tiled chroma search entries, by search type.
const SEARCH_CHROMA: [&str; 2] = ["collab_search_c2_f32", "collab_search_c2_f16"];

/// Tiled search entries, by channels, search type and radius bucket.
const SEARCH_TILED: [[[&str; 2]; 2]; 2] = [
    [
        ["collab_search_tiled_c1_f32_r9", "collab_search_tiled_c1_f32_r16"],
        ["collab_search_tiled_c1_f16_r9", "collab_search_tiled_c1_f16_r16"],
    ],
    [
        ["collab_search_tiled_c2_f32_r9", "collab_search_tiled_c2_f32_r16"],
        ["collab_search_tiled_c2_f16_r9", "collab_search_tiled_c2_f16_r16"],
    ],
];

/// Strip-shared search entries, by channels and search type.
const SEARCH_STRIP: [[&str; 2]; 2] = [
    ["collab_search_strip_c1_f32", "collab_search_strip_c1_f16"],
    ["collab_search_strip_c2_f32", "collab_search_strip_c2_f16"],
];

/// Sliding-box search entries, by channels and search type.
const SEARCH_BOX: [[&str; 2]; 2] = [
    ["collab_search_box_c1_f32", "collab_search_box_c1_f16"],
    ["collab_search_box_c2_f32", "collab_search_box_c2_f16"],
];

/// Wide 128-thread sliding-box search entries at R9, by channels and search type.
///
/// Chroma f32 needs 37,696 bytes of shared memory, past the 32 KB budget, so it has no entry.
const SEARCH_BOX_WIDE: [[Option<&str>; 2]; 2] = [
    [
        Some("collab_search_box_wide_c1_f32_r9"),
        Some("collab_search_box_wide_c1_f16_r9"),
    ],
    [None, Some("collab_search_box_wide_c2_f16_r9")],
];

/// Wave32 128-thread sliding-box search entries at R9, by channels and search type.
const SEARCH_BOX_WIDE_W32: [[Option<&str>; 2]; 2] = [
    [
        Some("collab_search_box_wide_w32_c1_f32_r9"),
        Some("collab_search_box_wide_w32_c1_f16_r9"),
    ],
    [None, Some("collab_search_box_wide_w32_c2_f16_r9")],
];

/// Wave64 64-thread single-wave sliding-box search entries at R9, by channels and search type.
const SEARCH_BOX_WIDE_W64: [[Option<&str>; 2]; 2] = [
    [
        Some("collab_search_box_wide_w64_c1_f32_r9"),
        Some("collab_search_box_wide_w64_c1_f16_r9"),
    ],
    [None, Some("collab_search_box_wide_w64_c2_f16_r9")],
];

/// Exact 128-thread wide search entries at R9, by channels and search type.
const SEARCH_BOX_EXACT: [[Option<&str>; 2]; 2] = [
    [
        Some("collab_search_box_exact_c1_f32_r9"),
        Some("collab_search_box_exact_c1_f16_r9"),
    ],
    [None, Some("collab_search_box_exact_c2_f16_r9")],
];

/// Filter entries, by group count and channels.
const FILTER: [[&str; 2]; 3] = [
    ["collab_filter_g4_c1", "collab_filter_g4_c2"],
    ["collab_filter_g8_c1", "collab_filter_g8_c2"],
    ["collab_filter_g16_c1", "collab_filter_g16_c2"],
];

/// Stride-9 LDS filter entries, by group count and channels.
const FILTER_LDS: [[&str; 2]; 3] = [
    ["collab_filter_lds_g4_c1", "collab_filter_lds_g4_c2"],
    ["collab_filter_lds_g8_c1", "collab_filter_lds_g8_c2"],
    ["collab_filter_lds_g16_c1", "collab_filter_lds_g16_c2"],
];

static COLLAB_KERNELS: LazyLock<HashMap<&'static str, &'static KernelEntry>> = LazyLock::new(|| {
    shader_index::ALL
        .iter()
        .copied()
        .filter(|entry| entry.name.starts_with("collab_"))
        .map(|entry| (entry.name, entry))
        .collect()
});

/// The generated shader entry that `key` picks.
pub(crate) fn collab_kernel_entry(key: CollabEntryKey) -> Result<&'static KernelEntry, GpuError> {
    let name = collab_entry_name(key)?;
    let found = COLLAB_KERNELS.get(name).copied();

    found.ok_or_else(|| missing_entry(key))
}

/// The name of the collab entry `key` picks.
///
/// A key no entry matches is an error. That covers an unknown group count or channel count, a
/// bucket on an entry not sized by one or a missing bucket on one that is, and the groups-16 chroma
/// f32 tile at R16.
pub(crate) fn collab_entry_name(key: CollabEntryKey) -> Result<&'static str, GpuError> {
    let name = match key.kind {
        CollabKind::Fused => fused_name(key),
        CollabKind::Search => search_name(key),
        CollabKind::SearchStrip => search_unbucketed_name(key, &SEARCH_STRIP),
        CollabKind::SearchBox => search_unbucketed_name(key, &SEARCH_BOX),
        CollabKind::SearchBoxWide => search_box_wide_name(key, &SEARCH_BOX_WIDE),
        CollabKind::SearchBoxWideW32 => search_box_wide_name(key, &SEARCH_BOX_WIDE_W32),
        CollabKind::SearchBoxWideW64 => search_box_wide_name(key, &SEARCH_BOX_WIDE_W64),
        CollabKind::SearchBoxExact => search_box_wide_name(key, &SEARCH_BOX_EXACT),
        CollabKind::Filter => filter_name(key, &FILTER),
        CollabKind::FilterLds => filter_name(key, &FILTER_LDS),
    };

    name.ok_or_else(|| missing_entry(key))
}

fn fused_name(key: CollabEntryKey) -> Option<&'static str> {
    let groups = groups_index(key.groups)?;
    let search = search_index(key.search);

    if key.tiled {
        let channels = channels_index(key.channels)?;
        let bucket = key.bucket?;
        let bucket = bucket_index(bucket);
        return FUSED_TILED[groups][channels][search][bucket];
    }

    match (key.channels, key.bucket) {
        (1, Some(bucket)) => {
            let bucket = bucket_index(bucket);
            Some(FUSED_LUMA[groups][search][bucket])
        },
        (2, None) => Some(FUSED_CHROMA[groups][search]),
        _ => None,
    }
}

fn search_name(key: CollabEntryKey) -> Option<&'static str> {
    if key.groups != SEARCH_GROUPS {
        return None;
    }

    let search = search_index(key.search);

    if key.tiled {
        let channels = channels_index(key.channels)?;
        let bucket = key.bucket?;
        let bucket = bucket_index(bucket);
        return Some(SEARCH_TILED[channels][search][bucket]);
    }

    match (key.channels, key.bucket) {
        (1, Some(bucket)) => {
            let bucket = bucket_index(bucket);
            Some(SEARCH_LUMA[search][bucket])
        },
        (2, None) => Some(SEARCH_CHROMA[search]),
        _ => None,
    }
}

fn search_unbucketed_name(key: CollabEntryKey, table: &[[&'static str; 2]; 2]) -> Option<&'static str> {
    let valid = (key.groups == SEARCH_GROUPS) & !key.tiled & key.bucket.is_none();
    if !valid {
        return None;
    }

    let channels = channels_index(key.channels)?;
    let search = search_index(key.search);
    Some(table[channels][search])
}

fn search_box_wide_name(key: CollabEntryKey, table: &[[Option<&'static str>; 2]; 2]) -> Option<&'static str> {
    let valid = (key.groups == SEARCH_GROUPS) & !key.tiled & (key.bucket == Some(RadiusBucket::R9));
    if !valid {
        return None;
    }

    let channels = channels_index(key.channels)?;
    let search = search_index(key.search);
    table[channels][search]
}

/// The filter reads the f32 ring and has no tile, so only an untiled f32 key without a bucket
/// names one.
fn filter_name(key: CollabEntryKey, table: &[[&'static str; 2]; 3]) -> Option<&'static str> {
    let plain = (key.search == SearchType::F32) & !key.tiled & key.bucket.is_none();
    if !plain {
        return None;
    }

    let groups = groups_index(key.groups)?;
    let channels = channels_index(key.channels)?;
    Some(table[groups][channels])
}

fn groups_index(groups: u32) -> Option<usize> {
    match groups {
        4 => Some(0),
        8 => Some(1),
        16 => Some(2),
        _ => None,
    }
}

fn channels_index(channels: u32) -> Option<usize> {
    match channels {
        1 => Some(0),
        2 => Some(1),
        _ => None,
    }
}

fn search_index(search: SearchType) -> usize {
    match search {
        SearchType::F32 => 0,
        SearchType::F16 => 1,
    }
}

fn bucket_index(bucket: RadiusBucket) -> usize {
    match bucket {
        RadiusBucket::R9 => 0,
        RadiusBucket::R16 => 1,
    }
}

/// Static workgroup shared-memory bytes declared by the collab entry for `key`.
///
/// Counts the transpose regions, the centre tile at the bucket's maximum radius, and the luma grain
/// rows at the bucket's maximum radius.
pub(crate) fn collab_entry_shared_bytes(key: CollabEntryKey) -> usize {
    let word_bytes = size_of::<f32>();
    let search_bytes = match key.search {
        SearchType::F32 => size_of::<f32>(),
        SearchType::F16 => size_of::<half::f16>(),
    };

    if key.kind == CollabKind::SearchStrip {
        return STRIP_SHARED_QUAD_FLOATS as usize * word_bytes;
    }

    if key.kind == CollabKind::SearchBox {
        let ref_tile_bytes = (SLIDING_BOX_TILE_PIXELS * key.channels) as usize * search_bytes;
        let sub_buf_bytes = SLIDING_BOX_SUB_FLOATS as usize * word_bytes;
        return ref_tile_bytes + sub_buf_bytes;
    }

    if key.kind == CollabKind::SearchBoxWide {
        let cand_tile_bytes = (SLIDING_BOX_WIDE_CAND_PIXELS * key.channels) as usize * search_bytes;
        let sub_buf_bytes = SLIDING_BOX_WIDE_SUB_FLOATS as usize * word_bytes;
        let grain_tile_bytes = if key.channels == 1 {
            GRAIN_AUTOCOV_WORDS as usize * word_bytes
        } else {
            word_bytes
        };
        return cand_tile_bytes + sub_buf_bytes + grain_tile_bytes;
    }

    if key.kind == CollabKind::SearchBoxWideW32 {
        let cand_tile_bytes = (SLIDING_BOX_WIDE_CAND_PIXELS * key.channels) as usize * search_bytes;
        let sub_buf_bytes = SLIDING_BOX_WIDE_W32_SUB_FLOATS as usize * word_bytes;
        let grain_tile_bytes = if key.channels == 1 {
            GRAIN_AUTOCOV_WORDS as usize * word_bytes
        } else {
            word_bytes
        };
        return cand_tile_bytes + sub_buf_bytes + grain_tile_bytes;
    }

    if key.kind == CollabKind::SearchBoxWideW64 {
        let cand_tile_bytes = (SLIDING_BOX_WIDE_W64_CAND_PIXELS * key.channels) as usize * search_bytes;
        let sub_buf_bytes = SLIDING_BOX_WIDE_W64_SUB_FLOATS as usize * word_bytes;
        let grain_tile_bytes = if key.channels == 1 {
            GRAIN_AUTOCOV_WORDS as usize * word_bytes
        } else {
            word_bytes
        };
        return cand_tile_bytes + sub_buf_bytes + grain_tile_bytes;
    }

    if key.kind == CollabKind::SearchBoxExact {
        let cand_tile_bytes = (SLIDING_BOX_EXACT_CAND_PIXELS * key.channels) as usize * search_bytes;
        let member_bytes = SLIDING_BOX_EXACT_MEMBER_WORDS as usize * word_bytes;
        return cand_tile_bytes + member_bytes;
    }

    let transpose_bytes = match key.kind {
        CollabKind::FilterLds => (key.groups * TRANSPOSE_STRIDE9_PINGPONG_FLOATS) as usize * word_bytes,
        CollabKind::Fused
        | CollabKind::Filter
        | CollabKind::Search
        | CollabKind::SearchStrip
        | CollabKind::SearchBox
        | CollabKind::SearchBoxWide
        | CollabKind::SearchBoxWideW32
        | CollabKind::SearchBoxWideW64
        | CollabKind::SearchBoxExact => 0,
    };

    let is_filter = matches!(key.kind, CollabKind::Filter | CollabKind::FilterLds);
    let radius_max = key.bucket.map_or(0, RadiusBucket::max_radius);
    let tile_bytes = if key.tiled && !is_filter {
        let width = tile_width(key.groups, radius_max);
        let height = tile_height(radius_max);
        (width * height * key.channels) as usize * search_bytes
    } else {
        0
    };

    let grain_bytes = if !key.tiled && key.channels == 1 && !is_filter {
        let words = (2 * radius_max + 1) * GRAIN_LAGS;
        words as usize * word_bytes
    } else {
        0
    };

    transpose_bytes + tile_bytes + grain_bytes
}

fn missing_entry(key: CollabEntryKey) -> GpuError {
    let name = match key.kind {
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

    let variant = format!("{key:?}");
    GpuError::MissingVariant { name, variant }
}
