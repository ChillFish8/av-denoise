mod accumulate;
mod collab;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod collab_search_verify;
mod collab_split;
pub(crate) mod motion_common;
mod motion_level3;
mod motion_quick_search;
mod motion_subpixel;
mod window;

use std::collections::BTreeMap;
use std::sync::LazyLock;

use av_gpu_client::tune::SiteCandidate;

pub use self::accumulate::AccumulateCandidate;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::accumulate::AccumulateSite;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::collab::{CollabInputs, CollabOutputs, CollabSite};
pub use self::collab::{CollabShape, CollabValues};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::collab_search_verify::{SEARCH_TIE_MARGIN, SearchVerifyContext, verify_search_members};
pub use self::collab_split::{COLLAB_FILTER, COLLAB_SEARCH, FilterCandidate, SearchVariant};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::collab_split::{CollabFilterSite, CollabSearchSite, SearchOutputs};
#[cfg(any(test, feature = "bench-api"))]
pub use self::collab_split::{SEARCH_VARIANT_COUNT, SEARCH_VARIANTS};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_level3::MotionLevel3Site;
pub use self::motion_level3::{Level3Candidate, MOTION_LEVEL3};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_quick_search::MotionQuickSearchSite;
pub use self::motion_quick_search::{MOTION_QUICK_SEARCH, QuickSearchCandidate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_subpixel::MotionSubpixelSite;
pub use self::motion_subpixel::{MOTION_SUBPIXEL, SubpixelCandidate};
pub use self::window::WindowCandidate;
#[cfg(test)]
pub(crate) use self::window::estimate_planes;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::window::{ConfidenceBinding, WindowPass, WindowSite};
#[cfg(any(test, feature = "bench-api"))]
pub use self::window::{SEPARABLE_MAX_ABS, SEPARABLE_MIN_PSNR};
pub use crate::collab::constants::CollabVariant;
#[cfg(any(test, feature = "bench-api"))]
pub use crate::collab::constants::{Centre, Walk, tile_height, tile_width};

/// The fused windowed NLM kernels, one launch per temporal offset.
pub const NLM_WINDOW: &str = "nlm_window";
/// The per-pixel accumulation on the separable NLM path.
pub const NLM_ACCUMULATE: &str = "nlm_accumulate";
/// The nl4d grouping, filtering and scatter kernel.
pub const COLLAB_FUSED: &str = "collab_fused";

/// Whether `name` is a candidate of the site `site` in this build.
pub fn candidate_known(site: &str, name: &str) -> bool {
    match site {
        NLM_WINDOW => WindowCandidate::from_name(name).is_some(),
        NLM_ACCUMULATE => AccumulateCandidate::from_name(name).is_some(),
        COLLAB_FUSED => CollabVariant::from_name(name).is_some(),
        COLLAB_SEARCH => SearchVariant::from_name(name).is_some(),
        COLLAB_FILTER => FilterCandidate::from_name(name).is_some(),
        MOTION_LEVEL3 => Level3Candidate::from_name(name).is_some(),
        MOTION_QUICK_SEARCH => QuickSearchCandidate::from_name(name).is_some(),
        MOTION_SUBPIXEL => SubpixelCandidate::from_name(name).is_some(),
        _ => false,
    }
}

/// FNV-1a 64-bit offset basis.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0100_0000_01b3;

fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    hash
}

fn fnv_u64(hash: u64, value: u64) -> u64 {
    let bytes = value.to_le_bytes();
    fnv_bytes(hash, &bytes)
}

fn matches_nlm_window(name: &str) -> bool {
    name.starts_with("nlm_window_")
}

fn matches_nlm_accumulate(name: &str) -> bool {
    name.starts_with("nlm_accumulate_")
}

fn matches_collab_fused(name: &str) -> bool {
    name.starts_with("collab_fused_")
}

fn matches_collab_search(name: &str) -> bool {
    name.starts_with("collab_search_")
}

fn matches_collab_filter(name: &str) -> bool {
    name.starts_with("collab_filter_")
}

fn matches_motion_subpixel(name: &str) -> bool {
    name == "pass_subpixel" || name.starts_with("pass_subpixel_")
}

fn matches_motion_level3(name: &str) -> bool {
    name == "pass_level_search_level3" || name.starts_with("pass_level_search_level3_")
}

fn matches_motion_quick_search(name: &str) -> bool {
    name == "pass_quick_search" || name.starts_with("pass_quick_search_")
}

pub(crate) type ShaderMatcher = fn(&str) -> bool;

fn site_digest<C: SiteCandidate>(matches_shader: ShaderMatcher) -> u64 {
    let mut hash = FNV_OFFSET;
    hash = fnv_bytes(hash, C::SITE.as_bytes());
    hash = fnv_u64(hash, C::ALL.len() as u64);

    for &candidate in C::ALL {
        let name_bytes = candidate.name().as_bytes();
        let fidelity_bytes = candidate.fidelity().class().name().as_bytes();
        hash = fnv_bytes(hash, name_bytes);
        hash = fnv_bytes(hash, fidelity_bytes);
    }

    #[cfg(any(feature = "vulkan", feature = "metal"))]
    {
        for entry in crate::gpu::shader_index::ALL {
            if matches_shader(entry.name) {
                hash = fnv_bytes(hash, entry.name.as_bytes());
                hash = fnv_u64(hash, entry.source_hash);
            }
        }
    }

    #[cfg(not(any(feature = "vulkan", feature = "metal")))]
    {
        let _ = matches_shader;
    }

    hash
}

fn insert_site<C: SiteCandidate>(
    catalog: &mut BTreeMap<String, u64>,
    name: &str,
    matches_shader: ShaderMatcher,
) {
    let key = name.to_string();
    let digest = site_digest::<C>(matches_shader);
    catalog.insert(key, digest);
}

fn build_site_catalog() -> BTreeMap<String, u64> {
    let mut catalog = BTreeMap::new();
    insert_site::<WindowCandidate>(&mut catalog, NLM_WINDOW, matches_nlm_window);
    insert_site::<AccumulateCandidate>(&mut catalog, NLM_ACCUMULATE, matches_nlm_accumulate);
    insert_site::<CollabVariant>(&mut catalog, COLLAB_FUSED, matches_collab_fused);
    insert_site::<SearchVariant>(&mut catalog, COLLAB_SEARCH, matches_collab_search);
    insert_site::<FilterCandidate>(&mut catalog, COLLAB_FILTER, matches_collab_filter);
    insert_site::<SubpixelCandidate>(&mut catalog, MOTION_SUBPIXEL, matches_motion_subpixel);
    insert_site::<Level3Candidate>(&mut catalog, MOTION_LEVEL3, matches_motion_level3);
    insert_site::<QuickSearchCandidate>(&mut catalog, MOTION_QUICK_SEARCH, matches_motion_quick_search);
    catalog
}

static SITE_CATALOG: LazyLock<BTreeMap<String, u64>> = LazyLock::new(build_site_catalog);

/// Per-site catalog hashes for every tunable launch site in this build.
pub fn site_catalog() -> &'static BTreeMap<String, u64> {
    &SITE_CATALOG
}

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) fn site_shader_matchers() -> Vec<(&'static str, ShaderMatcher)> {
    vec![
        (NLM_WINDOW, matches_nlm_window),
        (NLM_ACCUMULATE, matches_nlm_accumulate),
        (COLLAB_FUSED, matches_collab_fused),
        (COLLAB_SEARCH, matches_collab_search),
        (COLLAB_FILTER, matches_collab_filter),
        (MOTION_SUBPIXEL, matches_motion_subpixel),
        (MOTION_LEVEL3, matches_motion_level3),
        (MOTION_QUICK_SEARCH, matches_motion_quick_search),
    ]
}
