mod accumulate;
mod collab;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod collab_search_verify;
mod collab_split;
mod flow_guide_prefilter;
mod flow_ic_subpixel;
mod flow_l0_refine;
mod flow_pm_l1;
mod flow_pm_refine;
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
pub(crate) use self::collab_search_verify::{
    SEARCH_TIE_MARGIN,
    SearchVerifyContext,
    search_tie_margin,
    verify_search_members,
};
pub use self::collab_split::{COLLAB_FILTER, COLLAB_SEARCH, FilterCandidate, SearchVariant};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::collab_split::{CollabFilterSite, CollabSearchSite, SearchOutputs};
#[cfg(any(test, feature = "bench-api"))]
pub use self::collab_split::{SEARCH_VARIANT_COUNT, SEARCH_VARIANTS};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::flow_guide_prefilter::FlowGuidePrefilterOutputs;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::flow_guide_prefilter::FlowGuidePrefilterSite;
#[cfg(test)]
pub(crate) use self::flow_guide_prefilter::flow_guide_prefilter_key;
pub use self::flow_guide_prefilter::{FLOW_GUIDE_PREFILTER, FlowGuidePrefilterCandidate};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::flow_ic_subpixel::FlowIcSubpixelOutputs;
pub use self::flow_ic_subpixel::{FLOW_IC_SUBPIXEL, FlowIcSubpixelCandidate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::flow_ic_subpixel::{FlowIcSubpixelSite, flow_ic_subpixel_key};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) use self::flow_l0_refine::compare_l0_refine_outputs;
pub use self::flow_l0_refine::{FLOW_L0_REFINE, FlowL0RefineCandidate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::flow_l0_refine::{FlowL0RefineSite, flow_l0_refine_key};
pub use self::flow_pm_l1::{FLOW_PM_L1, FlowPmL1Candidate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::flow_pm_l1::{FlowPmL1Site, flow_pm_l1_key};
pub use self::flow_pm_refine::{FLOW_PM_REFINE, FlowPmRefineCandidate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::flow_pm_refine::{FlowPmRefineSite, flow_pm_refine_key};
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
        FLOW_GUIDE_PREFILTER => FlowGuidePrefilterCandidate::from_name(name).is_some(),
        FLOW_IC_SUBPIXEL => FlowIcSubpixelCandidate::from_name(name).is_some(),
        FLOW_L0_REFINE => FlowL0RefineCandidate::from_name(name).is_some(),
        FLOW_PM_L1 => FlowPmL1Candidate::from_name(name).is_some(),
        FLOW_PM_REFINE => FlowPmRefineCandidate::from_name(name).is_some(),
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

fn matches_flow_guide_prefilter(name: &str) -> bool {
    name.starts_with("flow_guide_prefilter")
}

fn matches_flow_ic_subpixel(name: &str) -> bool {
    name.starts_with("flow_ic_subpixel")
}

fn matches_flow_l0_refine(name: &str) -> bool {
    name.starts_with("flow_pm_l0_int_refine")
}

fn matches_flow_pm_l1(name: &str) -> bool {
    name.starts_with("flow_pm_propagate")
}

fn matches_flow_pm_refine(name: &str) -> bool {
    name.starts_with("flow_pm_refine")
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
    insert_site::<FlowGuidePrefilterCandidate>(
        &mut catalog,
        FLOW_GUIDE_PREFILTER,
        matches_flow_guide_prefilter,
    );
    insert_site::<FlowIcSubpixelCandidate>(&mut catalog, FLOW_IC_SUBPIXEL, matches_flow_ic_subpixel);
    insert_site::<FlowL0RefineCandidate>(&mut catalog, FLOW_L0_REFINE, matches_flow_l0_refine);
    insert_site::<FlowPmL1Candidate>(&mut catalog, FLOW_PM_L1, matches_flow_pm_l1);
    insert_site::<FlowPmRefineCandidate>(&mut catalog, FLOW_PM_REFINE, matches_flow_pm_refine);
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
        (FLOW_GUIDE_PREFILTER, matches_flow_guide_prefilter),
        (FLOW_IC_SUBPIXEL, matches_flow_ic_subpixel),
        (FLOW_L0_REFINE, matches_flow_l0_refine),
        (FLOW_PM_L1, matches_flow_pm_l1),
        (FLOW_PM_REFINE, matches_flow_pm_refine),
    ]
}
