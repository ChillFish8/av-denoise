mod accumulate;
mod collab;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod collab_search_verify;
mod collab_split;
mod motion_coarse;
pub(crate) mod motion_common;
mod motion_level1;
mod motion_level2;
mod motion_level3;
mod motion_quick_search;
mod motion_recalculate;
mod motion_subpixel;
mod window;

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
pub(crate) use self::motion_coarse::MotionCoarseSite;
pub use self::motion_coarse::{CoarseCandidate, MOTION_COARSE};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_level1::MotionLevel1Site;
pub use self::motion_level1::{Level1Candidate, MOTION_LEVEL1};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_level2::MotionLevel2Site;
pub use self::motion_level2::{Level2Candidate, MOTION_LEVEL2};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_level3::MotionLevel3Site;
pub use self::motion_level3::{Level3Candidate, MOTION_LEVEL3};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_quick_search::MotionQuickSearchSite;
pub use self::motion_quick_search::{MOTION_QUICK_SEARCH, QuickSearchCandidate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::motion_recalculate::MotionRecalculateSite;
pub use self::motion_recalculate::{MOTION_RECALCULATE, RecalculateCandidate};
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
        MOTION_COARSE => CoarseCandidate::from_name(name).is_some(),
        MOTION_LEVEL1 => Level1Candidate::from_name(name).is_some(),
        MOTION_LEVEL2 => Level2Candidate::from_name(name).is_some(),
        MOTION_LEVEL3 => Level3Candidate::from_name(name).is_some(),
        MOTION_QUICK_SEARCH => QuickSearchCandidate::from_name(name).is_some(),
        MOTION_RECALCULATE => RecalculateCandidate::from_name(name).is_some(),
        MOTION_SUBPIXEL => SubpixelCandidate::from_name(name).is_some(),
        _ => false,
    }
}
