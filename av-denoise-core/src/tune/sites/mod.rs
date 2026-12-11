mod accumulate;
mod collab;
mod collab_split;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu_accumulate;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu_window;
mod window;

pub use self::accumulate::AccumulateCandidate;
pub use self::collab::{CollabShape, CollabValues};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::collab::{GpuCollabInputs, GpuCollabOutputs, GpuCollabSite};
pub use self::collab_split::{
    COLLAB_FILTER,
    COLLAB_SEARCH,
    FilterCandidate,
    SEARCH_VARIANT_COUNT,
    SEARCH_VARIANTS,
    SearchVariant,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::collab_split::{GpuCollabFilterSite, GpuCollabSearchSite, GpuSearchOutputs};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::gpu_accumulate::GpuAccumulateSite;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::gpu_window::{GpuConfidenceBinding, GpuWindowPass, GpuWindowSite};
#[cfg(test)]
pub(crate) use self::window::estimate_planes;
pub use self::window::{SEPARABLE_MAX_ABS, SEPARABLE_MIN_PSNR, WindowCandidate};
pub use crate::collab::constants::{Centre, CollabVariant, Walk, tile_height, tile_width};
use crate::tune::site::SiteCandidate;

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
        _ => false,
    }
}
