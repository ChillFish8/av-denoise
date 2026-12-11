mod accumulate;
mod collab;
mod collab_split;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu_accumulate;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu_window;
mod window;

use cubecl::prelude::*;
use cubecl::server::Handle;

pub use self::accumulate::{AccumulateCandidate, AccumulateSite};
pub use self::collab::{
    CollabInputs,
    CollabOutputs,
    CollabShape,
    CollabSite,
    CollabValues,
    compare_collab_outputs,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::collab::{GpuCollabInputs, GpuCollabOutputs, GpuCollabSite};
pub use self::collab_split::{
    COLLAB_FILTER,
    COLLAB_SEARCH,
    CollabFilterSite,
    CollabSearchSite,
    FilterCandidate,
    SEARCH_VARIANT_COUNT,
    SEARCH_VARIANTS,
    SearchOutputs,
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
pub use self::window::{
    ConfidenceBinding,
    SEPARABLE_MAX_ABS,
    SEPARABLE_MIN_PSNR,
    WindowCandidate,
    WindowPass,
    WindowSite,
};
pub use crate::collab::kernels::fused::{Centre, CollabVariant, Walk, tile_height, tile_width};
use crate::tune::fidelity::{CompareResult, Fidelity, diff_plane};
use crate::tune::gpu::{read_f32, zero_accumulators};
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

/// The NLM accumulators a windowed or accumulate launch adds into.
#[derive(Debug, Clone)]
pub struct AccumOutputs {
    pub accum: Handle,
    pub weight_sum: Handle,
    pub max_weight: Handle,
    /// Elements in `accum`, one per channel per pixel.
    pub accum_len: usize,
    /// Elements in `weight_sum` and in `max_weight`.
    pub pixels: usize,
}

/// A cube count of zero that still compiles the kernel it launches.
///
/// CubeCL drops a static launch of zero cubes before compiling it, so the count is read from a
/// buffer of zeros instead.
pub(crate) fn no_cubes(client: &Client) -> CubeCount {
    let counts = [0u32; 3];
    let bytes = u32::as_bytes(&counts);
    let handle = client.create_from_slice(bytes);
    CubeCount::Dynamic(handle.binding())
}

impl AccumOutputs {
    /// Every accumulator a launch adds into.
    pub(crate) fn handles(&self) -> Vec<Handle> {
        vec![
            self.accum.clone(),
            self.weight_sum.clone(),
            self.max_weight.clone(),
        ]
    }
}

/// Allocates zeroed accumulators for `pixels` pixels and `accum_len` accumulator lanes.
pub fn allocate_accum(client: &Client, accum_len: usize, pixels: usize) -> AccumOutputs {
    let accum = client.empty(accum_len * size_of::<f32>());
    let weight_sum = client.empty(pixels * size_of::<f32>());
    let max_weight = client.empty(pixels * size_of::<f32>());
    let outputs = AccumOutputs {
        accum,
        weight_sum,
        max_weight,
        accum_len,
        pixels,
    };

    clear_accum(client, &outputs);

    outputs
}

pub fn clear_accum(client: &Client, outputs: &AccumOutputs) {
    zero_accumulators(
        client,
        &outputs.accum,
        &outputs.weight_sum,
        &outputs.max_weight,
        outputs.accum_len,
        outputs.pixels,
    );
}

/// Compares two sets of accumulators plane by plane under `fidelity`.
pub fn compare_accum(
    client: &Client,
    baseline: &AccumOutputs,
    candidate: &AccumOutputs,
    fidelity: Fidelity,
) -> Result<CompareResult, anyhow::Error> {
    let planes = [
        (&baseline.accum, &candidate.accum, baseline.accum_len),
        (&baseline.weight_sum, &candidate.weight_sum, baseline.pixels),
        (&baseline.max_weight, &candidate.max_weight, baseline.pixels),
    ];
    let mut diffs = Vec::with_capacity(planes.len());

    for (expected_handle, actual_handle, len) in planes {
        let expected = read_f32(client, expected_handle, len)?;
        let actual = read_f32(client, actual_handle, len)?;
        let diff = diff_plane(&expected, &actual);
        diffs.push(diff);
    }

    let verdict = fidelity.judge(&diffs);

    Ok(verdict)
}
