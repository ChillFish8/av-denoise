#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_gpu_client::tune::{CompareResult, FidelityClass, VariantSite, diff_plane};
use av_gpu_client::tune::{Families, FamilyId, Fidelity, FlatFamily, LaunchShape, SiteCandidate, SiteKey};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, zero_words};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::guide::{
    GuideFrame,
    GuideLayout,
    prefilter_kernel,
    run_prefilter_candidate,
    unpack_l0_unorm16x2_host,
};

/// Stage 0 perceptual `L0` bilateral prefilter and `L1` luma/sigma pyramid site.
pub const FLOW_GUIDE_PREFILTER: &str = "flow_guide_prefilter";

/// Maximum allowed per-element absolute drift for `pyramid_luma` and inlier `pyramid_sigma` values.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const PREFILTER_MAX_ABS: f32 = 1.0e-5;

/// Minimum allowed PSNR in dB for `pyramid_luma` under `Wg16x16Subl1`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const PREFILTER_LUMA_MIN_PSNR: f64 = 100.0;

/// Minimum allowed PSNR in dB for `pyramid_sigma` under `Wg16x16Subl1`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const PREFILTER_SIGMA_MIN_PSNR: f64 = 80.0;

/// Rounding fidelity bound advertised by the subgroup-shuffled `L1` reduction variant.
const PREFILTER_SUBL1_FIDELITY: Fidelity = Fidelity::Rounding {
    min_psnr: 100.0,
    max_abs: 1.0e-5,
};

/// Builds the [SiteKey] for `flow_guide_prefilter` at `width x height`.
pub fn flow_guide_prefilter_key(width: u32, height: u32) -> SiteKey {
    SiteKey::builder(FLOW_GUIDE_PREFILTER, width, height).build()
}

/// A launch variant for `flow_guide_prefilter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowGuidePrefilterCandidate {
    /// Exact 16x16 workgroup baseline with direct workgroup histogram atomics.
    Wg16x16,
    /// Exact 16x8 workgroup processing 2 pixels per thread over the same 16x16 tile.
    Wg16x8,
    /// Exact 16x16 workgroup with subgroup-coalesced histogram atomics.
    Wg16x16Subhist,
    /// 256x1 workgroup with subgroup-coalesced histograms and 16-lane shuffle `L1` reductions.
    Wg16x16Subl1,
}

impl FlowGuidePrefilterCandidate {
    /// Workgroup launch shape in threads.
    pub const fn shape(self) -> LaunchShape {
        match self {
            Self::Wg16x16 | Self::Wg16x16Subhist => LaunchShape { x: 16, y: 16 },
            Self::Wg16x8 => LaunchShape { x: 16, y: 8 },
            Self::Wg16x16Subl1 => LaunchShape { x: 256, y: 1 },
        }
    }

    /// Static shared-memory allocation in bytes.
    pub const fn shared_bytes(self) -> usize {
        match self {
            Self::Wg16x16 | Self::Wg16x8 | Self::Wg16x16Subhist => 3_216,
            Self::Wg16x16Subl1 => 2_192,
        }
    }

    /// Narrowest subgroup plane width required by this candidate.
    pub const fn min_plane_size(self) -> u32 {
        match self {
            Self::Wg16x16 | Self::Wg16x8 | Self::Wg16x16Subhist => 1,
            Self::Wg16x16Subl1 => 16,
        }
    }
}

const FLOW_GUIDE_PREFILTER_FAMILIES: &[FlatFamily<FlowGuidePrefilterCandidate>] = &[
    FlatFamily {
        id: FamilyId("wg16x16"),
        representative: FlowGuidePrefilterCandidate::Wg16x16,
        members: &[FlowGuidePrefilterCandidate::Wg16x16],
    },
    FlatFamily {
        id: FamilyId("wg16x8"),
        representative: FlowGuidePrefilterCandidate::Wg16x8,
        members: &[FlowGuidePrefilterCandidate::Wg16x8],
    },
    FlatFamily {
        id: FamilyId("subhist"),
        representative: FlowGuidePrefilterCandidate::Wg16x16Subhist,
        members: &[FlowGuidePrefilterCandidate::Wg16x16Subhist],
    },
    FlatFamily {
        id: FamilyId("subl1"),
        representative: FlowGuidePrefilterCandidate::Wg16x16Subl1,
        members: &[FlowGuidePrefilterCandidate::Wg16x16Subl1],
    },
];

impl SiteCandidate for FlowGuidePrefilterCandidate {
    const SITE: &'static str = FLOW_GUIDE_PREFILTER;
    const ALL: &'static [Self] = &[
        Self::Wg16x16,
        Self::Wg16x8,
        Self::Wg16x16Subhist,
        Self::Wg16x16Subl1,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Wg16x16 => "wg16x16",
            Self::Wg16x8 => "wg16x8",
            Self::Wg16x16Subhist => "wg16x16_subhist",
            Self::Wg16x16Subl1 => "wg16x16_subl1",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Wg16x16 | Self::Wg16x8 | Self::Wg16x16Subhist => Fidelity::Exact,
            Self::Wg16x16Subl1 => PREFILTER_SUBL1_FIDELITY,
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(FLOW_GUIDE_PREFILTER_FAMILIES)
    }
}

/// Output buffers produced by `flow_guide_prefilter`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FlowGuidePrefilterOutputs {
    pub(crate) l0: GpuBuffer,
    pub(crate) pyramid_luma: GpuBuffer,
    pub(crate) pyramid_sigma: GpuBuffer,
}

/// Tunable launch site for Stage 0 `flow_guide_prefilter`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FlowGuidePrefilterSite<'a> {
    pub(crate) client: &'a GpuClient,
    pub(crate) input_plane: &'a GpuBuffer,
    pub(crate) input_offset: u32,
    pub(crate) layout: &'a GuideLayout,
    pub(crate) slot: &'a GuideFrame,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
struct PrefilterPlanes {
    l0: Vec<f32>,
    pyramid_luma: Vec<f32>,
    pyramid_sigma: Vec<f32>,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl FlowGuidePrefilterSite<'_> {
    fn l1_count(&self) -> usize {
        let l1 = self.layout.l1();
        (l1.width * l1.height) as usize
    }

    fn read_l1_planes(&self, outputs: &FlowGuidePrefilterOutputs) -> Result<PrefilterPlanes, GpuError> {
        let l1_count = self.l1_count();
        let l0_packed: Vec<u32> = self.client.read(&outputs.l0)?;
        let l0 = unpack_l0_unorm16x2_host(&l0_packed, self.layout.width, self.layout.height);
        let mut pyramid_luma: Vec<f32> = self.client.read(&outputs.pyramid_luma)?;
        let mut pyramid_sigma: Vec<f32> = self.client.read(&outputs.pyramid_sigma)?;
        pyramid_luma.truncate(l1_count);
        pyramid_sigma.truncate(l1_count);

        Ok(PrefilterPlanes {
            l0,
            pyramid_luma,
            pyramid_sigma,
        })
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for FlowGuidePrefilterSite<'_> {
    type Candidate = FlowGuidePrefilterCandidate;
    type Outputs = FlowGuidePrefilterOutputs;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        flow_guide_prefilter_key(self.layout.width, self.layout.height)
    }

    fn shape(&self, candidate: FlowGuidePrefilterCandidate) -> LaunchShape {
        candidate.shape()
    }

    fn shared_bytes(&self, candidate: FlowGuidePrefilterCandidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, candidate: FlowGuidePrefilterCandidate) -> u32 {
        candidate.min_plane_size()
    }

    fn entry(&self, candidate: FlowGuidePrefilterCandidate) -> &'static KernelEntry {
        prefilter_kernel(candidate)
    }

    fn spec(&self, _candidate: FlowGuidePrefilterCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn launch(
        &self,
        candidate: FlowGuidePrefilterCandidate,
        outputs: &FlowGuidePrefilterOutputs,
    ) -> Result<(), GpuError> {
        run_prefilter_candidate(
            self.client,
            candidate,
            self.input_plane,
            self.input_offset,
            self.layout,
            &outputs.l0,
            &outputs.pyramid_luma,
            &outputs.pyramid_sigma,
        )
    }

    fn real_outputs(&self) -> FlowGuidePrefilterOutputs {
        FlowGuidePrefilterOutputs {
            l0: self.slot.l0.clone(),
            pyramid_luma: self.slot.pyramid_luma.clone(),
            pyramid_sigma: self.slot.pyramid_sigma.clone(),
        }
    }

    fn scratch_outputs(&self) -> Result<FlowGuidePrefilterOutputs, GpuError> {
        let outputs = FlowGuidePrefilterOutputs {
            l0: self.client.alloc(self.layout.l0_bytes())?,
            pyramid_luma: self.client.alloc(self.layout.pyramid_bytes())?,
            pyramid_sigma: self.client.alloc(self.layout.pyramid_bytes())?,
        };
        self.clear_outputs(&outputs)?;

        Ok(outputs)
    }

    fn clear_outputs(&self, outputs: &FlowGuidePrefilterOutputs) -> Result<(), GpuError> {
        zero_words(self.client, outputs.l0.whole())?;
        zero_words(self.client, outputs.pyramid_luma.whole())?;
        zero_words(self.client, outputs.pyramid_sigma.whole())
    }

    fn read_planes(&self, outputs: &FlowGuidePrefilterOutputs) -> Result<Vec<Vec<f32>>, GpuError> {
        let planes = self.read_l1_planes(outputs)?;

        Ok(vec![planes.l0, planes.pyramid_luma, planes.pyramid_sigma])
    }

    fn verify_candidate(
        &self,
        candidate: FlowGuidePrefilterCandidate,
        baseline_outputs: &FlowGuidePrefilterOutputs,
        candidate_outputs: &FlowGuidePrefilterOutputs,
    ) -> Result<CompareResult, GpuError> {
        let baseline = self.read_l1_planes(baseline_outputs)?;
        let candidate_planes = self.read_l1_planes(candidate_outputs)?;
        let exact = candidate.fidelity().class() == FidelityClass::Exact;

        Ok(compare_prefilter_outputs(&baseline, &candidate_planes, exact))
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn assert_bit_identical(label: &str, baseline: &[f32], candidate: &[f32]) -> Result<(), String> {
    if baseline.len() != candidate.len() {
        return Err(format!("flow_guide_prefilter {label} lengths differ"));
    }

    for (index, (&base_val, &cand_val)) in baseline.iter().zip(candidate.iter()).enumerate() {
        if base_val.to_bits() != cand_val.to_bits() {
            return Err(format!(
                "flow_guide_prefilter {label} mismatch at {index}: base={base_val} cand={cand_val}"
            ));
        }
    }

    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn compare_prefilter_outputs(
    baseline: &PrefilterPlanes,
    candidate: &PrefilterPlanes,
    exact: bool,
) -> CompareResult {
    let base_l0 = &baseline.l0;
    let cand_l0 = &candidate.l0;
    let base_luma = &baseline.pyramid_luma;
    let cand_luma = &candidate.pyramid_luma;
    let base_sigma = &baseline.pyramid_sigma;
    let cand_sigma = &candidate.pyramid_sigma;

    if let Err(reason) = assert_bit_identical("l0", base_l0, cand_l0) {
        return CompareResult::Fail(reason);
    }

    if exact {
        if let Err(reason) = assert_bit_identical("pyramid_luma", base_luma, cand_luma) {
            return CompareResult::Fail(reason);
        }

        if let Err(reason) = assert_bit_identical("pyramid_sigma", base_sigma, cand_sigma) {
            return CompareResult::Fail(reason);
        }

        return CompareResult::Pass;
    }

    if base_luma.len() != cand_luma.len() || base_sigma.len() != cand_sigma.len() {
        return CompareResult::Fail("flow_guide_prefilter pyramid lengths differ".to_string());
    }

    let luma_finite =
        base_luma.iter().all(|value| value.is_finite()) && cand_luma.iter().all(|value| value.is_finite());
    if !luma_finite {
        return CompareResult::Fail("non-finite pyramid_luma value".to_string());
    }

    let luma_diff = diff_plane(base_luma, cand_luma);
    if luma_diff.max_abs > PREFILTER_MAX_ABS {
        return CompareResult::Fail(format!(
            "pyramid_luma max_abs {:.6} exceeded {PREFILTER_MAX_ABS:.6}",
            luma_diff.max_abs
        ));
    }

    if luma_diff.psnr < PREFILTER_LUMA_MIN_PSNR {
        return CompareResult::Fail(format!(
            "pyramid_luma PSNR {:.2} dB below {PREFILTER_LUMA_MIN_PSNR:.2} dB",
            luma_diff.psnr
        ));
    }

    let sigma_finite =
        base_sigma.iter().all(|value| value.is_finite()) && cand_sigma.iter().all(|value| value.is_finite());
    if !sigma_finite {
        return CompareResult::Fail("non-finite pyramid_sigma value".to_string());
    }

    let sigma_diff = diff_plane(base_sigma, cand_sigma);
    if sigma_diff.psnr < PREFILTER_SIGMA_MIN_PSNR {
        return CompareResult::Fail(format!(
            "pyramid_sigma PSNR {:.2} dB below {PREFILTER_SIGMA_MIN_PSNR:.2} dB",
            sigma_diff.psnr
        ));
    }

    let sigma_outliers = base_sigma
        .iter()
        .zip(cand_sigma.iter())
        .filter(|(base_val, cand_val)| (*cand_val - *base_val).abs() > PREFILTER_MAX_ABS)
        .count();
    if sigma_outliers * 200 > base_sigma.len() {
        return CompareResult::Fail(format!(
            "pyramid_sigma outliers {sigma_outliers}/{} exceeded 0.5% limit",
            base_sigma.len()
        ));
    }

    CompareResult::Pass
}
