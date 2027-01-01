#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_gpu_client::tune::VariantSite;
use av_gpu_client::tune::{
    DeviceLimits,
    Families,
    FamilyId,
    Fidelity,
    FlatFamily,
    LaunchShape,
    Legality,
    SiteCandidate,
    SiteKey,
};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, zero_words};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::guide::{GuideFrame, GuideLayout};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::params::FlowParams;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::patchmatch::{FlowSoaBuffers, pm_refine_kernel, run_pm_l1_refine_direct};

/// Stage 2 `L1` PatchMatch refinement site (`luma` and `chroma`).
pub const FLOW_PM_REFINE: &str = "flow_pm_refine";

/// Builds the [SiteKey] for `flow_pm_refine` at an `l1_width x l1_height` grid.
pub fn flow_pm_refine_key(l1_width: u32, l1_height: u32, has_chroma: bool) -> SiteKey {
    SiteKey::builder(FLOW_PM_REFINE, l1_width, l1_height)
        .param("chroma", u8::from(has_chroma))
        .build()
}

/// A workgroup-shape launch variant for `L1` `flow_pm_refine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowPmRefineCandidate {
    /// Exact 16x16 workgroup baseline.
    Wg16x16,
    /// Exact 32x8 workgroup shape.
    Wg32x8,
    /// Exact 8x8 workgroup shape.
    Wg8x8,
}

impl FlowPmRefineCandidate {
    /// Direct dispatch workgroup dimensions `[x, y, z]` for an `l1_width x l1_height` flow grid.
    pub const fn groups(self, l1_width: u32, l1_height: u32) -> [u32; 3] {
        match self {
            Self::Wg16x16 => [l1_width.div_ceil(16), l1_height.div_ceil(16), 2],
            Self::Wg32x8 => [l1_width.div_ceil(32), l1_height.div_ceil(8), 2],
            Self::Wg8x8 => [l1_width.div_ceil(8), l1_height.div_ceil(8), 2],
        }
    }

    /// Workgroup launch shape in threads.
    pub const fn shape(self) -> LaunchShape {
        match self {
            Self::Wg16x16 => LaunchShape { x: 16, y: 16 },
            Self::Wg32x8 => LaunchShape { x: 32, y: 8 },
            Self::Wg8x8 => LaunchShape { x: 8, y: 8 },
        }
    }

    /// Static shared-memory allocation in bytes.
    pub const fn shared_bytes(self) -> usize {
        0
    }

    /// Whether this candidate fits within `limits`.
    pub fn fits_device(self, limits: &DeviceLimits, _legality: &Legality) -> bool {
        let shape = self.shape();
        let (max_x, max_y, _) = limits.max_cube_dim;
        self.shared_bytes() <= limits.max_shared_bytes
            && shape.units() <= limits.max_units_per_cube
            && shape.x <= max_x
            && shape.y <= max_y
    }
}

const FLOW_PM_REFINE_FAMILIES: &[FlatFamily<FlowPmRefineCandidate>] = &[
    FlatFamily {
        id: FamilyId("wg16x16"),
        representative: FlowPmRefineCandidate::Wg16x16,
        members: &[FlowPmRefineCandidate::Wg16x16],
    },
    FlatFamily {
        id: FamilyId("wg32x8"),
        representative: FlowPmRefineCandidate::Wg32x8,
        members: &[FlowPmRefineCandidate::Wg32x8],
    },
    FlatFamily {
        id: FamilyId("wg8x8"),
        representative: FlowPmRefineCandidate::Wg8x8,
        members: &[FlowPmRefineCandidate::Wg8x8],
    },
];

impl SiteCandidate for FlowPmRefineCandidate {
    const SITE: &'static str = FLOW_PM_REFINE;
    const ALL: &'static [Self] = &[Self::Wg16x16, Self::Wg32x8, Self::Wg8x8];

    fn name(self) -> &'static str {
        match self {
            Self::Wg16x16 => "wg16x16",
            Self::Wg32x8 => "wg32x8",
            Self::Wg8x8 => "wg8x8",
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(FLOW_PM_REFINE_FAMILIES)
    }
}

/// Tunable launch site for Stage 2 `L1` `flow_pm_refine`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FlowPmRefineSite<'a> {
    pub(crate) client: &'a GpuClient,
    pub(crate) prev_guide: &'a GuideFrame,
    pub(crate) curr_guide: &'a GuideFrame,
    pub(crate) layout: &'a GuideLayout,
    pub(crate) in_flows: &'a FlowSoaBuffers,
    pub(crate) out_flows: &'a FlowSoaBuffers,
    pub(crate) dir_stride_words: u32,
    pub(crate) frame_idx: u32,
    pub(crate) iter_flags: u32,
    pub(crate) params: FlowParams,
    pub(crate) has_chroma: bool,
    pub(crate) placeholder: &'a GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for FlowPmRefineSite<'_> {
    type Candidate = FlowPmRefineCandidate;
    type Outputs = FlowSoaBuffers;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        let l1 = self.layout.l1();
        flow_pm_refine_key(l1.width, l1.height, self.has_chroma)
    }

    fn shape(&self, candidate: FlowPmRefineCandidate) -> LaunchShape {
        candidate.shape()
    }

    fn shared_bytes(&self, candidate: FlowPmRefineCandidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, _candidate: FlowPmRefineCandidate) -> u32 {
        1
    }

    fn entry(&self, candidate: FlowPmRefineCandidate) -> &'static KernelEntry {
        pm_refine_kernel(candidate, self.has_chroma)
    }

    fn spec(&self, _candidate: FlowPmRefineCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn launch(&self, candidate: FlowPmRefineCandidate, outputs: &FlowSoaBuffers) -> Result<(), GpuError> {
        run_pm_l1_refine_direct(
            self.client,
            candidate,
            self.prev_guide,
            self.curr_guide,
            self.layout,
            self.in_flows,
            outputs,
            self.dir_stride_words,
            self.frame_idx,
            self.iter_flags,
            &self.params,
            self.has_chroma,
            self.placeholder,
        )
    }

    fn real_outputs(&self) -> FlowSoaBuffers {
        self.out_flows.clone()
    }

    fn scratch_outputs(&self) -> Result<FlowSoaBuffers, GpuError> {
        let outputs = FlowSoaBuffers {
            xy: self.client.alloc(self.out_flows.xy.bytes())?,
            cost: self.client.alloc(self.out_flows.cost.bytes())?,
        };
        self.clear_outputs(&outputs)?;

        Ok(outputs)
    }

    fn clear_outputs(&self, outputs: &FlowSoaBuffers) -> Result<(), GpuError> {
        zero_words(self.client, outputs.xy.whole())?;
        zero_words(self.client, outputs.cost.whole())
    }

    fn read_planes(&self, outputs: &FlowSoaBuffers) -> Result<Vec<Vec<f32>>, GpuError> {
        let xy: Vec<f32> = self.client.read(&outputs.xy)?;
        let cost: Vec<f32> = self.client.read(&outputs.cost)?;

        Ok(vec![xy, cost])
    }
}
