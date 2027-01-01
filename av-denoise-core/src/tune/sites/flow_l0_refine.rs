#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_gpu_client::tune::{CompareResult, FidelityClass, VariantSite};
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
    supports_exact_subgroup,
};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, zero_words};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::guide::{GuideFrame, GuideLayout};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::patchmatch::{FlowSoaBuffers, l0_refine_kernel, run_l0_refine_direct};

/// Stage 2 full-resolution `L0` integer refinement site.
pub const FLOW_L0_REFINE: &str = "flow_l0_refine";

/// Maximum allowed SAD delta when candidate and baseline select the same integer vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const L0_MATCHED_MAX_SAD_DELTA: f32 = 1.0e-5;

/// Maximum allowed SAD delta when matched vectors cross the `src_mad < 0.001` flat early-out boundary.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const L0_FLAT_BOUNDARY_MAX_SAD_DELTA: f32 = 5.0e-3;

/// Maximum allowed SAD delta on a tie-broken block where integer vectors differ.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const L0_TIE_MAX_SAD_DELTA: f32 = 2.0e-4;

/// Rounding fidelity bound advertised by subgroup-cooperative `L0` integer refinement variants.
const L0_SUBGROUP_FIDELITY: Fidelity = Fidelity::Rounding {
    min_psnr: 70.0,
    max_abs: 2.0e-4,
};

/// Builds the [SiteKey] for `flow_l0_refine` at `width x height`.
pub fn flow_l0_refine_key(width: u32, height: u32) -> SiteKey {
    SiteKey::builder(FLOW_L0_REFINE, width, height).build()
}

/// A launch variant for `flow_pm_l0_int_refine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowL0RefineCandidate {
    /// Exact 16x16 workgroup baseline with zero shared memory.
    Wg16x16,
    /// Exact 8x8 workgroup with shared-memory `prev_l0` tile.
    Wg8x8Tiled,
    /// 4 blocks per 128-thread workgroup using wave32 subgroup cooperation.
    Sub32B4,
    /// 8 blocks per 256-thread workgroup using wave32 subgroup cooperation.
    Sub32B8,
    /// 8 blocks per 128-thread workgroup using wave16 subgroup cooperation.
    Sub16B8,
    /// 4 blocks per 256-thread workgroup using wave64 subgroup cooperation.
    Sub64B4,
}

impl FlowL0RefineCandidate {
    /// Direct dispatch workgroup dimensions `[x, y, z]` for an `l1_width x l1_height` flow grid.
    pub const fn groups(self, l1_width: u32, l1_height: u32) -> [u32; 3] {
        match self {
            Self::Wg16x16 => [l1_width.div_ceil(16), l1_height.div_ceil(16), 2],
            Self::Wg8x8Tiled => [l1_width.div_ceil(8), l1_height.div_ceil(8), 2],
            Self::Sub32B4 | Self::Sub64B4 => [l1_width.div_ceil(4), l1_height, 2],
            Self::Sub32B8 | Self::Sub16B8 => [l1_width.div_ceil(8), l1_height, 2],
        }
    }

    /// Workgroup launch shape in threads.
    pub const fn shape(self) -> LaunchShape {
        match self {
            Self::Wg16x16 => LaunchShape { x: 16, y: 16 },
            Self::Wg8x8Tiled => LaunchShape { x: 8, y: 8 },
            Self::Sub32B4 | Self::Sub16B8 => LaunchShape { x: 128, y: 1 },
            Self::Sub32B8 | Self::Sub64B4 => LaunchShape { x: 256, y: 1 },
        }
    }

    /// Static shared-memory allocation in bytes.
    pub const fn shared_bytes(self) -> usize {
        match self {
            Self::Wg16x16 => 0,
            Self::Wg8x8Tiled => 7_056,
            Self::Sub32B4 | Self::Sub64B4 => 6_400,
            Self::Sub32B8 | Self::Sub16B8 => 12_800,
        }
    }

    /// Whether `limits` guarantees the exact subgroup width required by this candidate.
    pub fn legal_for(self, limits: &DeviceLimits) -> bool {
        match self {
            Self::Wg16x16 | Self::Wg8x8Tiled => true,
            Self::Sub32B4 | Self::Sub32B8 => supports_exact_subgroup(limits, 32),
            Self::Sub16B8 => supports_exact_subgroup(limits, 16),
            Self::Sub64B4 => supports_exact_subgroup(limits, 64),
        }
    }

    /// Whether this candidate is legal and fits within `limits`.
    pub fn fits_device(self, limits: &DeviceLimits, _legality: &Legality) -> bool {
        if !self.legal_for(limits) {
            return false;
        }

        let shape = self.shape();
        let (max_x, max_y, _) = limits.max_cube_dim;
        self.shared_bytes() <= limits.max_shared_bytes
            && shape.units() <= limits.max_units_per_cube
            && shape.x <= max_x
            && shape.y <= max_y
    }
}

const FLOW_L0_REFINE_FAMILIES: &[FlatFamily<FlowL0RefineCandidate>] = &[
    FlatFamily {
        id: FamilyId("wg16x16"),
        representative: FlowL0RefineCandidate::Wg16x16,
        members: &[FlowL0RefineCandidate::Wg16x16],
    },
    FlatFamily {
        id: FamilyId("wg8x8_tiled"),
        representative: FlowL0RefineCandidate::Wg8x8Tiled,
        members: &[FlowL0RefineCandidate::Wg8x8Tiled],
    },
    FlatFamily {
        id: FamilyId("sub32"),
        representative: FlowL0RefineCandidate::Sub32B4,
        members: &[FlowL0RefineCandidate::Sub32B4, FlowL0RefineCandidate::Sub32B8],
    },
    FlatFamily {
        id: FamilyId("sub16"),
        representative: FlowL0RefineCandidate::Sub16B8,
        members: &[FlowL0RefineCandidate::Sub16B8],
    },
    FlatFamily {
        id: FamilyId("sub64"),
        representative: FlowL0RefineCandidate::Sub64B4,
        members: &[FlowL0RefineCandidate::Sub64B4],
    },
];

impl SiteCandidate for FlowL0RefineCandidate {
    const SITE: &'static str = FLOW_L0_REFINE;
    const ALL: &'static [Self] = &[
        Self::Wg16x16,
        Self::Wg8x8Tiled,
        Self::Sub32B4,
        Self::Sub32B8,
        Self::Sub16B8,
        Self::Sub64B4,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Wg16x16 => "wg16x16",
            Self::Wg8x8Tiled => "wg8x8_tiled",
            Self::Sub32B4 => "sub32_b4",
            Self::Sub32B8 => "sub32_b8",
            Self::Sub16B8 => "sub16_b8",
            Self::Sub64B4 => "sub64_b4",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Wg16x16 | Self::Wg8x8Tiled => Fidelity::Exact,
            Self::Sub32B4 | Self::Sub32B8 | Self::Sub16B8 | Self::Sub64B4 => L0_SUBGROUP_FIDELITY,
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(FLOW_L0_REFINE_FAMILIES)
    }
}

/// Tunable launch site for Stage 2 full-resolution `flow_pm_l0_int_refine`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FlowL0RefineSite<'a> {
    pub(crate) client: &'a GpuClient,
    pub(crate) prev_guide: &'a GuideFrame,
    pub(crate) curr_guide: &'a GuideFrame,
    pub(crate) layout: &'a GuideLayout,
    pub(crate) in_xy: &'a GpuBuffer,
    pub(crate) out_flows: &'a FlowSoaBuffers,
    pub(crate) dir_stride_words: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for FlowL0RefineSite<'_> {
    type Candidate = FlowL0RefineCandidate;
    type Outputs = FlowSoaBuffers;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        flow_l0_refine_key(self.layout.width, self.layout.height)
    }

    fn shape(&self, candidate: FlowL0RefineCandidate) -> LaunchShape {
        candidate.shape()
    }

    fn shared_bytes(&self, candidate: FlowL0RefineCandidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, _candidate: FlowL0RefineCandidate) -> u32 {
        1
    }

    fn entry(&self, candidate: FlowL0RefineCandidate) -> &'static KernelEntry {
        l0_refine_kernel(candidate)
    }

    fn spec(&self, _candidate: FlowL0RefineCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: FlowL0RefineCandidate, limits: &DeviceLimits, _legality: &Legality) -> bool {
        candidate.legal_for(limits)
    }

    fn launch(&self, candidate: FlowL0RefineCandidate, outputs: &FlowSoaBuffers) -> Result<(), GpuError> {
        run_l0_refine_direct(
            self.client,
            candidate,
            self.prev_guide,
            self.curr_guide,
            self.layout,
            self.in_xy,
            outputs,
            self.dir_stride_words,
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

    fn verify_candidate(
        &self,
        candidate: FlowL0RefineCandidate,
        baseline_outputs: &FlowSoaBuffers,
        candidate_outputs: &FlowSoaBuffers,
    ) -> Result<CompareResult, GpuError> {
        let base_xy: Vec<f32> = self.client.read(&baseline_outputs.xy)?;
        let base_cost: Vec<f32> = self.client.read(&baseline_outputs.cost)?;
        let cand_xy: Vec<f32> = self.client.read(&candidate_outputs.xy)?;
        let cand_cost: Vec<f32> = self.client.read(&candidate_outputs.cost)?;
        let l1 = self.layout.l1();
        let l1_blocks = (l1.width * l1.height) as usize;
        let dir_stride = self.dir_stride_words as usize;
        let exact = candidate.fidelity().class() == FidelityClass::Exact;

        Ok(compare_l0_refine_outputs(
            &base_xy, &base_cost, &cand_xy, &cand_cost, l1_blocks, dir_stride, exact,
        ))
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn compare_l0_refine_outputs(
    base_xy: &[f32],
    base_cost: &[f32],
    cand_xy: &[f32],
    cand_cost: &[f32],
    l1_blocks: usize,
    dir_stride: usize,
    exact: bool,
) -> CompareResult {
    if base_xy.len() != cand_xy.len() || base_cost.len() != cand_cost.len() {
        return CompareResult::Fail("flow_l0_refine output buffer lengths differ".to_string());
    }

    let total_blocks = l1_blocks * 2;
    let cost_stride = dir_stride / 2;
    let mut tie_breaks = 0_usize;

    for dir in 0..2_usize {
        let dir_base = dir * dir_stride;
        let cost_base = dir * cost_stride;

        for block in 0..l1_blocks {
            let idx = dir_base + block * 2;
            let cost_idx = cost_base + block;
            let base_vx = base_xy[idx];
            let base_vy = base_xy[idx + 1];
            let base_sad = base_cost[cost_idx];
            let cand_vx = cand_xy[idx];
            let cand_vy = cand_xy[idx + 1];
            let cand_sad = cand_cost[cost_idx];

            if exact {
                if base_vx.to_bits() != cand_vx.to_bits()
                    || base_vy.to_bits() != cand_vy.to_bits()
                    || base_sad.to_bits() != cand_sad.to_bits()
                {
                    return CompareResult::Fail(format!(
                        "exact L0 refine mismatch at dir={dir} block={block}: \
                         base=({base_vx}, {base_vy}, {base_sad}) cand=({cand_vx}, {cand_vy}, {cand_sad})"
                    ));
                }

                continue;
            }

            if !base_vx.is_finite()
                || !base_vy.is_finite()
                || !base_sad.is_finite()
                || !cand_vx.is_finite()
                || !cand_vy.is_finite()
                || !cand_sad.is_finite()
            {
                return CompareResult::Fail(format!(
                    "non-finite L0 refine output at dir={dir} block={block}: \
                     base=({base_vx}, {base_vy}, {base_sad}) cand=({cand_vx}, {cand_vy}, {cand_sad})"
                ));
            }

            let sad_delta = (cand_sad - base_sad).abs();
            if cand_vx == base_vx && cand_vy == base_vy {
                let max_sad_delta = if base_sad == 0.0 || cand_sad == 0.0 {
                    L0_FLAT_BOUNDARY_MAX_SAD_DELTA
                } else {
                    L0_MATCHED_MAX_SAD_DELTA
                };

                if sad_delta > max_sad_delta {
                    return CompareResult::Fail(format!(
                        "matched L0 block SAD delta {sad_delta:.6} exceeded {max_sad_delta:.6} \
                         at dir={dir} block={block}"
                    ));
                }
            } else {
                if sad_delta > L0_TIE_MAX_SAD_DELTA {
                    return CompareResult::Fail(format!(
                        "tie-broken L0 block SAD delta {sad_delta:.6} exceeded {L0_TIE_MAX_SAD_DELTA:.6} \
                         at dir={dir} block={block}: base=({base_vx}, {base_vy}) cand=({cand_vx}, {cand_vy})"
                    ));
                }

                tie_breaks += 1;
            }
        }
    }

    if !exact && tie_breaks * 200 > total_blocks {
        return CompareResult::Fail(format!(
            "L0 tie-break count {tie_breaks}/{total_blocks} exceeded 0.5% limit"
        ));
    }

    CompareResult::Pass
}
