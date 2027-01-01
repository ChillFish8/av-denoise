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
use crate::motion::flow::params::FlowParams;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::flow::subpixel::{ic_subpixel_kernel, run_ic_subpixel_direct};

/// Stage 3 structure-gated 16x16 Inverse Compositional sub-pixel polish site.
pub const FLOW_IC_SUBPIXEL: &str = "flow_ic_subpixel";

/// Maximum allowed per-block pixel endpoint error on active IC blocks.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const IC_MAX_EPE: f64 = 0.05;

/// Threshold above which an active IC block counts as an outlier in pixel-space verification.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const IC_OUTLIER_EPE: f64 = 2.0e-3;

/// Maximum allowed RMSE over inlier active IC blocks (`epe <= IC_OUTLIER_EPE`).
#[cfg(any(feature = "vulkan", feature = "metal"))]
const IC_MAX_INLIER_RMSE: f64 = 2.0e-4;

/// Rounding fidelity bound advertised by subgroup-cooperative IC sub-pixel variants.
const IC_SUBGROUP_FIDELITY: Fidelity = Fidelity::Rounding {
    min_psnr: 75.0,
    max_abs: 2.0e-3,
};

/// Builds the [SiteKey] for `flow_ic_subpixel` at `width x height` and `ic_iters`.
pub fn flow_ic_subpixel_key(width: u32, height: u32, ic_iters: u32) -> SiteKey {
    SiteKey::builder(FLOW_IC_SUBPIXEL, width, height)
        .param("iters", ic_iters)
        .build()
}

/// A launch variant for `flow_ic_subpixel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowIcSubpixelCandidate {
    /// Subgroup-independent 64-thread workgroup with shared-memory template/target tiles.
    Wg64Tiled,
    /// 4 blocks per 128-thread workgroup using wave32 subgroup cooperation.
    Sub32B4,
    /// 8 blocks per 256-thread workgroup using wave32 subgroup cooperation.
    Sub32B8,
    /// 8 blocks per 128-thread workgroup using wave16 subgroup cooperation.
    Sub16B8,
    /// 16 blocks per 256-thread workgroup using wave16 subgroup cooperation.
    Sub16B16,
}

impl FlowIcSubpixelCandidate {
    /// Number of horizontal `L1` blocks processed by one workgroup.
    pub const fn blocks_per_group(self) -> u32 {
        match self {
            Self::Wg64Tiled => 1,
            Self::Sub32B4 => 4,
            Self::Sub32B8 => 8,
            Self::Sub16B8 => 8,
            Self::Sub16B16 => 16,
        }
    }

    /// Direct dispatch workgroup dimensions `[x, y, z]` for an `l1_width x l1_height` flow grid.
    pub const fn groups(self, l1_width: u32, l1_height: u32) -> [u32; 3] {
        [l1_width.div_ceil(self.blocks_per_group()), l1_height, 2]
    }

    /// Workgroup launch shape in threads.
    pub const fn shape(self) -> LaunchShape {
        match self {
            Self::Wg64Tiled => LaunchShape { x: 64, y: 1 },
            Self::Sub32B4 | Self::Sub16B8 => LaunchShape { x: 128, y: 1 },
            Self::Sub32B8 | Self::Sub16B16 => LaunchShape { x: 256, y: 1 },
        }
    }

    /// Static shared-memory allocation in bytes.
    pub const fn shared_bytes(self) -> usize {
        match self {
            Self::Wg64Tiled => 2_216,
            Self::Sub32B4 => 5_776,
            Self::Sub32B8 => 11_552,
            Self::Sub16B8 => 11_552,
            Self::Sub16B16 => 23_104,
        }
    }

    /// Whether `limits` guarantees the exact subgroup width required by this candidate.
    pub fn legal_for(self, limits: &DeviceLimits) -> bool {
        match self {
            Self::Wg64Tiled => true,
            Self::Sub32B4 | Self::Sub32B8 => supports_exact_subgroup(limits, 32),
            Self::Sub16B8 | Self::Sub16B16 => supports_exact_subgroup(limits, 16),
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

const FLOW_IC_SUBPIXEL_FAMILIES: &[FlatFamily<FlowIcSubpixelCandidate>] = &[
    FlatFamily {
        id: FamilyId("wg64_tiled"),
        representative: FlowIcSubpixelCandidate::Wg64Tiled,
        members: &[FlowIcSubpixelCandidate::Wg64Tiled],
    },
    FlatFamily {
        id: FamilyId("sub32"),
        representative: FlowIcSubpixelCandidate::Sub32B4,
        members: &[FlowIcSubpixelCandidate::Sub32B4, FlowIcSubpixelCandidate::Sub32B8],
    },
    FlatFamily {
        id: FamilyId("sub16"),
        representative: FlowIcSubpixelCandidate::Sub16B8,
        members: &[
            FlowIcSubpixelCandidate::Sub16B8,
            FlowIcSubpixelCandidate::Sub16B16,
        ],
    },
];

impl SiteCandidate for FlowIcSubpixelCandidate {
    const SITE: &'static str = FLOW_IC_SUBPIXEL;
    const ALL: &'static [Self] = &[
        Self::Wg64Tiled,
        Self::Sub32B4,
        Self::Sub32B8,
        Self::Sub16B8,
        Self::Sub16B16,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Wg64Tiled => "wg64_tiled",
            Self::Sub32B4 => "sub32_b4",
            Self::Sub32B8 => "sub32_b8",
            Self::Sub16B8 => "sub16_b8",
            Self::Sub16B16 => "sub16_b16",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Wg64Tiled => Fidelity::Exact,
            Self::Sub32B4 | Self::Sub32B8 | Self::Sub16B8 | Self::Sub16B16 => IC_SUBGROUP_FIDELITY,
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(FLOW_IC_SUBPIXEL_FAMILIES)
    }
}

/// Output buffers written by `flow_ic_subpixel`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub(crate) struct FlowIcSubpixelOutputs {
    pub(crate) out_flows: GpuBuffer,
    pub(crate) out_ic_active: GpuBuffer,
}

/// Tunable launch site for Stage 3 `flow_ic_subpixel`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct FlowIcSubpixelSite<'a> {
    pub(crate) client: &'a GpuClient,
    pub(crate) prev_guide: &'a GuideFrame,
    pub(crate) curr_guide: &'a GuideFrame,
    pub(crate) layout: &'a GuideLayout,
    pub(crate) in_flows: &'a GpuBuffer,
    pub(crate) out_flows: &'a GpuBuffer,
    pub(crate) out_ic_active: &'a GpuBuffer,
    pub(crate) dir_stride_words: u32,
    pub(crate) params: FlowParams,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for FlowIcSubpixelSite<'_> {
    type Candidate = FlowIcSubpixelCandidate;
    type Outputs = FlowIcSubpixelOutputs;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        flow_ic_subpixel_key(self.layout.width, self.layout.height, self.params.ic_iters)
    }

    fn shape(&self, candidate: FlowIcSubpixelCandidate) -> LaunchShape {
        candidate.shape()
    }

    fn shared_bytes(&self, candidate: FlowIcSubpixelCandidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, _candidate: FlowIcSubpixelCandidate) -> u32 {
        1
    }

    fn entry(&self, candidate: FlowIcSubpixelCandidate) -> &'static KernelEntry {
        ic_subpixel_kernel(candidate)
    }

    fn spec(&self, _candidate: FlowIcSubpixelCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: FlowIcSubpixelCandidate, limits: &DeviceLimits, _legality: &Legality) -> bool {
        candidate.legal_for(limits)
    }

    fn launch(
        &self,
        candidate: FlowIcSubpixelCandidate,
        outputs: &FlowIcSubpixelOutputs,
    ) -> Result<(), GpuError> {
        run_ic_subpixel_direct(
            self.client,
            candidate,
            self.prev_guide,
            self.curr_guide,
            self.layout,
            self.in_flows,
            &outputs.out_flows,
            &outputs.out_ic_active,
            self.dir_stride_words,
            &self.params,
        )
    }

    fn real_outputs(&self) -> FlowIcSubpixelOutputs {
        FlowIcSubpixelOutputs {
            out_flows: self.out_flows.clone(),
            out_ic_active: self.out_ic_active.clone(),
        }
    }

    fn scratch_outputs(&self) -> Result<FlowIcSubpixelOutputs, GpuError> {
        let out_flows = self.client.alloc(self.out_flows.bytes())?;
        let out_ic_active = self.client.alloc(self.out_ic_active.bytes())?;
        let outputs = FlowIcSubpixelOutputs {
            out_flows,
            out_ic_active,
        };
        self.clear_outputs(&outputs)?;

        Ok(outputs)
    }

    fn clear_outputs(&self, outputs: &FlowIcSubpixelOutputs) -> Result<(), GpuError> {
        zero_words(self.client, outputs.out_flows.whole())?;
        zero_words(self.client, outputs.out_ic_active.whole())
    }

    fn read_planes(&self, outputs: &FlowIcSubpixelOutputs) -> Result<Vec<Vec<f32>>, GpuError> {
        let flows: Vec<f32> = self.client.read(&outputs.out_flows)?;
        let active: Vec<f32> = self.client.read(&outputs.out_ic_active)?;

        Ok(vec![flows, active])
    }

    fn verify_candidate(
        &self,
        candidate: FlowIcSubpixelCandidate,
        baseline_outputs: &FlowIcSubpixelOutputs,
        candidate_outputs: &FlowIcSubpixelOutputs,
    ) -> Result<CompareResult, GpuError> {
        let base_flows: Vec<f32> = self.client.read(&baseline_outputs.out_flows)?;
        let base_active: Vec<f32> = self.client.read(&baseline_outputs.out_ic_active)?;
        let cand_flows: Vec<f32> = self.client.read(&candidate_outputs.out_flows)?;
        let cand_active: Vec<f32> = self.client.read(&candidate_outputs.out_ic_active)?;

        let l1 = self.layout.l1();
        let l1_blocks = (l1.width * l1.height) as usize;
        let dir_stride = self.dir_stride_words as usize;
        let exact = candidate.fidelity().class() == FidelityClass::Exact;

        Ok(compare_ic_outputs(
            &base_flows,
            &base_active,
            &cand_flows,
            &cand_active,
            l1_blocks,
            dir_stride,
            exact,
        ))
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn compare_ic_outputs(
    base_flows: &[f32],
    base_active: &[f32],
    cand_flows: &[f32],
    cand_active: &[f32],
    l1_blocks: usize,
    dir_stride: usize,
    exact: bool,
) -> CompareResult {
    if base_flows.len() != cand_flows.len() || base_active.len() != cand_active.len() {
        return CompareResult::Fail("flow_ic_subpixel output buffer lengths differ".to_string());
    }

    let mut active_blocks = 0_usize;
    let mut outliers = 0_usize;
    let mut inliers = 0_usize;
    let mut inlier_sq_sum = 0.0_f64;
    let mut max_epe = 0.0_f64;

    for dir in 0..2_usize {
        let active_dir_base = dir * l1_blocks;
        let flow_dir_base = dir * dir_stride;

        for block in 0..l1_blocks {
            let active_idx = active_dir_base + block;
            let flow_idx = flow_dir_base + block * 3;

            let base_flag = base_active[active_idx];
            let cand_flag = cand_active[active_idx];
            if base_flag.to_bits() != cand_flag.to_bits() {
                return CompareResult::Fail(format!(
                    "ic_active mismatch at dir={dir} block={block}: base={base_flag} cand={cand_flag}"
                ));
            }

            let base_cost = base_flows[flow_idx + 2];
            let cand_cost = cand_flows[flow_idx + 2];
            if base_cost.to_bits() != cand_cost.to_bits() {
                return CompareResult::Fail(format!(
                    "prev_cost mismatch at dir={dir} block={block}: base={base_cost} cand={cand_cost}"
                ));
            }

            let base_vx = base_flows[flow_idx];
            let base_vy = base_flows[flow_idx + 1];
            let cand_vx = cand_flows[flow_idx];
            let cand_vy = cand_flows[flow_idx + 1];

            if base_flag != 1.0 || exact {
                if base_vx.to_bits() != cand_vx.to_bits() || base_vy.to_bits() != cand_vy.to_bits() {
                    return CompareResult::Fail(format!(
                        "flow bit mismatch at dir={dir} block={block} (active={base_flag}): \
                         base=({base_vx}, {base_vy}) cand=({cand_vx}, {cand_vy})"
                    ));
                }

                continue;
            }

            if !base_vx.is_finite() || !base_vy.is_finite() || !cand_vx.is_finite() || !cand_vy.is_finite() {
                return CompareResult::Fail(format!(
                    "non-finite flow at dir={dir} block={block}: \
                     base=({base_vx}, {base_vy}) cand=({cand_vx}, {cand_vy})"
                ));
            }

            let epe = f64::from(cand_vx - base_vx).hypot(f64::from(cand_vy - base_vy));
            active_blocks += 1;
            max_epe = max_epe.max(epe);

            if epe > IC_OUTLIER_EPE {
                outliers += 1;
            } else {
                inliers += 1;
                inlier_sq_sum += epe * epe;
            }
        }
    }

    if active_blocks == 0 {
        return CompareResult::Pass;
    }

    if max_epe > IC_MAX_EPE {
        return CompareResult::Fail(format!(
            "max active EPE {max_epe:.6} exceeded limit {IC_MAX_EPE:.6}"
        ));
    }

    let max_outliers = (active_blocks * 5).div_ceil(10_000).max(1);
    if outliers > max_outliers {
        return CompareResult::Fail(format!(
            "outlier count {outliers}/{active_blocks} (epe > {IC_OUTLIER_EPE:.4}) exceeded limit {max_outliers}"
        ));
    }

    if inliers > 0 {
        let inlier_rmse = (inlier_sq_sum / inliers as f64).sqrt();
        if inlier_rmse > IC_MAX_INLIER_RMSE {
            return CompareResult::Fail(format!(
                "inlier RMSE {inlier_rmse:.6} exceeded limit {IC_MAX_INLIER_RMSE:.6}"
            ));
        }
    }

    CompareResult::Pass
}
