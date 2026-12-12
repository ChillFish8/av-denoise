#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_gpu_client::tune::{CompareResult, DeviceLimits, LaunchShape, Legality, SiteKey, VariantSite};
use av_gpu_client::tune::{Families, FamilyId, Fidelity, FlatFamily, SiteCandidate};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::motion_common::{
    MotionSearchOutputs,
    MotionVerifyContext,
    MotionVerifyPolicy,
    PredictorSource,
    supports_warp32,
    verify_motion_search_outputs,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    PASS_RECALCULATE_SEARCH,
    PASS_RECALCULATE_SEARCH_W32_5WIDE,
    PASS_RECALCULATE_SEARCH_W32_C25,
    PASS_RECALCULATE_SEARCH_W32_C25_DUAL,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::PassRingBuffers;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::fine::{
    FineInputs,
    RecalcScratch,
    dispatch_recalculate_search_entry,
    recalculate_output_ranges,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::FINE;

/// The fine recalculation motion search pass.
pub const MOTION_RECALCULATE: &str = "motion_recalculate";

/// Minimum PSNR accepted for rounding recalculate candidates against the baseline.
const RECALC_MIN_PSNR: f64 = 80.0;

/// Maximum per-block normalized cost error accepted for rounding recalculate candidates.
const RECALC_MAX_ABS: f32 = 1.0e-3;

/// Maximum fraction of blocks permitted to pick a tied or better vector than baseline.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const RECALC_MAX_MISMATCH_FRAC: f64 = 0.01;

/// Relative tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const RECALC_PENALIZED_TIE_REL: f32 = 2.0e-3;

/// Absolute tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const RECALC_PENALIZED_TIE_ABS: f32 = 1.0e-4;

/// Relative tolerance when checking a differing block's reported SSD against CPU recomputation.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const RECALC_SSD_CHECK_REL: f32 = 1.0e-3;

/// Pair stats word index for level-3 `v`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_V: u32 = 2;

/// Pair stats word index for level-3 `area`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_AREA: u32 = 3;

/// Shared memory bytes used by the baseline 64-thread recalculate search kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_SHARED_BYTES: usize = 896;

/// Shared memory bytes used by the single-tile Warp32 recalculate search kernels.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_SINGLE_TILE_SHARED_BYTES: usize = 912;

/// Shared memory bytes used by the dual-tile Warp32 recalculate search kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_DUAL_TILE_SHARED_BYTES: usize = 1_536;

const FAMILY_RECALC_64_PAIR: FamilyId = FamilyId("recalc_64_pair");
const FAMILY_WARP32_5WIDE: FamilyId = FamilyId("warp32_5wide");
const FAMILY_WARP32_C25: FamilyId = FamilyId("warp32_c25");

/// One kernel candidate for the `motion_recalculate` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecalculateCandidate {
    /// Original 64-thread two-lane-per-candidate kernel.
    Baseline,
    /// 32-thread Warp32 kernel with 5-wide horizontal blocking.
    Warp32Wide5,
    /// 32-thread Warp32 kernel with one candidate per lane.
    Warp32C25,
    /// 32-thread Warp32 kernel with one candidate per lane and dual-staged tiles.
    Warp32C25Dual,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl RecalculateCandidate {
    fn entry(self) -> &'static KernelEntry {
        match self {
            Self::Baseline => &PASS_RECALCULATE_SEARCH,
            Self::Warp32Wide5 => &PASS_RECALCULATE_SEARCH_W32_5WIDE,
            Self::Warp32C25 => &PASS_RECALCULATE_SEARCH_W32_C25,
            Self::Warp32C25Dual => &PASS_RECALCULATE_SEARCH_W32_C25_DUAL,
        }
    }

    fn threads(self) -> u32 {
        match self {
            Self::Baseline => 64,
            Self::Warp32Wide5 | Self::Warp32C25 | Self::Warp32C25Dual => 32,
        }
    }

    fn shared_bytes(self) -> usize {
        match self {
            Self::Baseline => BASELINE_SHARED_BYTES,
            Self::Warp32Wide5 | Self::Warp32C25 => WARP32_SINGLE_TILE_SHARED_BYTES,
            Self::Warp32C25Dual => WARP32_DUAL_TILE_SHARED_BYTES,
        }
    }
}

const RECALC_FAMILIES: &[FlatFamily<RecalculateCandidate>] = &[
    FlatFamily {
        id: FAMILY_RECALC_64_PAIR,
        representative: RecalculateCandidate::Baseline,
        members: &[RecalculateCandidate::Baseline],
    },
    FlatFamily {
        id: FAMILY_WARP32_5WIDE,
        representative: RecalculateCandidate::Warp32Wide5,
        members: &[RecalculateCandidate::Warp32Wide5],
    },
    FlatFamily {
        id: FAMILY_WARP32_C25,
        representative: RecalculateCandidate::Warp32C25,
        members: &[
            RecalculateCandidate::Warp32C25,
            RecalculateCandidate::Warp32C25Dual,
        ],
    },
];

impl SiteCandidate for RecalculateCandidate {
    const SITE: &'static str = MOTION_RECALCULATE;
    const ALL: &'static [Self] = &[
        Self::Baseline,
        Self::Warp32Wide5,
        Self::Warp32C25,
        Self::Warp32C25Dual,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Warp32Wide5 => "warp32_5wide",
            Self::Warp32C25 => "warp32_c25",
            Self::Warp32C25Dual => "warp32_c25_dual",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Baseline => Fidelity::Exact,
            Self::Warp32Wide5 | Self::Warp32C25 | Self::Warp32C25Dual => Fidelity::Rounding {
                min_psnr: RECALC_MIN_PSNR,
                max_abs: RECALC_MAX_ABS,
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(RECALC_FAMILIES)
    }
}

/// One `motion_recalculate` launch site for the fine recalculation search pass.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionRecalculateSite<'a> {
    client: &'a GpuClient,
    inputs: &'a FineInputs<'a>,
    scratch: &'a RecalcScratch,
    ring: &'a PassRingBuffers<'a>,
    stats: BufferRange<'a>,
    centre_slot: u32,
    lag: i32,
    real_vectors: BufferRange<'a>,
    real_costs: BufferRange<'a>,
    blocks_x: u32,
    blocks_y: u32,
    vector_bytes: u64,
    cost_bytes: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> MotionRecalculateSite<'a> {
    pub(crate) fn new(
        client: &'a GpuClient,
        inputs: &'a FineInputs<'a>,
        scratch: &'a RecalcScratch,
        ring: &'a PassRingBuffers<'a>,
        stats: BufferRange<'a>,
        centre_slot: u32,
        lag: i32,
    ) -> Result<Self, GpuError> {
        let dims = (inputs.width, inputs.height);
        let (real_vectors, real_costs) = recalculate_output_ranges(ring, dims, centre_slot, lag)?;
        let grid = PassGrid::for_level(inputs.width, inputs.height, &FINE);
        let blocks = grid.blocks();
        let vector_bytes = blocks * 2 * WORD_BYTES;
        let cost_bytes = blocks * WORD_BYTES;

        Ok(Self {
            client,
            inputs,
            scratch,
            ring,
            stats,
            centre_slot,
            lag,
            real_vectors,
            real_costs,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            vector_bytes,
            cost_bytes,
        })
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> VariantSite for MotionRecalculateSite<'a> {
    type Candidate = RecalculateCandidate;
    type Outputs = MotionSearchOutputs<'a>;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MOTION_RECALCULATE, self.inputs.width, self.inputs.height).build()
    }

    fn shape(&self, candidate: RecalculateCandidate) -> LaunchShape {
        LaunchShape {
            x: candidate.threads(),
            y: 1,
        }
    }

    fn shared_bytes(&self, candidate: RecalculateCandidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, candidate: RecalculateCandidate) -> u32 {
        match candidate {
            RecalculateCandidate::Baseline => 1,
            RecalculateCandidate::Warp32Wide5
            | RecalculateCandidate::Warp32C25
            | RecalculateCandidate::Warp32C25Dual => 32,
        }
    }

    fn entry(&self, candidate: RecalculateCandidate) -> &'static KernelEntry {
        candidate.entry()
    }

    fn spec(&self, _candidate: RecalculateCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: RecalculateCandidate, limits: &DeviceLimits, _legality: &Legality) -> bool {
        match candidate {
            RecalculateCandidate::Baseline => true,
            RecalculateCandidate::Warp32Wide5
            | RecalculateCandidate::Warp32C25
            | RecalculateCandidate::Warp32C25Dual => supports_warp32(limits),
        }
    }

    fn launch(
        &self,
        candidate: RecalculateCandidate,
        outputs: &MotionSearchOutputs<'a>,
    ) -> Result<(), GpuError> {
        let override_ranges = (outputs.vectors.range(), outputs.costs.range());

        dispatch_recalculate_search_entry(
            self.client,
            candidate.entry(),
            self.inputs,
            self.scratch,
            self.ring,
            self.stats,
            self.centre_slot,
            self.lag,
            Some(override_ranges),
        )
    }

    fn real_outputs(&self) -> MotionSearchOutputs<'a> {
        MotionSearchOutputs::borrowed(self.real_vectors, self.real_costs)
    }

    fn scratch_outputs(&self) -> Result<MotionSearchOutputs<'a>, GpuError> {
        MotionSearchOutputs::alloc_zeroed(self.client, self.vector_bytes, self.cost_bytes)
    }

    fn clear_outputs(&self, outputs: &MotionSearchOutputs<'a>) -> Result<(), GpuError> {
        outputs.clear(self.client)
    }

    fn read_planes(&self, outputs: &MotionSearchOutputs<'a>) -> Result<Vec<Vec<f32>>, GpuError> {
        let costs: Vec<f32> = outputs.costs.read_pod(self.client)?;

        Ok(vec![costs])
    }

    fn verify_candidate(
        &self,
        candidate: RecalculateCandidate,
        baseline: &MotionSearchOutputs<'a>,
        actual: &MotionSearchOutputs<'a>,
    ) -> Result<CompareResult, GpuError> {
        let context = MotionVerifyContext {
            client: self.client,
            centre: self.inputs.centre,
            neighbour: self.inputs.neighbour,
            guide_stats: self.stats,
            width: self.inputs.width,
            height: self.inputs.height,
            block: FINE.block,
            step: FINE.step,
            params: self.inputs.params,
            predictor: PredictorSource::RecalcInherited {
                parent: self.inputs.parent,
                parent_blocks_x: self.blocks_x.div_ceil(2),
                parent_blocks_y: self.blocks_y.div_ceil(2),
            },
            stats_v_index: STATS_V,
            stats_area_index: STATS_AREA,
            stats_v_scale: 1.0,
            stats_area_scale: 1.0,
        };
        let policy = MotionVerifyPolicy {
            fidelity: candidate.fidelity(),
            max_mismatch_frac: RECALC_MAX_MISMATCH_FRAC,
            penalized_tie_rel: RECALC_PENALIZED_TIE_REL,
            penalized_tie_abs: RECALC_PENALIZED_TIE_ABS,
            ssd_check_rel: RECALC_SSD_CHECK_REL,
        };

        verify_motion_search_outputs(&context, &policy, baseline, actual)
    }
}
