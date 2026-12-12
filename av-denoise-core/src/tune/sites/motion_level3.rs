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
    PASS_LEVEL_SEARCH_LEVEL3,
    PASS_LEVEL_SEARCH_LEVEL3_W32_2BLK_5WIDE,
    PASS_LEVEL_SEARCH_LEVEL3_W32_4BLK_5WIDE,
    PASS_LEVEL_SEARCH_LEVEL3_W32_4BLK_C25,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::LEVELS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, dispatch_level_search_entry};

/// The level-3 pyramid motion search pass.
pub const MOTION_LEVEL3: &str = "motion_level3";

/// Minimum PSNR accepted for rounding level-3 candidates against the baseline.
const LEVEL3_MIN_PSNR: f64 = 80.0;

/// Maximum per-block normalized cost error accepted for rounding level-3 candidates.
const LEVEL3_MAX_ABS: f32 = 1.0e-3;

/// Maximum fraction of blocks permitted to pick a tied or better vector than baseline.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL3_MAX_MISMATCH_FRAC: f64 = 0.01;

/// Relative tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL3_PENALIZED_TIE_REL: f32 = 2.0e-3;

/// Absolute tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL3_PENALIZED_TIE_ABS: f32 = 1.0e-4;

/// Relative tolerance when checking a differing block's reported SSD against CPU recomputation.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL3_SSD_CHECK_REL: f32 = 1.0e-3;

/// Pair stats word index for `quick_v`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_V: u32 = 0;

/// Pair stats word index for `quick_area`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_AREA: u32 = 1;

/// Shared memory bytes used by the baseline 64-thread single-block level-3 kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_SHARED_BYTES: usize = 2_896;

/// Shared memory bytes used by the 4-block-per-workgroup Warp32 level-3 kernels.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_4BLK_SHARED_BYTES: usize = 11_072;

/// Shared memory bytes used by the 2-block-per-workgroup Warp32 level-3 kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_2BLK_SHARED_BYTES: usize = 5_536;

const FAMILY_FINE_64_SINGLE_BLK: FamilyId = FamilyId("fine_64_single_blk");
const FAMILY_WARP32_5WIDE: FamilyId = FamilyId("warp32_5wide");
const FAMILY_WARP32_C25: FamilyId = FamilyId("warp32_c25");

/// One kernel candidate for the `motion_level3` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level3Candidate {
    /// Original 64-thread single-block kernel.
    Baseline,
    /// 128-thread Warp32 kernel with 4 blocks per workgroup and 5-wide horizontal blocking.
    Warp32Blocks4Wide5,
    /// 64-thread Warp32 kernel with 2 blocks per workgroup and 5-wide horizontal blocking.
    Warp32Blocks2Wide5,
    /// 128-thread Warp32 kernel with 4 blocks per workgroup and one candidate per lane.
    Warp32Blocks4C25,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl Level3Candidate {
    fn entry(self) -> &'static KernelEntry {
        match self {
            Self::Baseline => &PASS_LEVEL_SEARCH_LEVEL3,
            Self::Warp32Blocks4Wide5 => &PASS_LEVEL_SEARCH_LEVEL3_W32_4BLK_5WIDE,
            Self::Warp32Blocks2Wide5 => &PASS_LEVEL_SEARCH_LEVEL3_W32_2BLK_5WIDE,
            Self::Warp32Blocks4C25 => &PASS_LEVEL_SEARCH_LEVEL3_W32_4BLK_C25,
        }
    }

    fn threads(self) -> u32 {
        match self {
            Self::Baseline => 64,
            Self::Warp32Blocks4Wide5 | Self::Warp32Blocks4C25 => 128,
            Self::Warp32Blocks2Wide5 => 64,
        }
    }

    fn blocks_per_wg(self) -> u32 {
        match self {
            Self::Baseline => 1,
            Self::Warp32Blocks4Wide5 | Self::Warp32Blocks4C25 => 4,
            Self::Warp32Blocks2Wide5 => 2,
        }
    }

    fn shared_bytes(self) -> usize {
        match self {
            Self::Baseline => BASELINE_SHARED_BYTES,
            Self::Warp32Blocks4Wide5 | Self::Warp32Blocks4C25 => WARP32_4BLK_SHARED_BYTES,
            Self::Warp32Blocks2Wide5 => WARP32_2BLK_SHARED_BYTES,
        }
    }
}

const LEVEL3_FAMILIES: &[FlatFamily<Level3Candidate>] = &[
    FlatFamily {
        id: FAMILY_FINE_64_SINGLE_BLK,
        representative: Level3Candidate::Baseline,
        members: &[Level3Candidate::Baseline],
    },
    FlatFamily {
        id: FAMILY_WARP32_5WIDE,
        representative: Level3Candidate::Warp32Blocks4Wide5,
        members: &[
            Level3Candidate::Warp32Blocks4Wide5,
            Level3Candidate::Warp32Blocks2Wide5,
        ],
    },
    FlatFamily {
        id: FAMILY_WARP32_C25,
        representative: Level3Candidate::Warp32Blocks4C25,
        members: &[Level3Candidate::Warp32Blocks4C25],
    },
];

impl SiteCandidate for Level3Candidate {
    const SITE: &'static str = MOTION_LEVEL3;
    const ALL: &'static [Self] = &[
        Self::Baseline,
        Self::Warp32Blocks4Wide5,
        Self::Warp32Blocks2Wide5,
        Self::Warp32Blocks4C25,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Warp32Blocks4Wide5 => "warp32_4blk_5wide",
            Self::Warp32Blocks2Wide5 => "warp32_2blk_5wide",
            Self::Warp32Blocks4C25 => "warp32_4blk_c25",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Baseline => Fidelity::Exact,
            Self::Warp32Blocks4Wide5 | Self::Warp32Blocks2Wide5 | Self::Warp32Blocks4C25 => {
                Fidelity::Rounding {
                    min_psnr: LEVEL3_MIN_PSNR,
                    max_abs: LEVEL3_MAX_ABS,
                }
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(LEVEL3_FAMILIES)
    }
}

/// One `motion_level3` launch site for the level-3 pyramid motion search.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionLevel3Site<'a> {
    client: &'a GpuClient,
    inputs: &'a LevelInputs<'a>,
    real_vectors: BufferRange<'a>,
    real_costs: BufferRange<'a>,
    parent: &'a GpuBuffer,
    blocks_x: u32,
    blocks_y: u32,
    vector_bytes: u64,
    cost_bytes: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> MotionLevel3Site<'a> {
    pub(crate) fn new(
        client: &'a GpuClient,
        inputs: &'a LevelInputs<'a>,
        outputs: &LevelOutputs<'a>,
    ) -> Result<Self, GpuError> {
        let LevelStarts::Parent(parent) = inputs.starts else {
            return Err(GpuError::MissingVariant {
                name: MOTION_LEVEL3,
                variant: "level-3 search requires parent starts".to_string(),
            });
        };

        let grid = PassGrid::for_level(inputs.width, inputs.height, &LEVELS[2]);
        let blocks = grid.blocks();
        let vector_bytes = blocks * 2 * WORD_BYTES;
        let cost_bytes = blocks * WORD_BYTES;

        Ok(Self {
            client,
            inputs,
            real_vectors: outputs.vectors,
            real_costs: outputs.costs,
            parent,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            vector_bytes,
            cost_bytes,
        })
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> VariantSite for MotionLevel3Site<'a> {
    type Candidate = Level3Candidate;
    type Outputs = MotionSearchOutputs<'a>;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MOTION_LEVEL3, self.inputs.width, self.inputs.height).build()
    }

    fn shape(&self, candidate: Level3Candidate) -> LaunchShape {
        LaunchShape {
            x: candidate.threads(),
            y: 1,
        }
    }

    fn shared_bytes(&self, candidate: Level3Candidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, candidate: Level3Candidate) -> u32 {
        match candidate {
            Level3Candidate::Baseline => 1,
            Level3Candidate::Warp32Blocks4Wide5
            | Level3Candidate::Warp32Blocks2Wide5
            | Level3Candidate::Warp32Blocks4C25 => 32,
        }
    }

    fn entry(&self, candidate: Level3Candidate) -> &'static KernelEntry {
        candidate.entry()
    }

    fn spec(&self, _candidate: Level3Candidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: Level3Candidate, limits: &DeviceLimits, _legality: &Legality) -> bool {
        match candidate {
            Level3Candidate::Baseline => true,
            Level3Candidate::Warp32Blocks4Wide5
            | Level3Candidate::Warp32Blocks2Wide5
            | Level3Candidate::Warp32Blocks4C25 => supports_warp32(limits),
        }
    }

    fn launch(&self, candidate: Level3Candidate, outputs: &MotionSearchOutputs<'a>) -> Result<(), GpuError> {
        let groups_x = self.blocks_x.div_ceil(candidate.blocks_per_wg());
        let groups = [groups_x, self.blocks_y, 1];
        let level_outputs = LevelOutputs {
            vectors: outputs.vectors.range(),
            costs: outputs.costs.range(),
        };

        dispatch_level_search_entry(
            self.client,
            candidate.entry(),
            &LEVELS[2],
            self.inputs,
            &level_outputs,
            groups,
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
        candidate: Level3Candidate,
        baseline: &MotionSearchOutputs<'a>,
        actual: &MotionSearchOutputs<'a>,
    ) -> Result<CompareResult, GpuError> {
        let level = &LEVELS[2];
        let context = MotionVerifyContext {
            client: self.client,
            centre: self.inputs.centre,
            neighbour: self.inputs.neighbour,
            guide_stats: self.inputs.guide_stats,
            width: self.inputs.width,
            height: self.inputs.height,
            block: level.block,
            step: level.step,
            params: self.inputs.params,
            predictor: PredictorSource::ParentMedian {
                parent: self.parent,
                parent_blocks_x: self.blocks_x.div_ceil(2),
                parent_blocks_y: self.blocks_y.div_ceil(2),
            },
            stats_v_index: STATS_QUICK_V,
            stats_area_index: STATS_QUICK_AREA,
            stats_v_scale: 1.0,
            stats_area_scale: 1.0,
        };
        let policy = MotionVerifyPolicy {
            fidelity: candidate.fidelity(),
            max_mismatch_frac: LEVEL3_MAX_MISMATCH_FRAC,
            penalized_tie_rel: LEVEL3_PENALIZED_TIE_REL,
            penalized_tie_abs: LEVEL3_PENALIZED_TIE_ABS,
            ssd_check_rel: LEVEL3_SSD_CHECK_REL,
        };

        verify_motion_search_outputs(&context, &policy, baseline, actual)
    }
}
