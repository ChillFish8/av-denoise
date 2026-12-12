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
    PASS_LEVEL_SEARCH_LEVEL2,
    PASS_LEVEL_SEARCH_LEVEL2_W32_1BLK_T32_5WIDE,
    PASS_LEVEL_SEARCH_LEVEL2_W32_1BLK_T64_5WIDE,
    PASS_LEVEL_SEARCH_LEVEL2_W32_2BLK_T64_5WIDE,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::LEVELS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, dispatch_level_search_entry};

/// The level-2 pyramid motion search pass.
pub const MOTION_LEVEL2: &str = "motion_level2";

/// Minimum PSNR accepted for rounding level-2 candidates against the baseline.
const LEVEL2_MIN_PSNR: f64 = 80.0;

/// Maximum per-block normalized cost error accepted for rounding level-2 candidates.
const LEVEL2_MAX_ABS: f32 = 1.0e-3;

/// Maximum fraction of blocks permitted to pick a tied or better vector than baseline.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL2_MAX_MISMATCH_FRAC: f64 = 0.01;

/// Relative tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL2_PENALIZED_TIE_REL: f32 = 2.0e-3;

/// Absolute tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL2_PENALIZED_TIE_ABS: f32 = 1.0e-4;

/// Relative tolerance when checking a differing block's reported SSD against CPU recomputation.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL2_SSD_CHECK_REL: f32 = 1.0e-3;

/// Pair stats word index for `quick_v`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_V: u32 = 0;

/// Pair stats word index for `quick_area`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_AREA: u32 = 1;

/// Shared memory bytes used by the baseline 128-thread single-block level-2 kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_SHARED_BYTES: usize = 9_680;

/// Shared memory bytes used by the 64-thread single-block Warp32 level-2 kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_1BLK_T64_SHARED_BYTES: usize = 9_768;

/// Shared memory bytes used by the 32-thread single-block Warp32 level-2 kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_1BLK_T32_SHARED_BYTES: usize = 9_552;

/// Shared memory bytes used by the 64-thread 2-block Warp32 level-2 kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_2BLK_T64_SHARED_BYTES: usize = 19_104;

const FAMILY_FINE_128_SINGLE_BLK: FamilyId = FamilyId("fine_128_single_blk");
const FAMILY_WARP32_T64_5WIDE: FamilyId = FamilyId("warp32_t64_5wide");
const FAMILY_WARP32_T32_5WIDE: FamilyId = FamilyId("warp32_t32_5wide");

/// One kernel candidate for the `motion_level2` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level2Candidate {
    /// Original 128-thread single-block kernel.
    Baseline,
    /// 64-thread Warp32 kernel with 1 block per workgroup and 5-wide horizontal blocking.
    Warp32Block1T64Wide5,
    /// 32-thread Warp32 kernel with 1 block per workgroup and 5-wide horizontal blocking.
    Warp32Block1T32Wide5,
    /// 64-thread Warp32 kernel with 2 blocks per workgroup and 5-wide horizontal blocking.
    Warp32Blocks2T64Wide5,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl Level2Candidate {
    fn entry(self) -> &'static KernelEntry {
        match self {
            Self::Baseline => &PASS_LEVEL_SEARCH_LEVEL2,
            Self::Warp32Block1T64Wide5 => &PASS_LEVEL_SEARCH_LEVEL2_W32_1BLK_T64_5WIDE,
            Self::Warp32Block1T32Wide5 => &PASS_LEVEL_SEARCH_LEVEL2_W32_1BLK_T32_5WIDE,
            Self::Warp32Blocks2T64Wide5 => &PASS_LEVEL_SEARCH_LEVEL2_W32_2BLK_T64_5WIDE,
        }
    }

    fn threads(self) -> u32 {
        match self {
            Self::Baseline => 128,
            Self::Warp32Block1T64Wide5 | Self::Warp32Blocks2T64Wide5 => 64,
            Self::Warp32Block1T32Wide5 => 32,
        }
    }

    fn blocks_per_wg(self) -> u32 {
        match self {
            Self::Baseline | Self::Warp32Block1T64Wide5 | Self::Warp32Block1T32Wide5 => 1,
            Self::Warp32Blocks2T64Wide5 => 2,
        }
    }

    fn shared_bytes(self) -> usize {
        match self {
            Self::Baseline => BASELINE_SHARED_BYTES,
            Self::Warp32Block1T64Wide5 => WARP32_1BLK_T64_SHARED_BYTES,
            Self::Warp32Block1T32Wide5 => WARP32_1BLK_T32_SHARED_BYTES,
            Self::Warp32Blocks2T64Wide5 => WARP32_2BLK_T64_SHARED_BYTES,
        }
    }
}

const LEVEL2_FAMILIES: &[FlatFamily<Level2Candidate>] = &[
    FlatFamily {
        id: FAMILY_FINE_128_SINGLE_BLK,
        representative: Level2Candidate::Baseline,
        members: &[Level2Candidate::Baseline],
    },
    FlatFamily {
        id: FAMILY_WARP32_T64_5WIDE,
        representative: Level2Candidate::Warp32Block1T64Wide5,
        members: &[Level2Candidate::Warp32Block1T64Wide5],
    },
    FlatFamily {
        id: FAMILY_WARP32_T32_5WIDE,
        representative: Level2Candidate::Warp32Block1T32Wide5,
        members: &[
            Level2Candidate::Warp32Block1T32Wide5,
            Level2Candidate::Warp32Blocks2T64Wide5,
        ],
    },
];

impl SiteCandidate for Level2Candidate {
    const SITE: &'static str = MOTION_LEVEL2;
    const ALL: &'static [Self] = &[
        Self::Baseline,
        Self::Warp32Block1T64Wide5,
        Self::Warp32Block1T32Wide5,
        Self::Warp32Blocks2T64Wide5,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Warp32Block1T64Wide5 => "warp32_1blk_t64_5wide",
            Self::Warp32Block1T32Wide5 => "warp32_1blk_t32_5wide",
            Self::Warp32Blocks2T64Wide5 => "warp32_2blk_t64_5wide",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Baseline => Fidelity::Exact,
            Self::Warp32Block1T64Wide5 | Self::Warp32Block1T32Wide5 | Self::Warp32Blocks2T64Wide5 => {
                Fidelity::Rounding {
                    min_psnr: LEVEL2_MIN_PSNR,
                    max_abs: LEVEL2_MAX_ABS,
                }
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(LEVEL2_FAMILIES)
    }
}

/// One `motion_level2` launch site for the level-2 pyramid motion search.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionLevel2Site<'a> {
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
impl<'a> MotionLevel2Site<'a> {
    pub(crate) fn new(
        client: &'a GpuClient,
        inputs: &'a LevelInputs<'a>,
        outputs: &LevelOutputs<'a>,
    ) -> Result<Self, GpuError> {
        let LevelStarts::Parent(parent) = inputs.starts else {
            return Err(GpuError::MissingVariant {
                name: MOTION_LEVEL2,
                variant: "level-2 search requires parent starts".to_string(),
            });
        };

        let grid = PassGrid::for_level(inputs.width, inputs.height, &LEVELS[1]);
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
impl<'a> VariantSite for MotionLevel2Site<'a> {
    type Candidate = Level2Candidate;
    type Outputs = MotionSearchOutputs<'a>;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MOTION_LEVEL2, self.inputs.width, self.inputs.height).build()
    }

    fn shape(&self, candidate: Level2Candidate) -> LaunchShape {
        LaunchShape {
            x: candidate.threads(),
            y: 1,
        }
    }

    fn shared_bytes(&self, candidate: Level2Candidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, candidate: Level2Candidate) -> u32 {
        match candidate {
            Level2Candidate::Baseline => 1,
            Level2Candidate::Warp32Block1T64Wide5
            | Level2Candidate::Warp32Block1T32Wide5
            | Level2Candidate::Warp32Blocks2T64Wide5 => 32,
        }
    }

    fn entry(&self, candidate: Level2Candidate) -> &'static KernelEntry {
        candidate.entry()
    }

    fn spec(&self, _candidate: Level2Candidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: Level2Candidate, limits: &DeviceLimits, _legality: &Legality) -> bool {
        match candidate {
            Level2Candidate::Baseline => true,
            Level2Candidate::Warp32Block1T64Wide5
            | Level2Candidate::Warp32Block1T32Wide5
            | Level2Candidate::Warp32Blocks2T64Wide5 => supports_warp32(limits),
        }
    }

    fn launch(&self, candidate: Level2Candidate, outputs: &MotionSearchOutputs<'a>) -> Result<(), GpuError> {
        let groups_x = self.blocks_x.div_ceil(candidate.blocks_per_wg());
        let groups = [groups_x, self.blocks_y, 1];
        let level_outputs = LevelOutputs {
            vectors: outputs.vectors.range(),
            costs: outputs.costs.range(),
        };

        dispatch_level_search_entry(
            self.client,
            candidate.entry(),
            &LEVELS[1],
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
        candidate: Level2Candidate,
        baseline: &MotionSearchOutputs<'a>,
        actual: &MotionSearchOutputs<'a>,
    ) -> Result<CompareResult, GpuError> {
        let level = &LEVELS[1];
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
            max_mismatch_frac: LEVEL2_MAX_MISMATCH_FRAC,
            penalized_tie_rel: LEVEL2_PENALIZED_TIE_REL,
            penalized_tie_abs: LEVEL2_PENALIZED_TIE_ABS,
            ssd_check_rel: LEVEL2_SSD_CHECK_REL,
        };

        verify_motion_search_outputs(&context, &policy, baseline, actual)
    }
}
