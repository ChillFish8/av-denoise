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
    PASS_LEVEL_SEARCH_COARSE,
    PASS_LEVEL_SEARCH_COARSE_STEP,
    PASS_LEVEL_SEARCH_COARSE_STEP_W32_H2_G5_128,
    PASS_LEVEL_SEARCH_COARSE_STEP_W32_H2_G5_256,
    PASS_LEVEL_SEARCH_COARSE_STEP_W32_H2_G10_256,
    PASS_LEVEL_SEARCH_COARSE_W32_F32_G5_128,
    PASS_LEVEL_SEARCH_COARSE_W32_H2_G5_128,
    PASS_LEVEL_SEARCH_COARSE_W32_H2_G5_256,
    PASS_LEVEL_SEARCH_COARSE_W32_H2_G10_256,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::{COARSE, COARSE_SCALE, COARSE_STEP, LevelSpec};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::search::{
    LevelInputs,
    LevelOutputs,
    LevelStarts,
    default_coarse_kernel,
    dispatch_level_search_entry,
};

/// The coarse guide motion search pass.
pub const MOTION_COARSE: &str = "motion_coarse";

/// Minimum PSNR accepted for `Half2` rounding coarse candidates against the baseline.
const COARSE_H2_MIN_PSNR: f64 = 75.0;

/// Maximum per-block normalized cost error accepted for `Half2` coarse candidates.
const COARSE_H2_MAX_ABS: f32 = 2.0e-3;

/// Minimum PSNR accepted for `f32` rounding coarse candidates against the baseline.
const COARSE_F32_MIN_PSNR: f64 = 80.0;

/// Maximum per-block normalized cost error accepted for `f32` coarse candidates.
const COARSE_F32_MAX_ABS: f32 = 1.0e-3;

/// Maximum fraction of blocks permitted to pick a tied or better vector than baseline.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COARSE_MAX_MISMATCH_FRAC: f64 = 0.03;

/// Relative tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COARSE_PENALIZED_TIE_REL: f32 = 5.0e-3;

/// Absolute tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COARSE_PENALIZED_TIE_ABS: f32 = 1.0e-3;

/// Relative tolerance when checking a differing block's reported SSD against CPU recomputation.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COARSE_SSD_CHECK_REL: f32 = 1.0e-3;

/// Pair stats word index for `quick_v`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_V: u32 = 0;

/// Pair stats word index for `quick_area`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_AREA: u32 = 1;

/// Scale applied to `quick_v` on the coarse level.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COARSE_STATS_V_SCALE: f32 = 0.2;

/// Scale applied to `quick_area` on the coarse level.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const COARSE_STATS_AREA_SCALE: f32 = 0.05;

/// Shared memory bytes used by the baseline `radius = 24` coarse kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_R24_SHARED_BYTES: usize = 30_272;

/// Shared memory bytes used by the baseline `radius = 12` coarse step kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_R12_SHARED_BYTES: usize = 17_120;

/// Shared memory bytes used by the Warp32 `Half2` `radius = 24` coarse kernels.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_H2_R24_SHARED_BYTES: usize = 15_424;

/// Shared memory bytes used by the Warp32 `Half2` `radius = 12` coarse step kernels.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_H2_R12_SHARED_BYTES: usize = 8_800;

/// Shared memory bytes used by the Warp32 `f32` `radius = 24` coarse kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_F32_R24_SHARED_BYTES: usize = 30_272;

const FAMILY_COARSE_F32_BASELINE: FamilyId = FamilyId("coarse_f32_baseline");
const FAMILY_WARP32_HALF2_G5: FamilyId = FamilyId("warp32_half2_g5");
const FAMILY_WARP32_HALF2_G10: FamilyId = FamilyId("warp32_half2_g10");
const FAMILY_WARP32_F32_G5: FamilyId = FamilyId("warp32_f32_g5");

/// One kernel candidate for the `motion_coarse` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseCandidate {
    /// Original `f32` coarse search kernel.
    Baseline,
    /// 256-thread Warp32 `Half2`-tiled kernel with 5-wide horizontal dot blocking.
    Warp32Half2G5T256,
    /// 128-thread Warp32 `Half2`-tiled kernel with 5-wide horizontal dot blocking.
    Warp32Half2G5T128,
    /// 256-thread Warp32 `Half2`-tiled kernel with 10-wide horizontal dot blocking.
    Warp32Half2G10T256,
    /// 128-thread Warp32 `f32`-tiled kernel with 5-wide horizontal dot blocking (`radius = 24`).
    Warp32F32G5T128,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl CoarseCandidate {
    fn entry(self, radius: u32) -> &'static KernelEntry {
        let is_step = radius == COARSE_STEP.radius;
        match self {
            Self::Baseline => {
                if is_step {
                    &PASS_LEVEL_SEARCH_COARSE_STEP
                } else {
                    &PASS_LEVEL_SEARCH_COARSE
                }
            },
            Self::Warp32Half2G5T256 => {
                if is_step {
                    &PASS_LEVEL_SEARCH_COARSE_STEP_W32_H2_G5_256
                } else {
                    &PASS_LEVEL_SEARCH_COARSE_W32_H2_G5_256
                }
            },
            Self::Warp32Half2G5T128 => {
                if is_step {
                    &PASS_LEVEL_SEARCH_COARSE_STEP_W32_H2_G5_128
                } else {
                    &PASS_LEVEL_SEARCH_COARSE_W32_H2_G5_128
                }
            },
            Self::Warp32Half2G10T256 => {
                if is_step {
                    &PASS_LEVEL_SEARCH_COARSE_STEP_W32_H2_G10_256
                } else {
                    &PASS_LEVEL_SEARCH_COARSE_W32_H2_G10_256
                }
            },
            Self::Warp32F32G5T128 => &PASS_LEVEL_SEARCH_COARSE_W32_F32_G5_128,
        }
    }

    fn threads(self, radius: u32) -> u32 {
        let is_step = radius == COARSE_STEP.radius;
        match self {
            Self::Baseline => {
                if is_step {
                    128
                } else {
                    256
                }
            },
            Self::Warp32Half2G5T256 | Self::Warp32Half2G10T256 => 256,
            Self::Warp32Half2G5T128 | Self::Warp32F32G5T128 => 128,
        }
    }

    fn shared_bytes(self, radius: u32) -> usize {
        let is_step = radius == COARSE_STEP.radius;
        match self {
            Self::Baseline => {
                if is_step {
                    BASELINE_R12_SHARED_BYTES
                } else {
                    BASELINE_R24_SHARED_BYTES
                }
            },
            Self::Warp32Half2G5T256 | Self::Warp32Half2G5T128 | Self::Warp32Half2G10T256 => {
                if is_step {
                    WARP32_H2_R12_SHARED_BYTES
                } else {
                    WARP32_H2_R24_SHARED_BYTES
                }
            },
            Self::Warp32F32G5T128 => WARP32_F32_R24_SHARED_BYTES,
        }
    }
}

const COARSE_FAMILIES: &[FlatFamily<CoarseCandidate>] = &[
    FlatFamily {
        id: FAMILY_COARSE_F32_BASELINE,
        representative: CoarseCandidate::Baseline,
        members: &[CoarseCandidate::Baseline],
    },
    FlatFamily {
        id: FAMILY_WARP32_HALF2_G5,
        representative: CoarseCandidate::Warp32Half2G5T256,
        members: &[
            CoarseCandidate::Warp32Half2G5T256,
            CoarseCandidate::Warp32Half2G5T128,
        ],
    },
    FlatFamily {
        id: FAMILY_WARP32_HALF2_G10,
        representative: CoarseCandidate::Warp32Half2G10T256,
        members: &[CoarseCandidate::Warp32Half2G10T256],
    },
    FlatFamily {
        id: FAMILY_WARP32_F32_G5,
        representative: CoarseCandidate::Warp32F32G5T128,
        members: &[CoarseCandidate::Warp32F32G5T128],
    },
];

impl SiteCandidate for CoarseCandidate {
    const SITE: &'static str = MOTION_COARSE;
    const ALL: &'static [Self] = &[
        Self::Baseline,
        Self::Warp32Half2G5T256,
        Self::Warp32Half2G5T128,
        Self::Warp32Half2G10T256,
        Self::Warp32F32G5T128,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Warp32Half2G5T256 => "warp32_h2_g5_256",
            Self::Warp32Half2G5T128 => "warp32_h2_g5_128",
            Self::Warp32Half2G10T256 => "warp32_h2_g10_256",
            Self::Warp32F32G5T128 => "warp32_f32_g5_128",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Baseline => Fidelity::Exact,
            Self::Warp32Half2G5T256 | Self::Warp32Half2G5T128 | Self::Warp32Half2G10T256 => {
                Fidelity::Rounding {
                    min_psnr: COARSE_H2_MIN_PSNR,
                    max_abs: COARSE_H2_MAX_ABS,
                }
            },
            Self::Warp32F32G5T128 => Fidelity::Rounding {
                min_psnr: COARSE_F32_MIN_PSNR,
                max_abs: COARSE_F32_MAX_ABS,
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(COARSE_FAMILIES)
    }
}

/// One `motion_coarse` launch site for the coarse guide motion search.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionCoarseSite<'a> {
    client: &'a GpuClient,
    level: LevelSpec,
    inputs: &'a LevelInputs<'a>,
    real_vectors: BufferRange<'a>,
    real_costs: BufferRange<'a>,
    blocks_x: u32,
    blocks_y: u32,
    vector_bytes: u64,
    cost_bytes: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> MotionCoarseSite<'a> {
    pub(crate) fn new(
        client: &'a GpuClient,
        level: &LevelSpec,
        inputs: &'a LevelInputs<'a>,
        outputs: &LevelOutputs<'a>,
    ) -> Result<Self, GpuError> {
        let LevelStarts::Coarse = inputs.starts else {
            return Err(GpuError::MissingVariant {
                name: MOTION_COARSE,
                variant: "coarse search requires coarse starts".to_string(),
            });
        };

        let _ = default_coarse_kernel(level.radius)?;
        let grid = PassGrid::for_level(inputs.width, inputs.height, level);
        let blocks = grid.blocks();
        let vector_bytes = blocks * 2 * WORD_BYTES;
        let cost_bytes = blocks * WORD_BYTES;

        Ok(Self {
            client,
            level: *level,
            inputs,
            real_vectors: outputs.vectors,
            real_costs: outputs.costs,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            vector_bytes,
            cost_bytes,
        })
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> VariantSite for MotionCoarseSite<'a> {
    type Candidate = CoarseCandidate;
    type Outputs = MotionSearchOutputs<'a>;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MOTION_COARSE, self.inputs.width, self.inputs.height)
            .param("radius", self.level.radius)
            .build()
    }

    fn shape(&self, candidate: CoarseCandidate) -> LaunchShape {
        LaunchShape {
            x: candidate.threads(self.level.radius),
            y: 1,
        }
    }

    fn shared_bytes(&self, candidate: CoarseCandidate) -> usize {
        candidate.shared_bytes(self.level.radius)
    }

    fn min_plane_size(&self, candidate: CoarseCandidate) -> u32 {
        match candidate {
            CoarseCandidate::Baseline => 1,
            CoarseCandidate::Warp32Half2G5T256
            | CoarseCandidate::Warp32Half2G5T128
            | CoarseCandidate::Warp32Half2G10T256
            | CoarseCandidate::Warp32F32G5T128 => 32,
        }
    }

    fn entry(&self, candidate: CoarseCandidate) -> &'static KernelEntry {
        candidate.entry(self.level.radius)
    }

    fn spec(&self, _candidate: CoarseCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: CoarseCandidate, limits: &DeviceLimits, legality: &Legality) -> bool {
        match candidate {
            CoarseCandidate::Baseline => true,
            CoarseCandidate::Warp32Half2G5T256
            | CoarseCandidate::Warp32Half2G5T128
            | CoarseCandidate::Warp32Half2G10T256 => {
                supports_warp32(limits) && limits.supports_f16_search() && legality.f16_search
            },
            CoarseCandidate::Warp32F32G5T128 => supports_warp32(limits) && self.level.radius == COARSE.radius,
        }
    }

    fn launch(&self, candidate: CoarseCandidate, outputs: &MotionSearchOutputs<'a>) -> Result<(), GpuError> {
        let groups = [self.blocks_x, self.blocks_y, 1];
        let level_outputs = LevelOutputs {
            vectors: outputs.vectors.range(),
            costs: outputs.costs.range(),
        };

        dispatch_level_search_entry(
            self.client,
            candidate.entry(self.level.radius),
            &self.level,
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
        candidate: CoarseCandidate,
        baseline: &MotionSearchOutputs<'a>,
        actual: &MotionSearchOutputs<'a>,
    ) -> Result<CompareResult, GpuError> {
        let context = MotionVerifyContext {
            client: self.client,
            centre: self.inputs.centre,
            neighbour: self.inputs.neighbour,
            guide_stats: self.inputs.guide_stats,
            width: self.inputs.width,
            height: self.inputs.height,
            block: self.level.block,
            step: self.level.step,
            params: self.inputs.params,
            predictor: PredictorSource::Camera {
                buffer: self.inputs.camera,
                camera_index: self.inputs.camera_index,
                scale: COARSE_SCALE,
            },
            stats_v_index: STATS_QUICK_V,
            stats_area_index: STATS_QUICK_AREA,
            stats_v_scale: COARSE_STATS_V_SCALE,
            stats_area_scale: COARSE_STATS_AREA_SCALE,
        };
        let policy = MotionVerifyPolicy {
            fidelity: candidate.fidelity(),
            max_mismatch_frac: COARSE_MAX_MISMATCH_FRAC,
            penalized_tie_rel: COARSE_PENALIZED_TIE_REL,
            penalized_tie_abs: COARSE_PENALIZED_TIE_ABS,
            ssd_check_rel: COARSE_SSD_CHECK_REL,
        };

        verify_motion_search_outputs(&context, &policy, baseline, actual)
    }
}
