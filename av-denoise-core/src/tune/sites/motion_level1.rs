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
    PASS_LEVEL_SEARCH_LEVEL1,
    PASS_LEVEL_SEARCH_LEVEL1_SEEDED,
    PASS_LEVEL_SEARCH_LEVEL1_W32_F16_256,
    PASS_LEVEL_SEARCH_LEVEL1_W32_F16_256_SEEDED,
    PASS_LEVEL_SEARCH_LEVEL1_W32_F32_128,
    PASS_LEVEL_SEARCH_LEVEL1_W32_F32_128_SEEDED,
    PASS_LEVEL_SEARCH_LEVEL1_W32_F32_256,
    PASS_LEVEL_SEARCH_LEVEL1_W32_F32_256_SEEDED,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::LEVELS;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::search::{
    LevelInputs,
    LevelOutputs,
    LevelStarts,
    default_level1_kernel,
    dispatch_level_search_entry,
};

/// The level-1 pyramid motion search pass.
pub const MOTION_LEVEL1: &str = "motion_level1";

/// Minimum PSNR accepted for rounding level-1 candidates against the baseline.
const LEVEL1_MIN_PSNR: f64 = 75.0;

/// Maximum per-block normalized cost error accepted for rounding level-1 candidates.
const LEVEL1_MAX_ABS: f32 = 2.0e-3;

/// Maximum fraction of blocks permitted to pick a tied or better vector than baseline.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL1_MAX_MISMATCH_FRAC: f64 = 0.03;

/// Relative tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL1_PENALIZED_TIE_REL: f32 = 5.0e-3;

/// Absolute tolerance on the penalized objective when a candidate picks a different vector.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL1_PENALIZED_TIE_ABS: f32 = 1.0e-3;

/// Relative tolerance when checking a differing block's reported SSD against CPU recomputation.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL1_SSD_CHECK_REL: f32 = 1.0e-3;

/// Level-1 guide scale factor for camera predictor mapping.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const LEVEL1_SCALE: u32 = 1;

/// Pair stats word index for `quick_v`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_V: u32 = 0;

/// Pair stats word index for `quick_area`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const STATS_QUICK_AREA: u32 = 1;

/// Shared memory bytes used by the baseline 128-thread level-1 wide search kernels.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_SHARED_BYTES: usize = 11_976;

/// Shared memory bytes used by the Warp32 odd-padded `f32` level-1 kernels.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_F32_SHARED_BYTES: usize = 12_280;

/// Shared memory bytes used by the Warp32 packed `f16` level-1 kernels.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_F16_SHARED_BYTES: usize = 12_328;

const FAMILY_WIDE_128_DEFAULT: FamilyId = FamilyId("wide_128_default");
const FAMILY_WIDE_128_F32: FamilyId = FamilyId("wide_128_f32");
const FAMILY_WARP32_F32: FamilyId = FamilyId("warp32_f32");
const FAMILY_WARP32_F16: FamilyId = FamilyId("warp32_f16");

/// One kernel candidate for the `motion_level1` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level1Candidate {
    /// Original 128-thread default level-1 kernel (`f16` when supported, else `f32`).
    Baseline,
    /// Original 128-thread `f32` level-1 kernel when baseline uses `f16`.
    F32_128,
    /// 128-thread Warp32 odd-padded `f32` kernel with two-barrier top-4 reduction.
    Warp32F32_128,
    /// 256-thread Warp32 odd-padded `f32` kernel with 8-lane teams and two-barrier top-4 reduction.
    Warp32F32_256,
    /// 256-thread Warp32 packed `Half2` kernel with single-read shuffle staging and odd-padded LDS.
    Warp32F16_256,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl Level1Candidate {
    fn entry(self, seeded: bool, default_f16: bool) -> &'static KernelEntry {
        match (self, seeded) {
            (Self::Baseline, _) => default_level1_kernel(seeded, default_f16),
            (Self::F32_128, false) => &PASS_LEVEL_SEARCH_LEVEL1,
            (Self::F32_128, true) => &PASS_LEVEL_SEARCH_LEVEL1_SEEDED,
            (Self::Warp32F32_128, false) => &PASS_LEVEL_SEARCH_LEVEL1_W32_F32_128,
            (Self::Warp32F32_128, true) => &PASS_LEVEL_SEARCH_LEVEL1_W32_F32_128_SEEDED,
            (Self::Warp32F32_256, false) => &PASS_LEVEL_SEARCH_LEVEL1_W32_F32_256,
            (Self::Warp32F32_256, true) => &PASS_LEVEL_SEARCH_LEVEL1_W32_F32_256_SEEDED,
            (Self::Warp32F16_256, false) => &PASS_LEVEL_SEARCH_LEVEL1_W32_F16_256,
            (Self::Warp32F16_256, true) => &PASS_LEVEL_SEARCH_LEVEL1_W32_F16_256_SEEDED,
        }
    }

    fn threads(self) -> u32 {
        match self {
            Self::Baseline | Self::F32_128 | Self::Warp32F32_128 => 128,
            Self::Warp32F32_256 | Self::Warp32F16_256 => 256,
        }
    }

    fn shared_bytes(self) -> usize {
        match self {
            Self::Baseline | Self::F32_128 => BASELINE_SHARED_BYTES,
            Self::Warp32F32_128 | Self::Warp32F32_256 => WARP32_F32_SHARED_BYTES,
            Self::Warp32F16_256 => WARP32_F16_SHARED_BYTES,
        }
    }
}

const LEVEL1_FAMILIES: &[FlatFamily<Level1Candidate>] = &[
    FlatFamily {
        id: FAMILY_WIDE_128_DEFAULT,
        representative: Level1Candidate::Baseline,
        members: &[Level1Candidate::Baseline],
    },
    FlatFamily {
        id: FAMILY_WIDE_128_F32,
        representative: Level1Candidate::F32_128,
        members: &[Level1Candidate::F32_128],
    },
    FlatFamily {
        id: FAMILY_WARP32_F32,
        representative: Level1Candidate::Warp32F32_256,
        members: &[Level1Candidate::Warp32F32_256, Level1Candidate::Warp32F32_128],
    },
    FlatFamily {
        id: FAMILY_WARP32_F16,
        representative: Level1Candidate::Warp32F16_256,
        members: &[Level1Candidate::Warp32F16_256],
    },
];

impl SiteCandidate for Level1Candidate {
    const SITE: &'static str = MOTION_LEVEL1;
    const ALL: &'static [Self] = &[
        Self::Baseline,
        Self::F32_128,
        Self::Warp32F32_128,
        Self::Warp32F32_256,
        Self::Warp32F16_256,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::F32_128 => "f32_128",
            Self::Warp32F32_128 => "warp32_f32_128",
            Self::Warp32F32_256 => "warp32_f32_256",
            Self::Warp32F16_256 => "warp32_f16_256",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Baseline => Fidelity::Exact,
            Self::F32_128 | Self::Warp32F32_128 | Self::Warp32F32_256 | Self::Warp32F16_256 => {
                Fidelity::Rounding {
                    min_psnr: LEVEL1_MIN_PSNR,
                    max_abs: LEVEL1_MAX_ABS,
                }
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(LEVEL1_FAMILIES)
    }
}

/// One `motion_level1` launch site for the level-1 pyramid motion search.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionLevel1Site<'a> {
    client: &'a GpuClient,
    inputs: &'a LevelInputs<'a>,
    real_vectors: BufferRange<'a>,
    real_costs: BufferRange<'a>,
    seeded: bool,
    default_f16: bool,
    blocks_x: u32,
    blocks_y: u32,
    vector_bytes: u64,
    cost_bytes: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> MotionLevel1Site<'a> {
    pub(crate) fn new(
        client: &'a GpuClient,
        inputs: &'a LevelInputs<'a>,
        outputs: &LevelOutputs<'a>,
    ) -> Result<Self, GpuError> {
        let LevelStarts::Camera {
            seeds,
            coarse: Some(_),
        } = inputs.starts
        else {
            return Err(GpuError::MissingVariant {
                name: MOTION_LEVEL1,
                variant: "level-1 search requires camera starts with coarse parents".to_string(),
            });
        };

        let grid = PassGrid::for_level(inputs.width, inputs.height, &LEVELS[0]);
        let blocks = grid.blocks();
        let vector_bytes = blocks * 2 * WORD_BYTES;
        let cost_bytes = blocks * WORD_BYTES;
        let default_f16 = client.properties().supports_f16;

        Ok(Self {
            client,
            inputs,
            real_vectors: outputs.vectors,
            real_costs: outputs.costs,
            seeded: seeds.is_some(),
            default_f16,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            vector_bytes,
            cost_bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn with_default_f16(mut self, default_f16: bool) -> Self {
        self.default_f16 = default_f16;
        self
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> VariantSite for MotionLevel1Site<'a> {
    type Candidate = Level1Candidate;
    type Outputs = MotionSearchOutputs<'a>;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MOTION_LEVEL1, self.inputs.width, self.inputs.height)
            .param("seeded", u32::from(self.seeded))
            .param("f16_default", u32::from(self.default_f16))
            .build()
    }

    fn shape(&self, candidate: Level1Candidate) -> LaunchShape {
        LaunchShape {
            x: candidate.threads(),
            y: 1,
        }
    }

    fn shared_bytes(&self, candidate: Level1Candidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, candidate: Level1Candidate) -> u32 {
        match candidate {
            Level1Candidate::Baseline | Level1Candidate::F32_128 => 1,
            Level1Candidate::Warp32F32_128
            | Level1Candidate::Warp32F32_256
            | Level1Candidate::Warp32F16_256 => 32,
        }
    }

    fn entry(&self, candidate: Level1Candidate) -> &'static KernelEntry {
        candidate.entry(self.seeded, self.default_f16)
    }

    fn spec(&self, _candidate: Level1Candidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: Level1Candidate, limits: &DeviceLimits, legality: &Legality) -> bool {
        match candidate {
            Level1Candidate::Baseline => true,
            Level1Candidate::F32_128 => self.default_f16,
            Level1Candidate::Warp32F32_128 | Level1Candidate::Warp32F32_256 => supports_warp32(limits),
            Level1Candidate::Warp32F16_256 => {
                supports_warp32(limits) && limits.supports_f16_search() && legality.f16_search
            },
        }
    }

    fn launch(&self, candidate: Level1Candidate, outputs: &MotionSearchOutputs<'a>) -> Result<(), GpuError> {
        let groups = [self.blocks_x, self.blocks_y, 1];
        let level_outputs = LevelOutputs {
            vectors: outputs.vectors.range(),
            costs: outputs.costs.range(),
        };
        let kernel = candidate.entry(self.seeded, self.default_f16);

        dispatch_level_search_entry(
            self.client,
            kernel,
            &LEVELS[0],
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
        candidate: Level1Candidate,
        baseline: &MotionSearchOutputs<'a>,
        actual: &MotionSearchOutputs<'a>,
    ) -> Result<CompareResult, GpuError> {
        let level = &LEVELS[0];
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
            predictor: PredictorSource::Camera {
                buffer: self.inputs.camera,
                camera_index: self.inputs.camera_index,
                scale: LEVEL1_SCALE,
            },
            stats_v_index: STATS_QUICK_V,
            stats_area_index: STATS_QUICK_AREA,
            stats_v_scale: 1.0,
            stats_area_scale: 1.0,
        };
        let policy = MotionVerifyPolicy {
            fidelity: candidate.fidelity(),
            max_mismatch_frac: LEVEL1_MAX_MISMATCH_FRAC,
            penalized_tie_rel: LEVEL1_PENALIZED_TIE_REL,
            penalized_tie_abs: LEVEL1_PENALIZED_TIE_ABS,
            ssd_check_rel: LEVEL1_SSD_CHECK_REL,
        };

        verify_motion_search_outputs(&context, &policy, baseline, actual)
    }
}
