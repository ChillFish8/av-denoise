#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_gpu_client::tune::{DeviceLimits, LaunchShape, Legality, SiteKey, VariantSite};
use av_gpu_client::tune::{Families, FamilyId, Fidelity, FlatFamily, SiteCandidate};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::motion_common::{OwnedBufferRange, supports_warp32};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    PASS_QUICK_SEARCH,
    PASS_QUICK_SEARCH_W32_1BLK_T32_7WIDE,
    PASS_QUICK_SEARCH_W32_1BLK_T64_C49,
    PASS_QUICK_SEARCH_W32_4BLK_T128_7WIDE,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::stats::{QUICK_LEVEL, QuickInputs, StatsScratch, dispatch_quick_search_entry};

/// The quick noise estimation search pass.
pub const MOTION_QUICK_SEARCH: &str = "motion_quick_search";

/// Minimum PSNR accepted for rounding quick-search candidates against the baseline.
const QUICK_SEARCH_MIN_PSNR: f64 = 80.0;

/// Maximum per-block variance error accepted for rounding quick-search candidates.
const QUICK_SEARCH_MAX_ABS: f32 = 1.0e-4;

/// Shared memory bytes used by the baseline 128-thread quick search kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_SHARED_BYTES: usize = 2_048;

/// Shared memory bytes used by the 32-thread single-block Warp32 7-wide quick search kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_1BLK_T32_SHARED_BYTES: usize = 3_112;

/// Shared memory bytes used by the 128-thread 4-block Warp32 7-wide quick search kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_4BLK_T128_SHARED_BYTES: usize = 12_448;

/// Shared memory bytes used by the 64-thread candidate-per-lane Warp32 quick search kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_1BLK_T64_C49_SHARED_BYTES: usize = 3_120;

const FAMILY_QUICK_128_GLOBAL: FamilyId = FamilyId("quick_128_global");
const FAMILY_WARP32_7WIDE: FamilyId = FamilyId("warp32_7wide");
const FAMILY_WARP32_C49: FamilyId = FamilyId("warp32_c49");

/// One kernel candidate for the `motion_quick_search` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickSearchCandidate {
    /// Original 128-thread global-memory quick search kernel.
    Baseline,
    /// 32-thread Warp32 kernel with 1 block per workgroup and 7-wide sliding window.
    Warp32Block1T32Wide7,
    /// 128-thread Warp32 kernel with 4 blocks per workgroup and 7-wide sliding window.
    Warp32Blocks4T128Wide7,
    /// 64-thread Warp32 kernel with 1 block per workgroup and one candidate per lane.
    Warp32Block1T64C49,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl QuickSearchCandidate {
    fn entry(self) -> &'static KernelEntry {
        match self {
            Self::Baseline => &PASS_QUICK_SEARCH,
            Self::Warp32Block1T32Wide7 => &PASS_QUICK_SEARCH_W32_1BLK_T32_7WIDE,
            Self::Warp32Blocks4T128Wide7 => &PASS_QUICK_SEARCH_W32_4BLK_T128_7WIDE,
            Self::Warp32Block1T64C49 => &PASS_QUICK_SEARCH_W32_1BLK_T64_C49,
        }
    }

    fn threads(self) -> u32 {
        match self {
            Self::Baseline | Self::Warp32Blocks4T128Wide7 => 128,
            Self::Warp32Block1T32Wide7 => 32,
            Self::Warp32Block1T64C49 => 64,
        }
    }

    fn blocks_per_wg(self) -> u32 {
        match self {
            Self::Baseline | Self::Warp32Block1T32Wide7 | Self::Warp32Block1T64C49 => 1,
            Self::Warp32Blocks4T128Wide7 => 4,
        }
    }

    fn shared_bytes(self) -> usize {
        match self {
            Self::Baseline => BASELINE_SHARED_BYTES,
            Self::Warp32Block1T32Wide7 => WARP32_1BLK_T32_SHARED_BYTES,
            Self::Warp32Blocks4T128Wide7 => WARP32_4BLK_T128_SHARED_BYTES,
            Self::Warp32Block1T64C49 => WARP32_1BLK_T64_C49_SHARED_BYTES,
        }
    }
}

const QUICK_SEARCH_FAMILIES: &[FlatFamily<QuickSearchCandidate>] = &[
    FlatFamily {
        id: FAMILY_QUICK_128_GLOBAL,
        representative: QuickSearchCandidate::Baseline,
        members: &[QuickSearchCandidate::Baseline],
    },
    FlatFamily {
        id: FAMILY_WARP32_7WIDE,
        representative: QuickSearchCandidate::Warp32Block1T32Wide7,
        members: &[
            QuickSearchCandidate::Warp32Block1T32Wide7,
            QuickSearchCandidate::Warp32Blocks4T128Wide7,
        ],
    },
    FlatFamily {
        id: FAMILY_WARP32_C49,
        representative: QuickSearchCandidate::Warp32Block1T64C49,
        members: &[QuickSearchCandidate::Warp32Block1T64C49],
    },
];

impl SiteCandidate for QuickSearchCandidate {
    const SITE: &'static str = MOTION_QUICK_SEARCH;
    const ALL: &'static [Self] = &[
        Self::Baseline,
        Self::Warp32Block1T32Wide7,
        Self::Warp32Blocks4T128Wide7,
        Self::Warp32Block1T64C49,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Warp32Block1T32Wide7 => "warp32_1blk_t32_7wide",
            Self::Warp32Blocks4T128Wide7 => "warp32_4blk_t128_7wide",
            Self::Warp32Block1T64C49 => "warp32_1blk_t64_c49",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Baseline => Fidelity::Exact,
            Self::Warp32Block1T32Wide7 | Self::Warp32Blocks4T128Wide7 | Self::Warp32Block1T64C49 => {
                Fidelity::Rounding {
                    min_psnr: QUICK_SEARCH_MIN_PSNR,
                    max_abs: QUICK_SEARCH_MAX_ABS,
                }
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(QUICK_SEARCH_FAMILIES)
    }
}

/// One `motion_quick_search` launch site for quick noise estimation.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionQuickSearchSite<'a> {
    client: &'a GpuClient,
    inputs: &'a QuickInputs<'a>,
    scratch: &'a StatsScratch,
    pooled: &'a GpuBuffer,
    blocks_x: u32,
    blocks_y: u32,
    values_bytes: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> MotionQuickSearchSite<'a> {
    pub(crate) fn new(
        client: &'a GpuClient,
        inputs: &'a QuickInputs<'a>,
        scratch: &'a StatsScratch,
        pooled: &'a GpuBuffer,
    ) -> Self {
        let grid = PassGrid::for_level(inputs.width, inputs.height, &QUICK_LEVEL);
        let values_bytes = grid.blocks() * WORD_BYTES;

        Self {
            client,
            inputs,
            scratch,
            pooled,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            values_bytes,
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> VariantSite for MotionQuickSearchSite<'a> {
    type Candidate = QuickSearchCandidate;
    type Outputs = OwnedBufferRange<'a>;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MOTION_QUICK_SEARCH, self.inputs.width, self.inputs.height).build()
    }

    fn shape(&self, candidate: QuickSearchCandidate) -> LaunchShape {
        LaunchShape {
            x: candidate.threads(),
            y: 1,
        }
    }

    fn shared_bytes(&self, candidate: QuickSearchCandidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, candidate: QuickSearchCandidate) -> u32 {
        match candidate {
            QuickSearchCandidate::Baseline => 1,
            QuickSearchCandidate::Warp32Block1T32Wide7
            | QuickSearchCandidate::Warp32Blocks4T128Wide7
            | QuickSearchCandidate::Warp32Block1T64C49 => 32,
        }
    }

    fn entry(&self, candidate: QuickSearchCandidate) -> &'static KernelEntry {
        candidate.entry()
    }

    fn spec(&self, _candidate: QuickSearchCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: QuickSearchCandidate, limits: &DeviceLimits, _legality: &Legality) -> bool {
        match candidate {
            QuickSearchCandidate::Baseline => true,
            QuickSearchCandidate::Warp32Block1T32Wide7
            | QuickSearchCandidate::Warp32Blocks4T128Wide7
            | QuickSearchCandidate::Warp32Block1T64C49 => supports_warp32(limits),
        }
    }

    fn launch(
        &self,
        candidate: QuickSearchCandidate,
        outputs: &OwnedBufferRange<'a>,
    ) -> Result<(), GpuError> {
        let pooled = match outputs {
            OwnedBufferRange::Borrowed(_) => self.pooled,
            OwnedBufferRange::Owned(_) => &self.scratch.never_pooled,
        };
        let groups_x = self.blocks_x.div_ceil(candidate.blocks_per_wg());
        let groups = [groups_x, self.blocks_y, 1];
        let range = outputs.range();

        dispatch_quick_search_entry(
            self.client,
            candidate.entry(),
            self.inputs,
            self.scratch,
            pooled,
            groups,
            Some(range),
        )
    }

    fn real_outputs(&self) -> OwnedBufferRange<'a> {
        let range = self.scratch.block_values.range(0, self.values_bytes);

        OwnedBufferRange::Borrowed(range)
    }

    fn scratch_outputs(&self) -> Result<OwnedBufferRange<'a>, GpuError> {
        OwnedBufferRange::alloc_zeroed(self.client, self.values_bytes)
    }

    fn clear_outputs(&self, outputs: &OwnedBufferRange<'a>) -> Result<(), GpuError> {
        outputs.clear(self.client)
    }

    fn read_planes(&self, outputs: &OwnedBufferRange<'a>) -> Result<Vec<Vec<f32>>, GpuError> {
        let values: Vec<f32> = outputs.read_pod(self.client)?;

        Ok(vec![values])
    }
}
