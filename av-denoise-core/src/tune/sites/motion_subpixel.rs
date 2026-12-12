#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_gpu_client::tune::{DeviceLimits, LaunchShape, Legality, SiteKey, VariantSite};
use av_gpu_client::tune::{Families, FamilyId, Fidelity, FlatFamily, SiteCandidate};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::motion_common::{OwnedBufferRange, supports_warp32};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{PASS_SUBPIXEL, PASS_SUBPIXEL_T32, PASS_SUBPIXEL_T64, PASS_SUBPIXEL_T128};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::PassRingBuffers;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::fine::{FineInputs, dispatch_subpixel_entry, subpixel_offsets_range};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::grid::PassGrid;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::FINE;

/// The fine-level Lucas-Kanade sub-pixel refinement pass.
pub const MOTION_SUBPIXEL: &str = "motion_subpixel";

/// Minimum PSNR accepted for rounding sub-pixel candidates against the baseline.
const SUBPIXEL_MIN_PSNR: f64 = 80.0;

/// Maximum per-element offset error accepted for rounding sub-pixel candidates.
const SUBPIXEL_MAX_ABS: f32 = 1.0e-3;

/// Shared memory bytes used by the baseline single-tile 256-thread sub-pixel kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const BASELINE_SHARED_BYTES: usize = 5_504;

/// Shared memory bytes used by the 128-thread dual-tile Warp32 sub-pixel kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_T128_SHARED_BYTES: usize = 9_632;

/// Shared memory bytes used by the 64-thread dual-tile Warp32 sub-pixel kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_T64_SHARED_BYTES: usize = 9_592;

/// Shared memory bytes used by the 32-thread dual-tile Warp32 sub-pixel kernel.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const WARP32_T32_SHARED_BYTES: usize = 9_552;

const FAMILY_SINGLE_TILE_256: FamilyId = FamilyId("single_tile_256");
const FAMILY_WARP32_DUAL_TILE: FamilyId = FamilyId("warp32_dual_tile");

/// One kernel candidate for the `motion_subpixel` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubpixelCandidate {
    /// Original 256-thread single-tile kernel.
    Baseline,
    /// 128-thread dual odd-padded tile Warp32 kernel.
    Warp32T128,
    /// 64-thread dual odd-padded tile Warp32 kernel.
    Warp32T64,
    /// 32-thread single-warp dual odd-padded tile Warp32 kernel.
    Warp32T32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl SubpixelCandidate {
    fn entry(self) -> &'static KernelEntry {
        match self {
            Self::Baseline => &PASS_SUBPIXEL,
            Self::Warp32T128 => &PASS_SUBPIXEL_T128,
            Self::Warp32T64 => &PASS_SUBPIXEL_T64,
            Self::Warp32T32 => &PASS_SUBPIXEL_T32,
        }
    }

    fn threads(self) -> u32 {
        match self {
            Self::Baseline => 256,
            Self::Warp32T128 => 128,
            Self::Warp32T64 => 64,
            Self::Warp32T32 => 32,
        }
    }

    fn shared_bytes(self) -> usize {
        match self {
            Self::Baseline => BASELINE_SHARED_BYTES,
            Self::Warp32T128 => WARP32_T128_SHARED_BYTES,
            Self::Warp32T64 => WARP32_T64_SHARED_BYTES,
            Self::Warp32T32 => WARP32_T32_SHARED_BYTES,
        }
    }
}

const SUBPIXEL_FAMILIES: &[FlatFamily<SubpixelCandidate>] = &[
    FlatFamily {
        id: FAMILY_SINGLE_TILE_256,
        representative: SubpixelCandidate::Baseline,
        members: &[SubpixelCandidate::Baseline],
    },
    FlatFamily {
        id: FAMILY_WARP32_DUAL_TILE,
        representative: SubpixelCandidate::Warp32T128,
        members: &[
            SubpixelCandidate::Warp32T128,
            SubpixelCandidate::Warp32T64,
            SubpixelCandidate::Warp32T32,
        ],
    },
];

impl SiteCandidate for SubpixelCandidate {
    const SITE: &'static str = MOTION_SUBPIXEL;
    const ALL: &'static [Self] = &[Self::Baseline, Self::Warp32T128, Self::Warp32T64, Self::Warp32T32];

    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Warp32T128 => "warp32_t128",
            Self::Warp32T64 => "warp32_t64",
            Self::Warp32T32 => "warp32_t32",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            Self::Baseline => Fidelity::Exact,
            Self::Warp32T128 | Self::Warp32T64 | Self::Warp32T32 => Fidelity::Rounding {
                min_psnr: SUBPIXEL_MIN_PSNR,
                max_abs: SUBPIXEL_MAX_ABS,
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(SUBPIXEL_FAMILIES)
    }
}

/// One `motion_subpixel` launch site for fine-level Lucas-Kanade refinement.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct MotionSubpixelSite<'a> {
    client: &'a GpuClient,
    inputs: &'a FineInputs<'a>,
    ring: &'a PassRingBuffers<'a>,
    stats: BufferRange<'a>,
    centre_slot: u32,
    lag: i32,
    cell_aligned: bool,
    real_offsets: BufferRange<'a>,
    offset_bytes: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> MotionSubpixelSite<'a> {
    pub(crate) fn new(
        client: &'a GpuClient,
        inputs: &'a FineInputs<'a>,
        ring: &'a PassRingBuffers<'a>,
        stats: BufferRange<'a>,
        centre_slot: u32,
        lag: i32,
        cell_aligned: bool,
    ) -> Result<Self, GpuError> {
        let dims = (inputs.width, inputs.height);
        let real_offsets = subpixel_offsets_range(ring, dims, centre_slot, lag)?;
        let grid = PassGrid::for_level(inputs.width, inputs.height, &FINE);
        let offset_bytes = grid.blocks() * 2 * WORD_BYTES;

        Ok(Self {
            client,
            inputs,
            ring,
            stats,
            centre_slot,
            lag,
            cell_aligned,
            real_offsets,
            offset_bytes,
        })
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl<'a> VariantSite for MotionSubpixelSite<'a> {
    type Candidate = SubpixelCandidate;
    type Outputs = OwnedBufferRange<'a>;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MOTION_SUBPIXEL, self.inputs.width, self.inputs.height)
            .param("aligned", u32::from(self.cell_aligned))
            .param("rounds", self.inputs.params.lk_rounds)
            .build()
    }

    fn shape(&self, candidate: SubpixelCandidate) -> LaunchShape {
        LaunchShape {
            x: candidate.threads(),
            y: 1,
        }
    }

    fn shared_bytes(&self, candidate: SubpixelCandidate) -> usize {
        candidate.shared_bytes()
    }

    fn min_plane_size(&self, candidate: SubpixelCandidate) -> u32 {
        match candidate {
            SubpixelCandidate::Baseline => 1,
            SubpixelCandidate::Warp32T128 | SubpixelCandidate::Warp32T64 | SubpixelCandidate::Warp32T32 => 32,
        }
    }

    fn entry(&self, candidate: SubpixelCandidate) -> &'static KernelEntry {
        candidate.entry()
    }

    fn spec(&self, _candidate: SubpixelCandidate) -> Vec<u32> {
        Vec::new()
    }

    fn legal(&self, candidate: SubpixelCandidate, limits: &DeviceLimits, _legality: &Legality) -> bool {
        match candidate {
            SubpixelCandidate::Baseline => true,
            SubpixelCandidate::Warp32T128 | SubpixelCandidate::Warp32T64 | SubpixelCandidate::Warp32T32 => {
                supports_warp32(limits)
            },
        }
    }

    fn launch(&self, candidate: SubpixelCandidate, outputs: &OwnedBufferRange<'a>) -> Result<(), GpuError> {
        let range = outputs.range();
        dispatch_subpixel_entry(
            self.client,
            candidate.entry(),
            self.inputs,
            self.ring,
            self.stats,
            self.centre_slot,
            self.lag,
            self.cell_aligned,
            Some(range),
        )
    }

    fn real_outputs(&self) -> OwnedBufferRange<'a> {
        OwnedBufferRange::Borrowed(self.real_offsets)
    }

    fn scratch_outputs(&self) -> Result<OwnedBufferRange<'a>, GpuError> {
        OwnedBufferRange::alloc_zeroed(self.client, self.offset_bytes)
    }

    fn clear_outputs(&self, outputs: &OwnedBufferRange<'a>) -> Result<(), GpuError> {
        outputs.clear(self.client)
    }

    fn read_planes(&self, outputs: &OwnedBufferRange<'a>) -> Result<Vec<Vec<f32>>, GpuError> {
        let interleaved: Vec<f32> = outputs.read_pod(self.client)?;
        let count = interleaved.len() / 2;
        let mut dx = Vec::with_capacity(count);
        let mut dy = Vec::with_capacity(count);

        for &[x, y] in interleaved.as_chunks::<2>().0 {
            dx.push(x);
            dy.push(y);
        }

        Ok(vec![dx, dy])
    }
}
