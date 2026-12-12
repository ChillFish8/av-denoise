use super::NLM_WINDOW;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::buckets::{WindowBucket, window_shared_words};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::window::{WindowKind, WindowLaunch, WindowRadii, WindowWriteMode, window_entry};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::zero::zero_accumulators;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::tune::family::{Families, FamilyId, FlatFamily};
use crate::tune::fidelity::Fidelity;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::key::SiteKey;
use crate::tune::site::SiteCandidate;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::site::{LaunchShape, VariantSite};

/// The lowest PSNR a separable candidate may show against the baseline on any plane.
pub const SEPARABLE_MIN_PSNR: f64 = 80.0;

/// The largest absolute difference a separable candidate may show against the baseline.
pub const SEPARABLE_MAX_ABS: f32 = 1.0e-3;

/// A cube shape for the windowed NLM kernels, with direct or separable patch sums.
///
/// Each pixel walks the same search window in the same order whatever the cube shape, so the direct
/// shapes are bit identical. Separable sums add the same distances in another order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowCandidate {
    Block32x8,
    Block32x16,
    Separable32x8,
    Separable32x16,
    Separable16x16,
}

impl WindowCandidate {
    /// The cube's width and height in threads.
    pub fn block(self) -> (u32, u32) {
        match self {
            WindowCandidate::Block32x8 | WindowCandidate::Separable32x8 => (32, 8),
            WindowCandidate::Block32x16 | WindowCandidate::Separable32x16 => (32, 16),
            WindowCandidate::Separable16x16 => (16, 16),
        }
    }

    /// Whether each patch sums as rows, then as a column of row sums.
    pub fn separable(self) -> bool {
        matches!(
            self,
            WindowCandidate::Separable32x8
                | WindowCandidate::Separable32x16
                | WindowCandidate::Separable16x16
        )
    }
}

/// The direct block shapes and the separable shapes, each led by its 32x8 shape.
const WINDOW_FAMILIES: &[FlatFamily<WindowCandidate>] = &[
    FlatFamily {
        id: FamilyId("direct"),
        representative: WindowCandidate::Block32x8,
        members: &[WindowCandidate::Block32x8, WindowCandidate::Block32x16],
    },
    FlatFamily {
        id: FamilyId("separable"),
        representative: WindowCandidate::Separable32x8,
        members: &[
            WindowCandidate::Separable32x8,
            WindowCandidate::Separable32x16,
            WindowCandidate::Separable16x16,
        ],
    },
];

impl SiteCandidate for WindowCandidate {
    const SITE: &'static str = NLM_WINDOW;
    const ALL: &'static [Self] = &[
        WindowCandidate::Block32x8,
        WindowCandidate::Block32x16,
        WindowCandidate::Separable32x8,
        WindowCandidate::Separable32x16,
        WindowCandidate::Separable16x16,
    ];

    fn name(self) -> &'static str {
        match self {
            WindowCandidate::Block32x8 => "32x8",
            WindowCandidate::Block32x16 => "32x16",
            WindowCandidate::Separable32x8 => "32x8_separable",
            WindowCandidate::Separable32x16 => "32x16_separable",
            WindowCandidate::Separable16x16 => "16x16_separable",
        }
    }

    fn fidelity(self) -> Fidelity {
        if self.separable() {
            return Fidelity::Rounding {
                min_psnr: SEPARABLE_MIN_PSNR,
                max_abs: SEPARABLE_MAX_ABS,
            };
        }

        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(WINDOW_FAMILIES)
    }
}

/// Divides each pixel's `channels` sums and largest weight by its weight sum, one plane each.
///
/// A pixel with a zero weight sum reads as zero in every plane.
pub(crate) fn estimate_planes(
    accum: &[f32],
    weight_sum: &[f32],
    max_weight: &[f32],
    channels: u32,
) -> Vec<Vec<f32>> {
    let lanes = channels as usize;
    let pixels = weight_sum.len();
    let mut planes: Vec<Vec<f32>> = (0..=lanes).map(|_| Vec::with_capacity(pixels)).collect();

    for (pixel, &weight) in weight_sum.iter().enumerate() {
        let normalise = |value: f32| if weight == 0.0 { 0.0 } else { value / weight };

        for lane in 0..lanes {
            let sum = accum[pixel * lanes + lane];
            let estimate = normalise(sum);
            planes[lane].push(estimate);
        }

        let largest = normalise(max_weight[pixel]);
        planes[lanes].push(largest);
    }

    planes
}

/// Per-block confidence slices a temporal pair weights by on [GpuClient](crate::gpu::GpuClient).
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct ConfidenceBinding {
    /// Forward neighbour confidence buffer.
    pub forward: GpuBuffer,
    /// Byte offset of the forward slice in `forward`.
    pub forward_offset: u64,
    /// Backward neighbour confidence buffer.
    pub backward: GpuBuffer,
    /// Byte offset of the backward slice in `backward`.
    pub backward_offset: u64,
    /// Byte length of each confidence slice.
    pub bytes: u64,
    /// Pixels between neighbouring motion blocks.
    pub step: u32,
    /// Motion blocks across the frame.
    pub blocks_x: u32,
    /// Motion blocks down the frame.
    pub blocks_y: u32,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl ConfidenceBinding {
    fn views(&self) -> ConfidenceViews<'_> {
        let forward = self.forward.range(self.forward_offset, self.bytes);
        let backward = self.backward.range(self.backward_offset, self.bytes);

        ConfidenceViews {
            forward,
            backward,
            step: self.step,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
        }
    }
}

/// Which windowed kernel a [WindowSite] launches.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub enum WindowPass {
    /// The frame against itself, with one noise offset per search candidate in `offsets`.
    Single { offsets: GpuBuffer },
    /// A forward and a backward temporal neighbour.
    Pair {
        frame_fwd: u32,
        frame_bwd: u32,
        confidence: Option<ConfidenceBinding>,
    },
}

/// One windowed NLM launch over the whole search window on [GpuClient](crate::gpu::GpuClient).
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct WindowSite {
    pub client: GpuClient,
    pub pass: WindowPass,
    pub input: GpuBuffer,
    /// The prefiltered ring the distances read, when the pipeline has one.
    pub reference: Option<GpuBuffer>,
    pub outputs: AccumBuffers,
    pub frame_t: u32,
    /// The derived buffer holding the noise offset and the strength.
    pub noise: GpuBuffer,
    /// The derived buffer word the strength is read from.
    pub h2_field: u32,
    pub geometry: NlmGeometry,
    pub radii: WindowRadii,
    /// Whether the launch overwrites accumulators instead of adding into them.
    pub write_mode: WindowWriteMode,
    bucket: WindowBucket,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl WindowSite {
    /// Validates `radii` against the window size buckets and constructs a [WindowSite].
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument corresponds to one field of the window launch"
    )]
    pub fn new(
        client: GpuClient,
        pass: WindowPass,
        input: GpuBuffer,
        reference: Option<GpuBuffer>,
        outputs: AccumBuffers,
        frame_t: u32,
        noise: GpuBuffer,
        h2_field: u32,
        geometry: NlmGeometry,
        radii: WindowRadii,
    ) -> Result<Self, GpuError> {
        let bucket = WindowBucket::for_radii(radii.patch_radius, radii.search_radius)?;

        Ok(Self {
            client,
            pass,
            input,
            reference,
            outputs,
            frame_t,
            noise,
            h2_field,
            geometry,
            radii,
            write_mode: WindowWriteMode::Accumulate,
            bucket,
        })
    }

    /// Sets how the launch writes into the accumulator buffers.
    pub fn with_write_mode(mut self, write_mode: WindowWriteMode) -> Self {
        self.write_mode = write_mode;
        self
    }

    fn kind(&self) -> WindowKind {
        match (&self.pass, &self.reference) {
            (WindowPass::Single { .. }, None) => WindowKind::Single,
            (WindowPass::Single { .. }, Some(_)) => WindowKind::SingleRef,
            (WindowPass::Pair { .. }, None) => WindowKind::Pair,
            (WindowPass::Pair { .. }, Some(_)) => WindowKind::PairRef,
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for WindowSite {
    type Candidate = WindowCandidate;
    type Outputs = AccumBuffers;

    const PRESCREEN: bool = true;

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let (kernel, confidence, step) = match &self.pass {
            WindowPass::Single { .. } => ("single", false, 0),
            WindowPass::Pair { confidence, .. } => {
                let enabled = confidence.is_some();
                let step = confidence.as_ref().map_or(0, |binding| binding.step);
                ("pair", enabled, step)
            },
        };
        let has_reference = self.reference.is_some();

        SiteKey::builder(NLM_WINDOW, self.geometry.width, self.geometry.height)
            .param("kernel", kernel)
            .param("ref", u8::from(has_reference))
            .param("conf", u8::from(confidence))
            .param("step", step)
            .param("ch", self.geometry.channels)
            .param("pr", self.radii.patch_radius)
            .param("sr", self.radii.search_radius)
            .build()
    }

    fn shape(&self, candidate: WindowCandidate) -> LaunchShape {
        let (x, y) = candidate.block();
        LaunchShape { x, y }
    }

    fn shared_bytes(&self, candidate: WindowCandidate) -> usize {
        let pair = matches!(self.pass, WindowPass::Pair { .. });
        let words = window_shared_words(self.bucket, candidate, self.geometry.channels, pair);
        words as usize * WORD_BYTES as usize
    }

    fn entry(&self, candidate: WindowCandidate) -> &'static KernelEntry {
        window_entry(self.kind(), self.geometry.channels, candidate, self.bucket)
    }

    fn spec(&self, _candidate: WindowCandidate) -> Vec<u32> {
        let width = self.geometry.width;
        let height = self.geometry.height;
        let patch_radius = self.radii.patch_radius;
        let search_radius = self.radii.search_radius;

        match &self.pass {
            WindowPass::Single { .. } => vec![width, height, patch_radius, search_radius],
            WindowPass::Pair { confidence, .. } => {
                let (use_confidence, step, blocks_x, blocks_y) = match confidence {
                    Some(binding) => (1_u32, binding.step, binding.blocks_x, binding.blocks_y),
                    None => (0_u32, 1_u32, 1_u32, 1_u32),
                };
                vec![
                    width,
                    height,
                    patch_radius,
                    search_radius,
                    use_confidence,
                    step,
                    blocks_x,
                    blocks_y,
                ]
            },
        }
    }

    fn launch(&self, candidate: WindowCandidate, outputs: &AccumBuffers) -> Result<(), GpuError> {
        let launch = WindowLaunch {
            candidate,
            geometry: self.geometry,
            radii: self.radii,
            input: &self.input,
            reference: self.reference.as_ref(),
            noise: &self.noise,
            frame_t: self.frame_t,
            h2_field: self.h2_field,
        };

        match &self.pass {
            WindowPass::Single { offsets } => {
                launch.single_mode(&self.client, offsets, outputs, self.write_mode)
            },
            WindowPass::Pair {
                frame_fwd,
                frame_bwd,
                confidence,
            } => {
                let views = confidence.as_ref().map(ConfidenceBinding::views);
                launch.pair_mode(
                    &self.client,
                    (*frame_fwd, *frame_bwd),
                    views,
                    outputs,
                    self.write_mode,
                )
            },
        }
    }

    fn real_outputs(&self) -> AccumBuffers {
        self.outputs.clone()
    }

    fn scratch_outputs(&self) -> Result<AccumBuffers, GpuError> {
        let outputs = AccumBuffers::alloc(&self.client, self.geometry)?;
        zero_accumulators(&self.client, &outputs)?;
        Ok(outputs)
    }

    fn clear_outputs(&self, outputs: &AccumBuffers) -> Result<(), GpuError> {
        zero_accumulators(&self.client, outputs)
    }

    fn read_planes(&self, outputs: &AccumBuffers) -> Result<Vec<Vec<f32>>, GpuError> {
        let accum: Vec<f32> = self.client.read(&outputs.accum)?;
        let weight_sum: Vec<f32> = self.client.read(&outputs.weight_sum)?;
        let max_weight: Vec<f32> = self.client.read(&outputs.max_weight)?;
        let planes = estimate_planes(&accum, &weight_sum, &max_weight, self.geometry.channels);

        Ok(planes)
    }
}
