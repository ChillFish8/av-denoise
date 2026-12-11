use super::window::estimate_planes;
use super::{NLM_WINDOW, WindowCandidate};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
use crate::nlmeans::gpu::buckets::{WindowBucket, window_shared_words};
use crate::nlmeans::gpu::window::{WindowKind, WindowLaunch, WindowRadii, window_entry};
use crate::nlmeans::gpu::zero::zero_accumulators;
use crate::nlmeans::gpu::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::tune::gpu_site::GpuVariantSite;
use crate::tune::key::SiteKey;
use crate::tune::site::LaunchShape;

/// Per-block confidence slices a temporal pair weights by on [GpuClient](crate::gpu::GpuClient).
#[derive(Clone)]
pub struct GpuConfidenceBinding {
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

impl GpuConfidenceBinding {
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

/// Which windowed kernel a [GpuWindowSite] launches.
#[derive(Clone)]
pub enum GpuWindowPass {
    /// The frame against itself, with one noise offset per search candidate in `offsets`.
    Single { offsets: GpuBuffer },
    /// A forward and a backward temporal neighbour.
    Pair {
        frame_fwd: u32,
        frame_bwd: u32,
        confidence: Option<GpuConfidenceBinding>,
    },
}

/// One windowed NLM launch over the whole search window on [GpuClient](crate::gpu::GpuClient).
#[derive(Clone)]
pub struct GpuWindowSite {
    pub client: GpuClient,
    pub pass: GpuWindowPass,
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
    bucket: WindowBucket,
}

impl GpuWindowSite {
    /// Validates `radii` against the window size buckets and constructs a [GpuWindowSite].
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument corresponds to one field of the window launch"
    )]
    pub fn new(
        client: GpuClient,
        pass: GpuWindowPass,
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
            bucket,
        })
    }

    fn kind(&self) -> WindowKind {
        match (&self.pass, &self.reference) {
            (GpuWindowPass::Single { .. }, None) => WindowKind::Single,
            (GpuWindowPass::Single { .. }, Some(_)) => WindowKind::SingleRef,
            (GpuWindowPass::Pair { .. }, None) => WindowKind::Pair,
            (GpuWindowPass::Pair { .. }, Some(_)) => WindowKind::PairRef,
        }
    }
}

impl GpuVariantSite for GpuWindowSite {
    type Candidate = WindowCandidate;
    type Outputs = AccumBuffers;

    const PRESCREEN: bool = true;

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let (kernel, confidence, step) = match &self.pass {
            GpuWindowPass::Single { .. } => ("single", false, 0),
            GpuWindowPass::Pair { confidence, .. } => {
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
        let pair = matches!(self.pass, GpuWindowPass::Pair { .. });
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
            GpuWindowPass::Single { .. } => vec![width, height, patch_radius, search_radius],
            GpuWindowPass::Pair { confidence, .. } => {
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
            GpuWindowPass::Single { offsets } => launch.single(&self.client, offsets, outputs),
            GpuWindowPass::Pair {
                frame_fwd,
                frame_bwd,
                confidence,
            } => {
                let views = confidence.as_ref().map(GpuConfidenceBinding::views);
                launch.pair(&self.client, (*frame_fwd, *frame_bwd), views, outputs)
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
