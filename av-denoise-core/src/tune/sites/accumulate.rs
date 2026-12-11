use super::NLM_ACCUMULATE;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::pixel::{AccumulateShape, accumulate_entry, run_accumulate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::zero::zero_accumulators;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::{AccumBuffers, NlmGeometry};
use crate::tune::family::{Families, FamilyId, FlatFamily};
use crate::tune::fidelity::Fidelity;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::key::SiteKey;
use crate::tune::site::SiteCandidate;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::site::{LaunchShape, VariantSite};

/// A cube shape for the per-pixel `nlm_accumulate` kernel, which has no shared-memory tile.
///
/// Every pixel's arithmetic is independent of the cube shape, so every shape is bit identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulateCandidate {
    /// The baseline.
    ///
    /// On RDNA it runs 10 to 25% faster than 32x8 because the extra threads hide memory latency.
    Thin32x16,
    Thin32x8,
}

impl AccumulateCandidate {
    /// The cube's width and height in threads.
    pub fn block(self) -> (u32, u32) {
        match self {
            AccumulateCandidate::Thin32x16 => (32, 16),
            AccumulateCandidate::Thin32x8 => (32, 8),
        }
    }
}

/// One family per block shape.
const ACCUMULATE_FAMILIES: &[FlatFamily<AccumulateCandidate>] = &[
    FlatFamily {
        id: FamilyId("thin32x16"),
        representative: AccumulateCandidate::Thin32x16,
        members: &[AccumulateCandidate::Thin32x16],
    },
    FlatFamily {
        id: FamilyId("thin32x8"),
        representative: AccumulateCandidate::Thin32x8,
        members: &[AccumulateCandidate::Thin32x8],
    },
];

impl SiteCandidate for AccumulateCandidate {
    const SITE: &'static str = NLM_ACCUMULATE;
    const ALL: &'static [Self] = &[AccumulateCandidate::Thin32x16, AccumulateCandidate::Thin32x8];

    fn name(self) -> &'static str {
        match self {
            AccumulateCandidate::Thin32x16 => "32x16",
            AccumulateCandidate::Thin32x8 => "32x8",
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(ACCUMULATE_FAMILIES)
    }
}

/// One `nlm_accumulate` launch for the frame against itself on [GpuClient](crate::gpu::GpuClient).
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct AccumulateSite {
    pub client: GpuClient,
    pub input: GpuBuffer,
    pub weights: GpuBuffer,
    pub outputs: AccumBuffers,
    pub frame: u32,
    pub q_x: i32,
    pub q_y: i32,
    pub geometry: NlmGeometry,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for AccumulateSite {
    type Candidate = AccumulateCandidate;
    type Outputs = AccumBuffers;

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(NLM_ACCUMULATE, self.geometry.width, self.geometry.height)
            .param("ch", self.geometry.channels)
            .build()
    }

    fn shape(&self, candidate: AccumulateCandidate) -> LaunchShape {
        let (x, y) = candidate.block();
        LaunchShape { x, y }
    }

    fn shared_bytes(&self, _candidate: AccumulateCandidate) -> usize {
        0
    }

    fn entry(&self, candidate: AccumulateCandidate) -> &'static KernelEntry {
        accumulate_entry(candidate, self.geometry.channels)
    }

    fn spec(&self, _candidate: AccumulateCandidate) -> Vec<u32> {
        vec![self.geometry.width, self.geometry.height]
    }

    fn launch(&self, candidate: AccumulateCandidate, outputs: &AccumBuffers) -> Result<(), GpuError> {
        let shape = AccumulateShape::from(candidate);
        let offset = (self.q_x, self.q_y);
        run_accumulate(
            &self.client,
            shape,
            self.geometry,
            &self.input,
            &self.weights,
            outputs,
            self.frame,
            offset,
        )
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

        Ok(vec![accum, weight_sum, max_weight])
    }
}
