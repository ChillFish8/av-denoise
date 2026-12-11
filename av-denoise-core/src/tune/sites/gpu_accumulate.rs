use super::{AccumulateCandidate, NLM_ACCUMULATE};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry};
use crate::nlmeans::gpu::pixel::{AccumulateShape, accumulate_entry, run_accumulate};
use crate::nlmeans::gpu::zero::zero_accumulators;
use crate::nlmeans::gpu::{AccumBuffers, NlmGeometry};
use crate::tune::gpu_site::GpuVariantSite;
use crate::tune::key::SiteKey;
use crate::tune::site::LaunchShape;

/// One `nlm_accumulate` launch for the frame against itself on [GpuClient](crate::gpu::GpuClient).
#[derive(Clone)]
pub struct GpuAccumulateSite {
    pub client: GpuClient,
    pub input: GpuBuffer,
    pub weights: GpuBuffer,
    pub outputs: AccumBuffers,
    pub frame: u32,
    pub q_x: i32,
    pub q_y: i32,
    pub geometry: NlmGeometry,
}

impl GpuVariantSite for GpuAccumulateSite {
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
