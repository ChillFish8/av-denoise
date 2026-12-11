use std::time::{Duration, Instant};

use super::decide::{SampleTiming, Sampler};
use super::fidelity::FidelityClass;
use super::gpu_site::GpuVariantSite;
use super::site::SiteCandidate;

/// Samples candidates of a [GpuVariantSite] using [GpuClient::profile](crate::gpu::GpuClient::profile).
pub struct TimestampSampler<'a, S: GpuVariantSite> {
    site: &'a S,
    candidates: &'a [S::Candidate],
    outputs: &'a S::Outputs,
    launches: u32,
    started: Instant,
    excluded: Duration,
}

impl<'a, S: GpuVariantSite> TimestampSampler<'a, S> {
    pub fn new(site: &'a S, candidates: &'a [S::Candidate], outputs: &'a S::Outputs, launches: u32) -> Self {
        Self {
            site,
            candidates,
            outputs,
            launches,
            started: Instant::now(),
            excluded: Duration::ZERO,
        }
    }
}

impl<S: GpuVariantSite> Sampler for TimestampSampler<'_, S> {
    fn sample(&mut self, index: usize) -> Result<SampleTiming, anyhow::Error> {
        let candidate = self.candidates[index];
        let client = self.site.client();
        let launches = self.launches;
        let site = self.site;
        let outputs = self.outputs;

        let (_, elapsed) = client.profile(|_| {
            for _ in 0..launches {
                site.launch(candidate, outputs)?;
            }

            Ok(())
        })?;

        if elapsed.is_zero() {
            anyhow::bail!("the device timer reported no time for {}", candidate.name());
        }

        Ok(SampleTiming {
            total: elapsed,
            launches,
        })
    }

    fn elapsed(&self) -> Duration {
        let wall = self.started.elapsed();
        wall.saturating_sub(self.excluded)
    }

    fn exclude(&mut self, spent: Duration) {
        self.excluded += spent;
    }

    fn candidate_name(&self, index: usize) -> String {
        let candidate = self.candidates[index];
        candidate.name().to_string()
    }

    fn fidelity(&self, index: usize) -> FidelityClass {
        let candidate = self.candidates[index];
        let fidelity = candidate.fidelity();
        fidelity.class()
    }
}
