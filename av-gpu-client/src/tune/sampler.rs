use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use super::decide::{SampleTiming, Sampler};
use super::fidelity::FidelityClass;
use super::ledger::{TuneLedger, TuneProgressEvent};
use super::site::{SiteCandidate, VariantSite};

struct CandidateProgress<'a> {
    ledger: &'a TuneLedger,
    budget: usize,
    done: BTreeSet<usize>,
    emitted: usize,
}

impl<'a> CandidateProgress<'a> {
    fn new(ledger: &'a TuneLedger, budget: usize) -> Self {
        Self {
            ledger,
            budget,
            done: BTreeSet::new(),
            emitted: 0,
        }
    }

    fn mark_done(&mut self, index: usize) {
        let inserted = self.done.insert(index);
        if inserted && self.emitted < self.budget {
            self.emitted += 1;
            self.ledger.notify_progress(TuneProgressEvent::CandidateDone);
        }
    }

    fn finish(&mut self) {
        while self.emitted < self.budget {
            self.emitted += 1;
            self.ledger.notify_progress(TuneProgressEvent::CandidateDone);
        }
    }
}

/// Samples candidates of a [VariantSite] using [GpuClient::profile](crate::GpuClient::profile).
pub struct TimestampSampler<'a, S: VariantSite> {
    site: &'a S,
    candidates: &'a [S::Candidate],
    outputs: &'a S::Outputs,
    launches: u32,
    started: Instant,
    excluded: Duration,
    progress: Option<CandidateProgress<'a>>,
}

impl<'a, S: VariantSite> TimestampSampler<'a, S> {
    pub fn new(site: &'a S, candidates: &'a [S::Candidate], outputs: &'a S::Outputs, launches: u32) -> Self {
        Self {
            site,
            candidates,
            outputs,
            launches,
            started: Instant::now(),
            excluded: Duration::ZERO,
            progress: None,
        }
    }

    pub(crate) fn with_progress(mut self, ledger: &'a TuneLedger, budget: usize) -> Self {
        let tracker = CandidateProgress::new(ledger, budget);
        self.progress = Some(tracker);
        self
    }

    pub(crate) fn finish_progress(&mut self) {
        if let Some(progress) = self.progress.as_mut() {
            progress.finish();
        }
    }
}

impl<S: VariantSite> Sampler for TimestampSampler<'_, S> {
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

    fn on_candidate_done(&mut self, index: usize) {
        if let Some(progress) = self.progress.as_mut() {
            progress.mark_done(index);
        }
    }
}
