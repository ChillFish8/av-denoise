use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use super::consts::{MAX_LAUNCHES_PER_SAMPLE, SAMPLE_TARGET};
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

/// Adjusts a candidate's per-sample launch count when its observed batch duration falls outside
/// half to double [SAMPLE_TARGET], so candidates much faster or slower than the baseline still
/// collect [SAMPLE_TARGET]-sized samples.
pub(crate) fn adapt_launches(current: u32, elapsed: Duration) -> u32 {
    let min_target = SAMPLE_TARGET / 2;
    let max_target = SAMPLE_TARGET * 2;
    let needs_scale_up = elapsed < min_target && current < MAX_LAUNCHES_PER_SAMPLE;
    let needs_scale_down = elapsed > max_target && current > 1;

    if !needs_scale_up && !needs_scale_down {
        return current;
    }

    let elapsed_secs = elapsed.as_secs_f64();
    if elapsed_secs <= 0.0 {
        return MAX_LAUNCHES_PER_SAMPLE;
    }

    let scale = SAMPLE_TARGET.as_secs_f64() / elapsed_secs;
    let scaled = (f64::from(current) * scale).ceil();
    let clamped = scaled.clamp(1.0, f64::from(MAX_LAUNCHES_PER_SAMPLE));

    clamped as u32
}

/// Samples candidates of a [VariantSite] using [GpuClient::profile](crate::GpuClient::profile).
pub struct TimestampSampler<'a, S: VariantSite> {
    site: &'a S,
    candidates: &'a [S::Candidate],
    outputs: &'a S::Outputs,
    candidate_launches: Vec<u32>,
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
            candidate_launches: vec![launches; candidates.len()],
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
        let launches = self.candidate_launches[index];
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

        self.candidate_launches[index] = adapt_launches(launches, elapsed);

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
