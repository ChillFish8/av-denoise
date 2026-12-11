use std::cell::RefCell;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use super::consts::{BASELINE_INDEX, MAX_LAUNCHES_PER_SAMPLE, REWARM, SAMPLE_TARGET};
use super::decide::{DecideLimits, median};
use super::fidelity::{CompareResult, Fidelity, PlaneDiff, diff_plane};
use super::gpu_ledger::GpuTuneLedger;
use super::gpu_sampler::TimestampSampler;
use super::gpu_site::GpuVariantSite;
use super::key::SiteKey;
use super::precompile::Precompiled;
use super::priority::PriorityTable;
use super::result::{CandidateRecord, CompileProgress, SiteRanking};
use super::search::{SearchMode, SearchOutcome, SearchSpace, search_candidates};
use super::site::SiteCandidate;
use crate::gpu::GpuError;

/// Launches queued between syncs while the baseline re-warms.
const REWARM_BATCH: u32 = 8;

/// Single launches timed to calibrate the batch size, of which the median counts.
const CALIBRATION_SAMPLES: usize = 3;

/// Prebuilds rust-gpu candidate pipelines directly on the active [GpuClient](crate::gpu::GpuClient).
pub struct GpuPrecompile<'a> {
    ledger: Option<&'a GpuTuneLedger>,
    key: SiteKey,
    ceiling: Option<Duration>,
}

impl<'a> GpuPrecompile<'a> {
    /// Creates a standalone prebuilder for `key` with no ledger or time ceiling.
    pub fn new(key: SiteKey) -> Self {
        Self {
            ledger: None,
            key,
            ceiling: None,
        }
    }

    /// Creates a prebuilder attached to `ledger` for `key`.
    pub fn for_ledger(ledger: &'a GpuTuneLedger, key: SiteKey) -> Self {
        Self {
            ledger: Some(ledger),
            key,
            ceiling: None,
        }
    }

    /// Caps how long a single prebuild batch may spend before skipping remaining candidates.
    pub fn with_ceiling(mut self, ceiling: Duration) -> Self {
        self.ceiling = Some(ceiling);
        self
    }

    /// Prebuilds every candidate pipeline in `indices` without queueing any dispatch.
    pub fn prebuild_candidates<S: GpuVariantSite>(
        &self,
        site: &S,
        allowed: &[S::Candidate],
        indices: &[usize],
    ) -> Result<Precompiled, anyhow::Error> {
        self.run_batch(allowed, indices, |candidate| site.prebuild(candidate))
    }

    /// Prebuilds every candidate in `indices` and runs one untimed warmup launch of each.
    pub fn prebuild_batch<S: GpuVariantSite>(
        &self,
        site: &S,
        allowed: &[S::Candidate],
        indices: &[usize],
        outputs: &S::Outputs,
    ) -> Result<Precompiled, anyhow::Error> {
        self.run_batch(allowed, indices, |candidate| {
            site.prebuild(candidate)?;
            site.launch(candidate, outputs)?;
            site.client().sync()
        })
    }

    fn run_batch<C: SiteCandidate>(
        &self,
        allowed: &[C],
        indices: &[usize],
        mut build_one: impl FnMut(C) -> Result<(), GpuError>,
    ) -> Result<Precompiled, anyhow::Error> {
        let started = Instant::now();
        let mut precompiled = Precompiled::default();

        for &index in indices {
            let candidate = allowed[index];

            if index != BASELINE_INDEX
                && let Some(reason) = self.prior_failure(candidate.name())
            {
                precompiled.dropped.push((index, reason));
                continue;
            }

            if index != BASELINE_INDEX && self.ceiling_exhausted(started.elapsed()) {
                precompiled.skipped.push(index);
                continue;
            }

            let built = build_one(candidate);
            match built {
                Ok(()) => precompiled.kept.push(index),
                Err(error) if index == BASELINE_INDEX => {
                    anyhow::bail!("the baseline did not prebuild, {error}");
                },
                Err(error) => {
                    let reason = error.to_string();
                    if is_candidate_build_failure(&error) {
                        self.record_failure(candidate.name(), reason.clone());
                    }

                    tracing::warn!(
                        site = C::SITE,
                        key = %self.key,
                        candidate = candidate.name(),
                        %reason,
                        "dropping a candidate that did not prebuild"
                    );
                    precompiled.dropped.push((index, reason));
                },
            }
        }

        let spent = started.elapsed();
        precompiled.spent = spent;

        if let Some(ledger) = self.ledger {
            ledger.add_prebuild(&self.key, spent);
        }

        Ok(precompiled)
    }

    fn prior_failure(&self, candidate: &str) -> Option<String> {
        let ledger = self.ledger?;
        ledger.candidate_failure(&self.key, candidate)
    }

    fn record_failure(&self, candidate: &str, reason: String) {
        if let Some(ledger) = self.ledger {
            ledger.record_candidate_failure(&self.key, candidate, reason);
        }
    }

    fn ceiling_exhausted(&self, elapsed: Duration) -> bool {
        if let Some(ceiling) = self.ceiling
            && elapsed >= ceiling
        {
            return true;
        }

        if let Some(ledger) = self.ledger {
            let remaining = ledger.prebuild_left();
            return elapsed >= remaining;
        }

        false
    }
}

/// Whether `error` is a per-candidate pipeline build failure that tuning skips without aborting.
pub(crate) fn is_candidate_build_failure(error: &GpuError) -> bool {
    matches!(
        error,
        GpuError::MissingFeature { .. }
            | GpuError::SpecMismatch { .. }
            | GpuError::Shader { .. }
            | GpuError::Backend(_)
            | GpuError::PushTooLarge { .. }
            | GpuError::MissingVariant { .. }
    )
}

#[derive(Default)]
struct BatchCounts {
    asked: BTreeSet<usize>,
    skipped: BTreeSet<usize>,
}

impl BatchCounts {
    fn progress(&self) -> CompileProgress {
        CompileProgress {
            left: self.skipped.len(),
            total: self.asked.len(),
        }
    }
}

/// Tunes `site` in place for `key`, prebuilding batches through [GpuPrecompile] and recording
/// candidate build failures in `ledger`.
pub(crate) fn tune_gpu_site_with_ledger<S: GpuVariantSite>(
    site: &S,
    key: &SiteKey,
    allowed: &[S::Candidate],
    deadline: Instant,
    ledger: &GpuTuneLedger,
    priority: &PriorityTable,
    mode: SearchMode,
) -> Result<SiteRanking, anyhow::Error> {
    let key_identity = key.to_string();

    if allowed.len() == 1 {
        let ranking = untimed_baseline(allowed[BASELINE_INDEX], key_identity);
        return Ok(ranking);
    }

    let client = site.client();
    if !client.has_timestamps() {
        anyhow::bail!("the device lacks GPU timestamp queries required for tuning");
    }

    let baseline_outputs = site.scratch_outputs()?;
    let candidate_outputs = site.scratch_outputs()?;

    let baseline = allowed[BASELINE_INDEX];
    site.prebuild(baseline)?;
    site.launch(baseline, &candidate_outputs)?;
    client.sync()?;

    rewarm_gpu(site, &candidate_outputs)?;
    let launches = calibrate_gpu(site, &candidate_outputs)?;

    let mut limits = match mode {
        SearchMode::Families => DecideLimits::default(),
        SearchMode::Exhaustive => DecideLimits::exhaustive(),
    };
    let remaining = deadline.saturating_duration_since(Instant::now());
    limits.site_cap = limits.site_cap.min(remaining);

    let precompiler = GpuPrecompile::for_ledger(ledger, key.clone());
    let tried = RefCell::new(BatchCounts::default());
    let precompile_batch = |indices: &[usize]| {
        let precompiled = precompiler.prebuild_batch(site, allowed, indices, &candidate_outputs)?;

        {
            let mut counts = tried.borrow_mut();
            counts.asked.extend(indices);
            counts.skipped.extend(&precompiled.skipped);
        }

        Ok(precompiled)
    };
    let check =
        |indices: &[usize]| check_gpu_outputs(site, allowed, indices, &baseline_outputs, &candidate_outputs);

    let space = SearchSpace {
        allowed,
        priority,
        mode,
        prescreen: S::PRESCREEN,
    };
    let mut sampler = TimestampSampler::new(site, allowed, &candidate_outputs, launches);
    let outcome = search_candidates(&mut sampler, space, &limits, precompile_batch, check)?;

    let progress = tried.borrow().progress();
    let ranking = ranking_from(allowed, outcome, progress, key_identity);
    Ok(ranking)
}

fn rewarm_gpu<S: GpuVariantSite>(site: &S, outputs: &S::Outputs) -> Result<(), GpuError> {
    let client = site.client();
    let baseline = site.baseline();
    let started = Instant::now();

    while started.elapsed() < REWARM {
        for _ in 0..REWARM_BATCH {
            site.launch(baseline, outputs)?;
        }

        client.sync()?;
    }

    Ok(())
}

fn calibrate_gpu<S: GpuVariantSite>(site: &S, outputs: &S::Outputs) -> Result<u32, GpuError> {
    let client = site.client();
    let baseline = site.baseline();
    let mut singles = Vec::with_capacity(CALIBRATION_SAMPLES);

    for _ in 0..CALIBRATION_SAMPLES {
        let (_, elapsed) = client.profile(|_| site.launch(baseline, outputs))?;
        singles.push(elapsed);
    }

    let single_median = median(&singles);
    let single = single_median.max(Duration::from_nanos(1));
    let needed = SAMPLE_TARGET.as_secs_f64() / single.as_secs_f64();
    let launches = needed.ceil() as u32;
    let clamped = launches.clamp(1, MAX_LAUNCHES_PER_SAMPLE);

    Ok(clamped)
}

fn check_gpu_outputs<S: GpuVariantSite>(
    site: &S,
    allowed: &[S::Candidate],
    indices: &[usize],
    baseline_outputs: &S::Outputs,
    candidate_outputs: &S::Outputs,
) -> Vec<usize> {
    let baseline = allowed[BASELINE_INDEX];
    let baseline_planes = match run_once(site, baseline, baseline_outputs) {
        Ok(planes) => planes,
        Err(error) => {
            tracing::warn!(site = S::Candidate::SITE, %error, "cannot read baseline outputs");
            return Vec::new();
        },
    };

    let mut passed = Vec::with_capacity(indices.len());

    for &index in indices {
        if index == BASELINE_INDEX {
            passed.push(BASELINE_INDEX);
            continue;
        }

        let candidate = allowed[index];
        match run_once(site, candidate, candidate_outputs) {
            Ok(planes) => {
                let fidelity = candidate.fidelity();
                let verdict = judge_planes(&baseline_planes, &planes, fidelity);
                match verdict {
                    CompareResult::Pass => passed.push(index),
                    CompareResult::Fail(reason) => {
                        tracing::warn!(
                            site = S::Candidate::SITE,
                            candidate = candidate.name(),
                            %reason,
                            "dropping a candidate whose output differs from the baseline"
                        );
                    },
                }
            },
            Err(error) => {
                tracing::warn!(
                    site = S::Candidate::SITE,
                    candidate = candidate.name(),
                    %error,
                    "dropping a candidate whose output could not be checked"
                );
            },
        }
    }

    passed
}

fn run_once<S: GpuVariantSite>(
    site: &S,
    candidate: S::Candidate,
    outputs: &S::Outputs,
) -> Result<Vec<Vec<f32>>, GpuError> {
    site.clear_outputs(outputs)?;
    site.launch(candidate, outputs)?;
    site.read_planes(outputs)
}

fn judge_planes(expected: &[Vec<f32>], actual: &[Vec<f32>], fidelity: Fidelity) -> CompareResult {
    let diffs: Vec<PlaneDiff> = expected
        .iter()
        .zip(actual)
        .map(|(expected_plane, actual_plane)| diff_plane(expected_plane, actual_plane))
        .collect();

    fidelity.judge(&diffs)
}

fn untimed_baseline<C: SiteCandidate>(baseline: C, identity: String) -> SiteRanking {
    let record = CandidateRecord {
        name: baseline.name().to_string(),
        fidelity: baseline.fidelity().class(),
        baseline: true,
        median_ns: 0,
        samples: 0,
    };

    SiteRanking {
        candidates: vec![record],
        partial: false,
        progress: CompileProgress::default(),
        identity,
        search: None,
    }
}

fn ranking_from<C: SiteCandidate>(
    allowed: &[C],
    outcome: SearchOutcome,
    progress: CompileProgress,
    identity: String,
) -> SiteRanking {
    let mut candidates: Vec<CandidateRecord> = outcome
        .timing
        .timed
        .iter()
        .map(|stats| {
            let candidate = allowed[stats.index];
            let candidate_median = stats.samples.median();

            CandidateRecord {
                name: candidate.name().to_string(),
                fidelity: candidate.fidelity().class(),
                baseline: stats.index == BASELINE_INDEX,
                median_ns: candidate_median.as_nanos() as u64,
                samples: stats.samples.count() as u32,
            }
        })
        .collect();

    candidates.sort_by_key(|record| record.median_ns);

    SiteRanking {
        candidates,
        partial: progress.left > 0,
        progress,
        identity,
        search: Some(outcome.search),
    }
}
