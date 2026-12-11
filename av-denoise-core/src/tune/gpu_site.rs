use std::time::{Duration, Instant};

use super::consts::{BASELINE_INDEX, MAX_LAUNCHES_PER_SAMPLE, REWARM, SAMPLE_TARGET};
use super::decide::{DecideLimits, median};
use super::device::{DeviceIdentity, DeviceLimits, DeviceProfile};
use super::fidelity::{CompareResult, Fidelity, FidelityClass, PlaneDiff, diff_plane};
use super::gpu_sampler::TimestampSampler;
use super::key::SiteKey;
use super::legality::Legality;
use super::precompile::Precompiled;
use super::priority::PriorityTable;
use super::result::{CandidateRecord, CompileProgress, SiteRanking};
use super::search::{SearchMode, SearchOutcome, SearchSpace, search_candidates};
use super::site::{FitError, LaunchShape, SiteCandidate};
use crate::gpu::{GpuClient, GpuError, KernelEntry};

/// Launches queued between syncs while the baseline re-warms.
const REWARM_BATCH: u32 = 8;

/// Single launches timed to calibrate the batch size, of which the median counts.
const CALIBRATION_SAMPLES: usize = 3;

/// One tunable launch point on [GpuClient](crate::gpu::GpuClient).
pub trait GpuVariantSite {
    type Candidate: SiteCandidate;
    type Outputs;

    /// Whether every candidate takes a few short samples before full timing.
    const PRESCREEN: bool = false;

    fn client(&self) -> &GpuClient;

    fn key(&self) -> SiteKey;

    fn shape(&self, candidate: Self::Candidate) -> LaunchShape;

    /// The bytes of every shared-memory buffer the candidate's kernel allocates.
    fn shared_bytes(&self, candidate: Self::Candidate) -> usize;

    /// The narrowest plane the candidate's kernel works on.
    fn min_plane_size(&self, _candidate: Self::Candidate) -> u32 {
        1
    }

    /// The shader entry `candidate` runs.
    fn entry(&self, candidate: Self::Candidate) -> &'static KernelEntry;

    /// The specialisation values passed to `candidate`'s entry.
    fn spec(&self, candidate: Self::Candidate) -> Vec<u32>;

    fn launch(&self, candidate: Self::Candidate, outputs: &Self::Outputs) -> Result<(), GpuError>;

    /// The pipeline's own output buffers.
    fn real_outputs(&self) -> Self::Outputs;

    /// Freshly allocated outputs shaped like the real ones, zeroed on the GPU.
    fn scratch_outputs(&self) -> Result<Self::Outputs, GpuError>;

    /// Zeroes `outputs` on the GPU.
    fn clear_outputs(&self, outputs: &Self::Outputs) -> Result<(), GpuError>;

    /// Reads `outputs` back to the host as one `f32` plane per compared field.
    fn read_planes(&self, outputs: &Self::Outputs) -> Result<Vec<Vec<f32>>, GpuError>;

    /// Builds `candidate`'s pipeline without queueing a dispatch.
    fn prebuild(&self, candidate: Self::Candidate) -> Result<(), GpuError> {
        let entry = self.entry(candidate);
        let spec = self.spec(candidate);
        self.client().prebuild(entry, &spec)
    }

    /// The candidate that matches the original kernel and launch shape.
    fn baseline(&self) -> Self::Candidate {
        Self::Candidate::baseline()
    }

    /// Whether the candidate's code is allowed by `legality` on `limits`.
    fn legal(&self, _candidate: Self::Candidate, _limits: &DeviceLimits, _legality: &Legality) -> bool {
        true
    }

    /// Whether the candidate is legal under `legality` and its shared memory, thread count, cube shape,
    /// plane width and f16 requirement fit `limits`.
    fn fits(&self, candidate: Self::Candidate, limits: &DeviceLimits, legality: &Legality) -> bool {
        if !self.legal(candidate, limits, legality) {
            return false;
        }

        let shape = self.shape(candidate);
        let shared_bytes = self.shared_bytes(candidate);
        let min_plane = self.min_plane_size(candidate);
        let (max_x, max_y, _) = limits.max_cube_dim;
        let is_baseline = candidate == self.baseline();
        let entry = self.entry(candidate);

        let shared_fits = shared_bytes <= limits.max_shared_bytes;
        let units_fit = shape.units() <= limits.max_units_per_cube;
        let dims_fit = shape.x <= max_x && shape.y <= max_y;
        let plane_fits = is_baseline || limits.plane_size_min >= min_plane;
        let f16_fits = !entry.needs_f16 || limits.supports_f16_search();

        shared_fits && units_fit && dims_fit && plane_fits && f16_fits
    }
}

/// Every candidate of `site` that is legal under `legality` and fits `limits`, the baseline first.
pub fn gpu_legal_candidates<S: GpuVariantSite>(
    site: &S,
    limits: &DeviceLimits,
    legality: &Legality,
) -> Result<Vec<S::Candidate>, FitError> {
    let baseline = site.baseline();
    let baseline_class = baseline.fidelity().class();
    debug_assert_eq!(
        baseline_class,
        FidelityClass::Exact,
        "the {} baseline must be exact",
        S::Candidate::SITE
    );

    if !site.fits(baseline, limits, legality) {
        let shape = site.shape(baseline);
        let shared_bytes = site.shared_bytes(baseline);

        return Err(FitError {
            site: S::Candidate::SITE,
            shared_bytes,
            units: shape.units(),
        });
    }

    let others = S::Candidate::ALL
        .iter()
        .copied()
        .filter(|&candidate| candidate != baseline && site.fits(candidate, limits, legality));
    let mut fitted = vec![baseline];
    fitted.extend(others);

    Ok(fitted)
}

/// Compares `baseline` and `candidate` outputs plane by plane under `fidelity`.
pub fn compare_gpu_outputs<S: GpuVariantSite>(
    site: &S,
    baseline: &S::Outputs,
    candidate: &S::Outputs,
    fidelity: Fidelity,
) -> Result<CompareResult, GpuError> {
    let expected = site.read_planes(baseline)?;
    let actual = site.read_planes(candidate)?;
    let verdict = judge_planes(&expected, &actual, fidelity);

    Ok(verdict)
}

/// Tunes `site` on its [GpuClient](crate::gpu::GpuClient) and ranks every passing candidate.
pub fn tune_gpu_site<S: GpuVariantSite>(
    site: &S,
    priority: &PriorityTable,
    mode: SearchMode,
    limits: &DecideLimits,
) -> Result<SiteRanking, anyhow::Error> {
    let client = site.client();
    let device_identity = DeviceIdentity::from_gpu_client(client);
    let device_limits = DeviceLimits::from_gpu_client(client);
    let profile = DeviceProfile {
        identity: device_identity,
        limits: device_limits,
    };
    let legality = Legality::for_device(&profile);
    let allowed = gpu_legal_candidates(site, &profile.limits, &legality)?;
    let key_identity = site.key().to_string();

    if allowed.len() == 1 {
        let ranking = untimed_baseline(allowed[BASELINE_INDEX], key_identity);
        return Ok(ranking);
    }

    let baseline_outputs = site.scratch_outputs()?;
    let candidate_outputs = site.scratch_outputs()?;

    let baseline = allowed[BASELINE_INDEX];
    site.prebuild(baseline)?;
    site.launch(baseline, &candidate_outputs)?;
    client.sync()?;

    rewarm_gpu(site, &candidate_outputs)?;
    let launches = calibrate_gpu(site, &candidate_outputs)?;

    let precompile_batch = |indices: &[usize]| prebuild_batch(site, &allowed, indices, &candidate_outputs);
    let check =
        |indices: &[usize]| check_gpu_outputs(site, &allowed, indices, &baseline_outputs, &candidate_outputs);

    let space = SearchSpace {
        allowed: &allowed,
        priority,
        mode,
        prescreen: S::PRESCREEN,
    };
    let mut sampler = TimestampSampler::new(site, &allowed, &candidate_outputs, launches);
    let outcome = search_candidates(&mut sampler, space, limits, precompile_batch, check)?;

    let ranking = ranking_from(&allowed, outcome, key_identity);
    Ok(ranking)
}

/// Builds every candidate in `indices` and runs one untimed launch of each.
fn prebuild_batch<S: GpuVariantSite>(
    site: &S,
    allowed: &[S::Candidate],
    indices: &[usize],
    outputs: &S::Outputs,
) -> Result<Precompiled, anyhow::Error> {
    let started = Instant::now();
    let mut precompiled = Precompiled::default();

    for &index in indices {
        let candidate = allowed[index];
        let built = prebuild_one(site, candidate, outputs);

        match built {
            Ok(()) => precompiled.kept.push(index),
            Err(error) if index == BASELINE_INDEX => {
                anyhow::bail!("the baseline did not compile, {error}");
            },
            Err(error) => {
                let reason = error.to_string();
                tracing::warn!(
                    site = S::Candidate::SITE,
                    candidate = candidate.name(),
                    %reason,
                    "dropping a candidate that did not compile"
                );
                precompiled.dropped.push((index, reason));
            },
        }
    }

    precompiled.spent = started.elapsed();
    Ok(precompiled)
}

fn prebuild_one<S: GpuVariantSite>(
    site: &S,
    candidate: S::Candidate,
    outputs: &S::Outputs,
) -> Result<(), GpuError> {
    site.prebuild(candidate)?;
    site.launch(candidate, outputs)?;
    site.client().sync()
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
    let baseline_ready = run_once(site, baseline, baseline_outputs);
    let baseline_planes = match baseline_ready {
        Ok(planes) => planes,
        Err(error) => {
            tracing::warn!(
                site = S::Candidate::SITE,
                %error,
                "cannot read baseline outputs for fidelity check"
            );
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
        let checked = run_once(site, candidate, candidate_outputs);

        match checked {
            Ok(candidate_planes) => {
                let fidelity = candidate.fidelity();
                let verdict = judge_planes(&baseline_planes, &candidate_planes, fidelity);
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

fn ranking_from<C: SiteCandidate>(allowed: &[C], outcome: SearchOutcome, identity: String) -> SiteRanking {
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
        partial: false,
        progress: CompileProgress::default(),
        identity,
        search: Some(outcome.search),
    }
}
