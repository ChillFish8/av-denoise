use std::time::Duration;

use av_gpu_client::tune::{
    DeviceProfile,
    Legality,
    PROFILE_BLOCK_FRAMES,
    PROFILE_MIN_BLOCKS,
    PipelineProfile,
    PriorityTable,
    ProfileRecord,
    SearchMode,
    SiteKey,
    TuneProgressEvent,
    WARM_WINDOW,
    median,
    profile_wins,
};

use super::pass::{
    FrameCycle,
    PASSES_PER_KEY,
    PassInputs,
    census_frame_time,
    check_census,
    known_keys,
    pending_keys,
    significant_keys,
    take_census,
    timed_frame,
    tune_keys,
};
use crate::engine::EngineSpec;
use crate::error::Error;
use crate::gpu::GpuError;
use crate::tune::engine_set::EngineSet;
use crate::tune::setup::device_priority;

/// Where the profile comparison ended.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ProfilePhase {
    /// Only the baseline profile exists for this configuration on this device.
    NotApplicable,
    /// Compared, with the keys worth at least 2% of each alternative's census device time.
    Compared {
        records: Vec<ProfileRecord>,
        significant: Vec<SiteKey>,
    },
    /// The comparison could not run or finish, so a later run tries again.
    Unfinished,
}

/// Block times of one alternative against the baseline, and whether every significant key was ranked.
pub(crate) struct ProfileComparison {
    pub(crate) baseline_times: Vec<Duration>,
    pub(crate) alternative_times: Vec<Duration>,
    /// Keys worth at least 2% of the alternative's census device time.
    pub(crate) significant: Vec<SiteKey>,
    /// Whether the alternative's census timed a launch and every key worth at least 2% of its
    /// device time is settled.
    pub(crate) finished: bool,
}

/// How comparing one alternative profile with the baseline went.
pub(crate) enum ProfileTrial {
    /// Both were timed.
    Timed(ProfileComparison),
    /// The alternative cannot be built.
    Unbuilt,
    /// The comparison failed part way.
    Failed,
}

/// The fastest alternative profile compared so far.
pub(crate) struct BestAlternative {
    pub(crate) profile: PipelineProfile,
    pub(crate) median: Duration,
}

/// What timing the alternative profiles produced.
pub(crate) struct ProfileRun {
    pub(crate) phase: ProfilePhase,
    /// The fastest alternative, when it beats the baseline by the profile margin.
    pub(crate) winner: Option<BestAlternative>,
}

/// Operations used to compare alternative pipeline profiles against a baseline engine set.
pub(crate) trait ProfileRunner {
    type Set;

    fn sync(&mut self) -> Result<(), Error>;

    fn build_alternative(&mut self, profile: PipelineProfile) -> Result<Self::Set, Error>;

    fn compare_concurrent(&mut self, alternative: &mut Self::Set)
    -> Result<ProfileComparison, anyhow::Error>;

    fn time_baseline(&mut self) -> Result<Vec<Duration>, anyhow::Error>;

    fn release_baseline(&mut self) -> Result<(), Error>;

    fn time_alternative(&mut self, alternative: &mut Self::Set) -> Result<ProfileComparison, anyhow::Error>;

    fn rebuild_active(&mut self, profile: Option<PipelineProfile>) -> Result<(), Error>;

    fn on_profile_start(&mut self, _profile: PipelineProfile, _index: usize, _total: usize) {}

    fn flush_logs(&mut self) {}
}

/// Whether `error` was caused by a GPU out-of-memory allocation failure.
pub(crate) fn is_out_of_memory_error(error: &Error) -> bool {
    match error {
        Error::Gpu(inner) => is_out_of_memory_anyhow(inner),
        _ => false,
    }
}

fn is_out_of_memory_anyhow(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        let is_gpu_oom = matches!(
            cause.downcast_ref::<GpuError>(),
            Some(GpuError::OutOfMemory { .. })
        );
        let is_wrapped_oom = cause.downcast_ref::<Error>().is_some_and(is_out_of_memory_error);

        is_gpu_oom || is_wrapped_oom
    })
}

/// The profiles worth comparing with the baseline for this group on `device`, in the order
/// `table` gives them.
///
/// Every profile here differs from the baseline on this device. A group without nl4d has none.
pub(crate) fn alternative_profiles_for(
    is_nl4d: bool,
    device: &DeviceProfile,
    table: &PriorityTable,
) -> Vec<PipelineProfile> {
    if !is_nl4d {
        return Vec::new();
    }

    table
        .profiles
        .iter()
        .copied()
        .filter(|profile| differs_from_baseline(*profile, device))
        .collect()
}

/// Whether nl4d running `profile` on `device` builds a different pipeline from the baseline.
fn differs_from_baseline(profile: PipelineProfile, device: &DeviceProfile) -> bool {
    match profile {
        PipelineProfile::Baseline => false,
        PipelineProfile::F32Search => f32_profile_applies(true, device),
        PipelineProfile::SplitSearch => true,
    }
}

/// The alternative profiles for `set`, which has some when any of its engines is nl4d.
fn alternative_profiles(set: &EngineSet) -> Vec<PipelineProfile> {
    let is_nl4d = set.specs().iter().any(EngineSpec::is_nl4d);
    let device = set.device();
    let table = device_priority(device);

    alternative_profiles_for(is_nl4d, device, table)
}

/// Whether `F32Search` differs from the baseline, which needs nl4d and a legal f16 search.
pub(crate) fn f32_profile_applies(is_nl4d: bool, device: &DeviceProfile) -> bool {
    let legality = Legality::for_device(device);
    let runs_f16 = device.limits.supports_f16_search() && legality.f16_search;

    is_nl4d && runs_f16
}

struct EngineSetRunner<'a, 'b> {
    set: &'a mut EngineSet,
    inputs: &'a PassInputs<'b>,
}

impl ProfileRunner for EngineSetRunner<'_, '_> {
    type Set = EngineSet;

    fn sync(&mut self) -> Result<(), Error> {
        self.set.sync()
    }

    fn build_alternative(&mut self, profile: PipelineProfile) -> Result<Self::Set, Error> {
        self.set.alternative(self.inputs.config, profile)
    }

    fn compare_concurrent(
        &mut self,
        alternative: &mut Self::Set,
    ) -> Result<ProfileComparison, anyhow::Error> {
        compare_with(self.set, alternative, self.inputs)
    }

    fn time_baseline(&mut self) -> Result<Vec<Duration>, anyhow::Error> {
        time_baseline_only(self.set, self.inputs)
    }

    fn release_baseline(&mut self) -> Result<(), Error> {
        self.set.release_engines()
    }

    fn time_alternative(&mut self, alternative: &mut Self::Set) -> Result<ProfileComparison, anyhow::Error> {
        time_alternative_only(alternative, self.inputs)
    }

    fn rebuild_active(&mut self, profile: Option<PipelineProfile>) -> Result<(), Error> {
        let rebuilt = self.set.build_profile(self.inputs.config, profile)?;
        *self.set = rebuilt;
        Ok(())
    }

    fn on_profile_start(&mut self, profile: PipelineProfile, index: usize, total: usize) {
        let name = profile.name().to_string();
        let line = format!("comparing pipeline profile {name} ({}/{total})", index + 1);
        self.inputs.ledger.record_log(line);

        let event = TuneProgressEvent::ProfileStart {
            profile: name,
            index,
            total,
        };
        self.inputs.ledger.notify_progress(event);
    }

    fn flush_logs(&mut self) {
        self.inputs.ledger.flush_logs_at_info();
    }
}

/// Compares the applicable profiles with the baseline on whole frames, in the device table's order.
///
/// Each alternative is dropped right after timing. When an alternative does not fit alongside the
/// baseline, the comparison switches to sequential one-set-at-a-time timing and rebuilds the
/// winning profile or the baseline at the end.
pub(super) fn compare_profiles(
    set: &mut EngineSet,
    inputs: &PassInputs<'_>,
    mode: SearchMode,
) -> Result<ProfilePhase, Error> {
    let alternatives = alternative_profiles(set);
    if alternatives.is_empty() || inputs.ledger.deterministic() {
        return Ok(ProfilePhase::NotApplicable);
    }

    let mut runner = EngineSetRunner { set, inputs };

    execute_profile_comparison(&mut runner, &alternatives, mode)
}

/// Runs profile comparisons through `runner`, falling back to sequential mode on out-of-memory.
pub(crate) fn execute_profile_comparison<R: ProfileRunner>(
    runner: &mut R,
    alternatives: &[PipelineProfile],
    mode: SearchMode,
) -> Result<ProfilePhase, Error> {
    let mut sequential = false;
    let mut baseline_released = false;
    let mut sequential_baseline: Option<Vec<Duration>> = None;

    let total = alternatives.len();
    let mut index = 0usize;

    let run = time_profiles(alternatives, mode, |profile| {
        runner.on_profile_start(profile, index, total);
        index += 1;

        if let Err(error) = runner.sync() {
            runner.flush_logs();
            tracing::warn!(%error, profile = profile.name(), "cannot sync before building profile");
        }

        if !sequential {
            let outcome = try_concurrent_profile(runner, profile);
            match outcome {
                ConcurrentOutcome::Done(trial) => return trial,
                ConcurrentOutcome::OutOfMemory => {
                    tracing::info!(
                        profile = profile.name(),
                        "alternative profile does not fit alongside baseline, switching to sequential comparison"
                    );
                    sequential = true;

                    let baseline_times = match runner.time_baseline() {
                        Ok(times) => times,
                        Err(error) => {
                            runner.flush_logs();
                            tracing::warn!(%error, "timing baseline before sequential fallback failed");
                            return ProfileTrial::Failed;
                        },
                    };

                    if let Err(error) = runner.release_baseline() {
                        runner.flush_logs();
                        tracing::warn!(%error, "releasing baseline before sequential fallback failed");
                        return ProfileTrial::Failed;
                    }

                    baseline_released = true;
                    sequential_baseline = Some(baseline_times);
                },
            }
        }

        try_sequential_profile(runner, profile, &mut sequential_baseline)
    });

    if let Some(winner) = run.winner {
        tracing::info!(
            profile = winner.profile.name(),
            "a pipeline profile is faster on this device"
        );
        install_profile(runner, baseline_released, Some(winner.profile))?;
    } else if baseline_released {
        install_profile(runner, true, None)?;
    }

    Ok(run.phase)
}

enum ConcurrentOutcome {
    Done(ProfileTrial),
    OutOfMemory,
}

fn try_concurrent_profile<R: ProfileRunner>(runner: &mut R, profile: PipelineProfile) -> ConcurrentOutcome {
    let created = runner.build_alternative(profile);
    let mut alternative = match created {
        Ok(alternative) => alternative,
        Err(error) if is_out_of_memory_error(&error) => return ConcurrentOutcome::OutOfMemory,
        Err(error) => {
            runner.flush_logs();
            tracing::warn!(%error, profile = profile.name(), "cannot build a profile to compare");
            return ConcurrentOutcome::Done(ProfileTrial::Unbuilt);
        },
    };

    let compared = runner.compare_concurrent(&mut alternative);
    drop(alternative);
    let _ = runner.sync();

    match compared {
        Ok(comparison) => ConcurrentOutcome::Done(ProfileTrial::Timed(comparison)),
        Err(error) if is_out_of_memory_anyhow(&error) => ConcurrentOutcome::OutOfMemory,
        Err(error) => {
            runner.flush_logs();
            tracing::warn!(%error, profile = profile.name(), "the profile comparison failed");
            ConcurrentOutcome::Done(ProfileTrial::Failed)
        },
    }
}

fn try_sequential_profile<R: ProfileRunner>(
    runner: &mut R,
    profile: PipelineProfile,
    sequential_baseline: &mut Option<Vec<Duration>>,
) -> ProfileTrial {
    let created = runner.build_alternative(profile);
    let mut alternative = match created {
        Ok(alternative) => alternative,
        Err(error) => {
            runner.flush_logs();
            tracing::warn!(%error, profile = profile.name(), "cannot build a profile to compare");
            return ProfileTrial::Unbuilt;
        },
    };

    let timed = runner.time_alternative(&mut alternative);
    drop(alternative);
    let _ = runner.sync();

    match timed {
        Ok(mut comparison) => {
            comparison.baseline_times = sequential_baseline.take().unwrap_or_default();
            ProfileTrial::Timed(comparison)
        },
        Err(error) => {
            runner.flush_logs();
            tracing::warn!(%error, profile = profile.name(), "the profile comparison failed");
            ProfileTrial::Failed
        },
    }
}

fn install_profile<R: ProfileRunner>(
    runner: &mut R,
    baseline_released: bool,
    profile: Option<PipelineProfile>,
) -> Result<(), Error> {
    let _ = runner.sync();

    if !baseline_released {
        let rebuilt = runner.rebuild_active(profile);
        match rebuilt {
            Ok(()) => return Ok(()),
            Err(error) if is_out_of_memory_error(&error) => {
                tracing::info!(
                    "rebuilding winning profile alongside baseline hit out-of-memory, releasing baseline first"
                );
                runner.release_baseline()?;
            },
            Err(error) => {
                runner.flush_logs();
                tracing::warn!(%error, "cannot rebuild the winning profile, keeping baseline");
                return Ok(());
            },
        }
    }

    let rebuilt = runner.rebuild_active(profile);
    match rebuilt {
        Ok(()) => Ok(()),
        Err(error) if profile.is_some() => {
            runner.flush_logs();
            tracing::warn!(%error, "cannot rebuild the winning profile, restoring baseline");
            let _ = runner.sync();
            runner.rebuild_active(None)
        },
        Err(error) => Err(error),
    }
}

/// Times `alternatives` in order through `trial`, and picks the winner.
///
/// [SearchMode::Families] stops at the first profile that does not beat the best so far, the
/// baseline included, by the profile margin. The profiles after it stay untimed and are left out
/// of the records. [SearchMode::Exhaustive] times every profile.
pub(crate) fn time_profiles(
    alternatives: &[PipelineProfile],
    mode: SearchMode,
    mut trial: impl FnMut(PipelineProfile) -> ProfileTrial,
) -> ProfileRun {
    let mut baseline_times = Vec::new();
    let mut records = Vec::new();
    let mut significant = Vec::new();
    let mut finished = true;
    let mut best: Option<BestAlternative> = None;

    for (position, &profile) in alternatives.iter().enumerate() {
        let tried = trial(profile);
        let comparison = match tried {
            ProfileTrial::Timed(comparison) => comparison,
            ProfileTrial::Unbuilt => continue,
            ProfileTrial::Failed => {
                finished = false;
                continue;
            },
        };

        finished = finished && comparison.finished;
        significant.extend(comparison.significant);
        baseline_times.extend(comparison.baseline_times);

        let alternative_median = median(&comparison.alternative_times);
        records.push(ProfileRecord {
            profile,
            median_frame_ns: alternative_median.as_nanos() as u64,
            blocks: PROFILE_MIN_BLOCKS as u32,
        });

        let baseline_median = median(&baseline_times);
        let best_median = best
            .as_ref()
            .map_or(baseline_median, |best| best.median.min(baseline_median));
        let wins = profile_wins(best_median, alternative_median);

        let beats_best = best.as_ref().is_none_or(|best| alternative_median < best.median);
        if beats_best {
            best = Some(BestAlternative {
                profile,
                median: alternative_median,
            });
        }

        if mode == SearchMode::Families && !wins {
            let untimed: Vec<&str> = alternatives[position + 1..]
                .iter()
                .map(|profile| profile.name())
                .collect();
            if !untimed.is_empty() {
                tracing::info!(
                    profile = profile.name(),
                    ?untimed,
                    "this profile does not beat the best so far, so the rest stay untimed"
                );
            }

            break;
        }
    }

    if records.is_empty() {
        let phase = if finished {
            ProfilePhase::NotApplicable
        } else {
            ProfilePhase::Unfinished
        };

        return ProfileRun { phase, winner: None };
    }

    let baseline_median = median(&baseline_times);
    let baseline_blocks = (baseline_times.len() / PROFILE_BLOCK_FRAMES) as u32;
    let baseline_record = ProfileRecord {
        profile: PipelineProfile::Baseline,
        median_frame_ns: baseline_median.as_nanos() as u64,
        blocks: baseline_blocks,
    };
    records.insert(0, baseline_record);

    let winner = best.filter(|best| profile_wins(baseline_median, best.median));

    significant.sort();
    significant.dedup();

    let phase = if finished {
        ProfilePhase::Compared { records, significant }
    } else {
        ProfilePhase::Unfinished
    };

    ProfileRun { phase, winner }
}

/// Warms up `alternative`, takes its census, and tunes any launch sites it reaches that are not
/// yet settled.
fn prepare_alternative(
    alternative: &mut EngineSet,
    alternative_cycle: &mut FrameCycle<'_>,
    inputs: &PassInputs<'_>,
) -> Result<(Vec<SiteKey>, bool), anyhow::Error> {
    let fill_limit = inputs.frames.len() * PASSES_PER_KEY + WARM_WINDOW;
    let mut produced = 0;

    for _ in 0..fill_limit {
        let timed = timed_frame(alternative, alternative_cycle)?;
        if timed.is_some() {
            produced += 1;
        }

        if produced >= WARM_WINDOW {
            break;
        }
    }

    let census = take_census(alternative, inputs.ledger, alternative_cycle)?;
    let census_measured = check_census(&census);
    let census_time = census_frame_time(&census);
    let significant = significant_keys(&census, census_time);
    let known = known_keys(inputs);
    let order = pending_keys(&census, &known);
    if !order.is_empty() {
        let total_candidates = order.iter().map(|value| value.candidates).sum();
        let tune_start = TuneProgressEvent::TuneStart {
            total_candidates,
            total_sites: order.len(),
        };
        inputs.ledger.notify_progress(tune_start);
    }

    let tuned = tune_keys(alternative, inputs.ledger, alternative_cycle, &order);

    if let Some(error) = tuned.frame_error {
        return Err(error);
    }

    Ok((significant, census_measured))
}

fn is_profile_finished(inputs: &PassInputs<'_>, significant: &[SiteKey], census_measured: bool) -> bool {
    let mut settled = inputs.stored.clone();
    let ranked = inputs.ledger.result();
    settled.merge(ranked);
    let keys_settled = significant.iter().all(|key| settled.is_settled(key));

    census_measured && keys_settled
}

/// Tunes the keys only `alternative` reaches, then times both sets in interleaved blocks.
fn compare_with(
    baseline: &mut EngineSet,
    alternative: &mut EngineSet,
    inputs: &PassInputs<'_>,
) -> Result<ProfileComparison, anyhow::Error> {
    let mut baseline_cycle = FrameCycle::new(inputs.frames);
    let mut alternative_cycle = FrameCycle::new(inputs.frames);
    let (significant, census_measured) = prepare_alternative(alternative, &mut alternative_cycle, inputs)?;

    let mut baseline_times = Vec::new();
    let mut alternative_times = Vec::new();

    for _ in 0..PROFILE_MIN_BLOCKS {
        time_block(baseline, &mut baseline_cycle, &mut baseline_times)?;
        time_block(alternative, &mut alternative_cycle, &mut alternative_times)?;
    }

    let finished = is_profile_finished(inputs, &significant, census_measured);

    Ok(ProfileComparison {
        baseline_times,
        alternative_times,
        significant,
        finished,
    })
}

/// Times the baseline set alone before releasing it for sequential profile comparison.
fn time_baseline_only(
    baseline: &mut EngineSet,
    inputs: &PassInputs<'_>,
) -> Result<Vec<Duration>, anyhow::Error> {
    let mut baseline_cycle = FrameCycle::new(inputs.frames);
    let mut baseline_times = Vec::new();

    for _ in 0..PROFILE_MIN_BLOCKS {
        time_block(baseline, &mut baseline_cycle, &mut baseline_times)?;
    }

    Ok(baseline_times)
}

/// Tunes the keys only `alternative` reaches, then times `alternative` alone.
fn time_alternative_only(
    alternative: &mut EngineSet,
    inputs: &PassInputs<'_>,
) -> Result<ProfileComparison, anyhow::Error> {
    let mut alternative_cycle = FrameCycle::new(inputs.frames);
    let (significant, census_measured) = prepare_alternative(alternative, &mut alternative_cycle, inputs)?;

    let mut alternative_times = Vec::new();

    for _ in 0..PROFILE_MIN_BLOCKS {
        time_block(alternative, &mut alternative_cycle, &mut alternative_times)?;
    }

    let finished = is_profile_finished(inputs, &significant, census_measured);

    Ok(ProfileComparison {
        baseline_times: Vec::new(),
        alternative_times,
        significant,
        finished,
    })
}

/// Times one block of whole frames on the wall clock.
///
/// Each frame waits for the device before the next is pushed, so every time covers the frame's GPU
/// work.
fn time_block(
    set: &mut EngineSet,
    cycle: &mut FrameCycle<'_>,
    times: &mut Vec<Duration>,
) -> Result<(), anyhow::Error> {
    let mut timed_frames = 0;

    while timed_frames < PROFILE_BLOCK_FRAMES {
        let timed = timed_frame(set, cycle)?;
        if let Some(frame_time) = timed {
            times.push(frame_time);
            timed_frames += 1;
        }
    }

    Ok(())
}
