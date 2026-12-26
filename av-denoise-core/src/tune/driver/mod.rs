mod keep;
pub(super) mod pass;
pub(super) mod profiles;

use std::fmt;
use std::time::{Duration, Instant};

use av_gpu_client::tune::{
    DeviceIdentity,
    PipelineProfile,
    PriorityTable,
    SearchMode,
    TuneLedger,
    TuneLock,
    TuneLockOutcome,
    TunePhase,
    TuneProgressCallback,
    TuneProgressEvent,
    TuningConfig,
    TuningMode,
    reload_with_catalog,
    resolve_with_catalog,
};

use self::keep::{keep_result, summarise};
use self::pass::{PassInputs, PassSummary, run_pass};
use super::engine_set::EngineSet;
use super::frame::{TuningFrame, check_frames};
use super::profile_key::spec_profile_keys;
use super::setup::{KernelSetup, device_priority};
use super::sites::{candidate_known, site_catalog};
use crate::engine::EngineSpec;
use crate::gpu::GpuClient;

/// What a tuning pass asks for.
#[derive(Clone, Default)]
pub struct TuneRequest {
    /// Tunes every key again, including those the store already holds.
    pub force: bool,
    /// How widely each key is searched.
    ///
    /// [SearchMode::Exhaustive] times every candidate and every profile. Its report then sums up
    /// how the families search compares.
    pub mode: SearchMode,
    /// Optional callback notified as tuning progresses.
    pub progress: Option<TuneProgressCallback>,
}

impl fmt::Debug for TuneRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TuneRequest")
            .field("force", &self.force)
            .field("mode", &self.mode)
            .field("progress", &self.progress.is_some())
            .finish()
    }
}

fn notify_finished(progress: &Option<TuneProgressCallback>) {
    if let Some(callback) = progress {
        callback(TuneProgressEvent::Finished);
    }
}

struct ProgressGuard<'a> {
    ledger: &'a TuneLedger,
}

impl<'a> ProgressGuard<'a> {
    fn install(ledger: &'a TuneLedger, progress: Option<TuneProgressCallback>) -> Self {
        ledger.set_progress(progress);
        Self { ledger }
    }
}

impl Drop for ProgressGuard<'_> {
    fn drop(&mut self) {
        self.ledger.notify_progress(TuneProgressEvent::Finished);
        self.ledger.set_progress(None);
    }
}

/// How a tuning pass ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuneOutcome {
    /// Tuning ran and its result was kept.
    Tuned,
    /// The store already held a complete result for every engine.
    AlreadyTuned,
    /// Nothing was tuned, for the reason given. Stored results are used.
    Skipped(String),
}

/// What a tuning pass did.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneReport {
    pub outcome: TuneOutcome,
    /// Site keys fully ranked in this pass, by the main pass and the alternative profile passes together.
    pub tuned_keys: usize,
    /// Site keys this pass ranked partially, which a later run tunes again.
    pub partial_keys: usize,
    /// The time spent compiling candidates.
    pub compile: Duration,
    /// The whole call's wall time, any wait for the tune lock included.
    pub elapsed: Duration,
    /// Whether the result reached the store on disk.
    pub saved: bool,
    /// How the families search and the device table compare with the timings, after an exhaustive
    /// pass.
    pub summary: Option<String>,
}

impl TuneReport {
    fn finished(outcome: TuneOutcome, started: Instant) -> Self {
        Self {
            outcome,
            tuned_keys: 0,
            partial_keys: 0,
            compile: Duration::ZERO,
            elapsed: started.elapsed(),
            saved: false,
            summary: None,
        }
    }

    /// A report for a pass that tuned nothing, for `reason`, with no time elapsed.
    pub fn skipped(reason: impl Into<String>) -> Self {
        let reason = reason.into();
        tracing::info!(
            %reason,
            "kernel tuning skipped, launch sites without stored results run their baseline"
        );

        let outcome = TuneOutcome::Skipped(reason);
        Self {
            outcome,
            tuned_keys: 0,
            partial_keys: 0,
            compile: Duration::ZERO,
            elapsed: Duration::ZERO,
            saved: false,
            summary: None,
        }
    }

    /// [Self::skipped], timed from `started`.
    fn skipped_since(reason: impl Into<String>, started: Instant) -> Self {
        let mut report = Self::skipped(reason);
        report.elapsed = started.elapsed();
        report
    }
}

/// Tunes the engines `specs` describe on `frames`, and stores the result.
///
/// The pass builds its own engines and drops them afterwards. [TuningMode::Off] tunes nothing, and
/// any other mode tunes. A frame that does not match `specs` skips the pass, with the mismatch as the
/// reason. Each pass of an engine is tuned at its own plane size, and keeps its own stored profile.
pub fn tune_frames(
    client: &GpuClient,
    specs: &[EngineSpec],
    frames: &[TuningFrame],
    config: &TuningConfig,
    request: &TuneRequest,
) -> TuneReport {
    let started = Instant::now();

    if config.mode == TuningMode::Off {
        notify_finished(&request.progress);
        return TuneReport::skipped_since("tuning is off", started);
    }

    let checked = check_frames(specs, frames);
    if let Err(error) = checked {
        notify_finished(&request.progress);
        let reason = error.to_string();
        return TuneReport::skipped_since(reason, started);
    }

    let ledger = TuneLedger::new(config.deterministic);
    let setup = KernelSetup {
        ledger: Some(ledger),
        profile_override: Some(PipelineProfile::Baseline),
    };
    let built = EngineSet::build(client, specs, config, &setup);
    let mut set = match built {
        Ok(set) => set,
        Err(error) => {
            notify_finished(&request.progress);
            let reason = format!("{error:#}");
            return TuneReport::skipped_since(reason, started);
        },
    };

    tune_set(&mut set, frames, config, request)
}

/// Whether the store already holds a complete result for every engine `specs` describe.
///
/// Answers `true` when there is nothing to tune, because tuning is not [TuningMode::Auto].
pub fn is_tuned(client: &GpuClient, specs: &[EngineSpec], config: &TuningConfig) -> bool {
    if config.mode != TuningMode::Auto {
        return true;
    }

    let identity = DeviceIdentity::from_gpu_client(client);

    is_tuned_on(&identity, specs, config)
}

/// Whether the store holds a complete result on the device `identity` names for every engine of
/// `specs`.
///
/// Answers `true` when tuning is not [TuningMode::Auto].
pub(crate) fn is_tuned_on(identity: &DeviceIdentity, specs: &[EngineSpec], config: &TuningConfig) -> bool {
    if config.mode != TuningMode::Auto {
        return true;
    }

    let profile_keys = spec_profile_keys(specs);
    let catalog = site_catalog();
    let stored = resolve_with_catalog(config.store.as_deref(), identity, candidate_known, catalog);

    stored.is_complete(&profile_keys)
}

/// Tunes `set` in place on `frames`, then saves and remembers the result.
///
/// The streams are reset and the grain measured on `frames` is dropped afterwards, so the set is
/// ready for a fresh stream.
pub(crate) fn tune_set(
    set: &mut EngineSet,
    frames: &[TuningFrame],
    config: &TuningConfig,
    request: &TuneRequest,
) -> TuneReport {
    let started = Instant::now();

    let Some(ledger) = set.ledger().cloned() else {
        notify_finished(&request.progress);
        return TuneReport::skipped_since("tuning is not on for this engine set", started);
    };

    let _progress_guard = ProgressGuard::install(&ledger, request.progress.clone());

    if frames.is_empty() {
        return TuneReport::skipped_since("there are no frames to tune on", started);
    }

    let store = config.store.as_deref();
    let lock = TuneLock::acquire(store);
    let identity = set.device().identity.clone();
    let table = device_priority(set.device());
    let profile_keys = set.profile_keys();
    let catalog = site_catalog();
    let stored = reload_with_catalog(store, &identity, candidate_known, catalog);
    let deterministic = ledger.deterministic();
    let stored_plan = stored.kernel_plan(deterministic);
    ledger.seed(&stored_plan);

    if matches!(lock, TuneLockOutcome::TimedOut) {
        return TuneReport::skipped_since("another process is still tuning", started);
    }

    if !request.force && stored.is_complete(&profile_keys) {
        return TuneReport::finished(TuneOutcome::AlreadyTuned, started);
    }

    tracing::debug!("warming up before tuning");

    ledger.set_search_mode(request.mode);

    let inputs = PassInputs {
        identity: &identity,
        ledger: &ledger,
        frames,
        stored: &stored,
        config,
        request,
    };
    let pass = run_pass(set, &inputs);
    set.reset();
    ledger.clear_target();
    ledger.set_phase(TunePhase::Idle);
    ledger.set_search_mode(SearchMode::Families);
    set.discard_grain();

    let report = finalize_tune_pass(
        pass,
        &inputs,
        &profile_keys,
        &identity,
        &ledger,
        table,
        request.mode,
        started,
    );

    drop(lock);
    report
}

#[expect(
    clippy::too_many_arguments,
    reason = "converts a tuning pass outcome into a TuneReport with optional exhaustive summary"
)]
fn finalize_tune_pass(
    pass: Result<PassSummary, anyhow::Error>,
    inputs: &PassInputs<'_>,
    profile_keys: &[String],
    identity: &DeviceIdentity,
    ledger: &TuneLedger,
    table: &PriorityTable,
    mode: SearchMode,
    started: Instant,
) -> TuneReport {
    let summary = match pass {
        Ok(summary) => summary,
        Err(error) => {
            ledger.flush_logs_at_info();
            let reason = format!("{error:#}");
            return TuneReport::skipped_since(reason, started);
        },
    };

    let replayed = if mode == SearchMode::Exhaustive {
        Some(summarise(identity, ledger, &summary, table))
    } else {
        None
    };

    let mut report = keep_result(inputs, profile_keys, summary, started);
    report.summary = replayed;
    report
}
