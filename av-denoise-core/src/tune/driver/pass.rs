use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use av_gpu_client::tune::{
    CensusEntry,
    DeviceIdentity,
    MIN_SITE_SHARE,
    SiteKey,
    TuneLedger,
    TunePhase,
    TuneProgressEvent,
    TuneResult,
    TuningConfig,
    WARM_MAX,
    WARM_MIN,
    WARM_TOLERANCE,
    WARM_WINDOW,
    median,
};

use super::TuneRequest;
use super::profiles::{ProfilePhase, compare_profiles};
use crate::tune::engine_set::EngineSet;
use crate::tune::frame::TuningFrame;

/// How many passes over the tuning frames a target key gets to be reached and tuned.
pub(super) const PASSES_PER_KEY: usize = 2;

/// A site key and what it costs per frame on the baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyValue {
    pub key: SiteKey,
    pub per_frame: Duration,
    /// How many candidates the key has on this device.
    pub candidates: usize,
}

/// Orders keys most valuable first.
///
/// When `significant_only` is set, keys under [MIN_SITE_SHARE](crate::tune::MIN_SITE_SHARE) of
/// `frame_time` are dropped.
pub fn tuning_order(
    mut values: Vec<KeyValue>,
    frame_time: Duration,
    significant_only: bool,
) -> Vec<KeyValue> {
    if significant_only {
        let threshold = frame_time.as_secs_f64() * MIN_SITE_SHARE;
        values.retain(|value| value.per_frame.as_secs_f64() >= threshold);
    }

    values.sort_by_key(|value| Reverse(value.per_frame));
    values
}

/// Each census key with its cost per frame and candidate count.
pub fn key_values(census: &BTreeMap<SiteKey, CensusEntry>) -> Vec<KeyValue> {
    census
        .iter()
        .map(|(key, entry)| KeyValue {
            key: key.clone(),
            per_frame: entry.total,
            candidates: entry.candidates,
        })
        .collect()
}

/// The census keys not yet settled in `known`, most valuable first.
///
/// Keys with a partial ranking come after every unranked key.
pub fn pending_keys(census: &BTreeMap<SiteKey, CensusEntry>, known: &TuneResult) -> Vec<KeyValue> {
    let mut values = key_values(census);
    values.retain(|value| !known.is_settled(&value.key));

    let (partial, unranked): (Vec<KeyValue>, Vec<KeyValue>) =
        values.into_iter().partition(|value| known.is_partial(&value.key));
    let mut order = tuning_order(unranked, Duration::ZERO, false);
    let retries = tuning_order(partial, Duration::ZERO, false);
    order.extend(retries);

    order
}

/// Where the warm-up stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmUpState {
    Warming,
    /// Frame time held steady, at this median.
    Stable(Duration),
    /// The warm-up ran out of time, with this median over the last frames.
    Capped(Duration),
}

/// Watches per-frame times until they hold steady.
///
/// Times are steady when the last [WARM_WINDOW](crate::tune::WARM_WINDOW) frames are within
/// [WARM_TOLERANCE](crate::tune::WARM_TOLERANCE) of each other, at least
/// [WARM_MIN](crate::tune::WARM_MIN) into the warm-up. At [WARM_MAX](crate::tune::WARM_MAX) the
/// warm-up ends regardless.
#[derive(Debug, Clone, Default)]
pub struct WarmUpTracker {
    recent: Vec<Duration>,
}

impl WarmUpTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one frame's time and how long the warm-up has run.
    pub fn push(&mut self, frame_time: Duration, elapsed: Duration) -> WarmUpState {
        self.recent.push(frame_time);
        if self.recent.len() > WARM_WINDOW {
            self.recent.remove(0);
        }

        let recent_median = median(&self.recent);

        if elapsed >= WARM_MAX {
            return WarmUpState::Capped(recent_median);
        }

        let window_full = self.recent.len() == WARM_WINDOW;
        if window_full && elapsed >= WARM_MIN && self.is_steady() {
            return WarmUpState::Stable(recent_median);
        }

        WarmUpState::Warming
    }

    fn is_steady(&self) -> bool {
        let fastest = self.recent.iter().min().copied().unwrap_or_default();
        let slowest = self.recent.iter().max().copied().unwrap_or_default();
        let fastest_seconds = fastest.as_secs_f64();

        if fastest_seconds == 0.0 {
            return false;
        }

        let spread = slowest.as_secs_f64() / fastest_seconds - 1.0;
        spread <= WARM_TOLERANCE
    }
}

/// Hands out a fixed set of frames in order, starting over at the end.
pub(crate) struct FrameCycle<'a> {
    frames: &'a [TuningFrame],
    pub(crate) next: usize,
}

impl<'a> FrameCycle<'a> {
    pub(crate) fn new(frames: &'a [TuningFrame]) -> Self {
        Self { frames, next: 0 }
    }

    fn next_frame(&mut self) -> &'a TuningFrame {
        let frame = &self.frames[self.next];
        self.next = (self.next + 1) % self.frames.len();
        frame
    }

    fn len(&self) -> usize {
        self.frames.len()
    }
}

/// What every step of one pass reads.
pub(super) struct PassInputs<'a> {
    pub(super) identity: &'a DeviceIdentity,
    pub(super) ledger: &'a Arc<TuneLedger>,
    pub(super) frames: &'a [TuningFrame],
    pub(super) stored: &'a TuneResult,
    pub(super) config: &'a TuningConfig,
    pub(super) request: &'a TuneRequest,
}

/// What tuning a list of keys did.
pub(crate) struct TunedKeys {
    /// The frame error that ended tuning early, if one did.
    pub(crate) frame_error: Option<anyhow::Error>,
}

/// What the timed part of a pass produced.
pub(super) struct PassSummary {
    pub(super) frame_time: Duration,
    /// Keys worth at least 2% of the census device time, which completeness needs settled.
    pub(super) significant: Vec<SiteKey>,
    /// Whether the census timed any launch. Completeness needs it.
    pub(super) census_measured: bool,
    pub(super) profiles: ProfilePhase,
}

pub(super) fn run_pass(set: &mut EngineSet, inputs: &PassInputs<'_>) -> Result<PassSummary, anyhow::Error> {
    let mut cycle = FrameCycle::new(inputs.frames);

    inputs.ledger.notify_progress(TuneProgressEvent::WarmUp);
    let frame_time = warm_up(set, &mut cycle)?;

    tracing::info!(
        adapter = %inputs.identity.adapter,
        backend = %inputs.identity.backend,
        "tuning kernels for this device, this takes a while once per device and configuration"
    );

    inputs.ledger.begin_prebuild_pass();

    inputs.ledger.notify_progress(TuneProgressEvent::Census);
    let census = take_census(set, inputs.ledger, &mut cycle)?;
    let census_measured = check_census(&census);
    let census_time = census_frame_time(&census);
    let significant = significant_keys(&census, census_time);
    let known = known_keys(inputs);
    let order = pending_keys(&census, &known);

    let total_candidates = order.iter().map(|value| value.candidates).sum();
    let tune_start = TuneProgressEvent::TuneStart {
        total_candidates,
        total_sites: order.len(),
    };
    inputs.ledger.notify_progress(tune_start);

    let tuned = tune_keys(set, inputs.ledger, &mut cycle, &order);

    let profiles = match tuned.frame_error {
        Some(_) => ProfilePhase::Unfinished,
        None => {
            let mode = inputs.ledger.search_mode();
            compare_profiles(set, inputs, mode)?
        },
    };

    Ok(PassSummary {
        frame_time,
        significant,
        census_measured,
        profiles,
    })
}

/// Runs the next frame through `set` and returns the time it took.
///
/// Returns `None` while the window is still filling and no frame comes out.
pub(super) fn timed_frame(
    set: &mut EngineSet,
    cycle: &mut FrameCycle<'_>,
) -> Result<Option<Duration>, anyhow::Error> {
    let frame = cycle.next_frame();
    let timed = set.timed_frame(frame)?;

    Ok(timed)
}

/// Pushes frames until the first denoised frame comes out.
///
/// The first frames compile the kernels, so the warm-up starts timing only after them.
fn prime(set: &mut EngineSet, cycle: &mut FrameCycle<'_>) -> Result<(), anyhow::Error> {
    let span = set.window_span();
    let frame_limit = span.frame_count() * 2;

    for _ in 0..frame_limit {
        let timed = timed_frame(set, cycle)?;
        if timed.is_some() {
            return Ok(());
        }
    }

    anyhow::bail!("the engines produced no frame to time")
}

/// Runs frames until per-frame time holds steady, and returns its median.
fn warm_up(set: &mut EngineSet, cycle: &mut FrameCycle<'_>) -> Result<Duration, anyhow::Error> {
    prime(set, cycle)?;

    let started = Instant::now();
    let mut tracker = WarmUpTracker::new();

    loop {
        let timed = timed_frame(set, cycle)?;
        let Some(frame_time) = timed else {
            anyhow::bail!("the engines stopped producing frames");
        };

        let elapsed = started.elapsed();
        let state = tracker.push(frame_time, elapsed);

        match state {
            WarmUpState::Stable(median) | WarmUpState::Capped(median) => return Ok(median),
            WarmUpState::Warming => {},
        }
    }
}

/// Times every launch of one frame and returns each key's cost.
pub(super) fn take_census(
    set: &mut EngineSet,
    ledger: &TuneLedger,
    cycle: &mut FrameCycle<'_>,
) -> Result<BTreeMap<SiteKey, CensusEntry>, anyhow::Error> {
    ledger.set_phase(TunePhase::Census);
    let timed = timed_frame(set, cycle);
    ledger.set_phase(TunePhase::Idle);
    timed?;

    let census = ledger.take_census();
    Ok(census)
}

/// Whether the census timed any launch for a nonzero time.
pub(crate) fn census_measured(census: &BTreeMap<SiteKey, CensusEntry>) -> bool {
    census.values().any(|entry| !entry.total.is_zero())
}

/// [census_measured], with a warning when it is not.
pub(super) fn check_census(census: &BTreeMap<SiteKey, CensusEntry>) -> bool {
    let measured = census_measured(census);
    if !measured {
        tracing::warn!("the census timed no launch, so this configuration is tuned again later");
    }

    measured
}

/// The device time of every launch in the census, at least one nanosecond.
pub(super) fn census_frame_time(census: &BTreeMap<SiteKey, CensusEntry>) -> Duration {
    let total: Duration = census.values().map(|entry| entry.total).sum();
    total.max(Duration::from_nanos(1))
}

/// The keys worth at least 2% of frame time.
pub(super) fn significant_keys(
    census: &BTreeMap<SiteKey, CensusEntry>,
    frame_time: Duration,
) -> Vec<SiteKey> {
    let values = key_values(census);
    let order = tuning_order(values, frame_time, true);

    order.into_iter().map(|value| value.key).collect()
}

/// The keys this pass leaves alone, which are those it ranked or failed so far.
///
/// Without `force`, the stored keys are left alone too.
pub(super) fn known_keys(inputs: &PassInputs<'_>) -> TuneResult {
    let ranked_so_far = inputs.ledger.result();

    if inputs.request.force {
        return ranked_so_far;
    }

    let mut known = inputs.stored.clone();
    known.merge(ranked_so_far);
    known
}

/// Tunes each key in `order` in place.
///
/// A frame that fails ends tuning, keeping the keys ranked before it.
pub(crate) fn tune_keys(
    set: &mut EngineSet,
    ledger: &TuneLedger,
    cycle: &mut FrameCycle<'_>,
    order: &[KeyValue],
) -> TunedKeys {
    let frame_limit = cycle.len() * PASSES_PER_KEY + 1;
    let total_sites = order.len();
    let mut frame_error = None;
    ledger.set_phase(TunePhase::Tune);

    for (site_index, value) in order.iter().enumerate() {
        ledger.set_target(value.key.clone());

        let log_line = format!(
            "tuning launch site {} (candidates={})",
            value.key, value.candidates
        );
        ledger.record_log(log_line);
        tracing::debug!(key = %value.key, candidates = value.candidates, "tuning a launch site");

        let site_event = TuneProgressEvent::SiteStart {
            site: value.key.site().to_string(),
            site_index,
            total_sites,
            candidates: value.candidates,
        };
        ledger.notify_progress(site_event);

        let reached = drive_until_settled(set, ledger, cycle, frame_limit);
        match reached {
            Ok(true) => {},
            Ok(false) => {
                ledger.flush_logs_at_info();
                tracing::warn!(key = %value.key, "the launch site was not reached, it keeps its baseline");
            },
            Err(error) => {
                ledger.flush_logs_at_info();
                tracing::warn!(%error, "a frame failed while tuning, stopping");
                frame_error = Some(error);
                break;
            },
        }
    }

    ledger.clear_target();
    ledger.set_phase(TunePhase::Idle);

    TunedKeys { frame_error }
}

/// Pushes frames until the ledger's target settles. Returns whether it did.
///
/// It gives up after `frame_limit` frames. A target settles inside the frame that reaches it, so
/// the limit only ends a wait for a site the frames never reach.
fn drive_until_settled(
    set: &mut EngineSet,
    ledger: &TuneLedger,
    cycle: &mut FrameCycle<'_>,
    frame_limit: usize,
) -> Result<bool, anyhow::Error> {
    for _ in 0..frame_limit {
        timed_frame(set, cycle)?;

        if ledger.target_settled() {
            return Ok(true);
        }
    }

    Ok(false)
}
