use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::key::SiteKey;
use super::plan::KernelPlan;
use super::result::{SiteRanking, TuneResult, choose};
use super::search::SearchMode;

/// Progress updates emitted while a tuning pass runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuneProgressEvent {
    WarmUp,
    Census,
    TuneStart {
        total_candidates: usize,
        total_sites: usize,
    },
    SiteStart {
        site: String,
        site_index: usize,
        total_sites: usize,
        candidates: usize,
    },
    CandidateDone,
    ProfileStart {
        profile: String,
        index: usize,
        total: usize,
    },
    Finished,
}

/// Callback invoked as a tuning pass moves through phases, sites and candidates.
pub type TuneProgressCallback = Arc<dyn Fn(TuneProgressEvent) + Send + Sync>;

/// What the selector does at each launch while a ledger is attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TunePhase {
    /// Runs the planned candidate.
    #[default]
    Idle,
    /// Runs the planned candidate and times it.
    Census,
    /// Tunes the target key in place when its site is reached.
    Tune,
}

/// One site key's cost over a census.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CensusEntry {
    /// Total time of every launch at this key during the census.
    pub total: Duration,
    pub launches: u32,
    /// Candidates tuning this key times before it opens anything, from those that fit the device and
    /// pass the deterministic filter.
    pub candidates: usize,
}

/// The ledger's choice for one key.
pub enum LedgerChoice {
    /// The key's tuning failed, so it runs the baseline.
    Baseline,
    Named(String),
    /// The ledger has no choice for the key.
    Unplanned,
}

/// What the selector does at one launch.
pub enum Observed {
    Idle,
    Census,
    Tune,
}

#[derive(Debug, Clone)]
struct Target {
    key: SiteKey,
    /// Whether one caller is tuning the target, so every other caller runs untuned.
    claimed: bool,
    settled: bool,
}

/// Time spent prebuilding candidate pipelines and recorded candidate build failures.
#[derive(Debug, Default)]
struct PrebuildState {
    total: Duration,
    by_key: BTreeMap<SiteKey, Duration>,
    failed_candidates: BTreeMap<SiteKey, BTreeMap<String, String>>,
}

#[derive(Default)]
struct LedgerState {
    phase: TunePhase,
    search_mode: SearchMode,
    plan: KernelPlan,
    result: TuneResult,
    census: BTreeMap<SiteKey, CensusEntry>,
    seen: BTreeMap<SiteKey, usize>,
    target: Option<Target>,
    prebuild: PrebuildState,
    progress: Option<TuneProgressCallback>,
    logs: Vec<String>,
}

impl fmt::Debug for LedgerState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LedgerState")
            .field("phase", &self.phase)
            .field("search_mode", &self.search_mode)
            .field("plan", &self.plan)
            .field("result", &self.result)
            .field("census", &self.census)
            .field("seen", &self.seen)
            .field("target", &self.target)
            .field("prebuild", &self.prebuild)
            .field("progress", &self.progress.is_some())
            .field("logs", &self.logs.len())
            .finish()
    }
}

/// Tuning state shared by engines driven by a tuning pass.
///
/// Engines built with a ledger consult it at every launch site. Its phase and target say what each
/// launch does, and it collects census timings, candidate build failures, shader entry hashes, and
/// rankings. Every method holds the lock only briefly and never across GPU work.
#[derive(Debug, Default)]
pub struct TuneLedger {
    deterministic: bool,
    state: Mutex<LedgerState>,
}

impl TuneLedger {
    /// Creates a ledger in the idle phase.
    ///
    /// With `deterministic` set, only exact candidates are tuned or run.
    pub fn new(deterministic: bool) -> Arc<Self> {
        let ledger = Self {
            deterministic,
            state: Mutex::default(),
        };

        Arc::new(ledger)
    }

    pub fn deterministic(&self) -> bool {
        self.deterministic
    }

    /// How widely each key's candidates are searched, [SearchMode::Families] until set.
    pub fn search_mode(&self) -> SearchMode {
        self.lock().search_mode
    }

    pub fn set_search_mode(&self, mode: SearchMode) {
        self.lock().search_mode = mode;
    }

    /// Installs or clears the callback notified of tuning progress events.
    pub fn set_progress(&self, callback: Option<TuneProgressCallback>) {
        self.lock().progress = callback;
    }

    /// Delivers `event` to the installed progress callback, if any.
    pub fn notify_progress(&self, event: TuneProgressEvent) {
        let callback = self.lock().progress.clone();
        if let Some(callback) = callback {
            callback(event);
        }
    }

    /// Buffers a tuning log line so it can be replayed at `INFO` if an error occurs.
    pub fn record_log(&self, line: String) {
        self.lock().logs.push(line);
    }

    /// Drains buffered tuning log lines and emits each at `INFO`.
    pub fn flush_logs_at_info(&self) {
        let lines = {
            let mut state = self.lock();
            std::mem::take(&mut state.logs)
        };

        for line in lines {
            tracing::info!("{line}");
        }
    }

    #[cfg(test)]
    pub(crate) fn drain_logs(&self) -> Vec<String> {
        let mut state = self.lock();
        std::mem::take(&mut state.logs)
    }

    fn lock(&self) -> MutexGuard<'_, LedgerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds every choice in `plan` the ledger has none for yet.
    pub fn seed(&self, plan: &KernelPlan) {
        let mut state = self.lock();
        state.plan.fill_from(plan);
    }

    pub fn phase(&self) -> TunePhase {
        self.lock().phase
    }

    pub fn set_phase(&self, phase: TunePhase) {
        self.lock().phase = phase;
    }

    /// Names the key to tune when its site is next reached.
    pub fn set_target(&self, key: SiteKey) {
        let target = Target {
            key,
            claimed: false,
            settled: false,
        };

        self.lock().target = Some(target);
    }

    pub fn clear_target(&self) {
        self.lock().target = None;
    }

    /// Whether the target has been tuned or has failed, or no target is set.
    pub fn target_settled(&self) -> bool {
        let state = self.lock();
        state.target.as_ref().is_none_or(|target| target.settled)
    }

    /// Returns the census and clears it.
    pub fn take_census(&self) -> BTreeMap<SiteKey, CensusEntry> {
        let mut state = self.lock();
        std::mem::take(&mut state.census)
    }

    /// Every key reached since the ledger was built, with how many candidates tuning it times first.
    pub fn seen(&self) -> BTreeMap<SiteKey, usize> {
        self.lock().seen.clone()
    }

    /// Keys whose tuning failed.
    pub fn failed(&self) -> BTreeSet<SiteKey> {
        self.lock().result.failed.clone()
    }

    /// Candidates whose pipeline prebuild failed at `key`, mapped to their failure reasons.
    pub fn failed_candidates(&self, key: &SiteKey) -> BTreeMap<String, String> {
        let state = self.lock();
        state
            .prebuild
            .failed_candidates
            .get(key)
            .cloned()
            .unwrap_or_default()
    }

    /// The failure reason recorded when `candidate` failed to prebuild at `key`, if any.
    pub fn candidate_failure(&self, key: &SiteKey, candidate: &str) -> Option<String> {
        let state = self.lock();
        state
            .prebuild
            .failed_candidates
            .get(key)
            .and_then(|entries| entries.get(candidate))
            .cloned()
    }

    /// Records that `candidate` failed to prebuild at `key` so later searches skip it.
    pub fn record_candidate_failure(&self, key: &SiteKey, candidate: &str, reason: String) {
        let mut state = self.lock();
        let entry = state.prebuild.failed_candidates.entry(key.clone()).or_default();
        entry.insert(candidate.to_string(), reason);
    }

    /// The rankings and shader entry hashes recorded so far.
    pub fn result(&self) -> TuneResult {
        self.lock().result.clone()
    }

    /// Shader entry hashes recorded for every settled site key.
    pub fn entries_hashes(&self) -> BTreeMap<SiteKey, u64> {
        self.lock().result.entries_hashes.clone()
    }

    /// The current choice for every key, seeded and newly tuned.
    pub fn plan(&self) -> KernelPlan {
        self.lock().plan.clone()
    }

    /// Records that `key` was reached and says what its launch should do.
    ///
    /// Only the first caller to reach an unsettled target tunes it. The target stays claimed until
    /// it settles, so every other caller at that key runs untuned.
    pub fn observe(&self, key: &SiteKey, candidates: usize) -> Observed {
        let mut state = self.lock();
        state.seen.insert(key.clone(), candidates);

        match state.phase {
            TunePhase::Idle => Observed::Idle,
            TunePhase::Census => Observed::Census,
            TunePhase::Tune => claim_target(&mut state, key),
        }
    }

    pub fn choice(&self, key: &SiteKey) -> LedgerChoice {
        let state = self.lock();

        if state.result.failed.contains(key) {
            return LedgerChoice::Baseline;
        }

        match state.plan.get(key) {
            Some(name) => LedgerChoice::Named(name.to_owned()),
            None => LedgerChoice::Unplanned,
        }
    }

    pub fn add_census(&self, key: &SiteKey, candidates: usize, elapsed: Duration) {
        let mut state = self.lock();
        let entry = state.census.entry(key.clone()).or_default();
        entry.total += elapsed;
        entry.launches += 1;
        entry.candidates = candidates;
    }

    /// Starts a pass's prebuild time at zero.
    pub fn begin_prebuild_pass(&self) {
        let mut state = self.lock();
        state.prebuild.total = Duration::ZERO;
        state.prebuild.by_key.clear();
    }

    pub fn add_prebuild(&self, key: &SiteKey, spent: Duration) {
        let mut state = self.lock();
        state.prebuild.total += spent;

        let owned = key.clone();
        let entry = state.prebuild.by_key.entry(owned).or_default();
        *entry += spent;
    }

    /// Total time spent prebuilding candidate pipelines in the current pass.
    pub fn prebuild_time(&self) -> Duration {
        self.lock().prebuild.total
    }

    /// Time spent prebuilding each key's candidates.
    pub fn prebuild_times(&self) -> BTreeMap<SiteKey, Duration> {
        self.lock().prebuild.by_key.clone()
    }

    /// Stores `ranking` and `entries_hash` for `key` and makes its winner the active choice.
    pub fn record_ranking(&self, key: SiteKey, ranking: SiteRanking, entries_hash: u64) {
        let mut state = self.lock();
        let chosen = choose(&ranking.candidates, self.deterministic);
        if let Some(record) = chosen {
            state.plan.insert(key.clone(), &record.name);
        }

        let now = super::store::now_secs();
        state.result.failed.remove(&key);
        state.result.sites.insert(key.clone(), ranking);
        state.result.entries_hashes.insert(key.clone(), entries_hash);
        state.result.last_used.insert(key.clone(), now);
        settle(&mut state, &key);
    }

    pub fn record_failure(&self, key: SiteKey) {
        let mut state = self.lock();
        let now = super::store::now_secs();
        state.plan.remove(&key);
        state.result.sites.remove(&key);
        state.result.entries_hashes.remove(&key);
        state.result.failed.insert(key.clone());
        state.result.last_used.insert(key.clone(), now);
        settle(&mut state, &key);
    }
}

/// Hands the target to the caller at `key` when it is unsettled and nobody holds it yet.
fn claim_target(state: &mut LedgerState, key: &SiteKey) -> Observed {
    let Some(target) = state.target.as_mut() else {
        return Observed::Idle;
    };

    let claimable = !target.settled && !target.claimed && &target.key == key;
    if !claimable {
        return Observed::Idle;
    }

    target.claimed = true;

    Observed::Tune
}

fn settle(state: &mut LedgerState, key: &SiteKey) {
    if let Some(target) = state.target.as_mut()
        && &target.key == key
    {
        target.claimed = false;
        target.settled = true;
    }
}
