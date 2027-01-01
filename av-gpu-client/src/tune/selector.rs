use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Duration;

use super::device::{DeviceIdentity, DeviceLimits, DeviceProfile};
use super::fidelity::FidelityClass;
use super::key::SiteKey;
use super::ledger::{LedgerChoice, Observed, TuneLedger};
use super::legality::Legality;
use super::plan::{KernelPlan, PipelineProfile};
use super::precompile::tune_site_with_ledger;
use super::priority::PriorityTable;
use super::result::SiteRanking;
use super::search::{SearchMode, SiteSearch, first_timed};
use super::site::{SiteCandidate, VariantSite, legal_candidates};
use super::store::{TuneStore, entries_hash};
use crate::{GpuClient, GpuError};

/// What an engine needs to pick a candidate at each of its launch sites.
#[derive(Debug, Clone)]
pub struct EngineKernels {
    pub plan: KernelPlan,
    pub profile: PipelineProfile,
    /// Shared tuning state, attached only while a tuning pass drives the engine.
    pub ledger: Option<Arc<TuneLedger>>,
    /// What this device may run beyond the fit check.
    pub legality: Legality,
    /// The order tuning times this device's families in, and those it leaves out.
    pub priority: &'static PriorityTable,
}

impl Default for EngineKernels {
    fn default() -> Self {
        Self {
            plan: KernelPlan::default(),
            profile: PipelineProfile::default(),
            ledger: None,
            legality: Legality::default(),
            priority: PriorityTable::neutral(),
        }
    }
}

/// Picks and launches the planned candidate at each launch site.
#[derive(Clone)]
pub struct KernelSelector {
    client: GpuClient,
    identity: DeviceIdentity,
    limits: DeviceLimits,
    plan: KernelPlan,
    profile: PipelineProfile,
    ledger: Option<Arc<TuneLedger>>,
    legality: Legality,
    priority: &'static PriorityTable,
}

impl KernelSelector {
    /// A selector that runs every site's baseline.
    pub fn baseline(client: &GpuClient) -> Self {
        let kernels = EngineKernels::default();
        Self::new(client, kernels)
    }

    pub fn new(client: &GpuClient, kernels: EngineKernels) -> Self {
        let limits = DeviceLimits::from_gpu_client(client);
        Self::with_limits(client, kernels, limits)
    }

    /// A selector that checks candidates against `limits` instead of the client's own.
    pub fn with_limits(client: &GpuClient, kernels: EngineKernels, limits: DeviceLimits) -> Self {
        let identity = DeviceIdentity::from_gpu_client(client);

        Self {
            client: client.clone(),
            identity,
            limits,
            plan: kernels.plan,
            profile: kernels.profile,
            ledger: kernels.ledger,
            legality: kernels.legality,
            priority: kernels.priority,
        }
    }

    /// Builds a selector from `store`, invalidating any site whose shader hash differs from
    /// `current_hashes`.
    ///
    /// Uses [PriorityTable::neutral] by default. Callers can supply a device-specific table
    /// with [KernelSelector::with_priority].
    pub fn from_store(
        client: &GpuClient,
        store: &TuneStore,
        current_hashes: &BTreeMap<SiteKey, u64>,
        profile_key: &str,
        deterministic: bool,
    ) -> Self {
        let identity = DeviceIdentity::from_gpu_client(client);
        let limits = DeviceLimits::from_gpu_client(client);
        let device = DeviceProfile {
            identity: identity.clone(),
            limits,
        };
        let legality = Legality::for_device(&device);
        let priority = PriorityTable::neutral();
        let stored = store.load_for_hashes(&identity, current_hashes);
        let plan = stored.kernel_plan(deterministic);
        let profile = stored.profile_for(profile_key, deterministic);
        let kernels = EngineKernels {
            plan,
            profile,
            ledger: None,
            legality,
            priority,
        };

        Self {
            client: client.clone(),
            identity,
            limits,
            plan: kernels.plan,
            profile: kernels.profile,
            ledger: kernels.ledger,
            legality: kernels.legality,
            priority: kernels.priority,
        }
    }

    /// Forces `candidate` at every key of `site` that has no explicit key override.
    pub fn with_override(mut self, site: &str, candidate: &str) -> Self {
        self.plan = self.plan.with_site(site, candidate);
        self
    }

    /// Selects `profile` for pipeline-level switches.
    pub fn with_profile(mut self, profile: PipelineProfile) -> Self {
        self.profile = profile;
        self
    }

    /// Sets the device priority table used when tuning through an attached ledger.
    pub fn with_priority(mut self, priority: &'static PriorityTable) -> Self {
        self.priority = priority;
        self
    }

    pub fn client(&self) -> &GpuClient {
        &self.client
    }

    pub fn identity(&self) -> &DeviceIdentity {
        &self.identity
    }

    pub fn limits(&self) -> &DeviceLimits {
        &self.limits
    }

    pub fn profile(&self) -> PipelineProfile {
        self.profile
    }

    pub fn legality(&self) -> &Legality {
        &self.legality
    }

    pub fn plan(&self) -> &KernelPlan {
        &self.plan
    }

    pub fn ledger(&self) -> Option<&Arc<TuneLedger>> {
        self.ledger.as_ref()
    }

    pub fn priority(&self) -> &'static PriorityTable {
        self.priority
    }

    /// Resolves the candidate `run_with` will pick for `key` given `fits`, without observing or
    /// triggering tuning.
    ///
    /// Falls back to the baseline candidate when no planned choice is legal or fits.
    pub fn resolve_candidate<C: SiteCandidate>(
        &self,
        key: &SiteKey,
        fits: impl Fn(C, &DeviceLimits, &Legality) -> bool,
    ) -> C {
        if self.ledger.is_none() && self.plan.is_empty() {
            return C::baseline();
        }

        let baseline = C::baseline();
        let fitted: Vec<C> = C::ALL
            .iter()
            .copied()
            .filter(|&candidate| candidate == baseline || fits(candidate, &self.limits, &self.legality))
            .collect();

        let Some(ledger) = self.ledger.as_ref() else {
            let named = self.plan.get(key);
            return pick_planned(baseline, &fitted, named);
        };

        let allowed = filter_allowed(&fitted, ledger.deterministic());
        self.ledger_planned(baseline, key, &allowed, ledger)
    }

    /// Launches the chosen candidate of `site` on its real outputs.
    ///
    /// A key with no choice, an unknown name, or a candidate that is illegal under the selector's
    /// legality or does not fit runs the site's baseline. With a ledger attached, a census phase
    /// times the launch and a tune phase tunes the target key in place before its real launch.
    pub fn run<S: VariantSite>(&self, site: &S) -> Result<(), anyhow::Error> {
        let outputs = site.real_outputs();
        self.run_with(site, |candidate| site.launch(candidate, &outputs))
    }

    /// Picks the planned candidate for `site` and runs `launch` with it.
    ///
    /// Tuning still measures `site` against its own scratch outputs, while `launch` performs the
    /// live dispatch for the chosen candidate.
    pub fn run_with<S, F>(&self, site: &S, launch: F) -> Result<(), anyhow::Error>
    where
        S: VariantSite,
        F: Fn(S::Candidate) -> Result<(), GpuError>,
    {
        let fitted = legal_candidates(site, &self.limits, &self.legality)?;

        if self.ledger.is_none() && self.plan.is_empty() {
            let baseline = site.baseline();
            launch(baseline)?;
            return Ok(());
        }

        let key = site.key();

        let Some(ledger) = self.ledger.as_ref() else {
            let named = self.plan.get(&key);
            let candidate = pick_planned(site.baseline(), &fitted, named);
            launch(candidate)?;
            return Ok(());
        };

        let allowed = filter_allowed(&fitted, ledger.deterministic());
        let mode = ledger.search_mode();
        let timed = first_timed(&allowed, self.priority, mode);
        let observed = ledger.observe(&key, timed);

        match observed {
            Observed::Idle => {
                let candidate = self.ledger_planned(site.baseline(), &key, &allowed, ledger);
                launch(candidate)?;
            },
            Observed::Census => {
                let candidate = self.ledger_planned(site.baseline(), &key, &allowed, ledger);
                self.census_launch(site, &key, candidate, timed, ledger, launch)?;
            },
            Observed::Tune => {
                self.tune_key(site, &key, &allowed, ledger, mode);
                let candidate = self.ledger_planned(site.baseline(), &key, &allowed, ledger);
                launch(candidate)?;
            },
        }

        Ok(())
    }

    fn census_launch<S, F>(
        &self,
        site: &S,
        key: &SiteKey,
        candidate: S::Candidate,
        candidates: usize,
        ledger: &TuneLedger,
        launch: F,
    ) -> Result<(), GpuError>
    where
        S: VariantSite,
        F: Fn(S::Candidate) -> Result<(), GpuError>,
    {
        let client = site.client();
        if !client.has_timestamps() {
            return launch(candidate);
        }

        let mut launched = false;
        let profiled = client.profile(|_| {
            launched = true;
            launch(candidate)
        });

        match profiled {
            Ok(((), elapsed)) => {
                ledger.add_census(key, candidates, elapsed);
                Ok(())
            },
            Err(GpuError::NestedProfile | GpuError::TimestampsUnsupported) if !launched => launch(candidate),
            Err(error) if launched => {
                tracing::warn!(%error, %key, "timing a census launch failed after it ran");
                Ok(())
            },
            Err(error) => {
                tracing::warn!(%error, %key, "timing a census launch failed, it runs untimed");
                launch(candidate)
            },
        }
    }

    fn tune_key<S: VariantSite>(
        &self,
        site: &S,
        key: &SiteKey,
        allowed: &[S::Candidate],
        ledger: &TuneLedger,
        mode: SearchMode,
    ) {
        let guard = TargetGuard::new(ledger, key);
        let priority = self.priority;
        let hash = entries_hash(site, allowed);
        let attempt = AssertUnwindSafe(|| tune_site_with_ledger(site, key, allowed, ledger, priority, mode));
        let outcome = catch_unwind(attempt);

        match outcome {
            Ok(Ok(ranking)) => {
                let ranked = ranking.candidates.len();
                let line = format!("tuned launch site {key} (ranked={ranked})");
                ledger.record_log(line);
                tracing::debug!(%key, ranked, "tuned a launch site");

                if mode == SearchMode::Exhaustive {
                    log_timings(key, &ranking);
                }

                guard.record_ranking(ranking, hash);
            },
            Ok(Err(error)) => {
                ledger.flush_logs_at_info();
                tracing::warn!(%key, %error, "tuning failed, the baseline runs for this key");
            },
            Err(_) => {
                ledger.flush_logs_at_info();
                tracing::warn!(%key, "tuning panicked, the baseline runs for this key");
            },
        }
    }

    fn ledger_planned<C: SiteCandidate>(
        &self,
        baseline: C,
        key: &SiteKey,
        allowed: &[C],
        ledger: &TuneLedger,
    ) -> C {
        let choice = ledger.choice(key);
        let named = match &choice {
            LedgerChoice::Baseline => None,
            LedgerChoice::Named(name) => Some(name.as_str()),
            LedgerChoice::Unplanned => self.plan.get(key),
        };

        pick_planned(baseline, allowed, named)
    }
}

/// Settles a claimed target as failed unless a ranking is recorded through it.
struct TargetGuard<'a> {
    ledger: &'a TuneLedger,
    key: &'a SiteKey,
    ranked: bool,
}

impl<'a> TargetGuard<'a> {
    fn new(ledger: &'a TuneLedger, key: &'a SiteKey) -> Self {
        Self {
            ledger,
            key,
            ranked: false,
        }
    }

    fn record_ranking(mut self, ranking: SiteRanking, entries_hash: u64) {
        let key = self.key.clone();
        self.ledger.record_ranking(key, ranking, entries_hash);
        self.ranked = true;
    }
}

impl Drop for TargetGuard<'_> {
    fn drop(&mut self) {
        if !self.ranked {
            let key = self.key.clone();
            self.ledger.record_failure(key);
        }
    }
}

fn log_timings(key: &SiteKey, ranking: &SiteRanking) {
    let site = key.site();

    for record in &ranking.candidates {
        let family = family_label(ranking.search.as_ref(), &record.name);
        let median = Duration::from_nanos(record.median_ns);

        tracing::debug!(
            site,
            %key,
            candidate = %record.name,
            %family,
            ?median,
            "timed a candidate"
        );
    }
}

fn family_label(search: Option<&SiteSearch>, name: &str) -> String {
    let searched =
        search.and_then(|search| search.candidates.iter().find(|candidate| candidate.name == name));
    let Some(searched) = searched else {
        return String::new();
    };

    let ids: Vec<&str> = searched.families.iter().map(|family| family.0).collect();
    ids.join("+")
}

fn pick_planned<C: SiteCandidate>(baseline: C, allowed: &[C], named: Option<&str>) -> C {
    let parsed = named.and_then(C::from_name);

    match parsed {
        Some(candidate) if allowed.contains(&candidate) => candidate,
        _ => baseline,
    }
}

fn filter_allowed<C: SiteCandidate>(fitted: &[C], deterministic: bool) -> Vec<C> {
    fitted
        .iter()
        .copied()
        .filter(|candidate| !deterministic || candidate.fidelity().class() == FidelityClass::Exact)
        .collect()
}
