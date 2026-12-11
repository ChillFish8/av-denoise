use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::device::{DeviceIdentity, DeviceLimits, DeviceProfile};
use super::fidelity::FidelityClass;
use super::gpu_ledger::GpuTuneLedger;
use super::gpu_precompile::tune_gpu_site_with_ledger;
use super::gpu_site::{GpuVariantSite, gpu_legal_candidates};
use super::gpu_store::entries_hash;
use super::key::SiteKey;
use super::ledger::{LedgerChoice, Observed};
use super::legality::{DeviceClass, Legality};
use super::plan::{KernelPlan, PipelineProfile};
use super::priority::{PriorityTable, priority_for};
use super::result::SiteRanking;
use super::search::{SearchMode, SiteSearch, first_timed};
use super::site::SiteCandidate;
use super::store::TuneStore;
use crate::gpu::{GpuClient, GpuError};

/// What a rust-gpu engine needs to pick a candidate at each of its launch sites.
#[derive(Debug, Clone)]
pub struct GpuEngineKernels {
    pub plan: KernelPlan,
    pub profile: PipelineProfile,
    /// Shared tuning state, attached only while a tuning pass drives the engine.
    pub ledger: Option<Arc<GpuTuneLedger>>,
    /// What this device may run beyond the fit check.
    pub legality: Legality,
    /// The order tuning times this device's families in, and those it leaves out.
    pub priority: &'static PriorityTable,
}

impl Default for GpuEngineKernels {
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

/// Picks and launches the planned candidate at each rust-gpu site.
#[derive(Clone)]
pub struct GpuKernelSelector {
    client: GpuClient,
    identity: DeviceIdentity,
    limits: DeviceLimits,
    plan: KernelPlan,
    profile: PipelineProfile,
    ledger: Option<Arc<GpuTuneLedger>>,
    legality: Legality,
    priority: &'static PriorityTable,
}

impl GpuKernelSelector {
    /// A selector that runs every site's baseline.
    pub fn baseline(client: &GpuClient) -> Self {
        let kernels = GpuEngineKernels::default();
        Self::new(client, kernels)
    }

    pub fn new(client: &GpuClient, kernels: GpuEngineKernels) -> Self {
        let limits = DeviceLimits::from_gpu_client(client);
        Self::with_limits(client, kernels, limits)
    }

    /// A selector that checks candidates against `limits` instead of the client's own.
    pub fn with_limits(client: &GpuClient, kernels: GpuEngineKernels, limits: DeviceLimits) -> Self {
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
        let class = DeviceClass::of(&identity);
        let priority = priority_for(class, &identity.backend);
        let stored = store.load_for_hashes(&identity, current_hashes);
        let plan = stored.kernel_plan(deterministic);
        let profile = stored.profile_for(profile_key, deterministic);
        let kernels = GpuEngineKernels {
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

    pub fn ledger(&self) -> Option<&Arc<GpuTuneLedger>> {
        self.ledger.as_ref()
    }

    /// Launches the chosen candidate of `site` on its real outputs.
    ///
    /// A key with no choice, an unknown name, or a candidate that is illegal under the selector's
    /// legality or does not fit runs the site's baseline. With a ledger attached, a census phase
    /// times the launch and a tune phase tunes the target key in place before its real launch.
    pub fn run<S: GpuVariantSite>(&self, site: &S) -> Result<(), anyhow::Error> {
        let fitted = gpu_legal_candidates(site, &self.limits, &self.legality)?;
        let outputs = site.real_outputs();

        if self.ledger.is_none() && self.plan.is_empty() {
            let baseline = site.baseline();
            site.launch(baseline, &outputs)?;
            return Ok(());
        }

        let key = site.key();

        let Some(ledger) = self.ledger.as_ref() else {
            let named = self.plan.get(&key);
            let candidate = planned(site, &fitted, named);
            site.launch(candidate, &outputs)?;
            return Ok(());
        };

        let allowed = allowed_candidates::<S>(&fitted, ledger.deterministic());
        let mode = ledger.search_mode();
        let timed = first_timed(&allowed, self.priority, mode);
        let observed = ledger.observe(&key, timed);

        match observed {
            Observed::Idle => {
                let candidate = self.ledger_planned(site, &key, &allowed, ledger);
                site.launch(candidate, &outputs)?;
            },
            Observed::Census => {
                let candidate = self.ledger_planned(site, &key, &allowed, ledger);
                self.census_launch(site, &outputs, &key, candidate, timed, ledger)?;
            },
            Observed::Tune { deadline } => {
                self.tune_key(site, &key, &allowed, deadline, ledger, mode);
                let candidate = self.ledger_planned(site, &key, &allowed, ledger);
                site.launch(candidate, &outputs)?;
            },
        }

        Ok(())
    }

    fn census_launch<S: GpuVariantSite>(
        &self,
        site: &S,
        outputs: &S::Outputs,
        key: &SiteKey,
        candidate: S::Candidate,
        candidates: usize,
        ledger: &GpuTuneLedger,
    ) -> Result<(), GpuError> {
        let client = site.client();
        if !client.has_timestamps() {
            return site.launch(candidate, outputs);
        }

        let mut launched = false;
        let profiled = client.profile(|_| {
            launched = true;
            site.launch(candidate, outputs)
        });

        match profiled {
            Ok(((), elapsed)) => {
                ledger.add_census(key, candidates, elapsed);
                Ok(())
            },
            Err(GpuError::NestedProfile | GpuError::TimestampsUnsupported) if !launched => {
                site.launch(candidate, outputs)
            },
            Err(error) if launched => {
                tracing::warn!(%error, %key, "timing a census launch failed after it ran");
                Ok(())
            },
            Err(error) => {
                tracing::warn!(%error, %key, "timing a census launch failed, it runs untimed");
                site.launch(candidate, outputs)
            },
        }
    }

    fn tune_key<S: GpuVariantSite>(
        &self,
        site: &S,
        key: &SiteKey,
        allowed: &[S::Candidate],
        deadline: Instant,
        ledger: &GpuTuneLedger,
        mode: SearchMode,
    ) {
        let guard = GpuTargetGuard::new(ledger, key);
        let priority = self.priority;
        let hash = entries_hash(site, allowed);
        let attempt = AssertUnwindSafe(|| {
            tune_gpu_site_with_ledger(site, key, allowed, deadline, ledger, priority, mode)
        });
        let outcome = catch_unwind(attempt);

        match outcome {
            Ok(Ok(ranking)) => {
                tracing::info!(%key, ranked = ranking.candidates.len(), "tuned a launch site");

                if mode == SearchMode::Exhaustive {
                    log_timings(key, &ranking);
                }

                guard.record_ranking(ranking, hash);
            },
            Ok(Err(error)) => {
                tracing::warn!(%key, %error, "tuning failed, the baseline runs for this key");
            },
            Err(_) => {
                tracing::warn!(%key, "tuning panicked, the baseline runs for this key");
            },
        }
    }

    fn ledger_planned<S: GpuVariantSite>(
        &self,
        site: &S,
        key: &SiteKey,
        allowed: &[S::Candidate],
        ledger: &GpuTuneLedger,
    ) -> S::Candidate {
        let choice = ledger.choice(key);
        let named = match &choice {
            LedgerChoice::Baseline => None,
            LedgerChoice::Named(name) => Some(name.as_str()),
            LedgerChoice::Unplanned => self.plan.get(key),
        };

        planned(site, allowed, named)
    }
}

/// Settles a claimed target as failed unless a ranking is recorded through it.
struct GpuTargetGuard<'a> {
    ledger: &'a GpuTuneLedger,
    key: &'a SiteKey,
    ranked: bool,
}

impl<'a> GpuTargetGuard<'a> {
    fn new(ledger: &'a GpuTuneLedger, key: &'a SiteKey) -> Self {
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

impl Drop for GpuTargetGuard<'_> {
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

fn planned<S: GpuVariantSite>(site: &S, allowed: &[S::Candidate], named: Option<&str>) -> S::Candidate {
    let parsed = named.and_then(S::Candidate::from_name);

    match parsed {
        Some(candidate) if allowed.contains(&candidate) => candidate,
        _ => site.baseline(),
    }
}

fn allowed_candidates<S: GpuVariantSite>(fitted: &[S::Candidate], deterministic: bool) -> Vec<S::Candidate> {
    fitted
        .iter()
        .copied()
        .filter(|candidate| !deterministic || candidate.fidelity().class() == FidelityClass::Exact)
        .collect()
}
