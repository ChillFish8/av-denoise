use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tempfile::TempDir;

use super::probe::{ProbeCandidate, ProbeSite, small_device_limits};
use crate::testing::test_gpu_client;
use crate::tune::ledger::{LedgerChoice, Observed};
use crate::tune::sites::{AccumulateCandidate, CollabVariant, WindowCandidate, candidate_known};
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    DeviceIdentity,
    EngineKernels,
    FidelityClass,
    KernelPlan,
    KernelSelector,
    SearchMode,
    SiteCandidate,
    SiteKey,
    SiteRanking,
    TuneLedger,
    TunePhase,
    TuneResult,
    TuneStore,
    VariantSite,
};

fn selector_for(ledger: &Arc<TuneLedger>) -> KernelSelector {
    let client = test_gpu_client();
    let kernels = EngineKernels {
        ledger: Some(ledger.clone()),
        ..EngineKernels::default()
    };
    let limits = small_device_limits();

    KernelSelector::with_limits(&client, kernels, limits)
}

fn assert_all_known<C: SiteCandidate>() {
    for &candidate in C::ALL {
        let name = candidate.name();
        assert!(candidate_known(C::SITE, name), "{} {name} is known", C::SITE);
    }
}

#[test]
fn every_shipped_candidate_name_is_known() {
    assert_all_known::<WindowCandidate>();
    assert_all_known::<AccumulateCandidate>();
    assert_all_known::<CollabVariant>();
}

#[test]
fn unknown_sites_and_names_are_not_known() {
    assert!(!candidate_known("nlm_window", "64x64"));
    assert!(!candidate_known("retired_site", "32x8"));
}

#[test]
fn a_stored_result_drops_keys_with_unknown_names() {
    let mut result = TuneResult::default();
    let key = SiteKey::builder("nlm_window", 64, 64).build();
    let retired = CandidateRecord {
        name: "64x64".to_string(),
        fidelity: FidelityClass::Exact,
        baseline: false,
        median_ns: 10,
        samples: 20,
    };
    let ranking = SiteRanking {
        candidates: vec![retired],
        partial: false,
        progress: CompileProgress::default(),
        identity: String::new(),
        search: None,
    };
    result.sites.insert(key, ranking);

    let dropped = result.retain_known();

    assert_eq!(dropped, 1);
    assert!(result.sites.is_empty());
}

#[test]
fn an_idle_ledger_runs_its_seeded_plan() {
    let client = test_gpu_client();
    let site = ProbeSite::new(&client);
    let ledger = TuneLedger::new(false);
    let mut plan = KernelPlan::baseline();
    plan.insert(site.key(), "medium");
    ledger.seed(&plan);
    let selector = selector_for(&ledger);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Medium]);
    assert_eq!(ledger.seen().get(&site.key()), Some(&3));
}

#[test]
fn a_census_times_each_key_and_counts_its_candidates() {
    let client = test_gpu_client();
    let site = ProbeSite::new(&client);
    let ledger = TuneLedger::new(false);
    ledger.set_phase(TunePhase::Census);
    let selector = selector_for(&ledger);

    selector.run(&site).expect("the first run succeeds");
    selector.run(&site).expect("the second run succeeds");
    let census = ledger.take_census();
    let entry = census.get(&site.key()).expect("the key was timed");

    assert_eq!(entry.launches, 2);
    assert_eq!(entry.candidates, 3);
    assert!(ledger.take_census().is_empty(), "taking the census clears it");
}

#[test]
fn a_key_that_is_not_the_target_runs_its_plan() {
    let client = test_gpu_client();
    let site = ProbeSite::new(&client);
    let ledger = TuneLedger::new(false);
    ledger.set_phase(TunePhase::Tune);
    let other_key = SiteKey::builder("probe", 8192, 8192).build();
    let deadline = Instant::now() + Duration::from_secs(5);
    ledger.set_target(other_key, deadline);
    let selector = selector_for(&ledger);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Small]);
    assert!(!ledger.target_settled());
}

#[test]
fn the_target_key_is_settled_as_failed_and_runs_its_baseline() {
    let client = test_gpu_client();
    let mut site = ProbeSite::new(&client);
    site.fail_scratch = true;
    let ledger = TuneLedger::new(false);
    ledger.set_phase(TunePhase::Tune);
    let deadline = Instant::now() + Duration::from_secs(5);
    ledger.set_target(site.key(), deadline);
    let selector = selector_for(&ledger);

    selector.run(&site).expect("the run succeeds");
    let launches = site.launches();

    assert_eq!(launches, vec![ProbeCandidate::Small]);
    assert!(ledger.target_settled());
    assert!(ledger.failed().contains(&site.key()));
    assert!(ledger.result().failed.contains(&site.key()));
    assert!(ledger.result().sites.is_empty());
}

#[test]
fn a_failed_target_key_runs_the_site_baseline() {
    let client = test_gpu_client();
    let mut site = ProbeSite::new(&client);
    site.fail_scratch = true;
    site.site_baseline = Some(ProbeCandidate::Wide);
    let ledger = TuneLedger::new(false);
    ledger.set_phase(TunePhase::Tune);
    let key = site.key();
    let deadline = Instant::now() + Duration::from_secs(5);
    ledger.set_target(key.clone(), deadline);
    let selector = selector_for(&ledger);

    selector.run(&site).expect("the run succeeds");
    let launches = site.launches();

    assert_eq!(launches, vec![ProbeCandidate::Wide]);
    assert!(ledger.target_settled());
    assert!(ledger.failed().contains(&key));
}

#[test]
fn a_failed_key_drops_its_seeded_choice_and_runs_the_baseline() {
    let client = test_gpu_client();
    let mut site = ProbeSite::new(&client);
    site.fail_scratch = true;
    let ledger = TuneLedger::new(false);
    let mut plan = KernelPlan::baseline();
    plan.insert(site.key(), "medium");
    ledger.seed(&plan);
    ledger.set_phase(TunePhase::Tune);
    let deadline = Instant::now() + Duration::from_secs(5);
    ledger.set_target(site.key(), deadline);
    let selector = selector_for(&ledger);

    selector.run(&site).expect("the tuning run succeeds");
    ledger.set_phase(TunePhase::Idle);
    selector.run(&site).expect("the idle run succeeds");
    let launches = site.launches();

    assert_eq!(launches, vec![ProbeCandidate::Small, ProbeCandidate::Small]);
    assert_eq!(ledger.plan().get(&site.key()), None);
}

#[test]
fn only_one_caller_claims_the_target() {
    let key = SiteKey::builder("probe", 64, 64).build();
    let ledger = TuneLedger::new(false);
    ledger.set_phase(TunePhase::Tune);
    let deadline = Instant::now() + Duration::from_secs(5);
    ledger.set_target(key.clone(), deadline);

    let first = ledger.observe(&key, 3);
    let second = ledger.observe(&key, 3);

    assert!(matches!(first, Observed::Tune { .. }));
    assert!(matches!(second, Observed::Idle));
    assert!(!ledger.target_settled());
}

fn sample_key(width: u32) -> SiteKey {
    SiteKey::builder("nlm_accumulate", width, 64).build()
}

fn sample_ranking(winner: &str, winner_ns: u64, baseline_ns: u64) -> SiteRanking {
    SiteRanking {
        candidates: vec![
            CandidateRecord {
                name: winner.to_string(),
                fidelity: FidelityClass::Exact,
                baseline: false,
                median_ns: winner_ns,
                samples: 8,
            },
            CandidateRecord {
                name: AccumulateCandidate::Thin32x16.name().to_string(),
                fidelity: FidelityClass::Exact,
                baseline: true,
                median_ns: baseline_ns,
                samples: 8,
            },
        ],
        partial: false,
        progress: CompileProgress::default(),
        identity: String::new(),
        search: None,
    }
}

#[test]
fn target_is_claimed_once_and_settles_on_ranking() {
    let ledger = TuneLedger::new(false);
    let key = sample_key(128);
    let deadline = Instant::now() + Duration::from_secs(5);
    ledger.set_phase(TunePhase::Tune);
    ledger.set_target(key.clone(), deadline);

    assert!(!ledger.target_settled());

    let first = ledger.observe(&key, 3);
    let second = ledger.observe(&key, 3);
    assert!(matches!(first, Observed::Tune { .. }));
    assert!(matches!(second, Observed::Idle));

    let winner = AccumulateCandidate::Thin32x8.name();
    let ranking = sample_ranking(winner, 100, 200);
    ledger.record_ranking(key.clone(), ranking, 0x1234_5678);

    assert!(ledger.target_settled());
    assert_eq!(ledger.entries_hashes().get(&key), Some(&0x1234_5678));
    assert!(matches!(ledger.choice(&key), LedgerChoice::Named(name) if name == winner));
}

#[test]
fn recording_failure_clears_plan_and_entries_hash() {
    let ledger = TuneLedger::new(false);
    let key = sample_key(256);
    let winner = AccumulateCandidate::Thin32x8.name();
    let mut plan = KernelPlan::baseline();
    plan.insert(key.clone(), winner);
    ledger.seed(&plan);

    let ranking = sample_ranking(winner, 100, 200);
    ledger.record_ranking(key.clone(), ranking, 0xabcd);
    ledger.record_failure(key.clone());

    assert!(ledger.failed().contains(&key));
    assert!(!ledger.entries_hashes().contains_key(&key));
    assert!(matches!(ledger.choice(&key), LedgerChoice::Baseline));
}

#[test]
fn census_entries_accumulate_and_reset_on_take() {
    let ledger = TuneLedger::new(false);
    let key = sample_key(64);
    ledger.set_phase(TunePhase::Census);

    let observed = ledger.observe(&key, 4);
    assert!(matches!(observed, Observed::Census));

    ledger.add_census(&key, 4, Duration::from_micros(120));
    ledger.add_census(&key, 4, Duration::from_micros(180));

    let taken = ledger.take_census();
    let entry = taken.get(&key).expect("census entry exists");
    assert_eq!(entry.launches, 2);
    assert_eq!(entry.total, Duration::from_micros(300));
    assert_eq!(entry.candidates, 4);
    assert!(ledger.take_census().is_empty());
}

#[test]
fn candidate_failures_and_prebuild_budget_are_tracked_per_key() {
    let ledger = TuneLedger::new(true);
    let key = sample_key(96);
    ledger.set_search_mode(SearchMode::Exhaustive);
    ledger.begin_prebuild_pass(Duration::from_millis(500));

    assert!(ledger.deterministic());
    assert_eq!(ledger.search_mode(), SearchMode::Exhaustive);
    assert_eq!(ledger.prebuild_left(), Duration::from_millis(500));

    ledger.add_prebuild(&key, Duration::from_millis(120));
    ledger.record_candidate_failure(&key, "f16_variant", "missing f16".to_string());

    assert_eq!(ledger.prebuild_time(), Duration::from_millis(120));
    assert_eq!(ledger.prebuild_left(), Duration::from_millis(380));
    assert_eq!(
        ledger.prebuild_times().get(&key),
        Some(&Duration::from_millis(120))
    );
    assert_eq!(
        ledger.candidate_failure(&key, "f16_variant").as_deref(),
        Some("missing f16")
    );
    assert_eq!(ledger.failed_candidates(&key).len(), 1);
}

#[test]
fn ledger_result_round_trips_entries_hashes_through_tune_store_v7() {
    let client = test_gpu_client();
    let identity = DeviceIdentity::from_gpu_client(&client);
    let temp = TempDir::new().expect("temp dir");
    let store = TuneStore::at(temp.path());

    let ledger = TuneLedger::new(false);
    let key_a = sample_key(128);
    let key_b = sample_key(256);
    let winner = AccumulateCandidate::Thin32x8.name();
    let ranking_a = sample_ranking(winner, 100, 200);
    let ranking_b = sample_ranking(winner, 90, 200);

    ledger.record_ranking(key_a.clone(), ranking_a, 0x1111);
    ledger.record_ranking(key_b.clone(), ranking_b, 0x2222);

    let saved = ledger.result();
    store.save(&identity, &saved).expect("save v7 store");

    let mut current_hashes = BTreeMap::new();
    current_hashes.insert(key_a.clone(), 0x1111);
    current_hashes.insert(key_b.clone(), 0x9999);

    let loaded = store.load_for_hashes(&identity, &current_hashes);
    assert!(loaded.sites.contains_key(&key_a));
    assert_eq!(loaded.entries_hashes.get(&key_a), Some(&0x1111));
    assert!(!loaded.sites.contains_key(&key_b));
}
