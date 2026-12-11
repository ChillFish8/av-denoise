use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use tempfile::TempDir;

use crate::testing::test_gpu_client;
use crate::tune::ledger::{LedgerChoice, Observed};
use crate::tune::sites::AccumulateCandidate;
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    DeviceIdentity,
    FidelityClass,
    GpuTuneLedger,
    KernelPlan,
    SearchMode,
    SiteCandidate,
    SiteKey,
    SiteRanking,
    TunePhase,
    TuneStore,
};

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
    let ledger = GpuTuneLedger::new(false);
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
    let ledger = GpuTuneLedger::new(false);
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
    let ledger = GpuTuneLedger::new(false);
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
    let ledger = GpuTuneLedger::new(true);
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

    let ledger = GpuTuneLedger::new(false);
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
