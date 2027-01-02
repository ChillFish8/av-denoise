use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use av_gpu_client::test_support::tune::{LedgerChoice, Observed};
use tempfile::TempDir;

use super::probe::{ProbeCandidate, ProbeSite, small_device_limits};
use crate::engine::{ChromaLayout, ChromaSiting, EngineSpec, Geometry, SampleFormat};
use crate::nlmeans::{NlmeansAlgorithm, NlmeansOptions};
use crate::options::DenoisingMode;
use crate::testing::test_gpu_client;
use crate::tune::driver::is_tuned_on;
use crate::tune::profile_key::spec_profile_keys;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::sites::site_shader_matchers;
use crate::tune::sites::{
    AccumulateCandidate,
    COLLAB_FILTER,
    COLLAB_FUSED,
    COLLAB_SEARCH,
    CollabVariant,
    FLOW_GUIDE_PREFILTER,
    FLOW_IC_SUBPIXEL,
    FLOW_L0_REFINE,
    FLOW_PM_L1,
    FLOW_PM_REFINE,
    FilterCandidate,
    FlowGuidePrefilterCandidate,
    FlowIcSubpixelCandidate,
    FlowL0RefineCandidate,
    FlowPmL1Candidate,
    FlowPmRefineCandidate,
    NLM_ACCUMULATE,
    NLM_WINDOW,
    SearchVariant,
    WindowCandidate,
    candidate_known,
    site_catalog,
};
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    DeviceIdentity,
    EngineKernels,
    FidelityClass,
    KernelPlan,
    KernelSelector,
    PipelineProfile,
    ProfileRanking,
    ProfileRecord,
    SearchMode,
    SiteCandidate,
    SiteKey,
    SiteRanking,
    TuneLedger,
    TunePhase,
    TuneResult,
    TuneStore,
    TuningConfig,
    TuningMode,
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
    assert_all_known::<FlowGuidePrefilterCandidate>();
    assert_all_known::<FlowIcSubpixelCandidate>();
    assert_all_known::<FlowL0RefineCandidate>();
    assert_all_known::<FlowPmL1Candidate>();
    assert_all_known::<FlowPmRefineCandidate>();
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

    let dropped = result.retain_known_with(candidate_known);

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
    ledger.set_target(other_key);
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
    ledger.set_target(site.key());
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
    ledger.set_target(key.clone());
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
    ledger.set_target(site.key());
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
    ledger.set_target(key.clone());

    let first = ledger.observe(&key, 3);
    let second = ledger.observe(&key, 3);

    assert!(matches!(first, Observed::Tune));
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
    ledger.set_phase(TunePhase::Tune);
    ledger.set_target(key.clone());

    assert!(!ledger.target_settled());

    let first = ledger.observe(&key, 3);
    let second = ledger.observe(&key, 3);
    assert!(matches!(first, Observed::Tune));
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
fn candidate_failures_and_prebuild_times_are_tracked_per_key() {
    let ledger = TuneLedger::new(true);
    let key = sample_key(96);
    ledger.set_search_mode(SearchMode::Exhaustive);
    ledger.begin_prebuild_pass();

    assert!(ledger.deterministic());
    assert_eq!(ledger.search_mode(), SearchMode::Exhaustive);

    ledger.add_prebuild(&key, Duration::from_millis(120));
    ledger.record_candidate_failure(&key, "f16_variant", "missing f16".to_string());

    assert_eq!(ledger.prebuild_time(), Duration::from_millis(120));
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

#[test]
fn site_catalog_covers_every_known_site_with_at_least_one_shader() {
    let catalog = site_catalog();
    let expected_sites = [
        NLM_WINDOW,
        NLM_ACCUMULATE,
        COLLAB_FUSED,
        COLLAB_SEARCH,
        COLLAB_FILTER,
        FLOW_GUIDE_PREFILTER,
        FLOW_IC_SUBPIXEL,
        FLOW_L0_REFINE,
        FLOW_PM_L1,
        FLOW_PM_REFINE,
    ];

    assert_eq!(catalog.len(), expected_sites.len());

    for site in expected_sites {
        assert!(catalog.contains_key(site), "catalog missing {site}");
    }

    assert_all_known::<WindowCandidate>();
    assert_all_known::<AccumulateCandidate>();
    assert_all_known::<CollabVariant>();
    assert_all_known::<SearchVariant>();
    assert_all_known::<FilterCandidate>();
    assert_all_known::<FlowGuidePrefilterCandidate>();
    assert_all_known::<FlowIcSubpixelCandidate>();
    assert_all_known::<FlowL0RefineCandidate>();
    assert_all_known::<FlowPmL1Candidate>();
    assert_all_known::<FlowPmRefineCandidate>();

    #[cfg(any(feature = "vulkan", feature = "metal"))]
    {
        for (site, matches_shader) in site_shader_matchers() {
            let count = crate::gpu::shader_index::ALL
                .iter()
                .filter(|entry| matches_shader(entry.name))
                .count();
            assert!(count >= 1, "site {site} matched no shader in shader_index::ALL");
        }
    }
}

#[test]
fn is_tuned_on_rejects_legacy_complete_store_without_site_catalog() {
    let identity = DeviceIdentity {
        backend: "vulkan".to_string(),
        adapter: "Legacy Store Test Adapter".to_string(),
        vendor_id: 0x10DE,
        device_id: 0x25A0,
        driver: "test driver 1.0".to_string(),
        os: "linux".to_string(),
        subgroup_size: 32,
        compute_capability: None,
    };
    let geometry = Geometry {
        width: 64,
        height: 48,
        chroma: ChromaLayout::Gray,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    };
    let options = NlmeansOptions {
        mode: DenoisingMode::Spacial,
        ..NlmeansOptions::default()
    };
    let specs = vec![EngineSpec::Nlmeans {
        luma: Some(NlmeansAlgorithm::Fast(options)),
        chroma: None,
        geometry,
    }];
    let profile_keys = spec_profile_keys(&specs);
    let key = sample_key(64);
    let winner = AccumulateCandidate::Thin32x8.name();
    let ranking = sample_ranking(winner, 100, 200);

    let mut legacy = TuneResult::default();
    legacy.sites.insert(key.clone(), ranking);
    for profile_key in &profile_keys {
        let profile = ProfileRanking {
            complete: true,
            profiles: vec![ProfileRecord {
                profile: PipelineProfile::Baseline,
                median_frame_ns: 10_000_000,
                blocks: 2,
            }],
            sites: vec![key.clone()],
        };
        legacy.profiles.insert(profile_key.clone(), profile);
    }

    let legacy_dir = TempDir::new().expect("legacy temp dir");
    let legacy_store = TuneStore::at(legacy_dir.path());
    let path = legacy_store.save(&identity, &legacy).expect("save legacy store");
    let text = std::fs::read_to_string(&path).expect("read legacy store");
    let mut document: serde_json::Value = serde_json::from_str(&text).expect("parse legacy json");
    let object = document.as_object_mut().expect("top-level json object");
    object.remove("site_catalog");
    let stripped = serde_json::to_string_pretty(&document).expect("serialize stripped json");
    std::fs::write(&path, stripped).expect("write stripped store");

    let legacy_config = TuningConfig {
        mode: TuningMode::Auto,
        store: Some(legacy_dir.path().to_path_buf()),
        ..TuningConfig::default()
    };
    assert!(!is_tuned_on(&identity, &specs, &legacy_config));

    let stamped_dir = TempDir::new().expect("stamped temp dir");
    let stamped_store = TuneStore::at(stamped_dir.path());
    let mut stamped = legacy;
    stamped.site_catalog = site_catalog().clone();
    stamped_store
        .save(&identity, &stamped)
        .expect("save stamped store");

    let stamped_config = TuningConfig {
        mode: TuningMode::Auto,
        store: Some(stamped_dir.path().to_path_buf()),
        ..TuningConfig::default()
    };
    assert!(is_tuned_on(&identity, &specs, &stamped_config));
}

#[test]
fn tune_request_default_and_debug_reflect_progress_presence() {
    use crate::tune::{TuneProgressCallback, TuneProgressEvent, TuneRequest};

    let default_request = TuneRequest::default();
    assert!(!default_request.force);
    assert_eq!(default_request.mode, SearchMode::Families);
    assert!(default_request.progress.is_none());

    let default_debug = format!("{default_request:?}");
    assert!(default_debug.contains("progress: false"), "{default_debug}");

    let callback: TuneProgressCallback = Arc::new(|_event: TuneProgressEvent| {});
    let with_progress = TuneRequest {
        progress: Some(callback),
        ..TuneRequest::default()
    };
    let progress_debug = format!("{with_progress:?}");
    assert!(progress_debug.contains("progress: true"), "{progress_debug}");
}

#[test]
fn tune_frames_with_tuning_off_notifies_finished() {
    use std::sync::Mutex;

    use crate::tune::{TuneProgressCallback, TuneProgressEvent, TuneRequest, tune_frames};

    let client = test_gpu_client();
    let events: Arc<Mutex<Vec<TuneProgressEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    let callback: TuneProgressCallback = Arc::new(move |event| {
        sink.lock().unwrap().push(event);
    });
    let request = TuneRequest {
        progress: Some(callback),
        ..TuneRequest::default()
    };
    let config = TuningConfig {
        mode: TuningMode::Off,
        ..TuningConfig::default()
    };

    let _report = tune_frames(&client, &[], &[], &config, &request);

    let recorded = events.lock().unwrap().clone();
    assert_eq!(recorded, vec![TuneProgressEvent::Finished]);
}
