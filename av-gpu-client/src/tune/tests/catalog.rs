use std::collections::BTreeMap;

use crate::tune::store::{now_secs, remember};
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    DeviceIdentity,
    FidelityClass,
    PipelineProfile,
    ProfileRanking,
    ProfileRecord,
    SiteKey,
    SiteRanking,
    TUNE_TOUCH_INTERVAL_SECS,
    TuneResult,
    TuneStore,
    reload_with_catalog,
};

fn test_identity(tag: &str) -> DeviceIdentity {
    DeviceIdentity {
        backend: "vulkan".to_string(),
        adapter: format!("Catalog Test Adapter {tag}"),
        vendor_id: 0x10DE,
        device_id: 0x25A0,
        driver: "test driver 1.0".to_string(),
        os: "linux".to_string(),
        subgroup_size: 32,
        compute_capability: None,
    }
}

fn site_ranking(site: &str) -> SiteRanking {
    SiteRanking {
        candidates: vec![CandidateRecord {
            name: "baseline".to_string(),
            fidelity: FidelityClass::Exact,
            baseline: true,
            median_ns: 1_000,
            samples: 20,
        }],
        partial: false,
        progress: CompileProgress::default(),
        identity: format!("{site}|exact"),
        search: None,
    }
}

fn complete_profile(sites: Vec<SiteKey>) -> ProfileRanking {
    ProfileRanking {
        complete: true,
        profiles: vec![ProfileRecord {
            profile: PipelineProfile::Baseline,
            median_frame_ns: 20_000_000,
            blocks: 2,
        }],
        sites,
    }
}

fn catalog_from(entries: &[(&str, u64)]) -> BTreeMap<String, u64> {
    entries
        .iter()
        .map(|&(site, hash)| (site.to_string(), hash))
        .collect()
}

fn all_known(_site: &str, _name: &str) -> bool {
    true
}

#[test]
fn legacy_v7_store_without_site_catalog_loads_and_invalidates_completeness() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = TuneStore::at(dir.path());
    let device = test_identity("legacy");
    let key_a = SiteKey::builder("site_a", 1920, 1080).build();
    let now = now_secs();

    let mut initial = TuneResult::default();
    initial.sites.insert(key_a.clone(), site_ranking("site_a"));
    initial.entries_hashes.insert(key_a.clone(), 0x1111);
    initial.last_used.insert(key_a.clone(), now);
    initial
        .profiles
        .insert("p1".to_string(), complete_profile(vec![key_a.clone()]));

    let path = store.save_at(&device, &initial, now).expect("save store");
    let raw = std::fs::read_to_string(&path).expect("read store");
    let mut document: serde_json::Value = serde_json::from_str(&raw).expect("parse json");
    let object = document.as_object_mut().expect("top-level object");
    object.remove("site_catalog");
    let stripped = serde_json::to_string_pretty(&document).expect("serialize stripped json");
    std::fs::write(&path, stripped).expect("write stripped store");

    let current = catalog_from(&[("site_a", 0xAAAA)]);
    let loaded = store.load_at_with_catalog(&device, now, all_known, &current);

    assert!(!loaded.sites.contains_key(&key_a));
    assert!(!loaded.entries_hashes.contains_key(&key_a));
    assert!(!loaded.last_used.contains_key(&key_a));
    assert!(!loaded.is_complete(&["p1".to_string()]));
}

#[test]
fn new_site_in_catalog_preserves_existing_sites_and_marks_profiles_incomplete() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = TuneStore::at(dir.path());
    let device = test_identity("new_site");
    let key_a = SiteKey::builder("site_a", 1920, 1080).build();
    let now = now_secs();

    let mut initial = TuneResult::default();
    initial.sites.insert(key_a.clone(), site_ranking("site_a"));
    initial.entries_hashes.insert(key_a.clone(), 0x1111);
    initial.last_used.insert(key_a.clone(), now);
    initial
        .profiles
        .insert("p1".to_string(), complete_profile(vec![key_a.clone()]));
    initial.site_catalog = catalog_from(&[("site_a", 0xAAAA)]);

    store.save_at(&device, &initial, now).expect("save store");

    let upgraded = catalog_from(&[("site_a", 0xAAAA), ("site_b", 0xBBBB)]);
    let loaded = store.load_at_with_catalog(&device, now, all_known, &upgraded);

    assert!(loaded.is_settled(&key_a));
    assert_eq!(loaded.entries_hashes.get(&key_a), Some(&0x1111));
    assert!(!loaded.is_complete(&["p1".to_string()]));
}

#[test]
fn changed_site_hash_drops_only_affected_site_and_only_dependent_profiles() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = TuneStore::at(dir.path());
    let device = test_identity("changed_hash");
    let key_a = SiteKey::builder("site_a", 1920, 1080).build();
    let key_b = SiteKey::builder("site_b", 1920, 1080).build();
    let now = now_secs();

    let mut initial = TuneResult::default();
    initial.sites.insert(key_a.clone(), site_ranking("site_a"));
    initial.sites.insert(key_b.clone(), site_ranking("site_b"));
    initial.entries_hashes.insert(key_a.clone(), 0x1111);
    initial.entries_hashes.insert(key_b.clone(), 0x2222);
    initial.last_used.insert(key_a.clone(), now);
    initial.last_used.insert(key_b.clone(), now);
    initial
        .profiles
        .insert("p1".to_string(), complete_profile(vec![key_a.clone()]));
    initial
        .profiles
        .insert("p2".to_string(), complete_profile(vec![key_b.clone()]));
    initial.site_catalog = catalog_from(&[("site_a", 0xAAAA), ("site_b", 0xBBBB)]);

    store.save_at(&device, &initial, now).expect("save store");

    let changed = catalog_from(&[("site_a", 0x9999), ("site_b", 0xBBBB)]);
    let loaded = store.load_at_with_catalog(&device, now, all_known, &changed);

    assert!(!loaded.sites.contains_key(&key_a));
    assert!(!loaded.entries_hashes.contains_key(&key_a));
    assert!(loaded.is_settled(&key_b));
    assert_eq!(loaded.entries_hashes.get(&key_b), Some(&0x2222));
    assert!(!loaded.is_complete(&["p1".to_string()]));
    assert!(loaded.is_complete(&["p2".to_string()]));
}

#[test]
fn matching_site_catalog_stays_complete_and_round_trips_through_touch_used() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = TuneStore::at(dir.path());
    let device = test_identity("touch_round_trip");
    let key_a = SiteKey::builder("site_a", 1920, 1080).build();
    let now = now_secs();
    let catalog = catalog_from(&[("site_a", 0xAAAA)]);

    let mut initial = TuneResult::default();
    initial.sites.insert(key_a.clone(), site_ranking("site_a"));
    initial.last_used.insert(key_a.clone(), now);
    initial
        .profiles
        .insert("p1".to_string(), complete_profile(vec![key_a.clone()]));
    initial.site_catalog = catalog.clone();

    store.save_at(&device, &initial, now).expect("save store");

    let later = now + TUNE_TOUCH_INTERVAL_SECS;
    let touched = store.touch_used_at(&device, std::slice::from_ref(&key_a), later);
    assert!(touched);

    let loaded = store.load_at_with_catalog(&device, later, all_known, &catalog);
    assert_eq!(loaded.site_catalog, catalog);
    assert!(loaded.is_complete(&["p1".to_string()]));
    assert_eq!(loaded.last_used.get(&key_a), Some(&later));
}

#[test]
fn interleaved_multi_profile_save_keeps_untuned_profile_incomplete() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = TuneStore::at(dir.path());
    let device = test_identity("interleaved");
    let key_nlm = SiteKey::builder("nlm_window", 1920, 1080).build();
    let key_collab = SiteKey::builder("collab_search", 1920, 1080).build();
    let now = now_secs();

    let mut initial = TuneResult::default();
    initial.sites.insert(key_nlm.clone(), site_ranking("nlm_window"));
    initial
        .sites
        .insert(key_collab.clone(), site_ranking("collab_search"));
    initial.last_used.insert(key_nlm.clone(), now);
    initial.last_used.insert(key_collab.clone(), now);
    initial
        .profiles
        .insert("nlmeans".to_string(), complete_profile(vec![key_nlm.clone()]));
    initial
        .profiles
        .insert("nl4d".to_string(), complete_profile(vec![key_collab.clone()]));
    initial.site_catalog = catalog_from(&[("nlm_window", 0x1111), ("collab_search", 0x2222)]);

    store.save_at(&device, &initial, now).expect("save initial store");

    let upgraded = catalog_from(&[
        ("nlm_window", 0x1111),
        ("collab_search", 0x3333),
        ("motion_new", 0x4444),
    ]);

    // Step 1: nlmeans loads, reconciles, re-completes only nlmeans, and saves the new catalog.
    let mut after_nlmeans = store.load_at_with_catalog(&device, now, all_known, &upgraded);
    assert!(after_nlmeans.is_settled(&key_nlm));
    assert!(!after_nlmeans.sites.contains_key(&key_collab));
    assert!(!after_nlmeans.is_complete(&["nlmeans".to_string()]));
    assert!(!after_nlmeans.is_complete(&["nl4d".to_string()]));

    after_nlmeans
        .profiles
        .insert("nlmeans".to_string(), complete_profile(vec![key_nlm.clone()]));
    after_nlmeans.site_catalog = upgraded.clone();
    store
        .save_at(&device, &after_nlmeans, now)
        .expect("save after nlmeans");

    // Step 2: nl4d loads next and must still see itself as incomplete with collab_search missing.
    let for_nl4d = store.load_at_with_catalog(&device, now, all_known, &upgraded);
    assert!(for_nl4d.is_complete(&["nlmeans".to_string()]));
    assert!(!for_nl4d.is_complete(&["nl4d".to_string()]));
    assert!(!for_nl4d.sites.contains_key(&key_collab));

    // Also verify reload_with_catalog(None, ...) reconciles in-memory remembered results.
    let mem_device = test_identity("in_memory_reload");
    remember(None, &mem_device, &initial);
    let reconciled = reload_with_catalog(None, &mem_device, all_known, &upgraded);
    assert!(reconciled.is_settled(&key_nlm));
    assert!(!reconciled.sites.contains_key(&key_collab));
    assert!(!reconciled.is_complete(&["nlmeans".to_string()]));
    assert!(!reconciled.is_complete(&["nl4d".to_string()]));
}
