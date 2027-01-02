use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::lockfile::open_lock_file;
use crate::tune::store::{FORMAT_VERSION, now_secs, remember, resolve};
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
    StoreError,
    TUNE_TOUCH_INTERVAL_SECS,
    TUNE_TTL_SECS,
    TuneResult,
    TuneStore,
    prune_expired,
    remembered,
};

fn identity() -> DeviceIdentity {
    DeviceIdentity {
        backend: "vulkan".to_string(),
        adapter: "Test Adapter".to_string(),
        vendor_id: 0x1002,
        device_id: 0x7551,
        driver: "test driver 1.0".to_string(),
        os: "linux".to_string(),
        subgroup_size: 32,
        compute_capability: None,
    }
}

fn sample_result() -> TuneResult {
    let mut result = TuneResult::default();
    let key = SiteKey::builder("nlm_window", 1920, 1080).param("pr", 2).build();
    let ranking = SiteRanking {
        candidates: vec![
            CandidateRecord {
                name: "32x16".to_string(),
                fidelity: FidelityClass::Exact,
                baseline: false,
                median_ns: 800,
                samples: 40,
            },
            CandidateRecord {
                name: "32x8".to_string(),
                fidelity: FidelityClass::Exact,
                baseline: true,
                median_ns: 1000,
                samples: 40,
            },
        ],
        partial: false,
        progress: CompileProgress::default(),
        identity: "nlm_window|exact 1920x1080".to_string(),
        search: None,
    };
    let profile_sites = vec![key.clone()];
    let now = now_secs();
    result.last_used.insert(key.clone(), now);
    result.sites.insert(key, ranking);

    let profiles = ProfileRanking {
        complete: true,
        profiles: vec![ProfileRecord {
            profile: PipelineProfile::Baseline,
            median_frame_ns: 30_000_000,
            blocks: 3,
        }],
        sites: profile_sites,
    };
    result.profiles.insert("luma".to_string(), profiles);
    result
}

#[test]
fn a_saved_result_loads_back_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();

    let path = store.save(&device, &result).expect("the save succeeds");
    let loaded = store.load(&device);

    assert_eq!(path, store.path_for(&device));
    assert_eq!(loaded, result);
}

#[test]
fn failed_keys_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let mut result = sample_result();
    let failed_key = SiteKey::builder("collab", 1280, 720).param("pr", 1).build();
    let now = now_secs();
    result.last_used.insert(failed_key.clone(), now);
    result.failed.insert(failed_key);

    store.save(&device, &result).expect("the save succeeds");
    let loaded = store.load(&device);

    assert_eq!(loaded.failed, result.failed);
    assert_eq!(loaded, result);
}

#[test]
fn a_file_without_failed_keys_loads_with_none() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&text).unwrap();
    document.as_object_mut().unwrap().remove("failed");
    let stripped = serde_json::to_string_pretty(&document).unwrap();
    std::fs::write(&path, stripped).unwrap();

    let loaded = store.load(&device);

    assert!(loaded.failed.is_empty());
    assert_eq!(loaded, result);
}

#[test]
fn partial_rankings_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let mut result = sample_result();
    for ranking in result.sites.values_mut() {
        ranking.partial = true;
    }

    store.save(&device, &result).expect("the save succeeds");
    let loaded = store.load(&device);

    assert!(loaded.sites.values().all(|ranking| ranking.partial));
    assert_eq!(loaded, result);
}

#[test]
fn the_candidates_a_partial_key_has_left_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let mut result = sample_result();
    for ranking in result.sites.values_mut() {
        ranking.partial = true;
        ranking.progress = CompileProgress { left: 9, total: 26 };
    }

    store.save(&device, &result).expect("the save succeeds");
    let loaded = store.load(&device);

    assert_eq!(loaded, result);
}

#[test]
fn a_file_without_progress_or_profile_sites_still_loads() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let mut result = sample_result();
    for ranking in result.sites.values_mut() {
        ranking.partial = true;
        ranking.progress = CompileProgress { left: 9, total: 26 };
    }

    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&text).unwrap();
    let file = document.as_object_mut().unwrap();
    file.remove("progress");
    file.remove("identities");
    let profiles = file["profiles"].as_object_mut().unwrap();
    for profile in profiles.values_mut() {
        profile.as_object_mut().unwrap().remove("sites");
    }

    let stripped = serde_json::to_string_pretty(&document).unwrap();
    std::fs::write(&path, stripped).unwrap();

    let loaded = store.load(&device);

    assert!(loaded.sites.values().all(|ranking| ranking.partial));
    assert!(
        loaded
            .sites
            .values()
            .all(|ranking| ranking.progress == CompileProgress::default())
    );
    assert!(loaded.sites.values().all(|ranking| ranking.identity.is_empty()));
    assert!(loaded.profiles.values().all(|profile| profile.sites.is_empty()));
}

#[test]
fn a_file_without_partial_keys_loads_every_ranking_as_full() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&text).unwrap();
    document.as_object_mut().unwrap().remove("partial");
    let stripped = serde_json::to_string_pretty(&document).unwrap();
    std::fs::write(&path, stripped).unwrap();

    let loaded = store.load(&device);

    assert!(loaded.sites.values().all(|ranking| !ranking.partial));
    assert_eq!(loaded, result);
}

#[test]
fn the_file_is_named_by_the_identity_hash() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let hash = device.identity_hash();

    let path = store.path_for(&device);

    assert_eq!(path, dir.path().join(format!("{hash}.json")));
}

#[test]
fn a_save_leaves_no_temporary_file_behind() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();

    store.save(&device, &result).expect("the first save succeeds");
    store
        .save(&device, &result)
        .expect("a save over an existing file succeeds");
    let names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();

    assert_eq!(names.len(), 1, "{names:?}");
}

#[test]
fn a_missing_file_loads_an_empty_result() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());

    let loaded = store.load(&identity());

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_corrupt_file_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let path = store.path_for(&device);
    std::fs::write(&path, b"{ this is not json").unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn another_format_version_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let current = format!("\"format_version\": {FORMAT_VERSION}");
    let bumped = text.replace(&current, "\"format_version\": 999");
    std::fs::write(&path, bumped).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn unknown_candidate_names_drop_their_key() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let renamed = text.replace("\"32x16\"", "\"64x64\"");
    std::fs::write(&path, renamed).unwrap();

    let loaded = store.load_with_filter(&device, |site, name| {
        site == "nlm_window" && (name == "32x16" || name == "32x8")
    });

    let profile_keys = ["luma".to_string()];

    assert!(
        loaded.sites.is_empty(),
        "the key naming an unknown candidate is tuned again"
    );
    assert_eq!(loaded.profiles.len(), 1);
    assert!(!loaded.is_complete(&profile_keys), "the next run tunes again");
}

#[test]
fn unknown_fidelity_names_drop_their_key() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let renamed = text.replace("\"fidelity\": \"exact\"", "\"fidelity\": \"mystery\"");
    std::fs::write(&path, renamed).unwrap();

    let loaded = store.load(&device);

    let profile_keys = ["luma".to_string()];

    assert!(
        loaded.sites.is_empty(),
        "the key naming an unknown fidelity is tuned again"
    );
    assert_eq!(loaded.profiles.len(), 1);
    assert!(!loaded.is_complete(&profile_keys), "the next run tunes again");
}

#[test]
fn a_store_with_only_known_keys_stays_complete() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    store.save(&device, &result).unwrap();

    let loaded = store.load(&device);

    let profile_keys = ["luma".to_string()];
    assert!(loaded.is_complete(&profile_keys));
}

#[test]
fn clearing_removes_only_this_devices_file() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let mut other = identity();
    other.adapter = "Other Adapter".to_string();
    let result = sample_result();
    store.save(&device, &result).unwrap();
    store.save(&other, &result).unwrap();

    let removed = store.clear(&device).unwrap();
    let removed_again = store.clear(&device).unwrap();

    assert!(removed);
    assert!(!removed_again);
    assert!(store.path_for(&other).exists());
}

/// With no store there is nowhere to read from, and a result still has to reach every engine in the run.
#[test]
fn results_are_remembered_without_a_store() {
    let mut device = identity();
    device.adapter = "Remembered Without A Store".to_string();
    let result = sample_result();

    assert_eq!(remembered(None, &device), None);
    remember(None, &device, &result);

    assert_eq!(remembered(None, &device), Some(result.clone()));
    assert_eq!(resolve(None, &device), result);
}

#[test]
fn results_are_cached_per_store_directory() {
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let device = identity();
    let result = sample_result();

    remember(Some(first.path()), &device, &result);

    assert_eq!(resolve(Some(first.path()), &device), result);
    assert_eq!(resolve(Some(second.path()), &device), TuneResult::default());
}

#[test]
fn saving_into_a_file_path_reports_an_io_error() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let store = TuneStore::at(file.path());

    let saved = store.save(&identity(), &sample_result());

    assert!(matches!(saved, Err(StoreError::Io { .. })));
}

#[test]
fn a_file_for_another_identity_loads_empty() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let mut other = identity();
    other.adapter = "Other Adapter".to_string();
    let other_path = store.save(&other, &sample_result()).unwrap();
    std::fs::rename(&other_path, store.path_for(&device)).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_profile_key_without_its_baseline_record_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let path = store.save(&device, &sample_result()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let renamed = text.replace("\"profile\": \"baseline\"", "\"profile\": \"mystery\"");
    std::fs::write(&path, renamed).unwrap();

    let loaded = store.load(&device);

    assert!(loaded.profiles.is_empty(), "the profile key is compared again");
    assert_eq!(
        loaded.sites,
        sample_result().sites,
        "the rest of the file still decodes"
    );
}

/// A stored profile ranking with a split record at `split_millis`, beside a baseline at 100 ms.
fn profile_result(split_millis: u64) -> TuneResult {
    let mut result = sample_result();
    let split = ProfileRecord {
        profile: PipelineProfile::SplitSearch,
        median_frame_ns: split_millis * 1_000_000,
        blocks: 3,
    };
    let ranking = result.profiles.get_mut("luma").unwrap();
    ranking.profiles[0].median_frame_ns = 100_000_000;
    ranking.profiles.push(split);

    result
}

/// Saves `result` with a `packed_atomics` record at `packed_millis` added to its luma ranking.
fn save_with_packed_record(
    store: &TuneStore,
    device: &DeviceIdentity,
    result: &TuneResult,
    packed_millis: u64,
) {
    let path = store.save(device, result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&text).unwrap();
    let packed = serde_json::json!({
        "profile": "packed_atomics",
        "median_frame_ns": packed_millis * 1_000_000,
        "blocks": 3,
    });
    let ranking = document["profiles"]["luma"]["ranking"].as_array_mut().unwrap();
    ranking.push(packed);

    let edited = serde_json::to_string_pretty(&document).unwrap();
    std::fs::write(&path, edited).unwrap();
}

#[test]
fn a_stored_packed_atomics_profile_is_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let profile_keys = ["luma".to_string()];

    let packed_lost = profile_result(85);
    save_with_packed_record(&store, &device, &packed_lost, 90);
    let loaded = store.load(&device);

    assert_eq!(loaded, packed_lost, "only the packed record is skipped");
    assert!(loaded.is_complete(&profile_keys));
    assert_eq!(loaded.profile_for("luma", false), PipelineProfile::SplitSearch);

    let packed_won = profile_result(99);
    save_with_packed_record(&store, &device, &packed_won, 80);
    let loaded = store.load(&device);

    assert_eq!(loaded, packed_won, "only the packed record is skipped");
    assert!(loaded.is_complete(&profile_keys));
    assert_eq!(loaded.profile_for("luma", false), PipelineProfile::Baseline);
}

#[test]
fn a_failed_rename_removes_the_temporary_file() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    std::fs::create_dir(store.path_for(&device)).unwrap();

    let saved = store.save(&device, &sample_result());

    assert!(saved.is_err());
    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| name.to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn an_older_layout_of_another_version_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let path = store.path_for(&device);
    std::fs::write(&path, br#"{ "format_version": 1, "plans": {} }"#).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_version_two_store_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let current = format!("\"format_version\": {FORMAT_VERSION}");
    let version_two = text.replace(&current, "\"format_version\": 2");
    let old_key = version_two.replace("|pr=2", "|stored=2|pr=2");
    assert!(old_key.contains("stored=2"));
    std::fs::write(&path, old_key).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_version_three_store_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let current = format!("\"format_version\": {FORMAT_VERSION}");
    let version_three = text.replace(&current, "\"format_version\": 3");
    std::fs::write(&path, version_three).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_version_four_store_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let current = format!("\"format_version\": {FORMAT_VERSION}");
    let version_four = text.replace(&current, "\"format_version\": 4");
    std::fs::write(&path, version_four).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_version_five_store_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let current = format!("\"format_version\": {FORMAT_VERSION}");
    let version_five = text.replace(&current, "\"format_version\": 5");
    std::fs::write(&path, version_five).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_version_six_store_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let current = format!("\"format_version\": {FORMAT_VERSION}");
    let version_six = text.replace(&current, "\"format_version\": 6");
    std::fs::write(&path, version_six).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn a_version_seven_store_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let result = sample_result();
    let path = store.save(&device, &result).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let current = format!("\"format_version\": {FORMAT_VERSION}");
    let version_seven = text.replace(&current, "\"format_version\": 7");
    std::fs::write(&path, version_seven).unwrap();

    let loaded = store.load(&device);

    assert_eq!(loaded, TuneResult::default());
}

#[test]
fn entries_hashes_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let mut result = sample_result();
    let key = result.sites.keys().next().unwrap().clone();
    result.entries_hashes.insert(key, 0xdead_beef_cafe_babe);

    store.save(&device, &result).expect("the save succeeds");
    let loaded = store.load(&device);

    assert_eq!(loaded, result);
}

fn two_site_result() -> (TuneResult, SiteKey, SiteKey) {
    let mut result = TuneResult::default();
    let luma_key = SiteKey::builder("nlm_window", 1920, 1080).param("pr", 2).build();
    let chroma_key = SiteKey::builder("nlm_window", 960, 540).param("pr", 2).build();

    let make_ranking = |label: &str| SiteRanking {
        candidates: vec![
            CandidateRecord {
                name: "32x16".to_string(),
                fidelity: FidelityClass::Exact,
                baseline: false,
                median_ns: 800,
                samples: 40,
            },
            CandidateRecord {
                name: "32x8".to_string(),
                fidelity: FidelityClass::Exact,
                baseline: true,
                median_ns: 1000,
                samples: 40,
            },
        ],
        partial: false,
        progress: CompileProgress::default(),
        identity: label.to_string(),
        search: None,
    };

    result.sites.insert(luma_key.clone(), make_ranking("luma"));
    result.sites.insert(chroma_key.clone(), make_ranking("chroma"));
    result
        .entries_hashes
        .insert(luma_key.clone(), 0x1111_2222_3333_4444);
    result
        .entries_hashes
        .insert(chroma_key.clone(), 0x5555_6666_7777_8888);

    let luma_profile = ProfileRanking {
        complete: true,
        profiles: vec![ProfileRecord {
            profile: PipelineProfile::Baseline,
            median_frame_ns: 30_000_000,
            blocks: 3,
        }],
        sites: vec![luma_key.clone()],
    };
    let chroma_profile = ProfileRanking {
        complete: true,
        profiles: vec![ProfileRecord {
            profile: PipelineProfile::Baseline,
            median_frame_ns: 15_000_000,
            blocks: 3,
        }],
        sites: vec![chroma_key.clone()],
    };

    result.profiles.insert("luma".to_string(), luma_profile);
    result.profiles.insert("chroma".to_string(), chroma_profile);

    (result, luma_key, chroma_key)
}

#[test]
fn load_for_hashes_drops_only_mismatched_sites_and_marks_dependent_profiles_incomplete() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let (result, luma_key, chroma_key) = two_site_result();
    store.save(&device, &result).expect("the save succeeds");

    let mut current_hashes = BTreeMap::new();
    current_hashes.insert(luma_key.clone(), 0x9999_aaaa_bbbb_cccc);
    current_hashes.insert(chroma_key.clone(), 0x5555_6666_7777_8888);

    let loaded = store.load_for_hashes(&device, &current_hashes);

    assert!(!loaded.sites.contains_key(&luma_key));
    assert!(!loaded.entries_hashes.contains_key(&luma_key));
    assert!(loaded.sites.contains_key(&chroma_key));
    assert_eq!(
        loaded.entries_hashes.get(&chroma_key),
        Some(&0x5555_6666_7777_8888)
    );
    assert!(!loaded.profiles["luma"].complete);
    assert!(loaded.profiles["chroma"].complete);
    assert!(!loaded.is_complete(&["luma".to_string()]));
    assert!(loaded.is_complete(&["chroma".to_string()]));
}

#[test]
fn load_for_hashes_drops_site_missing_stored_hash() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let (mut result, luma_key, chroma_key) = two_site_result();
    result.entries_hashes.remove(&luma_key);
    store.save(&device, &result).expect("the save succeeds");

    let mut current_hashes = BTreeMap::new();
    current_hashes.insert(luma_key.clone(), 0x1111_2222_3333_4444);

    let loaded = store.load_for_hashes(&device, &current_hashes);

    assert!(!loaded.sites.contains_key(&luma_key));
    assert!(loaded.sites.contains_key(&chroma_key));
    assert!(!loaded.profiles["luma"].complete);
    assert!(loaded.profiles["chroma"].complete);
}

#[test]
fn merge_updates_and_preserves_entries_hashes() {
    let (mut base, luma_key, chroma_key) = two_site_result();

    let mut newer = TuneResult::default();
    let updated_luma = base.sites[&luma_key].clone();
    newer.sites.insert(luma_key.clone(), updated_luma);
    newer
        .entries_hashes
        .insert(luma_key.clone(), 0xaaaa_bbbb_cccc_dddd);

    let mut partial_chroma = base.sites[&chroma_key].clone();
    partial_chroma.partial = true;
    newer.sites.insert(chroma_key.clone(), partial_chroma);
    newer
        .entries_hashes
        .insert(chroma_key.clone(), 0x0000_0000_0000_0001);

    base.merge(newer);

    assert_eq!(base.entries_hashes.get(&luma_key), Some(&0xaaaa_bbbb_cccc_dddd));
    assert_eq!(base.entries_hashes.get(&chroma_key), Some(&0x5555_6666_7777_8888));

    let mut failed = TuneResult::default();
    failed.failed.insert(luma_key.clone());
    base.merge(failed);

    assert!(!base.entries_hashes.contains_key(&luma_key));
}

#[test]
fn retain_known_with_drops_entries_hashes_for_dropped_sites() {
    let (mut result, luma_key, chroma_key) = two_site_result();
    let removed_key = luma_key.clone();
    result.sites.get_mut(&removed_key).unwrap().candidates[0].name = "unknown_candidate".to_string();

    let dropped = result.retain_known_with(|_, candidate| candidate != "unknown_candidate");

    assert_eq!(dropped, 1);
    assert!(!result.entries_hashes.contains_key(&luma_key));
    assert_eq!(
        result.entries_hashes.get(&chroma_key),
        Some(&0x5555_6666_7777_8888)
    );
}

#[test]
fn ttl_pruning_drops_expired_keys_and_dependent_profiles_preserving_fresh_keys() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let (mut result, luma_key, chroma_key) = two_site_result();

    let base_time: u64 = 1_700_000_000;
    let expired_time = base_time - TUNE_TTL_SECS - 1;
    let fresh_time = base_time - TUNE_TTL_SECS + 60;

    result.last_used.insert(luma_key.clone(), expired_time);
    result.last_used.insert(chroma_key.clone(), fresh_time);

    // Direct prune_expired check
    let mut direct = result.clone();
    let pruned = prune_expired(&mut direct, base_time, TUNE_TTL_SECS);
    assert_eq!(pruned, 1);
    assert!(!direct.sites.contains_key(&luma_key));
    assert!(!direct.entries_hashes.contains_key(&luma_key));
    assert!(!direct.last_used.contains_key(&luma_key));
    assert!(!direct.profiles.contains_key("luma"));
    assert!(direct.sites.contains_key(&chroma_key));
    assert!(direct.profiles.contains_key("chroma"));
    assert!(direct.profiles["chroma"].complete);

    // Save at earlier timestamp when both keys are fresh, then load after luma expires.
    store.save_at(&device, &result, expired_time + 10).unwrap();
    let loaded = store.load_at(&device, base_time, |_, _| true);
    assert!(!loaded.sites.contains_key(&luma_key));
    assert!(!loaded.profiles.contains_key("luma"));
    assert!(loaded.sites.contains_key(&chroma_key));
    assert!(loaded.profiles.contains_key("chroma"));

    // Saving at base_time also prunes expired keys before writing to disk.
    store.save_at(&device, &result, base_time).unwrap();
    let reloaded = store.load_at(&device, base_time, |_, _| true);
    assert!(!reloaded.sites.contains_key(&luma_key));
    assert!(!reloaded.profiles.contains_key("luma"));
    assert!(reloaded.sites.contains_key(&chroma_key));
    assert!(reloaded.profiles.contains_key("chroma"));
}

#[test]
fn touch_used_throttles_within_24h_and_preserves_concurrent_keys_after_24h() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let (mut initial, luma_key, chroma_key) = two_site_result();

    let t0: u64 = 1_700_000_000;
    initial.last_used.insert(luma_key.clone(), t0);
    initial.last_used.insert(chroma_key.clone(), t0);
    store.save_at(&device, &initial, t0).unwrap();

    // Within 24h: must not rewrite disk.
    let within_24h = t0 + TUNE_TOUCH_INTERVAL_SECS - 1;
    let rewrote_early = store.touch_used_at(&device, std::slice::from_ref(&luma_key), within_24h);
    assert!(!rewrote_early, "fresh key within 24h must not rewrite the file");

    // Simulate another process adding a third key on disk concurrently.
    let concurrent_key = SiteKey::builder("other_site", 640, 480).build();
    let mut on_disk = initial.clone();
    on_disk
        .sites
        .insert(concurrent_key.clone(), initial.sites[&luma_key].clone());
    on_disk.last_used.insert(concurrent_key.clone(), t0 + 100);
    store.save_at(&device, &on_disk, t0 + 100).unwrap();

    // After 24h: updates last_used for luma_key and preserves concurrent_key on disk.
    let after_24h = t0 + TUNE_TOUCH_INTERVAL_SECS + 10;
    let rewrote_stale = store.touch_used_at(&device, std::slice::from_ref(&luma_key), after_24h);
    assert!(rewrote_stale, "stale key older than 24h must rewrite the file");

    let reloaded = store.load_at(&device, after_24h, |_, _| true);
    assert_eq!(reloaded.last_used.get(&luma_key), Some(&after_24h));
    assert_eq!(reloaded.last_used.get(&chroma_key), Some(&t0));
    assert!(
        reloaded.sites.contains_key(&concurrent_key),
        "concurrently added key on disk must be preserved"
    );

    // Calling again immediately hits the in-memory fast path with zero disk writes.
    let rewrote_again = store.touch_used_at(&device, std::slice::from_ref(&luma_key), after_24h + 60);
    assert!(!rewrote_again);
}

#[test]
fn touch_used_skips_silently_when_tune_lock_is_held() {
    let dir = tempfile::tempdir().unwrap();
    let store = TuneStore::at(dir.path());
    let device = identity();
    let (mut initial, luma_key, chroma_key) = two_site_result();

    let t0: u64 = 1_700_000_000;
    initial.last_used.insert(luma_key.clone(), t0);
    initial.last_used.insert(chroma_key.clone(), t0);
    store.save_at(&device, &initial, t0).unwrap();

    // Hold tune.lock exclusively from another handle.
    let lock_path = dir.path().join("tune.lock");
    let held_lock = open_lock_file(&lock_path).unwrap();
    held_lock.lock().unwrap();

    let after_24h = t0 + TUNE_TOUCH_INTERVAL_SECS + 10;
    let started = Instant::now();
    let rewrote = store.touch_used_at(&device, std::slice::from_ref(&luma_key), after_24h);
    let elapsed = started.elapsed();

    assert!(!rewrote, "touch_used must skip when tune.lock is held");
    assert!(
        elapsed < Duration::from_millis(250),
        "touch_used must not block when tune.lock is held, took {elapsed:?}"
    );

    // Disk file remains untouched.
    let reloaded = store.load_at(&device, after_24h, |_, _| true);
    assert_eq!(reloaded.last_used.get(&luma_key), Some(&t0));

    drop(held_lock);
}
