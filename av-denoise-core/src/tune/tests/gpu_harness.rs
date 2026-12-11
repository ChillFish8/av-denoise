use std::collections::{BTreeMap, BTreeSet};

use tempfile::TempDir;

use super::fixtures::{H2_INV_NORM, NOISE_OFFSET, RING_FRAMES, hashed_ring};
use super::probe::small_device_limits;
use crate::gpu::{GpuBuffer, GpuClient, shader_index};
use crate::nlmeans::gpu::buckets::WindowBucket;
use crate::nlmeans::gpu::pixel::accumulate_entry;
use crate::nlmeans::gpu::window::{WindowKind, WindowRadii, window_entry};
use crate::nlmeans::gpu::{AccumBuffers, NlmGeometry};
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_NOISE_OFFSET, DERIVED_WORDS};
use crate::testing::test_gpu_client;
use crate::tune::sites::{
    AccumulateCandidate,
    GpuAccumulateSite,
    GpuWindowPass,
    GpuWindowSite,
    NLM_WINDOW,
    WindowCandidate,
};
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    DecideLimits,
    DeviceClass,
    DeviceIdentity,
    DeviceLimits,
    FidelityClass,
    GpuTuneStore,
    GpuVariantSite,
    Legality,
    Sampler,
    SearchMode,
    SiteCandidate,
    SiteKey,
    SiteRanking,
    TimestampSampler,
    TuneResult,
    TuneStore,
    choose,
    entries_hash,
    gpu_legal_candidates,
    priority_for,
    tune_gpu_site,
};

fn upload_derived(client: &GpuClient, h2_field: u32, h2_inv_norm: f32, offset: f32) -> GpuBuffer {
    let mut words = vec![0.0_f32; DERIVED_WORDS as usize];
    words[h2_field as usize] = h2_inv_norm;
    words[DERIVED_NOISE_OFFSET as usize] = offset;
    client.upload_read_only(&words).expect("upload derived")
}

fn make_gpu_window_site(
    client: &GpuClient,
    width: u32,
    height: u32,
    channels: u32,
    patch_radius: u32,
    search_radius: u32,
    pair: bool,
) -> GpuWindowSite {
    let geometry = NlmGeometry {
        width,
        height,
        channels,
    };
    let radii = WindowRadii {
        patch_radius,
        search_radius,
    };
    let ring = hashed_ring(width, height, channels, RING_FRAMES, 11);
    let input = client.upload_read_only(&ring).expect("upload ring");
    let noise = upload_derived(client, DERIVED_H2_INV_NORM, H2_INV_NORM, NOISE_OFFSET);
    let outputs = AccumBuffers::alloc(client, geometry).expect("alloc accum");

    let pass = if pair {
        GpuWindowPass::Pair {
            frame_fwd: 0,
            frame_bwd: 2,
            confidence: None,
        }
    } else {
        let side = 2 * search_radius + 1;
        let offsets_len = (side * side) as usize;
        let offsets_data: Vec<f32> = (0..offsets_len).map(|index| 0.25 * (index % 5) as f32).collect();
        let offsets = client.upload_read_only(&offsets_data).expect("upload offsets");
        GpuWindowPass::Single { offsets }
    };

    GpuWindowSite::new(
        client.clone(),
        pass,
        input,
        None,
        outputs,
        1,
        noise,
        DERIVED_H2_INV_NORM,
        geometry,
        radii,
    )
    .expect("valid radii")
}

fn make_gpu_accumulate_site(client: &GpuClient, width: u32, height: u32, channels: u32) -> GpuAccumulateSite {
    let geometry = NlmGeometry {
        width,
        height,
        channels,
    };
    let ring = hashed_ring(width, height, channels, RING_FRAMES, 7);
    let input = client.upload_read_only(&ring).expect("upload ring");
    let pixels = (width * height) as usize;
    let weights_data = vec![0.5_f32; pixels];
    let weights = client.upload_read_only(&weights_data).expect("upload weights");
    let outputs = AccumBuffers::alloc(client, geometry).expect("alloc accum");

    GpuAccumulateSite {
        client: client.clone(),
        input,
        weights,
        outputs,
        frame: 1,
        q_x: 1,
        q_y: -1,
        geometry,
    }
}

#[test]
fn every_window_candidate_has_an_entry_per_bucket_and_kind() {
    let kinds = [
        WindowKind::Single,
        WindowKind::SingleRef,
        WindowKind::Pair,
        WindowKind::PairRef,
    ];
    let mut mapped = BTreeSet::new();

    for kind in kinds {
        for channels in [1_u32, 2] {
            for &candidate in WindowCandidate::ALL {
                for &bucket in WindowBucket::ALL {
                    let entry = window_entry(kind, channels, candidate, bucket);
                    let inserted = mapped.insert(entry.name);
                    assert!(inserted, "duplicate window entry {}", entry.name);
                }
            }
        }
    }

    let indexed: BTreeSet<&str> = shader_index::ALL
        .iter()
        .map(|entry| entry.name)
        .filter(|name| name.starts_with("nlm_window_"))
        .collect();

    assert_eq!(mapped, indexed);
}

#[test]
fn every_accumulate_candidate_has_an_entry() {
    let mut mapped = BTreeSet::new();

    for channels in [1_u32, 2] {
        for &candidate in AccumulateCandidate::ALL {
            let entry = accumulate_entry(candidate, channels);
            let inserted = mapped.insert(entry.name);
            assert!(inserted, "duplicate accumulate entry {}", entry.name);
        }
    }

    let indexed: BTreeSet<&str> = shader_index::ALL
        .iter()
        .map(|entry| entry.name)
        .filter(|name| name.starts_with("nlm_accumulate_"))
        .collect();

    assert_eq!(mapped, indexed);
}

#[test]
fn device_limits_and_identity_read_from_gpu_client() {
    let client = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&client);
    let identity = DeviceIdentity::from_gpu_client(&client);

    assert!(limits.max_shared_bytes >= 16 * 1024);
    assert!(limits.max_units_per_cube >= 256);
    assert!(limits.max_cube_dim.0 >= 256);
    assert!(limits.plane_size_min >= 4);
    assert!(limits.plane_size_max >= limits.plane_size_min);
    assert!(!identity.adapter.is_empty());
    assert!(!identity.backend.is_empty());
}

#[test]
fn fit_uses_the_rust_gpu_shared_limit() {
    let client = test_gpu_client();
    let site = make_gpu_window_site(&client, 64, 48, 2, 8, 8, true);
    let limits = small_device_limits();
    let legality = Legality::default();

    let fitted = gpu_legal_candidates(&site, &limits, &legality).expect("baseline fits");

    assert!(fitted.contains(&WindowCandidate::Block32x8));
    assert!(!fitted.contains(&WindowCandidate::Separable32x16));
}

#[test]
fn baseline_that_does_not_fit_is_a_fit_error() {
    let client = test_gpu_client();
    let site = make_gpu_window_site(&client, 64, 48, 2, 8, 8, true);
    let mut limits = small_device_limits();
    limits.max_shared_bytes = 4096;
    let legality = Legality::default();

    let result = gpu_legal_candidates(&site, &limits, &legality);

    assert!(result.is_err());
}

#[test]
fn timestamp_sampler_counts_launches() {
    let client = test_gpu_client();
    let site = make_gpu_accumulate_site(&client, 128, 96, 1);
    let outputs = site.scratch_outputs().expect("scratch outputs");
    let candidates = AccumulateCandidate::ALL;

    site.prebuild(candidates[0]).expect("prebuild");
    site.launch(candidates[0], &outputs).expect("warm launch");
    client.sync().expect("sync");

    let requested = 4_u32;
    let mut sampler = TimestampSampler::new(&site, candidates, &outputs, requested);
    let timing = sampler.sample(0).expect("sample");

    assert_eq!(timing.launches, requested);
    assert!(!timing.total.is_zero());
}

#[test]
fn tune_gpu_window_site_ranks_legal_candidates() {
    let client = test_gpu_client();
    let site = make_gpu_window_site(&client, 641, 359, 2, 4, 2, true);
    let device_limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();
    let expected = gpu_legal_candidates(&site, &device_limits, &legality).expect("legal candidates");

    let priority = priority_for(DeviceClass::Unknown, "vulkan");
    let limits = DecideLimits::exhaustive();
    let ranking = tune_gpu_site(&site, priority, SearchMode::Exhaustive, &limits).expect("tune site");

    let ranked_names: BTreeSet<&str> = ranking
        .candidates
        .iter()
        .map(|record| record.name.as_str())
        .collect();
    let expected_names: BTreeSet<&str> = expected.iter().map(|candidate| candidate.name()).collect();
    assert_eq!(ranked_names, expected_names);

    for candidate in &expected {
        if candidate.separable() {
            let record = ranking
                .candidates
                .iter()
                .find(|record| record.name == candidate.name())
                .expect("separable candidate ranked");
            assert_eq!(record.fidelity, FidelityClass::Rounding);
        }
    }

    let winner = choose(&ranking.candidates, false).expect("winner");
    assert!(expected_names.contains(winner.name.as_str()));
}

fn sample_ranking() -> (SiteKey, SiteRanking) {
    let key = SiteKey::builder(NLM_WINDOW, 641, 359)
        .param("kernel", "pair")
        .param("ch", 2)
        .build();
    let record = CandidateRecord {
        name: "32x8".to_string(),
        fidelity: FidelityClass::Exact,
        baseline: true,
        median_ns: 1200,
        samples: 12,
    };
    let ranking = SiteRanking {
        candidates: vec![record],
        partial: false,
        progress: CompileProgress::default(),
        identity: key.to_string(),
        search: None,
    };
    (key, ranking)
}

#[test]
fn gpu_store_round_trips_a_ranking() {
    let dir = TempDir::new().expect("temp dir");
    let client = test_gpu_client();
    let identity = DeviceIdentity::from_gpu_client(&client);
    let site = make_gpu_window_site(&client, 64, 48, 2, 4, 2, true);
    let hash = entries_hash(&site, WindowCandidate::ALL);

    let (key, ranking) = sample_ranking();
    let mut result = TuneResult::default();
    result.sites.insert(key.clone(), ranking.clone());
    let mut hashes = BTreeMap::new();
    hashes.insert(key.clone(), hash);

    let store = GpuTuneStore::at(dir.path());
    store.save(&identity, &result, &hashes).expect("save");

    let loaded = store.load(&identity, &hashes);
    assert_eq!(loaded.sites.get(&key), Some(&ranking));
}

#[test]
fn gpu_store_drops_keys_with_a_changed_entries_hash() {
    let dir = TempDir::new().expect("temp dir");
    let client = test_gpu_client();
    let identity = DeviceIdentity::from_gpu_client(&client);
    let (key, ranking) = sample_ranking();

    let mut result = TuneResult::default();
    result.sites.insert(key.clone(), ranking);
    let mut saved_hashes = BTreeMap::new();
    saved_hashes.insert(key.clone(), 0x1111_2222_3333_4444);

    let store = GpuTuneStore::at(dir.path());
    store.save(&identity, &result, &saved_hashes).expect("save");

    let mut changed_hashes = BTreeMap::new();
    changed_hashes.insert(key.clone(), 0x5555_6666_7777_8888);
    let loaded = store.load(&identity, &changed_hashes);

    assert!(loaded.sites.is_empty());
}

#[test]
fn gpu_store_ignores_the_cubecl_store() {
    let dir = TempDir::new().expect("temp dir");
    let client = test_gpu_client();
    let identity = DeviceIdentity::from_gpu_client(&client);
    let (key, ranking) = sample_ranking();

    let mut cubecl_result = TuneResult::default();
    cubecl_result.sites.insert(key.clone(), ranking.clone());

    let cubecl_store = TuneStore::at(dir.path());
    cubecl_store.save(&identity, &cubecl_result).expect("save cubecl");

    let gpu_store = GpuTuneStore::at(dir.path());
    let loaded_gpu = gpu_store.load(&identity, &BTreeMap::new());
    let loaded_cubecl = cubecl_store.load(&identity);

    assert!(loaded_gpu.sites.is_empty());
    assert_eq!(loaded_cubecl.sites.get(&key), Some(&ranking));
}
