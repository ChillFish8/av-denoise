use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tempfile::TempDir;

use super::fixtures::{RING_FRAMES, hashed_ring};
use super::probe::small_device_limits;
use crate::gpu::shader_index::ZERO_WORDS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry};
use crate::nlmeans::gpu::zero::zero_words;
use crate::nlmeans::gpu::{AccumBuffers, NlmGeometry};
use crate::testing::test_gpu_client;
use crate::tune::sites::{AccumulateCandidate, GpuAccumulateSite, NLM_ACCUMULATE};
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    DeviceIdentity,
    Families,
    FamilyId,
    Fidelity,
    FidelityClass,
    FlatFamily,
    GpuEngineKernels,
    GpuKernelSelector,
    GpuTuneLedger,
    GpuVariantSite,
    KernelPlan,
    LaunchShape,
    PipelineProfile,
    SiteCandidate,
    SiteKey,
    SiteRanking,
    TunePhase,
    TuneResult,
    TuneStore,
    entries_hash,
    gpu_legal_candidates,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectorProbe {
    Small,
    Medium,
    Huge,
}

impl SiteCandidate for SelectorProbe {
    const SITE: &'static str = "gpu_selector_probe";
    const ALL: &'static [Self] = &[SelectorProbe::Small, SelectorProbe::Medium, SelectorProbe::Huge];

    fn name(self) -> &'static str {
        match self {
            SelectorProbe::Small => "small",
            SelectorProbe::Medium => "medium",
            SelectorProbe::Huge => "huge",
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(&[
            FlatFamily {
                id: FamilyId("small"),
                representative: SelectorProbe::Small,
                members: &[SelectorProbe::Small],
            },
            FlatFamily {
                id: FamilyId("medium"),
                representative: SelectorProbe::Medium,
                members: &[SelectorProbe::Medium],
            },
            FlatFamily {
                id: FamilyId("huge"),
                representative: SelectorProbe::Huge,
                members: &[SelectorProbe::Huge],
            },
        ])
    }
}

struct MockSelectorSite {
    client: GpuClient,
    width: u32,
    launches: Arc<Mutex<Vec<SelectorProbe>>>,
}

impl MockSelectorSite {
    fn new(client: GpuClient, width: u32) -> Self {
        Self {
            client,
            width,
            launches: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn launches(&self) -> Vec<SelectorProbe> {
        self.launches.lock().expect("lock").clone()
    }
}

impl GpuVariantSite for MockSelectorSite {
    type Candidate = SelectorProbe;
    type Outputs = ();

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(SelectorProbe::SITE, self.width, 64).build()
    }

    fn shape(&self, candidate: SelectorProbe) -> LaunchShape {
        match candidate {
            SelectorProbe::Small => LaunchShape { x: 16, y: 16 },
            SelectorProbe::Medium => LaunchShape { x: 32, y: 8 },
            SelectorProbe::Huge => LaunchShape { x: 32, y: 16 },
        }
    }

    fn shared_bytes(&self, candidate: SelectorProbe) -> usize {
        match candidate {
            SelectorProbe::Small => 1024,
            SelectorProbe::Medium => 4096,
            SelectorProbe::Huge => 64 * 1024,
        }
    }

    fn entry(&self, _candidate: SelectorProbe) -> &'static KernelEntry {
        &ZERO_WORDS
    }

    fn spec(&self, _candidate: SelectorProbe) -> Vec<u32> {
        vec![64, 256]
    }

    fn launch(&self, candidate: SelectorProbe, _outputs: &()) -> Result<(), GpuError> {
        self.launches.lock().expect("lock").push(candidate);
        Ok(())
    }

    fn real_outputs(&self) {}

    fn scratch_outputs(&self) -> Result<(), GpuError> {
        Ok(())
    }

    fn clear_outputs(&self, _outputs: &()) -> Result<(), GpuError> {
        Ok(())
    }

    fn read_planes(&self, _outputs: &()) -> Result<Vec<Vec<f32>>, GpuError> {
        Ok(vec![vec![0.0_f32; 16]])
    }
}

fn make_accumulate_site(client: &GpuClient, width: u32, height: u32) -> GpuAccumulateSite {
    let geometry = NlmGeometry {
        width,
        height,
        channels: 1,
    };
    let ring = hashed_ring(width, height, 1, RING_FRAMES, 19);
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
fn selector_runs_planned_override_and_falls_back_when_unfit_or_unknown() {
    let client = test_gpu_client();
    let limits = small_device_limits();

    let site = MockSelectorSite::new(client.clone(), 128);
    let mut plan = KernelPlan::baseline();
    plan.insert(site.key(), "medium");
    let kernels = GpuEngineKernels {
        plan,
        ..GpuEngineKernels::default()
    };
    let selector = GpuKernelSelector::with_limits(&client, kernels, limits);
    selector.run(&site).expect("planned candidate runs");
    assert_eq!(site.launches(), vec![SelectorProbe::Medium]);

    // Unfit planned candidate falls back to baseline.
    let unfit_site = MockSelectorSite::new(client.clone(), 128);
    let mut unfit_plan = KernelPlan::baseline();
    unfit_plan.insert(unfit_site.key(), "huge");
    let unfit_kernels = GpuEngineKernels {
        plan: unfit_plan,
        ..GpuEngineKernels::default()
    };
    let unfit_selector = GpuKernelSelector::with_limits(&client, unfit_kernels, limits);
    unfit_selector.run(&unfit_site).expect("unfit falls back");
    assert_eq!(unfit_site.launches(), vec![SelectorProbe::Small]);

    // Unknown planned name falls back to baseline.
    let unknown_site = MockSelectorSite::new(client.clone(), 128);
    let mut unknown_plan = KernelPlan::baseline();
    unknown_plan.insert(unknown_site.key(), "retired");
    let unknown_kernels = GpuEngineKernels {
        plan: unknown_plan,
        ..GpuEngineKernels::default()
    };
    let unknown_selector = GpuKernelSelector::with_limits(&client, unknown_kernels, limits);
    unknown_selector.run(&unknown_site).expect("unknown falls back");
    assert_eq!(unknown_site.launches(), vec![SelectorProbe::Small]);

    // Forced site-wide override applies across resolutions.
    let override_selector = GpuKernelSelector::with_limits(&client, GpuEngineKernels::default(), limits)
        .with_override(SelectorProbe::SITE, "medium")
        .with_profile(PipelineProfile::SplitSearch);
    assert_eq!(override_selector.profile(), PipelineProfile::SplitSearch);

    let narrow = MockSelectorSite::new(client.clone(), 64);
    let wide = MockSelectorSite::new(client, 1024);
    override_selector.run(&narrow).expect("narrow runs");
    override_selector.run(&wide).expect("wide runs");
    assert_eq!(narrow.launches(), vec![SelectorProbe::Medium]);
    assert_eq!(wide.launches(), vec![SelectorProbe::Medium]);
}

#[test]
fn copied_gpu_buffers_stay_isolated_across_zeroing_and_selector_switches() {
    let client = test_gpu_client();
    let pattern: Vec<u32> = (0..1024_u32)
        .map(|index| index.wrapping_mul(2654435761) ^ 0x5a5a)
        .collect();
    let bytes = (pattern.len() * size_of::<u32>()) as u64;

    let source = client.upload(&pattern).expect("upload source");
    let copy: GpuBuffer = client.alloc(bytes).expect("alloc copy");
    client
        .copy_range(source.range(0, bytes), copy.range(0, bytes))
        .expect("copy source to copy");

    zero_words(&client, source.whole()).expect("zero source");

    let source_after = client.read::<u32>(&source).expect("read source");
    let copy_after = client.read::<u32>(&copy).expect("read copy");
    assert!(source_after.iter().all(|&word| word == 0));
    assert_eq!(copy_after, pattern);

    let baseline_selector = GpuKernelSelector::baseline(&client).with_profile(PipelineProfile::Baseline);
    let split_selector = GpuKernelSelector::baseline(&client)
        .with_profile(PipelineProfile::SplitSearch)
        .with_override(NLM_ACCUMULATE, AccumulateCandidate::Thin32x8.name());

    assert_eq!(baseline_selector.profile(), PipelineProfile::Baseline);
    assert_eq!(split_selector.profile(), PipelineProfile::SplitSearch);

    let site = make_accumulate_site(&client, 64, 48);
    baseline_selector.run(&site).expect("baseline selector runs");
    split_selector.run(&site).expect("split selector runs");
    client.sync().expect("sync after selector switch");
}

#[test]
fn selector_from_store_validates_entries_hashes() {
    let client = test_gpu_client();
    let identity = DeviceIdentity::from_gpu_client(&client);
    let temp = TempDir::new().expect("temp dir");
    let store = TuneStore::at(temp.path());

    let site = make_accumulate_site(&client, 64, 48);
    let key = site.key();
    let limits = crate::tune::DeviceLimits::from_gpu_client(&client);
    let legality = crate::tune::Legality::default();
    let fitted = gpu_legal_candidates(&site, &limits, &legality).expect("legal candidates");
    let expected_hash = entries_hash(&site, &fitted);

    let mut result = TuneResult::default();
    result.sites.insert(
        key.clone(),
        SiteRanking {
            candidates: vec![
                CandidateRecord {
                    name: AccumulateCandidate::Thin32x8.name().to_string(),
                    fidelity: FidelityClass::Exact,
                    baseline: false,
                    median_ns: 100,
                    samples: 8,
                },
                CandidateRecord {
                    name: AccumulateCandidate::Thin32x16.name().to_string(),
                    fidelity: FidelityClass::Exact,
                    baseline: true,
                    median_ns: 200,
                    samples: 8,
                },
            ],
            partial: false,
            progress: CompileProgress::default(),
            identity: key.to_string(),
            search: None,
        },
    );
    result.entries_hashes.insert(key.clone(), expected_hash);
    store.save(&identity, &result).expect("save store");

    let mut matching_hashes = BTreeMap::new();
    matching_hashes.insert(key.clone(), expected_hash);
    let matched = GpuKernelSelector::from_store(&client, &store, &matching_hashes, "profile", false);
    assert_eq!(
        matched.plan().get(&key),
        Some(AccumulateCandidate::Thin32x8.name())
    );

    let mut stale_hashes = BTreeMap::new();
    stale_hashes.insert(key.clone(), expected_hash ^ 1);
    let stale = GpuKernelSelector::from_store(&client, &store, &stale_hashes, "profile", false);
    assert_eq!(stale.plan().get(&key), None);
}

#[test]
fn selector_runs_census_and_in_place_tune_recording_entries_hash() {
    let client = test_gpu_client();
    let site = make_accumulate_site(&client, 64, 48);
    let key = site.key();
    let ledger = GpuTuneLedger::new(false);
    let kernels = GpuEngineKernels {
        ledger: Some(ledger.clone()),
        ..GpuEngineKernels::default()
    };
    let selector = GpuKernelSelector::new(&client, kernels);

    // Census phase records timestamped entry when timestamps are supported.
    ledger.set_phase(TunePhase::Census);
    selector.run(&site).expect("census run");
    let census = ledger.take_census();
    if client.has_timestamps() {
        let entry = census.get(&key).expect("census recorded");
        assert_eq!(entry.launches, 1);
    }

    // Tune phase tunes in place, settles target, and records entries_hash.
    if client.has_timestamps() {
        let deadline = Instant::now() + Duration::from_secs(30);
        ledger.set_phase(TunePhase::Tune);
        ledger.set_target(key.clone(), deadline);

        selector.run(&site).expect("tune run");
        assert!(ledger.target_settled());
        assert!(ledger.entries_hashes().contains_key(&key));
        assert!(ledger.result().sites.contains_key(&key));

        ledger.set_phase(TunePhase::Idle);
        selector.run(&site).expect("idle run with tuned plan");
        client.sync().expect("sync");
    }
}
