use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use tempfile::TempDir;

use super::fixtures::{RING_FRAMES, hashed_ring};
use super::probe::{ProbeCandidate, ProbeSite, small_device_limits};
use crate::gpu::shader_index::ZERO_WORDS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, zero_words};
use crate::nlmeans::{AccumBuffers, NlmGeometry};
use crate::testing::test_gpu_client as test_client;
use crate::tune::sites::{AccumulateCandidate, AccumulateSite, NLM_ACCUMULATE};
use crate::tune::{
    CandidateRecord,
    CompileProgress,
    DeviceClass,
    DeviceIdentity,
    DeviceLimits,
    EngineKernels,
    Families,
    FamilyId,
    Fidelity,
    FidelityClass,
    FlatFamily,
    KernelPlan,
    KernelSelector,
    LaunchShape,
    Legality,
    PipelineProfile,
    PriorityTable,
    SiteCandidate,
    SiteKey,
    SiteRanking,
    TuneLedger,
    TunePhase,
    TuneResult,
    TuneStore,
    VariantSite,
    entries_hash,
    fit_candidates,
    legal_candidates,
    priority_for,
    supports_exact_subgroup,
};

fn selector_with(plan: KernelPlan) -> KernelSelector {
    let client = test_client();
    let kernels = EngineKernels {
        plan,
        ..EngineKernels::default()
    };
    let limits = small_device_limits();

    KernelSelector::with_limits(&client, kernels, limits)
}

#[test]
fn candidate_names_round_trip() {
    for &candidate in ProbeCandidate::ALL {
        let name = candidate.name();
        let parsed = ProbeCandidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(ProbeCandidate::baseline(), ProbeCandidate::Small);
}

#[test]
fn the_fit_check_drops_candidates_past_the_shared_memory_cap() {
    let client = test_client();
    let site = ProbeSite::new(&client);
    let limits = small_device_limits();

    let fitted = fit_candidates(&site, &limits).expect("the baseline fits");

    assert_eq!(
        fitted,
        vec![
            ProbeCandidate::Small,
            ProbeCandidate::Medium,
            ProbeCandidate::Wide
        ]
    );
}

#[test]
fn the_fit_check_counts_threads_cube_dims_and_plane_width() {
    let client = test_client();
    let site = ProbeSite::new(&client);
    let mut limits = small_device_limits();
    limits.max_units_per_cube = 1024;
    limits.max_cube_dim = (32, 1024, 64);
    limits.plane_size_min = 8;

    let fitted = fit_candidates(&site, &limits).expect("the baseline fits");

    // `Wide` is 64 threads across, past the 32 the device allows, and `Medium` needs 16-wide planes.
    assert_eq!(fitted, vec![ProbeCandidate::Small]);
}

#[test]
fn the_fit_check_drops_candidates_past_the_thread_cap() {
    let client = test_client();
    let site = ProbeSite::new(&client);
    let mut limits = small_device_limits();
    limits.max_units_per_cube = 512;

    let fitted = fit_candidates(&site, &limits).expect("the baseline fits");

    assert_eq!(fitted, vec![ProbeCandidate::Small, ProbeCandidate::Medium]);
}

#[test]
fn the_baseline_fits_planes_narrower_than_it_needs() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.baseline_plane = 8;
    let mut limits = small_device_limits();
    limits.plane_size_min = 4;

    let fitted = fit_candidates(&site, &limits).expect("the baseline skips the plane check");

    // `Medium` needs 16-wide planes and is not the baseline, so the 4-wide planes drop it.
    assert_eq!(fitted, vec![ProbeCandidate::Small, ProbeCandidate::Wide]);
}

#[test]
fn a_baseline_that_does_not_fit_is_an_error() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.baseline_shared = 40 * 1024;
    let limits = small_device_limits();

    let error = fit_candidates(&site, &limits).expect_err("the baseline is too large");

    assert_eq!(error.site, "probe");
    assert_eq!(error.shared_bytes, 40 * 1024);
}

#[test]
fn a_missing_plan_entry_runs_the_baseline() {
    let plan = KernelPlan::baseline();
    let selector = selector_with(plan);
    let client = test_client();
    let site = ProbeSite::new(&client);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Small]);
}

#[test]
fn a_planned_candidate_runs() {
    let client = test_client();
    let site = ProbeSite::new(&client);
    let mut plan = KernelPlan::baseline();
    let key = site.key();
    plan.insert(key, "medium");
    let selector = selector_with(plan);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Medium]);
}

/// A stored winner can come from another resolution in the same bucket, or from a device with
/// more shared memory, and must never be launched where it does not fit.
#[test]
fn a_planned_candidate_that_no_longer_fits_runs_the_baseline() {
    let client = test_client();
    let site = ProbeSite::new(&client);
    let mut plan = KernelPlan::baseline();
    let key = site.key();
    plan.insert(key, "huge");
    let selector = selector_with(plan);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Small]);
}

#[test]
fn an_unknown_planned_name_runs_the_baseline() {
    let client = test_client();
    let site = ProbeSite::new(&client);
    let mut plan = KernelPlan::baseline();
    let key = site.key();
    plan.insert(key, "retired");
    let selector = selector_with(plan);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Small]);
}

#[test]
fn a_site_wide_plan_entry_runs_at_every_key() {
    let plan = KernelPlan::baseline().with_site("probe", "wide");
    let selector = selector_with(plan);
    let client = test_client();
    let mut narrow = ProbeSite::new(&client);
    narrow.width = 64;
    let mut wide = ProbeSite::new(&client);
    wide.width = 4096;

    selector.run(&narrow).expect("the run succeeds");
    selector.run(&wide).expect("the run succeeds");

    assert_eq!(narrow.launches(), vec![ProbeCandidate::Wide]);
    assert_eq!(wide.launches(), vec![ProbeCandidate::Wide]);
}

#[test]
fn a_baseline_that_does_not_fit_fails_the_run() {
    let plan = KernelPlan::baseline();
    let selector = selector_with(plan);
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.baseline_shared = 40 * 1024;

    let result = selector.run(&site);

    assert!(result.is_err());
    assert!(site.launches().is_empty());
}

#[test]
fn the_site_baseline_leads_the_fitted_list() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.site_baseline = Some(ProbeCandidate::Wide);
    let limits = small_device_limits();

    let fitted = fit_candidates(&site, &limits).expect("the baseline fits");

    assert_eq!(
        fitted,
        vec![
            ProbeCandidate::Wide,
            ProbeCandidate::Small,
            ProbeCandidate::Medium
        ]
    );
}

#[test]
fn a_site_baseline_needing_wide_planes_still_fits_narrow_planes() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.site_baseline = Some(ProbeCandidate::Wide);
    site.baseline_plane = 64;
    let mut limits = small_device_limits();
    limits.plane_size_min = 4;
    limits.plane_size_max = 4;

    let fitted = fit_candidates(&site, &limits).expect("the site baseline skips the plane check");

    assert_eq!(fitted, vec![ProbeCandidate::Wide, ProbeCandidate::Small]);
}

#[test]
fn an_illegal_candidate_is_never_offered() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.illegal = vec![ProbeCandidate::Medium];
    let limits = small_device_limits();

    let fitted = fit_candidates(&site, &limits).expect("the baseline fits");

    assert_eq!(fitted, vec![ProbeCandidate::Small, ProbeCandidate::Wide]);
}

#[test]
fn an_illegal_baseline_is_a_fit_error() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.illegal = vec![ProbeCandidate::Small];
    let limits = small_device_limits();

    let result = fit_candidates(&site, &limits);

    assert!(result.is_err());
}

#[test]
fn a_missing_plan_entry_runs_the_site_baseline() {
    let plan = KernelPlan::baseline();
    let selector = selector_with(plan);
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.site_baseline = Some(ProbeCandidate::Wide);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Wide]);
}

/// A stored plan can come from a runtime that allows a candidate this one forbids.
#[test]
fn a_planned_illegal_candidate_runs_the_site_baseline() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.site_baseline = Some(ProbeCandidate::Wide);
    site.illegal = vec![ProbeCandidate::Small];
    let mut plan = KernelPlan::baseline();
    let key = site.key();
    plan.insert(key, "small");
    let selector = selector_with(plan);

    selector.run(&site).expect("the run succeeds");

    assert_eq!(site.launches(), vec![ProbeCandidate::Wide]);
}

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

impl VariantSite for MockSelectorSite {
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

fn make_accumulate_site(client: &GpuClient, width: u32, height: u32) -> AccumulateSite {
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

    AccumulateSite {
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
    let client = test_client();
    let limits = small_device_limits();

    let site = MockSelectorSite::new(client.clone(), 128);
    let mut plan = KernelPlan::baseline();
    plan.insert(site.key(), "medium");
    let kernels = EngineKernels {
        plan,
        ..EngineKernels::default()
    };
    let selector = KernelSelector::with_limits(&client, kernels, limits);
    selector.run(&site).expect("planned candidate runs");
    assert_eq!(site.launches(), vec![SelectorProbe::Medium]);

    // Unfit planned candidate falls back to baseline.
    let unfit_site = MockSelectorSite::new(client.clone(), 128);
    let mut unfit_plan = KernelPlan::baseline();
    unfit_plan.insert(unfit_site.key(), "huge");
    let unfit_kernels = EngineKernels {
        plan: unfit_plan,
        ..EngineKernels::default()
    };
    let unfit_selector = KernelSelector::with_limits(&client, unfit_kernels, limits);
    unfit_selector.run(&unfit_site).expect("unfit falls back");
    assert_eq!(unfit_site.launches(), vec![SelectorProbe::Small]);

    // Unknown planned name falls back to baseline.
    let unknown_site = MockSelectorSite::new(client.clone(), 128);
    let mut unknown_plan = KernelPlan::baseline();
    unknown_plan.insert(unknown_site.key(), "retired");
    let unknown_kernels = EngineKernels {
        plan: unknown_plan,
        ..EngineKernels::default()
    };
    let unknown_selector = KernelSelector::with_limits(&client, unknown_kernels, limits);
    unknown_selector.run(&unknown_site).expect("unknown falls back");
    assert_eq!(unknown_site.launches(), vec![SelectorProbe::Small]);

    // Forced site-wide override applies across resolutions.
    let override_selector = KernelSelector::with_limits(&client, EngineKernels::default(), limits)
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
    let client = test_client();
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

    let baseline_selector = KernelSelector::baseline(&client).with_profile(PipelineProfile::Baseline);
    let split_selector = KernelSelector::baseline(&client)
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
    let client = test_client();
    let identity = DeviceIdentity::from_gpu_client(&client);
    let temp = TempDir::new().expect("temp dir");
    let store = TuneStore::at(temp.path());

    let site = make_accumulate_site(&client, 64, 48);
    let key = site.key();
    let limits = crate::tune::DeviceLimits::from_gpu_client(&client);
    let legality = crate::tune::Legality::default();
    let fitted = legal_candidates(&site, &limits, &legality).expect("legal candidates");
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
    let matched = KernelSelector::from_store(&client, &store, &matching_hashes, "profile", false);
    assert_eq!(
        matched.plan().get(&key),
        Some(AccumulateCandidate::Thin32x8.name())
    );

    let mut stale_hashes = BTreeMap::new();
    stale_hashes.insert(key.clone(), expected_hash ^ 1);
    let stale = KernelSelector::from_store(&client, &store, &stale_hashes, "profile", false);
    assert_eq!(stale.plan().get(&key), None);
}

#[test]
fn selector_from_store_defaults_to_neutral_priority_and_accepts_override() {
    let client = test_client();
    let temp = TempDir::new().expect("temp dir");
    let store = TuneStore::at(temp.path());
    let hashes = BTreeMap::new();

    let selector = KernelSelector::from_store(&client, &store, &hashes, "profile", false);
    assert!(
        std::ptr::eq(selector.priority(), PriorityTable::neutral()),
        "from_store must default to PriorityTable::neutral()"
    );

    let non_neutral = priority_for(DeviceClass::Amd, "vulkan");
    assert!(
        !std::ptr::eq(non_neutral, PriorityTable::neutral()),
        "AMD Vulkan table must be non-neutral"
    );

    let updated = selector.with_priority(non_neutral);
    assert!(
        std::ptr::eq(updated.priority(), non_neutral),
        "with_priority must replace the selector priority table"
    );
}

#[test]
fn selector_runs_census_and_in_place_tune_recording_entries_hash() {
    let client = test_client();
    let site = make_accumulate_site(&client, 64, 48);
    let key = site.key();
    let ledger = TuneLedger::new(false);
    let kernels = EngineKernels {
        ledger: Some(ledger.clone()),
        ..EngineKernels::default()
    };
    let selector = KernelSelector::new(&client, kernels);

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
        ledger.set_phase(TunePhase::Tune);
        ledger.set_target(key.clone());

        selector.run(&site).expect("tune run");
        assert!(ledger.target_settled());
        assert!(ledger.entries_hashes().contains_key(&key));
        assert!(ledger.result().sites.contains_key(&key));

        ledger.set_phase(TunePhase::Idle);
        selector.run(&site).expect("idle run with tuned plan");
        client.sync().expect("sync");
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FidelityProbe {
    Baseline,
    ExactAlt,
    RoundingFast,
}

impl SiteCandidate for FidelityProbe {
    const SITE: &'static str = "fidelity_probe";
    const ALL: &'static [Self] = &[
        FidelityProbe::Baseline,
        FidelityProbe::ExactAlt,
        FidelityProbe::RoundingFast,
    ];

    fn name(self) -> &'static str {
        match self {
            FidelityProbe::Baseline => "baseline",
            FidelityProbe::ExactAlt => "exact_alt",
            FidelityProbe::RoundingFast => "rounding_fast",
        }
    }

    fn fidelity(self) -> Fidelity {
        match self {
            FidelityProbe::Baseline | FidelityProbe::ExactAlt => Fidelity::Exact,
            FidelityProbe::RoundingFast => Fidelity::Rounding {
                min_psnr: 75.0,
                max_abs: 2.0e-3,
            },
        }
    }

    fn families() -> Families<Self> {
        Families::Flat(&[
            FlatFamily {
                id: FamilyId("baseline"),
                representative: FidelityProbe::Baseline,
                members: &[FidelityProbe::Baseline],
            },
            FlatFamily {
                id: FamilyId("exact_alt"),
                representative: FidelityProbe::ExactAlt,
                members: &[FidelityProbe::ExactAlt],
            },
            FlatFamily {
                id: FamilyId("rounding_fast"),
                representative: FidelityProbe::RoundingFast,
                members: &[FidelityProbe::RoundingFast],
            },
        ])
    }
}

fn accept_all<C: SiteCandidate>(_candidate: C, _limits: &DeviceLimits, _legality: &Legality) -> bool {
    true
}

#[test]
fn resolve_candidate_mirrors_plan_ledger_and_deterministic_rules() {
    let client = test_client();
    let limits = small_device_limits();
    let probe_key = SiteKey::builder(ProbeCandidate::SITE, 128, 64).build();

    // Empty plan + no ledger returns baseline.
    let empty_selector = KernelSelector::with_limits(&client, EngineKernels::default(), limits);
    assert_eq!(
        empty_selector.resolve_candidate::<ProbeCandidate>(&probe_key, accept_all),
        ProbeCandidate::baseline(),
        "empty plan without ledger must resolve to baseline"
    );

    // Plan naming Medium returns Medium when fits accepts it, and baseline when fits rejects it.
    let mut medium_plan = KernelPlan::baseline();
    medium_plan.insert(probe_key.clone(), "medium");
    let medium_selector = KernelSelector::with_limits(
        &client,
        EngineKernels {
            plan: medium_plan,
            ..EngineKernels::default()
        },
        limits,
    );
    assert_eq!(
        medium_selector.resolve_candidate::<ProbeCandidate>(&probe_key, accept_all),
        ProbeCandidate::Medium,
        "planned candidate that fits must be selected"
    );
    assert_eq!(
        medium_selector.resolve_candidate::<ProbeCandidate>(&probe_key, |candidate, _, _| {
            candidate != ProbeCandidate::Medium
        }),
        ProbeCandidate::baseline(),
        "planned candidate rejected by fits must fall back to baseline"
    );

    // Deterministic ledger rejects a Rounding candidate named by plan or ledger, but still allows
    // Exact candidates.
    let fidelity_key = SiteKey::builder(FidelityProbe::SITE, 128, 64).build();
    let mut rounding_plan = KernelPlan::baseline();
    rounding_plan.insert(fidelity_key.clone(), "rounding_fast");

    let det_ledger = TuneLedger::new(true);
    let det_selector = KernelSelector::with_limits(
        &client,
        EngineKernels {
            plan: rounding_plan.clone(),
            ledger: Some(det_ledger.clone()),
            ..EngineKernels::default()
        },
        limits,
    );
    assert_eq!(
        det_selector.resolve_candidate::<FidelityProbe>(&fidelity_key, accept_all),
        FidelityProbe::Baseline,
        "deterministic ledger must reject rounding candidate from plan"
    );

    let mut ledger_rounding_seed = KernelPlan::baseline();
    ledger_rounding_seed.insert(fidelity_key.clone(), "rounding_fast");
    det_ledger.seed(&ledger_rounding_seed);
    assert_eq!(
        det_selector.resolve_candidate::<FidelityProbe>(&fidelity_key, accept_all),
        FidelityProbe::Baseline,
        "deterministic ledger must reject rounding candidate from ledger"
    );

    let exact_key = SiteKey::builder(FidelityProbe::SITE, 256, 64).build();
    let mut exact_seed = KernelPlan::baseline();
    exact_seed.insert(exact_key.clone(), "exact_alt");
    det_ledger.seed(&exact_seed);
    assert_eq!(
        det_selector.resolve_candidate::<FidelityProbe>(&exact_key, accept_all),
        FidelityProbe::ExactAlt,
        "deterministic ledger must still select exact candidates"
    );
    assert!(
        det_ledger.seen().is_empty(),
        "resolve_candidate must not mutate ledger seen state"
    );

    // Non-deterministic ledger: Unplanned falls back to plan, Named overrides plan (and falls back
    // to baseline when rejected by fits), and Baseline (failure) overrides plan.
    let nondet_ledger = TuneLedger::new(false);
    let nondet_selector = KernelSelector::with_limits(
        &client,
        EngineKernels {
            plan: rounding_plan,
            ledger: Some(nondet_ledger.clone()),
            ..EngineKernels::default()
        },
        limits,
    );
    assert_eq!(
        nondet_selector.resolve_candidate::<FidelityProbe>(&fidelity_key, accept_all),
        FidelityProbe::RoundingFast,
        "LedgerChoice::Unplanned must fall back to plan"
    );

    let mut named_seed = KernelPlan::baseline();
    named_seed.insert(fidelity_key.clone(), "exact_alt");
    nondet_ledger.seed(&named_seed);
    assert_eq!(
        nondet_selector.resolve_candidate::<FidelityProbe>(&fidelity_key, accept_all),
        FidelityProbe::ExactAlt,
        "LedgerChoice::Named must override plan"
    );
    assert_eq!(
        nondet_selector.resolve_candidate::<FidelityProbe>(&fidelity_key, |candidate, _, _| {
            candidate != FidelityProbe::ExactAlt
        }),
        FidelityProbe::Baseline,
        "LedgerChoice::Named rejected by fits must fall back to baseline"
    );

    nondet_ledger.record_failure(fidelity_key.clone());
    assert_eq!(
        nondet_selector.resolve_candidate::<FidelityProbe>(&fidelity_key, accept_all),
        FidelityProbe::Baseline,
        "LedgerChoice::Baseline after failure must override plan"
    );
    assert!(
        nondet_ledger.seen().is_empty(),
        "resolve_candidate must never observe keys on the ledger"
    );
}

fn limits_with_planes(plane_size_min: u32, plane_size_max: u32) -> DeviceLimits {
    DeviceLimits {
        plane_size_min,
        plane_size_max,
        ..small_device_limits()
    }
}

#[test]
fn supports_exact_subgroup_checks_pinnable_and_fixed_widths() {
    // Intel Xe2: pinnable 16..=32.
    let xe2 = limits_with_planes(16, 32);
    assert!(supports_exact_subgroup(&xe2, 16), "Xe2 supports 16");
    assert!(supports_exact_subgroup(&xe2, 32), "Xe2 supports 32");
    assert!(!supports_exact_subgroup(&xe2, 8), "Xe2 rejects 8");
    assert!(!supports_exact_subgroup(&xe2, 64), "Xe2 rejects 64");
    assert!(
        !supports_exact_subgroup(&xe2, 24),
        "Xe2 rejects non-power-of-two 24"
    );

    // NVIDIA / Apple Metal: fixed 32.
    let wave32 = limits_with_planes(32, 32);
    assert!(!supports_exact_subgroup(&wave32, 16), "fixed wave32 rejects 16");
    assert!(supports_exact_subgroup(&wave32, 32), "fixed wave32 supports 32");
    assert!(!supports_exact_subgroup(&wave32, 64), "fixed wave32 rejects 64");

    // AMD Vega: fixed 64.
    let wave64 = limits_with_planes(64, 64);
    assert!(!supports_exact_subgroup(&wave64, 16), "fixed wave64 rejects 16");
    assert!(!supports_exact_subgroup(&wave64, 32), "fixed wave64 rejects 32");
    assert!(supports_exact_subgroup(&wave64, 64), "fixed wave64 supports 64");

    // Intel Gen12: pinnable 8..=32.
    let gen12 = limits_with_planes(8, 32);
    assert!(supports_exact_subgroup(&gen12, 8), "Gen12 supports 8");
    assert!(supports_exact_subgroup(&gen12, 16), "Gen12 supports 16");
    assert!(supports_exact_subgroup(&gen12, 32), "Gen12 supports 32");
    assert!(!supports_exact_subgroup(&gen12, 64), "Gen12 rejects 64");

    // Non-power-of-two widths are always rejected, even inside the numeric range.
    let wide_range = limits_with_planes(0, 64);
    assert!(
        !supports_exact_subgroup(&wide_range, 0),
        "0 is not a power of two"
    );
    assert!(
        !supports_exact_subgroup(&wide_range, 12),
        "12 is not a power of two"
    );
    assert!(
        !supports_exact_subgroup(&wide_range, 24),
        "24 is not a power of two"
    );
}
