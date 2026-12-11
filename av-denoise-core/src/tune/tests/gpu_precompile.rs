use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::engine::gpu_timing::{GpuDeviceTimed, GpuDeviceTimer, gpu_timed};
use crate::gpu::shader_index::{COLLAB_FMA_F16_PROBE, ZERO_WORDS};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, OpenOptions};
use crate::nlmeans::gpu::zero::zero_words;
use crate::testing::{test_gpu_client, test_gpu_client_with};
use crate::tune::{
    Families,
    FamilyId,
    Fidelity,
    FlatFamily,
    GpuPrecompile,
    GpuTuneLedger,
    GpuVariantSite,
    LaunchShape,
    SiteCandidate,
    SiteKey,
    TunePhase,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MockCandidate {
    Baseline,
    F16Probe,
    BackendError,
    Healthy,
}

impl SiteCandidate for MockCandidate {
    const SITE: &'static str = "gpu_precompile_probe";
    const ALL: &'static [Self] = &[
        MockCandidate::Baseline,
        MockCandidate::F16Probe,
        MockCandidate::BackendError,
        MockCandidate::Healthy,
    ];

    fn name(self) -> &'static str {
        match self {
            MockCandidate::Baseline => "baseline",
            MockCandidate::F16Probe => "f16_probe",
            MockCandidate::BackendError => "backend_error",
            MockCandidate::Healthy => "healthy",
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(&[
            FlatFamily {
                id: FamilyId("baseline"),
                representative: MockCandidate::Baseline,
                members: &[MockCandidate::Baseline],
            },
            FlatFamily {
                id: FamilyId("f16_probe"),
                representative: MockCandidate::F16Probe,
                members: &[MockCandidate::F16Probe],
            },
            FlatFamily {
                id: FamilyId("backend_error"),
                representative: MockCandidate::BackendError,
                members: &[MockCandidate::BackendError],
            },
            FlatFamily {
                id: FamilyId("healthy"),
                representative: MockCandidate::Healthy,
                members: &[MockCandidate::Healthy],
            },
        ])
    }
}

struct MockGpuSite {
    client: GpuClient,
    fail_baseline: bool,
    prebuild_calls: Arc<Mutex<Vec<MockCandidate>>>,
}

impl MockGpuSite {
    fn new(client: GpuClient) -> Self {
        Self {
            client,
            fail_baseline: false,
            prebuild_calls: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn prebuild_calls(&self) -> Vec<MockCandidate> {
        self.prebuild_calls.lock().expect("lock").clone()
    }
}

impl GpuVariantSite for MockGpuSite {
    type Candidate = MockCandidate;
    type Outputs = GpuBuffer;

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(MockCandidate::SITE, 64, 1).build()
    }

    fn shape(&self, _candidate: MockCandidate) -> LaunchShape {
        LaunchShape { x: 64, y: 1 }
    }

    fn shared_bytes(&self, _candidate: MockCandidate) -> usize {
        0
    }

    fn entry(&self, candidate: MockCandidate) -> &'static KernelEntry {
        match candidate {
            MockCandidate::F16Probe => &COLLAB_FMA_F16_PROBE,
            MockCandidate::Baseline | MockCandidate::BackendError | MockCandidate::Healthy => &ZERO_WORDS,
        }
    }

    fn spec(&self, candidate: MockCandidate) -> Vec<u32> {
        match candidate {
            MockCandidate::F16Probe => Vec::new(),
            MockCandidate::Baseline | MockCandidate::BackendError | MockCandidate::Healthy => vec![64, 256],
        }
    }

    fn prebuild(&self, candidate: MockCandidate) -> Result<(), GpuError> {
        self.prebuild_calls.lock().expect("lock").push(candidate);

        if self.fail_baseline && candidate == MockCandidate::Baseline {
            return Err(GpuError::Backend("baseline build failed".to_string()));
        }

        if candidate == MockCandidate::BackendError {
            return Err(GpuError::Backend("simulated backend build error".to_string()));
        }

        let entry = self.entry(candidate);
        let spec = self.spec(candidate);
        self.client.prebuild(entry, &spec)
    }

    fn launch(&self, _candidate: MockCandidate, outputs: &GpuBuffer) -> Result<(), GpuError> {
        zero_words(&self.client, outputs.whole())
    }

    fn real_outputs(&self) -> GpuBuffer {
        self.client.alloc(256).expect("alloc output")
    }

    fn scratch_outputs(&self) -> Result<GpuBuffer, GpuError> {
        self.client.alloc(256)
    }

    fn clear_outputs(&self, outputs: &GpuBuffer) -> Result<(), GpuError> {
        zero_words(&self.client, outputs.whole())
    }

    fn read_planes(&self, outputs: &GpuBuffer) -> Result<Vec<Vec<f32>>, GpuError> {
        let data = self.client.read::<f32>(outputs)?;
        Ok(vec![data])
    }
}

#[test]
fn prebuild_records_f16_and_backend_failures_without_poisoning_client() {
    let options = OpenOptions {
        disable_f16: true,
        ..OpenOptions::default()
    };
    let client = test_gpu_client_with(options);
    let site = MockGpuSite::new(client.clone());
    let key = site.key();
    let ledger = GpuTuneLedger::new(false);
    let precompiler = GpuPrecompile::for_ledger(&ledger, key.clone());
    let outputs = site.scratch_outputs().expect("scratch outputs");

    let allowed = MockCandidate::ALL;
    let precompiled = precompiler
        .prebuild_batch(&site, allowed, &[0, 1, 2, 3], &outputs)
        .expect("non-baseline failures do not abort the batch");

    assert_eq!(precompiled.kept, vec![0, 3]);
    assert_eq!(precompiled.dropped.len(), 2);
    assert!(precompiled.reason_for(1).is_some());
    assert!(precompiled.reason_for(2).is_some());

    let failed = ledger.failed_candidates(&key);
    assert!(failed.contains_key("f16_probe"));
    assert!(failed.contains_key("backend_error"));
    assert!(!failed.contains_key("baseline"));
    assert!(!failed.contains_key("healthy"));

    // Subsequent batch skips previously failed candidates without re-invoking prebuild.
    let calls_before = site.prebuild_calls().len();
    let second = precompiler
        .prebuild_candidates(&site, allowed, &[1, 2, 3])
        .expect("second batch succeeds");
    assert_eq!(second.kept, vec![3]);
    assert_eq!(second.dropped.len(), 2);
    assert_eq!(site.prebuild_calls().len(), calls_before + 1);

    // Client remains usable after MissingFeature and Backend prebuild errors.
    let buf = client.upload(&[7_u32; 64]).expect("upload after prebuild errors");
    zero_words(&client, buf.whole()).expect("dispatch after prebuild errors");
    let read = client.read::<u32>(&buf).expect("read after prebuild errors");
    assert!(read.iter().all(|&word| word == 0));
}

#[test]
fn baseline_prebuild_failure_returns_error() {
    let client = test_gpu_client();
    let mut site = MockGpuSite::new(client);
    site.fail_baseline = true;
    let key = site.key();
    let precompiler = GpuPrecompile::new(key);

    let result = precompiler.prebuild_candidates(&site, MockCandidate::ALL, &[0, 3]);
    assert!(result.is_err());
}

#[test]
fn zero_ceiling_skips_non_baseline_candidates() {
    let client = test_gpu_client();
    let site = MockGpuSite::new(client);
    let key = site.key();
    let precompiler = GpuPrecompile::new(key).with_ceiling(Duration::ZERO);

    let precompiled = precompiler
        .prebuild_candidates(&site, MockCandidate::ALL, &[0, 3])
        .expect("batch succeeds");

    assert_eq!(precompiled.kept, vec![0]);
    assert_eq!(precompiled.skipped, vec![3]);
}

struct TimedHarness {
    timer: GpuDeviceTimer,
}

impl GpuDeviceTimed for TimedHarness {
    fn gpu_device_timer(&mut self) -> &mut GpuDeviceTimer {
        &mut self.timer
    }
}

#[test]
fn gpu_device_timer_samples_every_nth_frame_and_respects_ledger_and_timestamps() {
    let mut timer = GpuDeviceTimer::default();
    timer.set_every(3);

    let mut sampled = Vec::new();
    for _ in 0..7 {
        timer.begin_frame();
        sampled.push(timer.is_sampling());
    }
    assert_eq!(sampled, [true, false, false, true, false, false, true]);

    let ledger = GpuTuneLedger::new(false);
    timer.set_every(1);
    timer.set_ledger(Some(ledger.clone()));
    timer.begin_frame();
    assert!(timer.is_sampling());

    ledger.set_phase(TunePhase::Census);
    assert!(!timer.is_sampling());

    ledger.set_phase(TunePhase::Tune);
    assert!(!timer.is_sampling());

    ledger.set_phase(TunePhase::Idle);
    assert!(timer.is_sampling());

    timer.stop_sampling();
    assert!(!timer.is_sampling());
    timer.begin_frame();
    assert!(timer.is_sampling());

    timer.set_has_timestamps(false);
    timer.begin_frame();
    assert!(!timer.is_sampling());
    timer.record(Duration::from_millis(5));
    let (total, frames) = timer.settle();
    assert_eq!(total, Duration::ZERO);
    assert_eq!(frames, 0);
}

#[test]
fn gpu_timed_measures_work_and_prevents_nested_profile() {
    let client = test_gpu_client();
    let mut harness = TimedHarness {
        timer: GpuDeviceTimer::for_client(&client),
    };
    harness.timer.set_every(1);
    harness.timer.begin_frame();

    let buf = client.upload(&[42_u32; 4096]).expect("upload");
    let mut inner_ran = false;

    let outer_result = gpu_timed(&client, &mut harness, |inner| {
        zero_words(&client, buf.whole()).expect("outer zero");

        // Nested gpu_timed on the same thread must run untimed without NestedProfile error.
        gpu_timed(&client, inner, |_| {
            inner_ran = true;
            zero_words(&client, buf.whole()).expect("inner zero");
        });

        123_u32
    });

    assert_eq!(outer_result, 123);
    assert!(inner_ran);

    let read = client.read::<u32>(&buf).expect("read");
    assert!(read.iter().all(|&word| word == 0));

    let timing = harness.timer.timing();
    if client.has_timestamps() {
        assert_eq!(timing.device_samples, 1);
    } else {
        assert_eq!(timing.device_samples, 0);
        assert_eq!(timing.device_time, Duration::ZERO);
    }
}
