use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::gpu::shader_index::COPY_WORDS;
use crate::gpu::{GpuClient, GpuError, KernelEntry};
use crate::tune::{
    DeviceIdentity,
    DeviceLimits,
    DeviceProfile,
    Families,
    FamilyId,
    Fidelity,
    FidelityClass,
    FlatFamily,
    LaunchShape,
    Legality,
    SampleTiming,
    Sampler,
    SiteCandidate,
    SiteKey,
    VariantSite,
};

/// A device with a 32 KB shared-memory cap and 16-wide planes, the Apple-class limits.
pub(crate) fn small_device_limits() -> DeviceLimits {
    DeviceLimits {
        plane_size_min: 16,
        plane_size_max: 16,
        max_shared_bytes: 32 * 1024,
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 64),
        compute_units: None,
        f16_buffer: false,
        f16_arithmetic: false,
    }
}

/// A device profile with the given identity and 32-wide planes.
pub(crate) fn faked_profile(
    backend: &str,
    vendor_id: u32,
    device_id: u32,
    compute_capability: Option<u32>,
) -> DeviceProfile {
    let identity = DeviceIdentity {
        backend: backend.to_string(),
        adapter: "faked".to_string(),
        vendor_id,
        device_id,
        driver: "faked".to_string(),
        os: "linux".to_string(),
        subgroup_size: 32,
        compute_capability,
    };
    let mut limits = small_device_limits();
    limits.plane_size_min = 32;
    limits.plane_size_max = 32;
    limits.max_shared_bytes = 48 * 1024;
    limits.f16_buffer = true;
    limits.f16_arithmetic = true;

    DeviceProfile { identity, limits }
}

/// Returns each candidate's scripted durations in turn, repeating the last one.
pub(crate) struct ScriptedSampler {
    scripts: BTreeMap<usize, Vec<Duration>>,
    served: BTreeMap<usize, usize>,
    pub(crate) failing: Vec<usize>,
    elapsed: Duration,
}

impl ScriptedSampler {
    pub(crate) fn new(scripts: &[(usize, &[u64])]) -> Self {
        let mut scripted = BTreeMap::new();
        for &(index, micros) in scripts {
            let durations = micros.iter().map(|&value| Duration::from_micros(value)).collect();
            scripted.insert(index, durations);
        }

        Self {
            scripts: scripted,
            served: BTreeMap::new(),
            failing: Vec::new(),
            elapsed: Duration::ZERO,
        }
    }

    pub(crate) fn served(&self, index: usize) -> usize {
        self.served.get(&index).copied().unwrap_or(0)
    }
}

impl Sampler for ScriptedSampler {
    fn sample(&mut self, index: usize) -> Result<SampleTiming, anyhow::Error> {
        if self.failing.contains(&index) {
            anyhow::bail!("candidate {index} failed to launch");
        }

        let script = &self.scripts[&index];
        let position = self.served(index).min(script.len() - 1);
        let total = script[position];
        *self.served.entry(index).or_insert(0) += 1;
        self.elapsed += total;

        Ok(SampleTiming { total, launches: 1 })
    }

    fn elapsed(&self) -> Duration {
        self.elapsed
    }

    fn fidelity(&self, _index: usize) -> FidelityClass {
        FidelityClass::Exact
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProbeCandidate {
    Small,
    Medium,
    Wide,
    Huge,
}

impl SiteCandidate for ProbeCandidate {
    const SITE: &'static str = "probe";
    const ALL: &'static [Self] = &[
        ProbeCandidate::Small,
        ProbeCandidate::Medium,
        ProbeCandidate::Wide,
        ProbeCandidate::Huge,
    ];

    fn name(self) -> &'static str {
        match self {
            ProbeCandidate::Small => "small",
            ProbeCandidate::Medium => "medium",
            ProbeCandidate::Wide => "wide",
            ProbeCandidate::Huge => "huge",
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(PROBE_FAMILIES)
    }
}

/// One family per probe candidate, so every candidate is timed with the first batch.
const PROBE_FAMILIES: &[FlatFamily<ProbeCandidate>] = &[
    FlatFamily {
        id: FamilyId("small"),
        representative: ProbeCandidate::Small,
        members: &[ProbeCandidate::Small],
    },
    FlatFamily {
        id: FamilyId("medium"),
        representative: ProbeCandidate::Medium,
        members: &[ProbeCandidate::Medium],
    },
    FlatFamily {
        id: FamilyId("wide"),
        representative: ProbeCandidate::Wide,
        members: &[ProbeCandidate::Wide],
    },
    FlatFamily {
        id: FamilyId("huge"),
        representative: ProbeCandidate::Huge,
        members: &[ProbeCandidate::Huge],
    },
];

/// A site that records which candidate each launch ran instead of touching the GPU.
#[derive(Clone)]
pub(crate) struct ProbeSite {
    pub(crate) client: GpuClient,
    pub(crate) width: u32,
    pub(crate) baseline_shared: usize,
    /// The narrowest plane the site's baseline works on.
    pub(crate) baseline_plane: u32,
    /// The baseline this site reports instead of the first listed candidate.
    pub(crate) site_baseline: Option<ProbeCandidate>,
    /// Candidates this site never allows.
    pub(crate) illegal: Vec<ProbeCandidate>,
    pub(crate) launched: Arc<Mutex<Vec<ProbeCandidate>>>,
    /// Whether allocating scratch outputs fails, which makes any tuning of this site fail.
    pub(crate) fail_scratch: bool,
    /// How long each launch blocks the calling thread.
    pub(crate) launch_delay: Duration,
    /// The candidates prebuilt so far, kept across passes to simulate cached builds.
    pub(crate) cache: Option<Arc<Mutex<Vec<ProbeCandidate>>>>,
    pub(crate) cold_delay: Duration,
}

impl ProbeSite {
    pub(crate) fn new(client: &GpuClient) -> Self {
        Self {
            client: client.clone(),
            width: 64,
            baseline_shared: 1024,
            baseline_plane: 1,
            site_baseline: None,
            illegal: Vec::new(),
            launched: Arc::new(Mutex::new(Vec::new())),
            fail_scratch: false,
            launch_delay: Duration::ZERO,
            cache: None,
            cold_delay: Duration::ZERO,
        }
    }

    /// How long prebuilding `candidate` blocks, which is `cold_delay` the first time a cache sees it.
    fn delay_for(&self, candidate: ProbeCandidate) -> Duration {
        let Some(cache) = &self.cache else {
            return self.launch_delay;
        };

        let mut cached = cache.lock().expect("probe lock");
        if cached.contains(&candidate) {
            return self.launch_delay;
        }

        cached.push(candidate);
        self.cold_delay
    }

    pub(crate) fn launches(&self) -> Vec<ProbeCandidate> {
        self.launched.lock().expect("probe lock").clone()
    }
}

impl VariantSite for ProbeSite {
    type Candidate = ProbeCandidate;
    type Outputs = ();

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        SiteKey::builder(ProbeCandidate::SITE, self.width, 64).build()
    }

    fn shape(&self, candidate: ProbeCandidate) -> LaunchShape {
        match candidate {
            ProbeCandidate::Wide => LaunchShape { x: 64, y: 16 },
            _ => LaunchShape { x: 32, y: 8 },
        }
    }

    fn shared_bytes(&self, candidate: ProbeCandidate) -> usize {
        match candidate {
            ProbeCandidate::Small => self.baseline_shared,
            ProbeCandidate::Medium => 24 * 1024,
            ProbeCandidate::Wide => 1024,
            ProbeCandidate::Huge => 48 * 1024,
        }
    }

    fn min_plane_size(&self, candidate: ProbeCandidate) -> u32 {
        let baseline = VariantSite::baseline(self);
        if candidate == baseline {
            return self.baseline_plane;
        }

        match candidate {
            ProbeCandidate::Medium => 16,
            _ => 1,
        }
    }

    fn entry(&self, _candidate: ProbeCandidate) -> &'static KernelEntry {
        &COPY_WORDS
    }

    fn spec(&self, candidate: ProbeCandidate) -> Vec<u32> {
        vec![candidate as u32]
    }

    fn legal(&self, candidate: ProbeCandidate, _limits: &DeviceLimits, _legality: &Legality) -> bool {
        !self.illegal.contains(&candidate)
    }

    fn baseline(&self) -> ProbeCandidate {
        self.site_baseline.unwrap_or_else(ProbeCandidate::baseline)
    }

    fn prebuild(&self, candidate: ProbeCandidate) -> Result<(), GpuError> {
        let delay = self.delay_for(candidate);
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }

        Ok(())
    }

    fn launch(&self, candidate: ProbeCandidate, _outputs: &()) -> Result<(), GpuError> {
        self.launched.lock().expect("probe lock").push(candidate);
        Ok(())
    }

    fn real_outputs(&self) {}

    fn scratch_outputs(&self) -> Result<(), GpuError> {
        if self.fail_scratch {
            return Err(GpuError::Backend("scratch allocation failed".to_string()));
        }

        Ok(())
    }

    fn clear_outputs(&self, _outputs: &()) -> Result<(), GpuError> {
        Ok(())
    }

    fn read_planes(&self, _outputs: &()) -> Result<Vec<Vec<f32>>, GpuError> {
        Ok(vec![vec![0.0]])
    }
}
