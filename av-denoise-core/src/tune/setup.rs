use std::sync::Arc;

use av_gpu_client::tune::{
    DeviceClass,
    DeviceIdentity,
    DeviceLimits,
    DeviceProfile,
    EngineKernels,
    Legality,
    PipelineProfile,
    PriorityTable,
    SiteKey,
    TuneLedger,
    TuneStore,
    TuningConfig,
    TuningMode,
    resolve_with_catalog,
};

use super::priority::priority_for;
use super::profile_key::profile_key;
use super::sites::{candidate_known, site_catalog};
use crate::engine::{Engine, EngineSpec};
use crate::error::Error;
use crate::gpu::GpuClient;

/// How the engines of one group are wired for tuning.
#[derive(Debug, Clone, Default)]
pub(crate) struct KernelSetup {
    /// Shared tuning state, present when the engines may tune in place.
    pub ledger: Option<Arc<TuneLedger>>,
    /// A profile to build whatever the store says, used to compare profiles.
    pub profile_override: Option<PipelineProfile>,
}

/// The plan, profile, ledger, legality rules and family priority an engine on `device` is built with.
///
/// [TuningMode::Off] runs every baseline under the device's legality rules. Otherwise the stored
/// result for the device picks each key's candidate and the plane's profile, and seeds the ledger
/// when one is attached.
pub(crate) fn engine_kernels(
    setup: &KernelSetup,
    config: &TuningConfig,
    profile_key: &str,
    device: &DeviceProfile,
) -> EngineKernels {
    let legality = Legality::for_device(device);
    let priority = device_priority(device);

    if config.mode == TuningMode::Off {
        return EngineKernels {
            legality,
            priority,
            ..EngineKernels::default()
        };
    }

    let catalog = site_catalog();
    let stored = resolve_with_catalog(
        config.store.as_deref(),
        &device.identity,
        candidate_known,
        catalog,
    );
    if let Some(dir) = config.store.as_deref() {
        let used_keys: Vec<SiteKey> = match stored.profiles.get(profile_key) {
            Some(ranking) if !ranking.sites.is_empty() => ranking.sites.clone(),
            _ => stored.sites.keys().cloned().collect(),
        };

        if !used_keys.is_empty() {
            let store = TuneStore::at(dir);
            store.touch_used(&device.identity, &used_keys);
        }
    }
    let plan = stored.kernel_plan(config.deterministic);
    let stored_profile = stored.profile_for(profile_key, config.deterministic);
    let profile = setup.profile_override.unwrap_or(stored_profile);
    let ledger = setup.ledger.clone();

    if let Some(ledger) = &ledger {
        ledger.seed(&plan);
    }

    EngineKernels {
        plan,
        profile,
        ledger,
        legality,
        priority,
    }
}

/// The family and pipeline profile order for `device`.
pub(crate) fn device_priority(device: &DeviceProfile) -> &'static PriorityTable {
    let class = DeviceClass::of(&device.identity);
    priority_for(class, &device.identity.backend)
}

/// Builds `spec` on `client` from the store's picks, with no tuning ledger.
///
/// Each pass reads the profile stored under its own profile key. With [TuningMode::Off] every
/// launch site runs its baseline under the device's legality rules.
pub fn build_engine(
    client: &GpuClient,
    spec: EngineSpec,
    config: &TuningConfig,
) -> Result<Box<dyn Engine>, Error> {
    let profile = device_profile(client);
    let setup = KernelSetup::default();

    spec.build(client, |pass| {
        let key = profile_key(pass);
        engine_kernels(&setup, config, &key, &profile)
    })
}

pub(crate) fn device_profile(client: &GpuClient) -> DeviceProfile {
    let identity = DeviceIdentity::from_gpu_client(client);
    let limits = DeviceLimits::from_gpu_client(client);

    DeviceProfile { identity, limits }
}
