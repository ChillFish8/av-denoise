pub mod accelerate;
pub mod device;
pub mod enumerate;
mod placement;
mod probe;
mod resolve;
pub mod sniff;
#[cfg(test)]
mod tests;

use av_denoise_core::tune::{
    DeviceIdentity,
    DeviceLimits,
    DeviceProfile,
    TuningConfig,
    TuningMode,
    build_engine as build_settled_engine,
};
use av_denoise_core::{Engine, EngineSpec, GpuClient};

use self::accelerate::Accelerator;
pub use self::device::Device;
pub use self::enumerate::selected_device_memory_bytes;
pub(crate) use self::placement::DevicePlacement;
pub use self::placement::SharedDevice;
use self::resolve::resolve;
use self::sniff::sniff_best_accelerator;
use crate::host::DenoiserError;
use crate::host::io::{ClientIo, PlaneIo};
use crate::tune::default_store_dir;

/// An engine and the plane I/O for the runtime it was built on.
pub(crate) struct BuiltEngine {
    pub engine: Box<dyn Engine>,
    pub io: Box<dyn PlaneIo>,
    pub accelerator: Accelerator,
    pub client: GpuClient,
}

fn profile_of(client: &GpuClient) -> DeviceProfile {
    let identity = DeviceIdentity::from_gpu_client(client);
    let limits = DeviceLimits::from_gpu_client(client);
    DeviceProfile { identity, limits }
}

/// Work to run on the client of whichever accelerator [run_on_best] picks.
trait OnClient {
    type Output;

    fn run(self, client: GpuClient, accelerator: Accelerator) -> Result<Self::Output, DenoiserError>;
}

/// Builds an engine for `spec` on the client from the stored tuning results.
struct BuildEngine {
    spec: EngineSpec,
    tuning: TuningMode,
    deterministic: bool,
}

impl OnClient for BuildEngine {
    type Output = BuiltEngine;

    fn run(self, client: GpuClient, accelerator: Accelerator) -> Result<BuiltEngine, DenoiserError> {
        let config = TuningConfig {
            mode: self.tuning,
            store: default_store_dir(),
            deterministic: self.deterministic,
        };
        let engine = build_settled_engine(&client, self.spec, &config)?;
        let io = ClientIo::new(client.clone());

        Ok(BuiltEngine {
            engine,
            io: Box::new(io),
            accelerator,
            client,
        })
    }
}

/// Hands back the opened client.
struct OpenClient;

impl OnClient for OpenClient {
    type Output = GpuClient;

    fn run(self, client: GpuClient, _accelerator: Accelerator) -> Result<GpuClient, DenoiserError> {
        Ok(client)
    }
}

/// Reads the client's device profile.
struct DescribeDevice;

impl OnClient for DescribeDevice {
    type Output = DeviceProfile;

    fn run(self, client: GpuClient, _accelerator: Accelerator) -> Result<DeviceProfile, DenoiserError> {
        let profile = profile_of(&client);
        Ok(profile)
    }
}

/// Opens a client on the first accelerator in `accelerators` that works, then runs `task` on it.
fn run_on_best<T: OnClient>(
    accelerators: &[Accelerator],
    device: &Device,
    placement: &DevicePlacement,
    task: T,
) -> Result<T::Output, DenoiserError> {
    if let Some(client) = placement.provided_client() {
        let accelerator = Accelerator::from_gpu_api(client.api());
        return task.run(client, accelerator);
    }

    let Some(accelerator) = sniff_best_accelerator(accelerators, device) else {
        let error = unavailable_error(accelerators, device);
        return Err(error);
    };

    let client = placement
        .open(accelerator, *device)
        .map_err(anyhow::Error::from)?;

    task.run(client, accelerator)
}

/// Why no accelerator in `accelerators` runs on `device`.
fn unavailable_error(accelerators: &[Accelerator], device: &Device) -> DenoiserError {
    let mut rejection = None;
    for &accelerator in accelerators {
        match resolve(accelerator, *device) {
            Ok(_) => return DenoiserError::NoAcceleratorAvailable,
            Err(error) => {
                rejection.get_or_insert(error);
            },
        }
    }

    match rejection {
        Some(error) => DenoiserError::Other(error.into()),
        None => DenoiserError::NoAcceleratorAvailable,
    }
}

/// Builds `spec` on the first accelerator in `accelerators` that works.
pub(crate) fn build_engine(
    accelerators: &[Accelerator],
    device: &Device,
    placement: &DevicePlacement,
    spec: EngineSpec,
    tuning: TuningMode,
    deterministic: bool,
) -> Result<BuiltEngine, DenoiserError> {
    let task = BuildEngine {
        spec,
        tuning,
        deterministic,
    };
    run_on_best(accelerators, device, placement, task)
}

/// Opens a client for `accelerators` and `device`.
pub(crate) fn selected_client(
    accelerators: &[Accelerator],
    device: &Device,
) -> Result<GpuClient, DenoiserError> {
    let placement = DevicePlacement::own();
    run_on_best(accelerators, device, &placement, OpenClient)
}

/// Opens a standalone GPU client for `accelerators` and `device`.
pub fn open_client(accelerators: &[Accelerator], device: &Device) -> Result<GpuClient, DenoiserError> {
    selected_client(accelerators, device)
}

/// The profile of the device [build_engine] picks for `accelerators` and `device`.
pub fn selected_device(
    accelerators: &[Accelerator],
    device: &Device,
) -> Result<DeviceProfile, DenoiserError> {
    let placement = DevicePlacement::own();
    run_on_best(accelerators, device, &placement, DescribeDevice)
}
