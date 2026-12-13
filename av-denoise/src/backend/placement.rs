use std::collections::HashMap;
#[cfg(all(test, feature = "vulkan"))]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use av_denoise_core::{GpuApi, GpuClient, GpuError, WeakGpuClient};

use super::accelerate::Accelerator;
use super::device::Device;
use crate::cache::open_options;

/// The API, the device, and how many queue lanes the shared client opened.
type SharedKey = (GpuApi, Device, u32);

static SHARED_CLIENTS: LazyLock<Mutex<HashMap<SharedKey, WeakGpuClient>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// How a placement opens or shares its [GpuClient].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlacementMode {
    /// Always use the process-wide shared client, binding `worker` to one of `queues` lanes.
    Shared,
    /// Prefer a shared client with per-worker lanes; if the device exposes only one compute queue
    /// and `worker > 0`, open a dedicated client so extra workers do not serialize on one queue.
    SharedOrOwn,
    /// Always open a dedicated GPU client for this placement.
    Own,
}

/// Whether a denoiser's engines share the process's client or open a device of their own.
pub(crate) struct DevicePlacement {
    mode: PlacementMode,
    /// The worker whose queue lane a shared client binds, and how many lanes the run opens.
    lane: (usize, u32),
    opened: OnceLock<GpuClient>,
    #[cfg(all(test, feature = "vulkan"))]
    handed_out: AtomicUsize,
}

impl std::fmt::Debug for DevicePlacement {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DevicePlacement")
            .field("mode", &self.mode)
            .field("opened", &self.opened.get().is_some())
            .finish()
    }
}

impl DevicePlacement {
    /// Every engine shares the process-wide client for the selected `(accelerator, device)`.
    pub(crate) fn shared() -> Self {
        Self::new(PlacementMode::Shared, (0, 1))
    }

    /// Like [Self::shared], but worker `worker` of `workers` gets its own queue lane on the
    /// shared device. One worker, or a device with one queue, is the same as [Self::shared].
    pub(crate) fn shared_lane(worker: usize, workers: usize) -> Self {
        let queues = workers.clamp(1, u32::MAX as usize) as u32;
        Self::new(PlacementMode::Shared, (worker, queues))
    }

    /// Like [Self::shared_lane], but when the device exposes only one compute queue, workers
    /// after worker 0 open a dedicated device so they do not serialize on a single queue.
    pub(crate) fn shared_lane_or_own(worker: usize, workers: usize) -> Self {
        let queues = workers.clamp(1, u32::MAX as usize) as u32;
        Self::new(PlacementMode::SharedOrOwn, (worker, queues))
    }

    /// Opens one dedicated GPU client for this placement and reuses it across its engines.
    pub(crate) fn own() -> Self {
        Self::new(PlacementMode::Own, (0, 1))
    }

    fn new(mode: PlacementMode, lane: (usize, u32)) -> Self {
        Self {
            mode,
            lane,
            opened: OnceLock::new(),
            #[cfg(all(test, feature = "vulkan"))]
            handed_out: AtomicUsize::new(0),
        }
    }

    /// Opens or reuses a [GpuClient] for `accelerator` and `device`.
    pub(crate) fn open(&self, accelerator: Accelerator, device: Device) -> Result<GpuClient, GpuError> {
        let api = accelerator.gpu_api();

        match self.mode {
            PlacementMode::Shared => {
                let (worker, queues) = self.lane;
                let client = open_shared(api, device, queues)?;
                Ok(client.for_worker(worker))
            },
            PlacementMode::SharedOrOwn => {
                let (worker, queues) = self.lane;
                let client = open_shared(api, device, queues)?;
                if client.queue_count() >= 2 || worker == 0 {
                    return Ok(client.for_worker(worker));
                }

                self.open_own(api, device)
            },
            PlacementMode::Own => self.open_own(api, device),
        }
    }

    fn open_own(&self, api: GpuApi, device: Device) -> Result<GpuClient, GpuError> {
        if let Some(existing) = self.opened.get() {
            #[cfg(all(test, feature = "vulkan"))]
            self.handed_out.fetch_add(1, Ordering::Relaxed);
            return Ok(existing.clone());
        }

        let options = open_options(api);
        let client = GpuClient::open_with(device, options)?;
        let stored = self.opened.get_or_init(|| client);
        #[cfg(all(test, feature = "vulkan"))]
        self.handed_out.fetch_add(1, Ordering::Relaxed);
        Ok(stored.clone())
    }

    #[cfg(all(test, feature = "vulkan"))]
    pub(crate) fn opened(&self) -> Option<&GpuClient> {
        self.opened.get()
    }

    #[cfg(all(test, feature = "vulkan"))]
    pub(crate) fn handed_out(&self) -> usize {
        self.handed_out.load(Ordering::Relaxed)
    }
}

fn open_shared(api: GpuApi, device: Device, queues: u32) -> Result<GpuClient, GpuError> {
    let key = (api, device, queues);

    {
        let clients = SHARED_CLIENTS.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(existing) = clients.get(&key).and_then(WeakGpuClient::upgrade) {
            return Ok(existing);
        }
    }

    let mut options = open_options(api);
    options.requested_queues = queues;
    let client = GpuClient::open_with(device, options)?;

    let mut clients = SHARED_CLIENTS.lock().unwrap_or_else(|err| err.into_inner());
    if let Some(existing) = clients.get(&key).and_then(WeakGpuClient::upgrade) {
        return Ok(existing);
    }

    clients.insert(key, client.downgrade());
    Ok(client)
}
