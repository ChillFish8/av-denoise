#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use av_denoise_core::{GpuApi, GpuClient, GpuError};

use super::accelerate::Accelerator;
use super::device::Device;
use crate::cache::open_options;

/// A scoped GPU device shared across workers by cloning.
///
/// Opens one [GpuClient] lazily on first use with the requested queue lane count and clones it for
/// subsequent callers. The device drops once every clone and every denoiser built on it are
/// dropped.
#[derive(Clone)]
pub struct SharedDevice {
    inner: Arc<SharedDeviceInner>,
}

struct SharedDeviceInner {
    queues: u32,
    client: Mutex<Option<GpuClient>>,
}

impl std::fmt::Debug for SharedDevice {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let opened = self
            .inner
            .client
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .is_some();

        formatter
            .debug_struct("SharedDevice")
            .field("queues", &self.inner.queues)
            .field("opened", &opened)
            .finish()
    }
}

impl SharedDevice {
    /// Creates a shared device handle that opens `lanes` hardware queue lanes on first use.
    pub fn new(lanes: usize) -> Self {
        let queues = lanes.clamp(1, u32::MAX as usize) as u32;
        let inner = SharedDeviceInner {
            queues,
            client: Mutex::new(None),
        };

        Self {
            inner: Arc::new(inner),
        }
    }

    /// Opens one [GpuClient] on first call and clones it for subsequent callers.
    pub(crate) fn open(&self, api: GpuApi, device: Device) -> Result<GpuClient, GpuError> {
        {
            let guard = self.inner.client.lock().unwrap_or_else(|err| err.into_inner());
            if let Some(existing) = guard.as_ref() {
                return Ok(existing.clone());
            }
        }

        let mut options = open_options(api);
        options.requested_queues = self.inner.queues;
        let client = GpuClient::open_with(device, options)?;

        let mut guard = self.inner.client.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(existing) = guard.as_ref() {
            return Ok(existing.clone());
        }

        *guard = Some(client.clone());
        Ok(client)
    }
}

/// How a placement opens or shares its [GpuClient].
#[derive(Debug)]
enum PlacementMode {
    /// Opens a dedicated GPU client for this placement and reuses it.
    Own,
    /// Uses a caller-provided GPU client stored in `opened`.
    Provided,
    /// Shares one [SharedDevice], binding `worker` to one of its queue lanes.
    Shared { shared: SharedDevice, worker: usize },
    /// Prefers a queue lane on [SharedDevice]. If the device exposes only one compute queue and
    /// `worker > 0`, falls back to a dedicated client for this placement.
    SharedOrOwn { shared: SharedDevice, worker: usize },
}

/// How a denoiser's engines obtain and reuse their [GpuClient].
pub(crate) struct DevicePlacement {
    mode: PlacementMode,
    opened: OnceLock<GpuClient>,
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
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
    /// Opens one dedicated GPU client for this placement and reuses it across its engines.
    pub(crate) fn own() -> Self {
        Self::new(PlacementMode::Own, OnceLock::new())
    }

    /// Reuses a caller-provided [GpuClient] across engines and rebuilds.
    pub(crate) fn with_client(client: GpuClient) -> Self {
        let opened = OnceLock::from(client);
        Self::new(PlacementMode::Provided, opened)
    }

    /// Opens through `shared` and binds `worker` to its own queue lane.
    pub(crate) fn shared_lane(shared: SharedDevice, worker: usize) -> Self {
        let mode = PlacementMode::Shared { shared, worker };
        Self::new(mode, OnceLock::new())
    }

    /// Like [Self::shared_lane], but when the device exposes only one compute queue, workers
    /// after worker 0 open a dedicated device so they do not serialize on a single queue.
    pub(crate) fn shared_lane_or_own(shared: SharedDevice, worker: usize) -> Self {
        let mode = PlacementMode::SharedOrOwn { shared, worker };
        Self::new(mode, OnceLock::new())
    }

    fn new(mode: PlacementMode, opened: OnceLock<GpuClient>) -> Self {
        Self {
            mode,
            opened,
            #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
            handed_out: AtomicUsize::new(0),
        }
    }

    /// Returns the caller-provided [GpuClient] when this placement was built with [Self::with_client].
    pub(crate) fn provided_client(&self) -> Option<GpuClient> {
        if !matches!(self.mode, PlacementMode::Provided) {
            return None;
        }

        let existing = self.opened.get()?;
        #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
        self.handed_out.fetch_add(1, Ordering::Relaxed);
        Some(existing.clone())
    }

    /// Opens or reuses a [GpuClient] for `accelerator` and `device`.
    pub(crate) fn open(&self, accelerator: Accelerator, device: Device) -> Result<GpuClient, GpuError> {
        let api = accelerator.gpu_api();

        match &self.mode {
            PlacementMode::Own | PlacementMode::Provided => self.open_own(api, device),
            PlacementMode::Shared { shared, worker } => {
                let client = shared.open(api, device)?;
                let worker_client = client.for_worker(*worker);
                Ok(worker_client)
            },
            PlacementMode::SharedOrOwn { shared, worker } => {
                let client = shared.open(api, device)?;
                if client.queue_count() >= 2 || *worker == 0 {
                    let worker_client = client.for_worker(*worker);
                    return Ok(worker_client);
                }

                self.open_own(api, device)
            },
        }
    }

    fn open_own(&self, api: GpuApi, device: Device) -> Result<GpuClient, GpuError> {
        if let Some(existing) = self.opened.get() {
            #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
            self.handed_out.fetch_add(1, Ordering::Relaxed);
            return Ok(existing.clone());
        }

        let options = open_options(api);
        let client = GpuClient::open_with(device, options)?;
        let stored = self.opened.get_or_init(|| client);
        #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
        self.handed_out.fetch_add(1, Ordering::Relaxed);
        Ok(stored.clone())
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn opened(&self) -> Option<&GpuClient> {
        self.opened.get()
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn handed_out(&self) -> usize {
        self.handed_out.load(Ordering::Relaxed)
    }
}
