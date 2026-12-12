use std::collections::HashMap;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use av_denoise_core::{GpuApi, GpuClient, GpuError};

use super::accelerate::Accelerator;
use super::device::Device;
use crate::cache::open_options;

/// The API, the device, and how many queue lanes the shared client opened.
type SharedKey = (GpuApi, Device, u32);

static SHARED_CLIENTS: LazyLock<Mutex<HashMap<SharedKey, GpuClient>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Whether a denoiser's engines share the process's client or open a device of their own.
pub(crate) struct DevicePlacement {
    own: bool,
    /// The worker whose queue lane a shared client binds, and how many lanes the run opens.
    lane: (usize, u32),
    opened: OnceLock<GpuClient>,
    #[cfg(test)]
    handed_out: AtomicUsize,
}

impl std::fmt::Debug for DevicePlacement {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DevicePlacement")
            .field("own", &self.own)
            .field("opened", &self.opened.get().is_some())
            .finish()
    }
}

impl DevicePlacement {
    /// Every engine shares the process-wide client for the selected `(accelerator, device)`.
    pub(crate) fn shared() -> Self {
        Self::new(false, (0, 1))
    }

    /// Like [Self::shared], but worker `worker` of `workers` gets its own queue lane on the
    /// shared device. One worker, or a device with one queue, is the same as [Self::shared].
    pub(crate) fn shared_lane(worker: usize, workers: usize) -> Self {
        let queues = workers.clamp(1, u32::MAX as usize) as u32;
        Self::new(false, (worker, queues))
    }

    /// Opens one dedicated GPU client for this placement and reuses it across its engines.
    pub(crate) fn own() -> Self {
        Self::new(true, (0, 1))
    }

    fn new(own: bool, lane: (usize, u32)) -> Self {
        Self {
            own,
            lane,
            opened: OnceLock::new(),
            #[cfg(test)]
            handed_out: AtomicUsize::new(0),
        }
    }

    /// Opens or reuses a [GpuClient] for `accelerator` and `device`.
    pub(crate) fn open(&self, accelerator: Accelerator, device: Device) -> Result<GpuClient, GpuError> {
        let api = accelerator.gpu_api();

        if !self.own {
            let (worker, queues) = self.lane;
            let client = open_shared(api, device, queues)?;
            return Ok(client.for_worker(worker));
        }

        if let Some(existing) = self.opened.get() {
            #[cfg(test)]
            self.handed_out.fetch_add(1, Ordering::Relaxed);
            return Ok(existing.clone());
        }

        let options = open_options(api);
        let client = GpuClient::open_with(device, options)?;
        let stored = self.opened.get_or_init(|| client);
        #[cfg(test)]
        self.handed_out.fetch_add(1, Ordering::Relaxed);
        Ok(stored.clone())
    }

    #[cfg(test)]
    pub(crate) fn opened(&self) -> Option<&GpuClient> {
        self.opened.get()
    }

    #[cfg(test)]
    pub(crate) fn handed_out(&self) -> usize {
        self.handed_out.load(Ordering::Relaxed)
    }
}

fn open_shared(api: GpuApi, device: Device, queues: u32) -> Result<GpuClient, GpuError> {
    let key = (api, device, queues);

    {
        let clients = SHARED_CLIENTS.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(existing) = clients.get(&key) {
            return Ok(existing.clone());
        }
    }

    let mut options = open_options(api);
    options.requested_queues = queues;
    let client = GpuClient::open_with(device, options)?;

    let mut clients = SHARED_CLIENTS.lock().unwrap_or_else(|err| err.into_inner());
    let stored = clients.entry(key).or_insert(client);
    Ok(stored.clone())
}
