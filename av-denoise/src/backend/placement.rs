use std::collections::HashMap;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use av_denoise_core::{GpuApi, GpuClient, GpuError};

use super::accelerate::Accelerator;
use super::device::Device;
use crate::cache::open_options;

type SharedKey = (GpuApi, Device);

static SHARED_CLIENTS: LazyLock<Mutex<HashMap<SharedKey, GpuClient>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Whether a denoiser's engines share the process's client or open a device of their own.
pub(crate) struct DevicePlacement {
    own: bool,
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
        Self::new(false)
    }

    /// Opens one dedicated GPU client for this placement and reuses it across its engines.
    pub(crate) fn own() -> Self {
        Self::new(true)
    }

    fn new(own: bool) -> Self {
        Self {
            own,
            opened: OnceLock::new(),
            #[cfg(test)]
            handed_out: AtomicUsize::new(0),
        }
    }

    /// Opens or reuses a [GpuClient] for `accelerator` and `device`.
    pub(crate) fn open(&self, accelerator: Accelerator, device: Device) -> Result<GpuClient, GpuError> {
        let api = accelerator.gpu_api();

        if !self.own {
            return open_shared(api, device);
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

fn open_shared(api: GpuApi, device: Device) -> Result<GpuClient, GpuError> {
    let key = (api, device);

    {
        let clients = SHARED_CLIENTS.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(existing) = clients.get(&key) {
            return Ok(existing.clone());
        }
    }

    let options = open_options(api);
    let client = GpuClient::open_with(device, options)?;

    let mut clients = SHARED_CLIENTS.lock().unwrap_or_else(|err| err.into_inner());
    let stored = clients.entry(key).or_insert(client);
    Ok(stored.clone())
}
