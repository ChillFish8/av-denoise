use std::panic::{self, AssertUnwindSafe, PanicHookInfo};
use std::sync::Mutex;

use av_denoise_core::GpuClient;

use super::accelerate::Accelerator;
use super::device::Device;
use crate::cache::open_options;

/// Backends already reported as unavailable, and the lock guarding the panic hook.
pub(super) static PROBED: Mutex<Vec<Accelerator>> = Mutex::new(Vec::new());

/// Opens a GPU client for `accelerator` on `device`, or reports that the backend cannot run here.
pub(crate) fn open_client(accelerator: Accelerator, device: Device) -> Option<GpuClient> {
    let mut probed = PROBED.lock().unwrap_or_else(|err| err.into_inner());
    let options = open_options(accelerator.gpu_api());

    let opened = quiet_panics(|| {
        let client = GpuClient::open_with(device, options)?;
        client.sync()?;
        Ok::<GpuClient, av_denoise_core::GpuError>(client)
    });

    match opened {
        Ok(Ok(client)) => Some(client),
        Ok(Err(err)) => {
            tracing::debug!(err = ?err, "could not use the {accelerator} runtime");
            None
        },
        Err(_) => {
            if !probed.contains(&accelerator) {
                probed.push(accelerator);
                tracing::warn!(
                    "the {accelerator} backend is enabled but did not start, its driver libraries are probably missing"
                );
            }

            None
        },
    }
}

/// Runs `work`, turning a panic into an `Err` and routing the panic message to the debug log.
pub(super) fn quiet_panics<T>(work: impl FnOnce() -> T) -> std::thread::Result<T> {
    let previous = panic::take_hook();
    let quiet_hook = Box::new(|info: &PanicHookInfo<'_>| tracing::debug!("{info}"));
    panic::set_hook(quiet_hook);

    let unwind_safe_work = AssertUnwindSafe(work);
    let result = panic::catch_unwind(unwind_safe_work);
    panic::set_hook(previous);
    result
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    #[test]
    fn a_panic_inside_becomes_an_error() {
        let _probed = PROBED.lock().unwrap_or_else(|err| err.into_inner());

        let panicked = quiet_panics(|| panic!("the backend fell over"));
        let returned = quiet_panics(|| 7);

        assert!(panicked.is_err());
        assert_eq!(returned.unwrap(), 7);
    }

    #[test]
    fn the_panic_hook_is_restored() {
        let _probed = PROBED.lock().unwrap_or_else(|err| err.into_inner());

        let marker = Arc::new(AtomicBool::new(false));
        let flag = marker.clone();
        let marking_hook = Box::new(move |_: &PanicHookInfo<'_>| flag.store(true, Ordering::SeqCst));
        panic::set_hook(marking_hook);

        let _ = quiet_panics(|| panic!("swallowed by the quiet hook"));
        assert!(
            !marker.load(Ordering::SeqCst),
            "the quiet hook did not replace the installed one",
        );

        let _ = panic::catch_unwind(|| panic!("seen by the restored hook"));
        let restored = marker.load(Ordering::SeqCst);
        let _ = panic::take_hook();

        assert!(restored, "the probe left its own panic hook installed");
    }
}
