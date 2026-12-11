//! Picking a backend that actually works on this machine

use super::accelerate::Accelerator;
use super::device::Device;
use super::probe::open_client;
use super::resolve::resolve;

/// Returns the first accelerator, in order of preference, whose client can be built and synchronised
/// on `device`.
///
/// ```no_run
/// use av_denoise::Device;
/// use av_denoise::accelerate::get_default_accelerators;
/// use av_denoise::sniff::sniff_best_accelerator;
///
/// let preferred = get_default_accelerators();
/// match sniff_best_accelerator(&preferred, &Device::Default) {
///     Some(accelerator) => println!("running on {accelerator}"),
///     None => println!("no usable backend on this machine"),
/// }
/// ```
pub fn sniff_best_accelerator(enable: &[Accelerator], device: &Device) -> Option<Accelerator> {
    for &accelerator in enable {
        let Ok(_) = resolve(accelerator, *device) else {
            continue;
        };

        if open_client(accelerator, *device).is_some() {
            return Some(accelerator);
        }
    }

    None
}
