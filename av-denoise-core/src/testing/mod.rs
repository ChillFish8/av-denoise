#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) mod models;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) mod signals;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use std::str::FromStr;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{Device, GpuApi, GpuClient, OpenOptions};
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use crate::gpu::{KernelEntry, SubgroupSizes};

const ACCELERATOR_ENV: &str = "AVD_TEST_ACCELERATOR";
const DEVICE_ENV: &str = "AVD_TEST_DEVICE";

/// The subgroup size every subgroup probe pins.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) const PROBE_SUBGROUP_SIZE: u32 = 64;

/// Every accelerator name, in the order the default is picked from.
const ACCELERATORS: &[&str] = &["vulkan", "metal"];

/// Luma template standard deviation (in 8-bit units) for AV1 film grain parameters and `seed`.
pub fn luma_seed_sigma(coeffs: &[i32; 24], ar_shift: u32, grain_scale_shift: u32, seed: u16) -> f64 {
    crate::grain::template::seed_sigma(
        coeffs,
        ar_shift,
        grain_scale_shift,
        crate::grain::template::TemplatePlane::Luma,
        seed,
    )
}

/// Opens a GPU client on the device `AVD_TEST_DEVICE` names.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn test_gpu_client() -> GpuClient {
    let options = OpenOptions::default();
    test_gpu_client_with(options)
}

/// Opens a GPU client with `options` on the device `AVD_TEST_DEVICE` names.
///
/// Unless `options` names an API, it is the one `AVD_TEST_ACCELERATOR` names, or the default when
/// that is not a GPU API. The pipeline cache goes in a shared directory under the system temp
/// directory unless `options` names one.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn test_gpu_client_with(mut options: OpenOptions) -> GpuClient {
    if options.api.is_none() {
        let api = test_gpu_api();
        options.api = Some(api);
    }

    if options.pipeline_cache_dir.is_none() {
        let test_cache_dir = std::env::temp_dir().join("av-denoise-test-pipelines");
        options.pipeline_cache_dir = Some(test_cache_dir);
    }

    let selector = test_selector();
    let opened = GpuClient::open_with(selector, options);
    opened.unwrap_or_else(|error| panic!("{DEVICE_ENV}={selector:?}: {error}"))
}

/// Whether `client` runs `probe` on the [PROBE_SUBGROUP_SIZE] lanes the probe pins.
///
/// A device that cannot pin that size runs the probe on the driver's width, and the caller skips
/// its test. Metal never pins a size.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) fn probe_runs_pinned(client: &GpuClient, probe: &KernelEntry) -> bool {
    #[cfg(feature = "vulkan")]
    let required = probe.subgroup_size;
    #[cfg(not(feature = "vulkan"))]
    let required = None;

    let sizes = client.properties().pinnable_subgroup_sizes;
    let pinned = SubgroupSizes::pinned(sizes, required);
    if pinned == Some(PROBE_SUBGROUP_SIZE) {
        return true;
    }

    let name = probe.name;
    eprintln!("skipped: {name} needs a device that can pin wave{PROBE_SUBGROUP_SIZE}");
    false
}

/// The GPU API `AVD_TEST_ACCELERATOR` names, or the default one.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn test_gpu_api() -> GpuApi {
    match test_accelerator() {
        #[cfg(feature = "vulkan")]
        "vulkan" => GpuApi::Vulkan,
        #[cfg(feature = "metal")]
        "metal" => GpuApi::Metal,
        _ => GpuApi::default(),
    }
}

/// The device selector `AVD_TEST_DEVICE` names, parsed.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn test_selector() -> Device {
    let label = test_device_label();
    let parsed = Device::from_str(&label);
    parsed.unwrap_or_else(|message| panic!("{DEVICE_ENV}={label}: {message}"))
}

/// The device selector the test environment names, such as `discrete:1`.
///
/// Without `AVD_TEST_DEVICE` it is `default`, which leaves the pick to the backend.
pub fn test_device_label() -> String {
    std::env::var(DEVICE_ENV).unwrap_or_else(|_| "default".to_string())
}

/// The accelerator the test environment names, or the first one this build has.
///
/// Without `AVD_TEST_ACCELERATOR` the first compiled backend is used, in the order vulkan, metal.
/// Panics when the name is unknown, not compiled in, or no backend is compiled at all.
pub fn test_accelerator() -> &'static str {
    let requested = std::env::var(ACCELERATOR_ENV).ok();
    let compiled = compiled_accelerators();
    let picked = pick_accelerator(requested.as_deref(), &compiled);
    picked.unwrap_or_else(|message| panic!("{message}"))
}

fn compiled_accelerators() -> Vec<&'static str> {
    let features = [
        ("vulkan", cfg!(feature = "vulkan")),
        ("metal", cfg!(feature = "metal")),
    ];

    features
        .into_iter()
        .filter(|(_, enabled)| *enabled)
        .map(|(name, _)| name)
        .collect()
}

/// Picks the accelerator `requested` names, or the first of `compiled` in [ACCELERATORS] order when
/// nothing is requested.
///
/// The error says why the name cannot be used, or that no backend is compiled in at all.
fn pick_accelerator(requested: Option<&str>, compiled: &[&str]) -> Result<&'static str, String> {
    let Some(name) = requested else {
        let first_compiled = ACCELERATORS.iter().find(|known| compiled.contains(known));
        let accepted = ACCELERATORS.join(", ");
        let message =
            format!("no accelerator is compiled in, build with `--features` naming one of {accepted}");
        return first_compiled.copied().ok_or(message);
    };

    let Some(known) = ACCELERATORS.iter().find(|known| **known == name) else {
        let accepted = ACCELERATORS.join(", ");
        let message =
            format!("{ACCELERATOR_ENV}={name} is not a known accelerator, expected one of {accepted}");
        return Err(message);
    };

    if !compiled.contains(known) {
        let message =
            format!("{ACCELERATOR_ENV}={name} is known but not compiled in, build with `--features {name}`");
        return Err(message);
    }

    Ok(known)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_the_first_compiled_in_accelerator_order() {
        let over_metal = pick_accelerator(None, &["metal", "vulkan"]);
        let only_metal = pick_accelerator(None, &["metal"]);

        assert_eq!(over_metal, Ok("vulkan"));
        assert_eq!(only_metal, Ok("metal"));
    }

    #[test]
    fn default_without_a_compiled_backend_is_an_error() {
        let message = pick_accelerator(None, &[]).unwrap_err();

        assert!(message.contains("--features"));
    }

    #[test]
    fn requested_compiled_accelerator_is_used() {
        let picked = pick_accelerator(Some("metal"), &["vulkan", "metal"]);

        assert_eq!(picked, Ok("metal"));
    }

    #[test]
    fn unknown_accelerator_lists_the_accepted_names() {
        let message = pick_accelerator(Some("opencl"), &["vulkan"]).unwrap_err();

        assert!(message.contains("opencl"));
        assert!(message.contains("vulkan, metal"));
    }

    #[test]
    fn known_but_missing_accelerator_names_the_feature() {
        let message = pick_accelerator(Some("metal"), &["vulkan"]).unwrap_err();

        assert!(message.contains("`--features metal`"));
    }
}
