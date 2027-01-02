use std::fmt::Display;
use std::ptr::NonNull;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandQueue,
    MTLCommonCounterSetTimestamp,
    MTLCompileOptions,
    MTLComputePipelineState,
    MTLCopyAllDevices,
    MTLCounterSamplingPoint,
    MTLCounterSet,
    MTLCreateSystemDefaultDevice,
    MTLDevice,
    MTLGPUFamily,
    MTLLanguageVersion,
    MTLLibrary,
};

use crate::{
    CooperativeMatrixProperties,
    CooperativeMatrixScope,
    CooperativeMatrixType,
    Device,
    DeviceProperties,
    EnumeratedDevice,
    GpuError,
    GpuFeatures,
    OpenOptions,
};

/// The byte multiple Metal needs for a compute buffer's binding offset.
const COMPUTE_BUFFER_OFFSET_ALIGNMENT: u64 = 4;

/// Maximum workgroups per dimension exposed to callers, avoiding `u32` overflow in limit tests.
const MAX_COMPUTE_WORKGROUPS: u32 = 65_535;

/// Fallback timestamp period on Intel GPUs when two-point calibration is degenerate.
const INTEL_FALLBACK_TIMESTAMP_PERIOD: f32 = 83.333;

/// Minimal MSL kernel used to probe the device's exact SIMDgroup execution width.
const SUBGROUP_PROBE_SOURCE: &str =
    "#include <metal_stdlib>\nusing namespace metal;\nkernel void probe_subgroup() {}\n";

/// A Metal device opened directly through `objc2-metal`, with its one command queue.
pub(super) struct MetalDevice {
    /// The underlying `MTLDevice`.
    pub raw: Retained<ProtocolObject<dyn MTLDevice>>,
    /// The single serial `MTLCommandQueue` used for all submissions.
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub properties: DeviceProperties,
    /// Whether the device writes GPU timestamps at encoder boundaries.
    pub timestamps: bool,
    /// The cached timestamp counter set, when `timestamps` is true.
    pub timestamp_counter_set: Option<Retained<ProtocolObject<dyn MTLCounterSet>>>,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period: f32,
    /// The device's `recommendedMaxWorkingSetSize`, in bytes.
    pub working_set: u64,
}

// SAFETY: `MTLDevice`, `MTLCommandQueue`, and `MTLCounterSet` are thread-safe in Metal and may be
// retained, released, and called from any thread.
unsafe impl Send for MetalDevice {}
// SAFETY: `MTLDevice`, `MTLCommandQueue`, and `MTLCounterSet` allow concurrent shared access.
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    /// Lists the Metal GPUs, discrete first and integrated after.
    pub fn enumerate() -> Result<Vec<EnumeratedDevice>, GpuError> {
        autoreleasepool(|_| {
            let raw_devices = all_devices();
            let (discrete, integrated): (Vec<_>, Vec<_>) = raw_devices
                .into_iter()
                .partition(|device| is_discrete_device(device));

            let mut devices = Vec::with_capacity(discrete.len() + integrated.len());
            for (index, device) in discrete.into_iter().enumerate() {
                devices.push(EnumeratedDevice {
                    selector: Device::Discrete { index },
                    name: device.name().to_string(),
                    vendor_id: 0,
                    device_id: 0,
                    is_discrete: true,
                    device_memory_bytes: device.recommendedMaxWorkingSetSize(),
                });
            }

            for (index, device) in integrated.into_iter().enumerate() {
                devices.push(EnumeratedDevice {
                    selector: Device::Integrated { index },
                    name: device.name().to_string(),
                    vendor_id: 0,
                    device_id: 0,
                    is_discrete: false,
                    device_memory_bytes: device.recommendedMaxWorkingSetSize(),
                });
            }

            Ok(devices)
        })
    }

    /// Opens the device `selector` names with the requested features and options.
    pub fn open(selector: Device, options: &OpenOptions) -> Result<MetalDevice, GpuError> {
        autoreleasepool(|_| {
            let raw_devices = all_devices();
            let raw = select_device(raw_devices, selector)?;

            let supports_metal3 = raw.supportsFamily(MTLGPUFamily::Metal3);
            let supports_apple7 = raw.supportsFamily(MTLGPUFamily::Apple7);
            let supports_f16 = (supports_apple7 || supports_metal3) && !options.disable_f16;
            let supported = GpuFeatures {
                f16: supports_f16,
                int8: supports_metal3,
                int16: supports_metal3,
                int64: supports_metal3,
                float64: false,
                atomic_f32_add: supports_metal3,
                atomic_f32_shared_add: supports_metal3,
                cooperative_matrix: supports_apple7,
                ..GpuFeatures::none()
            };

            let missing = supported.missing_names(options.required_features);
            if let Some(&feature) = missing.first() {
                return Err(GpuError::MissingFeature {
                    name: "device",
                    feature,
                });
            }

            let requested = options.required_features.union(options.optional_features);
            let enabled = supported.intersect(requested);

            let queue = raw
                .newCommandQueue()
                .ok_or_else(|| device_error("create a command queue", "newCommandQueue returned nil"))?;

            let cooperative_matrices = if enabled.cooperative_matrix {
                apple_cooperative_matrices()
            } else {
                Vec::new()
            };

            let name = raw.name().to_string();
            let working_set = raw.recommendedMaxWorkingSetSize();
            let max_shared = raw.maxThreadgroupMemoryLength();
            let max_shared_bytes = u32::try_from(max_shared).unwrap_or(u32::MAX);
            let max_threads = raw.maxThreadsPerThreadgroup();
            let max_workgroup_size = [
                max_threads.width as u32,
                max_threads.height as u32,
                max_threads.depth as u32,
            ];
            let max_workgroup_invocations = max_threads.width as u32;
            let subgroup_size = probe_subgroup_size(&raw, supports_apple7);
            let timestamp_counter_set = find_timestamp_counter_set(&raw);
            let timestamps = timestamp_counter_set.is_some();
            let timestamp_period = detect_timestamp_period(&raw, &name);

            let properties = DeviceProperties {
                name,
                vendor_id: 0,
                device_id: 0,
                driver_version: 0,
                subgroup_size,
                pinnable_subgroup_sizes: None,
                supports_f16: enabled.f16,
                enabled_features: enabled,
                cooperative_matrices,
                max_workgroups: [MAX_COMPUTE_WORKGROUPS; 3],
                max_shared_bytes,
                max_workgroup_invocations,
                max_workgroup_size,
                host_mapped_device_memory: raw.hasUnifiedMemory(),
                device_memory_bytes: working_set,
                storage_offset_alignment: COMPUTE_BUFFER_OFFSET_ALIGNMENT,
            };

            Ok(MetalDevice {
                raw,
                queue,
                properties,
                timestamps,
                timestamp_counter_set,
                timestamp_period,
                working_set,
            })
        })
    }
}

fn all_devices() -> Vec<Retained<ProtocolObject<dyn MTLDevice>>> {
    let copied = MTLCopyAllDevices();
    let mut devices: Vec<_> = copied.to_vec();
    if devices.is_empty()
        && let Some(default_device) = MTLCreateSystemDefaultDevice()
    {
        devices.push(default_device);
    }

    devices
}

fn is_discrete_device(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    !device.isLowPower() && !device.hasUnifiedMemory()
}

/// Probes the exact SIMDgroup execution width by compiling a minimal compute pipeline.
fn probe_subgroup_size(device: &ProtocolObject<dyn MTLDevice>, supports_apple7: bool) -> u32 {
    let fallback = if supports_apple7 { 32 } else { 64 };
    let source = NSString::from_str(SUBGROUP_PROBE_SOURCE);
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version3_0);

    let library = match device.newLibraryWithSource_options_error(&source, Some(&options)) {
        Ok(library) => library,
        Err(error) => {
            tracing::warn!(
                error = %error.localizedDescription(),
                fallback,
                "failed to compile subgroup probe library, using fallback width",
            );
            return fallback;
        },
    };

    let entry_name = NSString::from_str("probe_subgroup");
    let Some(function) = library.newFunctionWithName(&entry_name) else {
        tracing::warn!(
            fallback,
            "subgroup probe entry point missing, using fallback width"
        );
        return fallback;
    };

    let pipeline = match device.newComputePipelineStateWithFunction_error(&function) {
        Ok(pipeline) => pipeline,
        Err(error) => {
            tracing::warn!(
                error = %error.localizedDescription(),
                fallback,
                "failed to build subgroup probe pipeline, using fallback width",
            );
            return fallback;
        },
    };

    let width = pipeline.threadExecutionWidth() as u32;
    if width > 0 && width.is_power_of_two() {
        return width;
    }

    tracing::warn!(
        probed = width,
        fallback,
        "subgroup probe returned non-power-of-two width, using fallback width",
    );
    fallback
}

/// Finds the Metal timestamp counter set when stage-boundary counter sampling is supported.
fn find_timestamp_counter_set(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
    if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
        return None;
    }

    let counter_sets = device.counterSets()?;
    // SAFETY: `MTLCommonCounterSetTimestamp` is an immutable framework constant string.
    let expected_name = unsafe { MTLCommonCounterSetTimestamp };

    counter_sets
        .to_vec()
        .into_iter()
        .find(|counter_set| counter_set.name().isEqualToString(expected_name))
}

/// Returns nanoseconds per GPU timestamp tick.
fn detect_timestamp_period(device: &ProtocolObject<dyn MTLDevice>, name: &str) -> f32 {
    if !name.starts_with("Intel") {
        return 1.0;
    }

    let (cpu_start, gpu_start) = sample_timestamps(device);
    let (cpu_end, gpu_end) = sample_timestamps(device);
    let cpu_delta = cpu_end.saturating_sub(cpu_start);
    let gpu_delta = gpu_end.saturating_sub(gpu_start);
    if cpu_delta > 0 && gpu_delta > 0 {
        return cpu_delta as f32 / gpu_delta as f32;
    }

    INTEL_FALLBACK_TIMESTAMP_PERIOD
}

fn sample_timestamps(device: &ProtocolObject<dyn MTLDevice>) -> (u64, u64) {
    let mut cpu: u64 = 0;
    let mut gpu: u64 = 0;
    let cpu_ptr = NonNull::from(&mut cpu);
    let gpu_ptr = NonNull::from(&mut gpu);
    // SAFETY: both pointers point to live local `u64` variables for the duration of the call.
    unsafe { device.sampleTimestamps_gpuTimestamp(cpu_ptr, gpu_ptr) };
    (cpu, gpu)
}

fn apple_cooperative_matrices() -> Vec<CooperativeMatrixProperties> {
    let entries = [
        (
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
        ),
        (
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F32,
            CooperativeMatrixType::F32,
        ),
        (
            CooperativeMatrixType::F32,
            CooperativeMatrixType::F32,
            CooperativeMatrixType::F32,
            CooperativeMatrixType::F32,
        ),
    ];

    entries
        .into_iter()
        .map(
            |(a_type, b_type, c_type, result_type)| CooperativeMatrixProperties {
                m_size: 8,
                n_size: 8,
                k_size: 8,
                a_type,
                b_type,
                c_type,
                result_type,
                saturating_accumulation: false,
                scope: CooperativeMatrixScope::Subgroup,
            },
        )
        .collect()
}

/// Picks the device `selector` names.
///
/// Discrete GPUs come first and integrated ones after, so `discrete:0` and `default` are the first
/// GPU on every Mac. An integrated index counts only integrated GPUs.
fn select_device(
    devices: Vec<Retained<ProtocolObject<dyn MTLDevice>>>,
    selector: Device,
) -> Result<Retained<ProtocolObject<dyn MTLDevice>>, GpuError> {
    let count = devices.len();
    let (mut ordered, integrated): (Vec<_>, Vec<_>) =
        devices.into_iter().partition(|device| is_discrete_device(device));
    let integrated_start = ordered.len();
    ordered.extend(integrated);

    let index = match selector {
        Device::Default => 0,
        Device::Discrete { index } => index,
        Device::Integrated { index } => integrated_start + index,
        Device::Virtual { .. } | Device::Cpu => {
            let message =
                format!("{selector:?} is not supported, expected default, discrete[:N] or integrated[:N]");
            return Err(GpuError::Device(message));
        },
    };

    let found = ordered.into_iter().nth(index);
    let Some(device) = found else {
        let message = format!("no Metal device matches {selector:?}, {count} listed");
        return Err(GpuError::Device(message));
    };

    Ok(device)
}

pub(super) fn device_error(action: &str, error: impl Display) -> GpuError {
    let message = format!("cannot {action}, {error}");
    GpuError::Device(message)
}
