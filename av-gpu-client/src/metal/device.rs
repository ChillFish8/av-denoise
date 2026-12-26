use std::fmt::Display;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLDevice, MTLGPUFamily};
use wgpu_hal::metal::Api;
use wgpu_hal::{Adapter as _, ExposedAdapter, Instance as _, InstanceDescriptor};
use wgpu_types::{DeviceType, Features, InstanceFlags, MemoryHints};

use crate::features::{DEFAULT_APP_NAME, sanitize_app_name};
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

/// A Metal device opened through wgpu-hal, with its one queue.
pub(super) struct MetalDevice {
    pub device: wgpu_hal::metal::Device,
    pub queue: wgpu_hal::metal::Queue,
    /// The `MTLDevice` under `device`, which buffers are made on.
    pub raw: Retained<ProtocolObject<dyn MTLDevice>>,
    pub properties: DeviceProperties,
    /// Whether the device writes GPU timestamps at encoder boundaries.
    pub timestamps: bool,
    /// The device's `recommendedMaxWorkingSetSize`, in bytes.
    pub working_set: u64,
}

impl MetalDevice {
    /// Lists the Metal GPUs, discrete first and integrated after.
    pub fn enumerate() -> Result<Vec<EnumeratedDevice>, GpuError> {
        let instance = create_instance(DEFAULT_APP_NAME)?;
        // SAFETY: the instance is live and no surface is passed.
        let adapters = unsafe { instance.enumerate_adapters(None) };
        let (discrete, integrated): (Vec<_>, Vec<_>) = adapters
            .into_iter()
            .partition(|adapter| adapter.info.device_type == DeviceType::DiscreteGpu);

        let mut devices = Vec::with_capacity(discrete.len() + integrated.len());
        for (index, adapter) in discrete.into_iter().enumerate() {
            let device_memory_bytes = adapter.adapter.raw_device().recommendedMaxWorkingSetSize();
            devices.push(EnumeratedDevice {
                selector: Device::Discrete { index },
                name: adapter.info.name,
                vendor_id: adapter.info.vendor,
                device_id: adapter.info.device,
                is_discrete: true,
                device_memory_bytes,
            });
        }

        for (index, adapter) in integrated.into_iter().enumerate() {
            let device_memory_bytes = adapter.adapter.raw_device().recommendedMaxWorkingSetSize();
            devices.push(EnumeratedDevice {
                selector: Device::Integrated { index },
                name: adapter.info.name,
                vendor_id: adapter.info.vendor,
                device_id: adapter.info.device,
                is_discrete: false,
                device_memory_bytes,
            });
        }

        Ok(devices)
    }

    /// Opens the device `selector` names with the requested features and options.
    pub fn open(selector: Device, options: &OpenOptions) -> Result<MetalDevice, GpuError> {
        let app_name = sanitize_app_name(options.app_name.as_deref());
        let instance = create_instance(app_name)?;

        // SAFETY: the instance is live and no surface is passed.
        let adapters = unsafe { instance.enumerate_adapters(None) };
        let exposed = select_adapter(adapters, selector)?;

        let raw_adapter = exposed.adapter.raw_device();
        let supports_metal3 = raw_adapter.supportsFamily(MTLGPUFamily::Metal3);
        let supports_apple7 = raw_adapter.supportsFamily(MTLGPUFamily::Apple7);
        let supports_f16 = exposed.features.contains(Features::SHADER_F16) && !options.disable_f16;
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

        let mut features = Features::empty();
        if enabled.f16 {
            features |= Features::SHADER_F16;
        }

        if exposed.features.contains(Features::TIMESTAMP_QUERY) {
            features |= Features::TIMESTAMP_QUERY;
        }

        let limits = &exposed.capabilities.limits;
        let hints = MemoryHints::Performance;
        // SAFETY: the features and limits are ones the adapter reports.
        let opened = unsafe { exposed.adapter.open(features, limits, &hints) };
        let open = opened.map_err(|error| device_error("open the device", error))?;

        let cooperative_matrices = if enabled.cooperative_matrix {
            apple_cooperative_matrices()
        } else {
            Vec::new()
        };

        let raw = open.device.raw_device().clone();
        let working_set = raw.recommendedMaxWorkingSetSize();
        let max_groups = limits.max_compute_workgroups_per_dimension;
        let max_shared = raw.maxThreadgroupMemoryLength();
        let max_shared_bytes = u32::try_from(max_shared).unwrap_or(u32::MAX);
        let max_workgroup_size = [
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
            limits.max_compute_workgroup_size_z,
        ];
        let properties = DeviceProperties {
            name: exposed.info.name.clone(),
            vendor_id: exposed.info.vendor,
            device_id: exposed.info.device,
            driver_version: 0,
            subgroup_size: exposed.info.subgroup_max_size,
            pinnable_subgroup_sizes: None,
            supports_f16: enabled.f16,
            enabled_features: enabled,
            cooperative_matrices,
            max_workgroups: [max_groups; 3],
            max_shared_bytes,
            max_workgroup_invocations: limits.max_compute_invocations_per_workgroup,
            max_workgroup_size,
            host_mapped_device_memory: true,
            device_memory_bytes: working_set,
            storage_offset_alignment: COMPUTE_BUFFER_OFFSET_ALIGNMENT,
        };

        Ok(MetalDevice {
            device: open.device,
            queue: open.queue,
            raw,
            properties,
            timestamps: features.contains(Features::TIMESTAMP_QUERY),
            working_set,
        })
    }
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

fn create_instance(app_name: &str) -> Result<wgpu_hal::metal::Instance, GpuError> {
    let instance_info = InstanceDescriptor {
        name: app_name,
        flags: InstanceFlags::empty(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        telemetry: None,
        display: None,
    };
    // SAFETY: the descriptor names no display, so the instance holds no borrowed handles.
    let created = unsafe { wgpu_hal::metal::Instance::init(&instance_info) };
    created.map_err(|error| device_error("create the instance", error))
}

/// Picks the adapter `selector` names.
///
/// Discrete GPUs come first and integrated ones after, so `discrete:0` and `default` are the first
/// GPU on every Mac. An integrated index counts only integrated GPUs.
fn select_adapter(
    adapters: Vec<ExposedAdapter<Api>>,
    selector: Device,
) -> Result<ExposedAdapter<Api>, GpuError> {
    let count = adapters.len();
    let (mut ordered, integrated): (Vec<_>, Vec<_>) = adapters
        .into_iter()
        .partition(|adapter| adapter.info.device_type == DeviceType::DiscreteGpu);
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
    let Some(adapter) = found else {
        let message = format!("no Metal device matches {selector:?}, {count} listed");
        return Err(GpuError::Device(message));
    };

    Ok(adapter)
}

pub(super) fn device_error(action: &str, error: impl Display) -> GpuError {
    let message = format!("cannot {action}, {error}");
    GpuError::Device(message)
}
