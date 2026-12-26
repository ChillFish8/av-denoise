use std::ffi::{CStr, CString, c_char};
use std::fmt::Display;

use ash::vk;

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
    SubgroupSizes,
};

/// The subgroup operations every shader module declares.
const SUBGROUP_OPERATIONS: &[(vk::SubgroupFeatureFlags, &str)] = &[
    (vk::SubgroupFeatureFlags::BASIC, "subgroup basic"),
    (vk::SubgroupFeatureFlags::VOTE, "subgroup vote"),
    (vk::SubgroupFeatureFlags::ARITHMETIC, "subgroup arithmetic"),
    (vk::SubgroupFeatureFlags::BALLOT, "subgroup ballot"),
    (vk::SubgroupFeatureFlags::SHUFFLE, "subgroup shuffle"),
    (
        vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
        "subgroup shuffle relative",
    ),
];

/// A Vulkan instance and the logical device opened on one of its physical devices.
pub(super) struct VulkanDevice {
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    /// The queue family every queue comes from.
    pub family: u32,
    /// How many queues of `family` the device was created with.
    pub queue_count: u32,
    /// Whether `VK_EXT_memory_budget` is enabled.
    pub memory_budget: bool,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub properties: DeviceProperties,
    /// The UUID a pipeline cache made on this device carries in its header.
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    /// The device's `maxPushConstantsSize`.
    pub max_push_bytes: u32,
    pub push_descriptor: ash::khr::push_descriptor::Device,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period: f32,
    /// The bits a timestamp on the compute queue carries. Zero means the queue has no timestamps.
    pub timestamp_valid_bits: u32,
    /// Label attached to buffer allocations created on this device.
    pub buffer_label: String,
    /// Keeps the Vulkan loader loaded while the instance lives.
    _entry: ash::Entry,
}

impl VulkanDevice {
    /// Lists the discrete and integrated Vulkan GPUs in instance enumeration order.
    pub fn enumerate() -> Result<Vec<EnumeratedDevice>, GpuError> {
        // SAFETY: loading the Vulkan loader runs its initialisation code, which is sound for any
        // conforming loader. The entry lives across the instance lifetime.
        let loaded = unsafe { ash::Entry::load() };
        let entry = loaded.map_err(|error| device_error("load Vulkan", error))?;
        let instance = create_instance(&entry, DEFAULT_APP_NAME)?;

        let listed = enumerate_on(&instance);
        // SAFETY: nothing created from the instance outlives this function.
        unsafe { instance.destroy_instance(None) };

        listed
    }

    /// Opens the device `selector` names with the requested features and options.
    pub fn open(
        selector: Device,
        options: &OpenOptions,
        requested_queues: u32,
    ) -> Result<VulkanDevice, GpuError> {
        // SAFETY: loading the Vulkan loader runs its initialisation code, which is sound for any
        // conforming loader. The entry is kept alive for as long as the instance.
        let loaded = unsafe { ash::Entry::load() };
        let entry = loaded.map_err(|error| device_error("load Vulkan", error))?;
        let app_name = sanitize_app_name(options.app_name.as_deref());
        let instance = create_instance(&entry, app_name)?;

        let opened = open_on(&entry, &instance, selector, options, requested_queues);
        match opened {
            Ok(parts) => Ok(VulkanDevice {
                instance,
                physical: parts.physical,
                device: parts.device,
                family: parts.family,
                queue_count: parts.queue_count,
                memory_budget: parts.memory_budget,
                memory: parts.memory,
                properties: parts.properties,
                pipeline_cache_uuid: parts.pipeline_cache_uuid,
                max_push_bytes: parts.max_push_bytes,
                push_descriptor: parts.push_descriptor,
                timestamp_period: parts.timestamp_period,
                timestamp_valid_bits: parts.timestamp_valid_bits,
                buffer_label: format!("{app_name} buffer"),
                _entry: entry,
            }),
            Err(error) => {
                // SAFETY: nothing created from the instance outlives this failed open.
                unsafe { instance.destroy_instance(None) };
                Err(error)
            },
        }
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // SAFETY: the owner destroys every object made on the device before dropping it, and the
        // device is the only object made on the instance.
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// The parts of a [VulkanDevice] made on an existing instance.
struct DeviceParts {
    physical: vk::PhysicalDevice,
    device: ash::Device,
    family: u32,
    queue_count: u32,
    memory_budget: bool,
    memory: vk::PhysicalDeviceMemoryProperties,
    properties: DeviceProperties,
    pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    max_push_bytes: u32,
    push_descriptor: ash::khr::push_descriptor::Device,
    timestamp_period: f32,
    timestamp_valid_bits: u32,
}

fn create_instance(entry: &ash::Entry, app_name: &str) -> Result<ash::Instance, GpuError> {
    let app_name_c = CString::new(app_name).unwrap_or_else(|_| CString::from(c"av-gpu-client"));
    let application = vk::ApplicationInfo::default()
        .application_name(&app_name_c)
        .engine_name(c"av-gpu-client")
        .api_version(vk::API_VERSION_1_3);
    let create_info = vk::InstanceCreateInfo::default().application_info(&application);

    // SAFETY: the create info and the application info it points to live across the call.
    let created = unsafe { entry.create_instance(&create_info, None) };
    created.map_err(|error| device_error("create a Vulkan instance", error))
}

fn open_on(
    entry: &ash::Entry,
    instance: &ash::Instance,
    selector: Device,
    options: &OpenOptions,
    requested_queues: u32,
) -> Result<DeviceParts, GpuError> {
    let physical = select_physical(instance, selector)?;
    let support = Support::query(instance, physical)?;
    support.check()?;

    let mut supported = support.gpu_features;
    if options.disable_f16 {
        supported.f16 = false;
    }

    let missing = supported.missing_names(options.required_features);
    if let Some(&feature) = missing.first() {
        return Err(GpuError::MissingFeature {
            name: "device",
            feature,
        });
    }

    let requested_features = options.required_features.union(options.optional_features);
    let enabled_gpu = supported.intersect(requested_features);

    let (family, queue_count) = compute_family(instance, physical, requested_queues)?;
    let timestamp_valid_bits = timestamp_valid_bits(instance, physical, family);
    let features = EnabledFeatures {
        memory_budget: support.memory_budget,
        subgroup_sizes: support.subgroup_control.pinnable_sizes(),
        gpu: enabled_gpu,
    };
    let device = create_device(instance, physical, family, queue_count, features)?;

    let cooperative_matrices = if enabled_gpu.cooperative_matrix {
        query_cooperative_matrices(entry, instance, physical)?
    } else {
        Vec::new()
    };

    // SAFETY: `physical` came from this instance.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let properties = support.device_properties(&memory, enabled_gpu, cooperative_matrices);
    let push_descriptor = ash::khr::push_descriptor::Device::new(instance, &device);

    Ok(DeviceParts {
        physical,
        device,
        family,
        queue_count,
        memory_budget: support.memory_budget,
        memory,
        properties,
        pipeline_cache_uuid: support.properties.pipeline_cache_uuid,
        max_push_bytes: support.properties.limits.max_push_constants_size,
        push_descriptor,
        timestamp_period: support.properties.limits.timestamp_period,
        timestamp_valid_bits,
    })
}

fn enumerate_on(instance: &ash::Instance) -> Result<Vec<EnumeratedDevice>, GpuError> {
    // SAFETY: the instance is valid for the call.
    let listed = unsafe { instance.enumerate_physical_devices() };
    let physicals = listed.map_err(|error| device_error("list devices", error))?;

    let mut devices = Vec::new();
    let mut discrete_index = 0usize;
    let mut integrated_index = 0usize;

    for physical in physicals {
        // SAFETY: `physical` came from this instance.
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let (selector, is_discrete) = match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => {
                let selector = Device::Discrete {
                    index: discrete_index,
                };
                discrete_index += 1;
                (selector, true)
            },
            vk::PhysicalDeviceType::INTEGRATED_GPU => {
                let selector = Device::Integrated {
                    index: integrated_index,
                };
                integrated_index += 1;
                (selector, false)
            },
            _ => continue,
        };

        // SAFETY: `physical` came from this instance.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let device_memory_bytes = device_local_memory_bytes(&memory);
        let raw_name = properties.device_name_as_c_str();
        let name = raw_name.map(CStr::to_string_lossy).unwrap_or_default();
        devices.push(EnumeratedDevice {
            selector,
            name: name.into_owned(),
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            is_discrete,
            device_memory_bytes,
        });
    }

    Ok(devices)
}

/// Picks the physical device `selector` names, in the order Vulkan lists them.
///
/// An index counts only devices of its own type, so `discrete:1` is the second discrete GPU. The
/// default is the first discrete GPU, then integrated, other and virtual ones in turn.
fn select_physical(instance: &ash::Instance, selector: Device) -> Result<vk::PhysicalDevice, GpuError> {
    // SAFETY: the instance is valid for the call.
    let listed = unsafe { instance.enumerate_physical_devices() };
    let physicals = listed.map_err(|error| device_error("list devices", error))?;

    let typed: Vec<(vk::PhysicalDevice, vk::PhysicalDeviceType)> = physicals
        .into_iter()
        .map(|physical| {
            // SAFETY: `physical` came from this instance.
            let properties = unsafe { instance.get_physical_device_properties(physical) };
            (physical, properties.device_type)
        })
        .collect();
    select_matching_physical(&typed, selector)
}

fn select_matching_physical(
    typed: &[(vk::PhysicalDevice, vk::PhysicalDeviceType)],
    selector: Device,
) -> Result<vk::PhysicalDevice, GpuError> {
    let found = match selector {
        Device::Discrete { index } => nth_device_of_type(typed, vk::PhysicalDeviceType::DISCRETE_GPU, index),
        Device::Integrated { index } => {
            nth_device_of_type(typed, vk::PhysicalDeviceType::INTEGRATED_GPU, index)
        },
        Device::Default => {
            let preference = [
                vk::PhysicalDeviceType::DISCRETE_GPU,
                vk::PhysicalDeviceType::INTEGRATED_GPU,
                vk::PhysicalDeviceType::OTHER,
                vk::PhysicalDeviceType::VIRTUAL_GPU,
            ];
            preference
                .into_iter()
                .find_map(|device_type| nth_device_of_type(typed, device_type, 0))
        },
        Device::Virtual { .. } | Device::Cpu => {
            let message =
                format!("{selector:?} is not supported, expected default, discrete[:N] or integrated[:N]");
            return Err(GpuError::Device(message));
        },
    };

    let Some(physical) = found else {
        let count = typed.len();
        let message = format!("no Vulkan device matches {selector:?}, {count} listed");
        return Err(GpuError::Device(message));
    };

    Ok(physical)
}

fn nth_device_of_type(
    typed: &[(vk::PhysicalDevice, vk::PhysicalDeviceType)],
    wanted: vk::PhysicalDeviceType,
    index: usize,
) -> Option<vk::PhysicalDevice> {
    typed
        .iter()
        .filter(|(_, device_type)| *device_type == wanted)
        .nth(index)
        .map(|(physical, _)| *physical)
}

/// What a physical device reports about the features the shader modules need.
struct Support {
    name: String,
    properties: vk::PhysicalDeviceProperties,
    subgroup_size: u32,
    subgroup_stages: vk::ShaderStageFlags,
    subgroup_operations: vk::SubgroupFeatureFlags,
    /// How far pipelines on the device can control their subgroups.
    subgroup_control: SubgroupControl,
    gpu_features: GpuFeatures,
    memory_model: bool,
    memory_model_device_scope: bool,
    timeline_semaphore: bool,
    memory_budget: bool,
    push_descriptor: bool,
}

impl Support {
    /// Reads what the device supports.
    ///
    /// Extension-gated structs are only chained when the physical device advertises the matching
    /// extension, and Vulkan 1.3 structs are only chained on a 1.3 device.
    fn query(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Support, GpuError> {
        // SAFETY: `physical` came from this instance.
        let listed = unsafe { instance.enumerate_device_extension_properties(physical) };
        let extensions = listed.map_err(|error| device_error("list extensions", error))?;
        let has_extension = |wanted: &CStr| {
            extensions.iter().any(|extension| {
                let name = extension.extension_name_as_c_str();
                name == Ok(wanted)
            })
        };
        let memory_budget = has_extension(ash::ext::memory_budget::NAME);
        let push_descriptor = has_extension(ash::khr::push_descriptor::NAME);
        let shader_atomic_float_ext = has_extension(ash::ext::shader_atomic_float::NAME);
        let cooperative_matrix_ext = has_extension(ash::khr::cooperative_matrix::NAME);

        // SAFETY: `physical` came from this instance.
        let base_properties = unsafe { instance.get_physical_device_properties(physical) };
        let has_vulkan13 = base_properties.api_version >= vk::API_VERSION_1_3;

        let mut vulkan11_properties = vk::PhysicalDeviceVulkan11Properties::default();
        let mut vulkan13_properties = vk::PhysicalDeviceVulkan13Properties::default();
        let mut cooperative_matrix_properties = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default().push_next(&mut vulkan11_properties);
        if has_vulkan13 {
            properties2 = properties2.push_next(&mut vulkan13_properties);
        }

        if cooperative_matrix_ext {
            properties2 = properties2.push_next(&mut cooperative_matrix_properties);
        }
        // SAFETY: `physical` came from this instance and the chain outlives the call.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties2) };
        let properties = properties2.properties;

        let mut vulkan11_features = vk::PhysicalDeviceVulkan11Features::default();
        let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default();
        let mut vulkan13_features = vk::PhysicalDeviceVulkan13Features::default();
        let mut atomic_float_features = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        let mut cooperative_matrix_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vulkan11_features)
            .push_next(&mut vulkan12_features);
        if has_vulkan13 {
            features2 = features2.push_next(&mut vulkan13_features);
        }

        if shader_atomic_float_ext {
            features2 = features2.push_next(&mut atomic_float_features);
        }

        if cooperative_matrix_ext {
            features2 = features2.push_next(&mut cooperative_matrix_features);
        }
        // SAFETY: `physical` came from this instance and the chain outlives the call.
        unsafe { instance.get_physical_device_features2(physical, &mut features2) };
        let features10 = features2.features;

        let subgroup_control = SubgroupControl {
            size_control: vulkan13_features.subgroup_size_control == vk::TRUE,
            full_subgroups: vulkan13_features.compute_full_subgroups == vk::TRUE,
            stages: vulkan13_properties.required_subgroup_size_stages,
            min: vulkan13_properties.min_subgroup_size,
            max: vulkan13_properties.max_subgroup_size,
        };

        let storage_buffer_16bit = vulkan11_features.storage_buffer16_bit_access == vk::TRUE;
        let storage_buffer_8bit = vulkan12_features.storage_buffer8_bit_access == vk::TRUE;
        let coop_compute = cooperative_matrix_properties
            .cooperative_matrix_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE);
        let gpu_features = GpuFeatures {
            f16: vulkan12_features.shader_float16 == vk::TRUE && storage_buffer_16bit,
            int8: vulkan12_features.shader_int8 == vk::TRUE && storage_buffer_8bit,
            int16: features10.shader_int16 == vk::TRUE && storage_buffer_16bit,
            int64: features10.shader_int64 == vk::TRUE,
            float64: features10.shader_float64 == vk::TRUE,
            atomic_f32_add: shader_atomic_float_ext
                && atomic_float_features.shader_buffer_float32_atomic_add == vk::TRUE,
            atomic_f32_shared_add: shader_atomic_float_ext
                && atomic_float_features.shader_shared_float32_atomic_add == vk::TRUE,
            cooperative_matrix: cooperative_matrix_ext
                && cooperative_matrix_features.cooperative_matrix == vk::TRUE
                && coop_compute,
            ..GpuFeatures::none()
        };

        let raw_name = properties.device_name_as_c_str();
        let name = raw_name.map(CStr::to_string_lossy).unwrap_or_default();

        Ok(Support {
            name: name.into_owned(),
            properties,
            subgroup_size: vulkan11_properties.subgroup_size,
            subgroup_stages: vulkan11_properties.subgroup_supported_stages,
            subgroup_operations: vulkan11_properties.subgroup_supported_operations,
            subgroup_control,
            gpu_features,
            memory_model: vulkan12_features.vulkan_memory_model == vk::TRUE,
            memory_model_device_scope: vulkan12_features.vulkan_memory_model_device_scope == vk::TRUE,
            timeline_semaphore: vulkan12_features.timeline_semaphore == vk::TRUE,
            memory_budget,
            push_descriptor,
        })
    }

    /// Fails with every requirement the device lacks.
    fn check(&self) -> Result<(), GpuError> {
        let mut missing = Vec::new();

        let api_version = self.properties.api_version;
        let major = vk::api_version_major(api_version);
        let minor = vk::api_version_minor(api_version);
        if (major, minor) < (1, 3) {
            let requirement = format!("Vulkan 1.3 (it has {major}.{minor})");
            missing.push(requirement);
        }

        let requirements = [
            (self.memory_model, "vulkanMemoryModel"),
            (self.memory_model_device_scope, "vulkanMemoryModelDeviceScope"),
            (self.timeline_semaphore, "timelineSemaphore"),
            (self.push_descriptor, "VK_KHR_push_descriptor"),
        ];
        for (supported, name) in requirements {
            if !supported {
                let requirement = name.to_string();
                missing.push(requirement);
            }
        }

        if !self.subgroup_stages.contains(vk::ShaderStageFlags::COMPUTE) {
            let requirement = "subgroup operations in compute shaders".to_string();
            missing.push(requirement);
        }

        for (operation, name) in SUBGROUP_OPERATIONS {
            if !self.subgroup_operations.contains(*operation) {
                let requirement = name.to_string();
                missing.push(requirement);
            }
        }

        if missing.is_empty() {
            return Ok(());
        }

        let listed = missing.join(", ");
        let message = format!("`{}` lacks {listed}", self.name);
        Err(GpuError::Device(message))
    }

    /// The properties of the device opened with `enabled_features` and `cooperative_matrices`.
    fn device_properties(
        &self,
        memory: &vk::PhysicalDeviceMemoryProperties,
        enabled_features: GpuFeatures,
        cooperative_matrices: Vec<CooperativeMatrixProperties>,
    ) -> DeviceProperties {
        let host_mapped = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let host_mapped_device_memory = memory
            .memory_types_as_slice()
            .iter()
            .any(|memory_type| memory_type.property_flags.contains(host_mapped));
        let device_memory_bytes = device_local_memory_bytes(memory);
        let limits = &self.properties.limits;
        let storage_offset_alignment = limits.min_storage_buffer_offset_alignment;

        DeviceProperties {
            name: self.name.clone(),
            vendor_id: self.properties.vendor_id,
            device_id: self.properties.device_id,
            driver_version: self.properties.driver_version,
            subgroup_size: self.subgroup_size,
            pinnable_subgroup_sizes: self.subgroup_control.pinnable_sizes(),
            supports_f16: enabled_features.f16,
            enabled_features,
            cooperative_matrices,
            max_workgroups: limits.max_compute_work_group_count,
            max_shared_bytes: limits.max_compute_shared_memory_size,
            max_workgroup_invocations: limits.max_compute_work_group_invocations,
            max_workgroup_size: limits.max_compute_work_group_size,
            host_mapped_device_memory,
            device_memory_bytes,
            storage_offset_alignment: storage_offset_alignment.max(4),
        }
    }
}

/// The size in bytes of the largest device-local memory heap on the device.
fn device_local_memory_bytes(memory: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    memory
        .memory_heaps_as_slice()
        .iter()
        .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|heap| heap.size)
        .max()
        .unwrap_or(0)
}

/// How far pipelines on a device can control their subgroups.
#[derive(Debug, Clone, Copy)]
pub struct SubgroupControl {
    /// Whether the device has the `subgroupSizeControl` feature.
    pub size_control: bool,
    /// Whether the device has the `computeFullSubgroups` feature.
    pub full_subgroups: bool,
    /// The stages a pipeline can require a subgroup size on.
    pub stages: vk::ShaderStageFlags,
    /// The device's `minSubgroupSize`.
    pub min: u32,
    /// The device's `maxSubgroupSize`.
    pub max: u32,
}

impl SubgroupControl {
    /// The subgroup sizes a compute pipeline can require, or `None` when it cannot require one.
    pub fn pinnable_sizes(&self) -> Option<SubgroupSizes> {
        let compute = self.stages.contains(vk::ShaderStageFlags::COMPUTE);
        if !(self.size_control && compute) {
            return None;
        }

        Some(SubgroupSizes {
            min: self.min,
            max: self.max,
            full_subgroups: self.full_subgroups,
        })
    }
}

/// The queue family to open and how many of its queues to create.
///
/// One queue (or none asked for) takes the first compute family, as a single-queue client always
/// did. More take the compute family with the most queues up to `requested`, when it has at
/// least two, and fall back to one queue of the first compute family otherwise.
fn compute_family(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    requested: u32,
) -> Result<(u32, u32), GpuError> {
    // SAFETY: `physical` came from this instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let position = families
        .iter()
        .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE));

    let Some(first) = position else {
        let message = "the device has no compute queue".to_string();
        return Err(GpuError::Device(message));
    };

    if requested <= 1 {
        return Ok((first as u32, 1));
    }

    let mut best = (first as u32, 1);
    for (index, family) in families.iter().enumerate() {
        if !family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            continue;
        }

        let count = family.queue_count.min(requested);
        if count >= 2 && count > best.1 {
            best = (index as u32, count);
        }
    }

    Ok(best)
}

/// The bits a timestamp written on a queue of `family` carries.
fn timestamp_valid_bits(instance: &ash::Instance, physical: vk::PhysicalDevice, family: u32) -> u32 {
    // SAFETY: `physical` came from this instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    families
        .get(family as usize)
        .map_or(0, |properties| properties.timestamp_valid_bits)
}

/// The optional features a logical device is opened with.
#[derive(Debug, Clone, Copy)]
struct EnabledFeatures {
    /// Whether `VK_EXT_memory_budget` is enabled.
    memory_budget: bool,
    /// The subgroup sizes pipelines can pin, which turns on subgroup size control.
    subgroup_sizes: Option<SubgroupSizes>,
    /// The typed GPU shader features enabled on this logical device.
    gpu: GpuFeatures,
}

/// Opens the logical device with the required features and the optional ones in `features`.
fn create_device(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    queue_count: u32,
    features: EnabledFeatures,
) -> Result<ash::Device, GpuError> {
    let priorities = vec![1.0; queue_count as usize];
    let queue_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities);
    let queue_infos = [queue_info];

    let needs_atomic_float = features.gpu.atomic_f32_add || features.gpu.atomic_f32_shared_add;
    let push_descriptor_name = ash::khr::push_descriptor::NAME.as_ptr();
    let mut extensions: Vec<*const c_char> = vec![push_descriptor_name];
    if features.memory_budget {
        let memory_budget_name = ash::ext::memory_budget::NAME.as_ptr();
        extensions.push(memory_budget_name);
    }

    if needs_atomic_float {
        let atomic_float_name = ash::ext::shader_atomic_float::NAME.as_ptr();
        extensions.push(atomic_float_name);
    }

    if features.gpu.cooperative_matrix {
        let cooperative_matrix_name = ash::khr::cooperative_matrix::NAME.as_ptr();
        extensions.push(cooperative_matrix_name);
    }

    let features10 = vk::PhysicalDeviceFeatures::default()
        .shader_int16(features.gpu.int16)
        .shader_int64(features.gpu.int64)
        .shader_float64(features.gpu.float64);
    let storage_buffer_16bit = features.gpu.f16 || features.gpu.int16;
    let mut vulkan11_features =
        vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(storage_buffer_16bit);
    let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(features.gpu.f16)
        .shader_int8(features.gpu.int8)
        .storage_buffer8_bit_access(features.gpu.int8)
        .vulkan_memory_model(true)
        .vulkan_memory_model_device_scope(true)
        .timeline_semaphore(true);
    let subgroup_sizes = features.subgroup_sizes;
    let pins_subgroup_size = subgroup_sizes.is_some();
    let full_subgroups = subgroup_sizes.is_some_and(|sizes| sizes.full_subgroups);
    let mut vulkan13_features = vk::PhysicalDeviceVulkan13Features::default()
        .subgroup_size_control(pins_subgroup_size)
        .compute_full_subgroups(full_subgroups);
    let mut atomic_float_features = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
        .shader_buffer_float32_atomic_add(features.gpu.atomic_f32_add)
        .shader_shared_float32_atomic_add(features.gpu.atomic_f32_shared_add);
    let mut cooperative_matrix_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
        .cooperative_matrix(features.gpu.cooperative_matrix);

    let mut create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&extensions)
        .enabled_features(&features10)
        .push_next(&mut vulkan11_features)
        .push_next(&mut vulkan12_features)
        .push_next(&mut vulkan13_features);
    if needs_atomic_float {
        create_info = create_info.push_next(&mut atomic_float_features);
    }

    if features.gpu.cooperative_matrix {
        create_info = create_info.push_next(&mut cooperative_matrix_features);
    }

    // SAFETY: every feature and extension enabled here was checked as supported, and the create
    // info chain outlives the call.
    let created = unsafe { instance.create_device(physical, &create_info, None) };
    created.map_err(|error| device_error("create the device", error))
}

fn query_cooperative_matrices(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Result<Vec<CooperativeMatrixProperties>, GpuError> {
    let cooperative_matrix = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: `VK_KHR_cooperative_matrix` is advertised by `physical` on this instance.
    let listed = unsafe { cooperative_matrix.get_physical_device_cooperative_matrix_properties(physical) };
    let raw = listed.map_err(|error| device_error("list cooperative matrix properties", error))?;

    let entries = raw
        .into_iter()
        .filter_map(convert_cooperative_matrix_properties)
        .collect();
    Ok(entries)
}

fn convert_cooperative_matrix_properties(
    raw: vk::CooperativeMatrixPropertiesKHR<'_>,
) -> Option<CooperativeMatrixProperties> {
    let a_type = convert_component_type(raw.a_type)?;
    let b_type = convert_component_type(raw.b_type)?;
    let c_type = convert_component_type(raw.c_type)?;
    let result_type = convert_component_type(raw.result_type)?;
    let scope = convert_scope(raw.scope)?;

    Some(CooperativeMatrixProperties {
        m_size: raw.m_size,
        n_size: raw.n_size,
        k_size: raw.k_size,
        a_type,
        b_type,
        c_type,
        result_type,
        saturating_accumulation: raw.saturating_accumulation == vk::TRUE,
        scope,
    })
}

fn convert_component_type(component: vk::ComponentTypeKHR) -> Option<CooperativeMatrixType> {
    match component {
        vk::ComponentTypeKHR::FLOAT16 => Some(CooperativeMatrixType::F16),
        vk::ComponentTypeKHR::FLOAT32 => Some(CooperativeMatrixType::F32),
        vk::ComponentTypeKHR::FLOAT64 => Some(CooperativeMatrixType::F64),
        vk::ComponentTypeKHR::SINT8 => Some(CooperativeMatrixType::I8),
        vk::ComponentTypeKHR::SINT16 => Some(CooperativeMatrixType::I16),
        vk::ComponentTypeKHR::SINT32 => Some(CooperativeMatrixType::I32),
        vk::ComponentTypeKHR::SINT64 => Some(CooperativeMatrixType::I64),
        vk::ComponentTypeKHR::UINT8 => Some(CooperativeMatrixType::U8),
        vk::ComponentTypeKHR::UINT16 => Some(CooperativeMatrixType::U16),
        vk::ComponentTypeKHR::UINT32 => Some(CooperativeMatrixType::U32),
        vk::ComponentTypeKHR::UINT64 => Some(CooperativeMatrixType::U64),
        _ => None,
    }
}

fn convert_scope(scope: vk::ScopeKHR) -> Option<CooperativeMatrixScope> {
    match scope {
        vk::ScopeKHR::SUBGROUP => Some(CooperativeMatrixScope::Subgroup),
        vk::ScopeKHR::WORKGROUP => Some(CooperativeMatrixScope::Workgroup),
        vk::ScopeKHR::DEVICE => Some(CooperativeMatrixScope::Device),
        vk::ScopeKHR::QUEUE_FAMILY => Some(CooperativeMatrixScope::QueueFamily),
        _ => None,
    }
}

fn device_error(action: &str, error: impl Display) -> GpuError {
    let message = format!("cannot {action}, {error}");
    GpuError::Device(message)
}
