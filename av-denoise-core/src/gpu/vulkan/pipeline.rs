use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use ash::vk;

use super::device::VulkanDevice;
use super::lock;
use super::pipeline_cache::DiskCache;
use super::queue::backend_error;
use crate::gpu::client::MAX_BINDINGS;
use crate::gpu::launch::check_push_size;
use crate::gpu::shaders::{KernelEntry, spirv_words};
use crate::gpu::{GpuError, SubgroupSizes};

/// New pipelines built between saves of the disk cache.
const PIPELINES_PER_SAVE: u64 = 32;

/// A pipeline and the layout its descriptors and push constants bind to.
#[derive(Debug, Copy, Clone)]
pub(super) struct BoundPipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

/// Compute pipelines built so far, one per kernel and set of spec values.
pub(super) struct Pipelines {
    disk: DiskCache,
    kernels: Mutex<HashMap<&'static str, Kernel>>,
    builds: AtomicU64,
    /// The device's `maxPushConstantsSize`.
    max_push_bytes: u32,
    /// The subgroup sizes a pipeline can require on the device.
    subgroup_sizes: Option<SubgroupSizes>,
}

/// The subgroups a kernel's pipelines require.
#[derive(Debug, Clone, Copy)]
struct SubgroupPin {
    /// The subgroup size every pipeline requires, or `None` for the driver's choice.
    size: Option<u32>,
    /// Whether every subgroup must be full.
    full_subgroups: bool,
}

/// The shader module and layouts of one kernel, shared by its pipelines.
struct Kernel {
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// The subgroups every pipeline of the kernel requires.
    subgroup: SubgroupPin,
    /// Pipelines keyed by their spec values.
    pipelines: HashMap<Vec<u32>, vk::Pipeline>,
}

impl Pipelines {
    /// Creates an empty set, with the disk cache in `dir` or the default directory.
    pub fn new(device: &VulkanDevice, dir: Option<&Path>) -> Result<Pipelines, GpuError> {
        let disk = DiskCache::open(device, dir)?;

        Ok(Pipelines {
            disk,
            kernels: Mutex::new(HashMap::new()),
            builds: AtomicU64::new(0),
            max_push_bytes: device.max_push_bytes,
            subgroup_sizes: device.properties.pinnable_subgroup_sizes,
        })
    }

    /// Pipelines built since the set was created.
    pub fn builds(&self) -> u64 {
        self.builds.load(Ordering::Relaxed)
    }

    /// The pipeline for `kernel` with `spec`, built on first use.
    ///
    /// Builds happen under one lock, so threads asking for new pipelines wait on each other. Every
    /// 32nd build saves the disk cache once the lock is released.
    pub fn get(
        &self,
        device: &ash::Device,
        kernel: &'static KernelEntry,
        spec: &[u32],
    ) -> Result<BoundPipeline, GpuError> {
        let (bound, save_now) = {
            let mut kernels = lock(&self.kernels);

            let compiled = match kernels.entry(kernel.name) {
                Entry::Occupied(occupied) => occupied.into_mut(),
                Entry::Vacant(vacant) => {
                    let subgroup_size = SubgroupSizes::pinned(self.subgroup_sizes, kernel.subgroup_size);
                    let threads = kernel.workgroup[0];
                    let full_subgroups =
                        SubgroupSizes::fills_subgroups(self.subgroup_sizes, subgroup_size, threads);
                    let pin = SubgroupPin {
                        size: subgroup_size,
                        full_subgroups,
                    };
                    let created = Kernel::new(device, kernel, self.max_push_bytes, pin)?;
                    vacant.insert(created)
                },
            };
            let layout = compiled.layout;

            if let Some(pipeline) = compiled.pipelines.get(spec) {
                return Ok(BoundPipeline {
                    pipeline: *pipeline,
                    layout,
                });
            }

            let pipeline = compiled.build(device, self.disk.cache, kernel, spec)?;
            compiled.pipelines.insert(spec.to_vec(), pipeline);

            let builds = self.builds.fetch_add(1, Ordering::Relaxed) + 1;
            let bound = BoundPipeline { pipeline, layout };
            (bound, builds.is_multiple_of(PIPELINES_PER_SAVE))
        };

        if save_now {
            self.disk.save(device);
        }

        Ok(bound)
    }

    /// Saves the disk cache when any pipeline was built since the last save.
    pub fn save_if_changed(&self, device: &ash::Device) {
        let unsaved = self.builds() % PIPELINES_PER_SAVE;
        if unsaved > 0 {
            self.disk.save(device);
        }
    }

    /// Destroys every pipeline and the disk cache. The device must be idle.
    pub fn destroy(&mut self, device: &ash::Device) {
        let kernels = self.kernels.get_mut();
        let kernels = kernels.unwrap_or_else(PoisonError::into_inner);

        for (_, kernel) in kernels.drain() {
            kernel.destroy(device);
        }

        self.disk.destroy(device);
    }
}

impl Kernel {
    fn new(
        device: &ash::Device,
        kernel: &'static KernelEntry,
        max_push_bytes: u32,
        subgroup: SubgroupPin,
    ) -> Result<Kernel, GpuError> {
        check_push_size(kernel.name, kernel.push_bytes, max_push_bytes)?;

        let words = spirv_words(kernel)?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: the words are a SPIR-V module built for this API version.
        let created = unsafe { device.create_shader_module(&module_info, None) };
        let module = created.map_err(|error| backend_error("create a shader module", error))?;

        let set_layout = match create_set_layout(device, kernel.bindings) {
            Ok(set_layout) => set_layout,
            Err(error) => {
                // SAFETY: the module was made above and nothing else uses it.
                unsafe { device.destroy_shader_module(module, None) };
                return Err(error);
            },
        };

        let layout = match create_pipeline_layout(device, set_layout, kernel.push_bytes) {
            Ok(layout) => layout,
            Err(error) => {
                // SAFETY: both objects were made above and nothing else uses them.
                unsafe {
                    device.destroy_descriptor_set_layout(set_layout, None);
                    device.destroy_shader_module(module, None);
                }
                return Err(error);
            },
        };

        Ok(Kernel {
            module,
            set_layout,
            layout,
            subgroup,
            pipelines: HashMap::new(),
        })
    }

    /// Builds the kernel's pipeline with `spec` applied through specialisation info.
    ///
    /// A kernel with a subgroup size requires it of the pipeline, and full subgroups when it can.
    fn build(
        &self,
        device: &ash::Device,
        cache: vk::PipelineCache,
        kernel: &'static KernelEntry,
        spec: &[u32],
    ) -> Result<vk::Pipeline, GpuError> {
        let value_bytes = size_of::<u32>();
        let map_entries: Vec<vk::SpecializationMapEntry> = kernel
            .spec_ids
            .iter()
            .enumerate()
            .map(|(index, spec_id)| vk::SpecializationMapEntry {
                constant_id: *spec_id,
                offset: (index * value_bytes) as u32,
                size: value_bytes,
            })
            .collect();
        let spec_data: &[u8] = bytemuck::cast_slice(spec);
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&map_entries)
            .data(spec_data);

        let entry_name = CString::new(kernel.entry).map_err(|error| shader_error(kernel, error))?;
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module)
            .name(&entry_name)
            .specialization_info(&specialization);

        let mut required_size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        if let Some(size) = self.subgroup.size {
            required_size = required_size.required_subgroup_size(size);
            stage = stage.push_next(&mut required_size);
        }

        if self.subgroup.full_subgroups {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }

        let create_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout);

        // SAFETY: the module, layout and cache are live, and every pointer in the create info
        // outlives the call.
        let created = unsafe { device.create_compute_pipelines(cache, &[create_info], None) };
        let mut pipelines = created.map_err(|(_, error)| shader_error(kernel, error))?;

        Ok(pipelines.remove(0))
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: the device is idle, so no submission still uses these objects.
        unsafe {
            for pipeline in self.pipelines.into_values() {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}

fn shader_error(kernel: &KernelEntry, error: impl std::fmt::Display) -> GpuError {
    let reason = format!("cannot create the pipeline, {error}");
    GpuError::Shader {
        name: kernel.name,
        reason,
    }
}

/// A push descriptor set layout of one storage buffer at each of `bindings`.
fn create_set_layout(device: &ash::Device, bindings: &[u32]) -> Result<vk::DescriptorSetLayout, GpuError> {
    let layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
        .iter()
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(*binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let create_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
        .bindings(&layout_bindings);

    // SAFETY: push descriptors are enabled and the bindings outlive the call.
    let created = unsafe { device.create_descriptor_set_layout(&create_info, None) };
    created.map_err(|error| backend_error("create a descriptor set layout", error))
}

fn create_pipeline_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_bytes: u32,
) -> Result<vk::PipelineLayout, GpuError> {
    let set_layouts = [set_layout];
    let push_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: push_bytes,
    };
    let push_ranges: &[vk::PushConstantRange] = if push_bytes > 0 { &[push_range] } else { &[] };
    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(push_ranges);

    // SAFETY: the set layout is live and the arrays outlive the call.
    let created = unsafe { device.create_pipeline_layout(&create_info, None) };
    created.map_err(|error| backend_error("create a pipeline layout", error))
}

/// Binds `pipeline`, `descriptors`, and `push` onto `command_buffer` for a compute dispatch.
fn bind_compute_state<'a>(
    device: &VulkanDevice,
    command_buffer: vk::CommandBuffer,
    pipeline: BoundPipeline,
    bind_pipeline: bool,
    descriptors: impl Iterator<Item = (u32, &'a vk::DescriptorBufferInfo)>,
    push: &[u8],
) {
    let mut writes = [vk::WriteDescriptorSet::default(); MAX_BINDINGS];
    let mut count = 0;
    for (binding, info) in descriptors {
        let infos = std::slice::from_ref(info);
        writes[count] = vk::WriteDescriptorSet::default()
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(infos);
        count += 1;
    }
    let writes = &writes[..count];

    let bind_point = vk::PipelineBindPoint::COMPUTE;
    // SAFETY: the command buffer is recording under the lock, the pipeline and layout are live
    // until the device is idle, and every buffer outlives the submission that uses it.
    unsafe {
        if bind_pipeline {
            device
                .device
                .cmd_bind_pipeline(command_buffer, bind_point, pipeline.pipeline);
        }

        if !writes.is_empty() {
            device.push_descriptor.cmd_push_descriptor_set(
                command_buffer,
                bind_point,
                pipeline.layout,
                0,
                writes,
            );
        }

        if !push.is_empty() {
            device.device.cmd_push_constants(
                command_buffer,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push,
            );
        }
    }
}

/// Records one dispatch of `pipeline` with each buffer of `descriptors` bound at its binding number
/// and `push` as push constants.
pub(super) fn record_dispatch<'a>(
    device: &VulkanDevice,
    command_buffer: vk::CommandBuffer,
    pipeline: BoundPipeline,
    bind_pipeline: bool,
    descriptors: impl Iterator<Item = (u32, &'a vk::DescriptorBufferInfo)>,
    push: &[u8],
    groups: [u32; 3],
) {
    bind_compute_state(device, command_buffer, pipeline, bind_pipeline, descriptors, push);
    // SAFETY: the compute pipeline, descriptors, and push constants are bound above.
    unsafe {
        device
            .device
            .cmd_dispatch(command_buffer, groups[0], groups[1], groups[2]);
    }
}

/// Records one indirect dispatch of `pipeline` reading `[x, y, z]` group counts from `indirect`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches record_dispatch with indirect buffer and offset"
)]
pub(super) fn record_dispatch_indirect<'a>(
    device: &VulkanDevice,
    command_buffer: vk::CommandBuffer,
    pipeline: BoundPipeline,
    bind_pipeline: bool,
    descriptors: impl Iterator<Item = (u32, &'a vk::DescriptorBufferInfo)>,
    push: &[u8],
    indirect: vk::Buffer,
    indirect_offset: u64,
) {
    bind_compute_state(device, command_buffer, pipeline, bind_pipeline, descriptors, push);
    // SAFETY: the compute pipeline, descriptors, and push constants are bound above, and
    // `indirect` has `INDIRECT_BUFFER` usage with at least 12 bytes at 4-byte aligned `indirect_offset`.
    unsafe {
        device
            .device
            .cmd_dispatch_indirect(command_buffer, indirect, indirect_offset);
    }
}
