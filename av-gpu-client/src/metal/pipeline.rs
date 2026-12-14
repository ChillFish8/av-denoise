use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt::Display;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use wgpu_hal::metal::{
    BindGroupLayout,
    Buffer,
    CommandEncoder,
    ComputePipeline,
    Device,
    PipelineLayout,
    QuerySet,
};
use wgpu_hal::{
    BindGroupDescriptor,
    BindGroupEntry,
    BindGroupLayoutDescriptor,
    BindGroupLayoutFlags,
    BufferBinding,
    CommandEncoder as _,
    ComputePassDescriptor,
    ComputePipelineDescriptor,
    Device as _,
    PassTimestampWrites,
    PipelineLayoutDescriptor,
    PipelineLayoutFlags,
    ProgrammableStage,
    ShaderInput,
    ShaderModuleDescriptor,
};
use wgpu_types::{BindGroupLayoutEntry, BindingType, BufferBindingType, ShaderRuntimeChecks, ShaderStages};

use super::lock;
use crate::GpuError;
use crate::launch::check_push_size;
use crate::shaders::{KernelEntry, msl_source};

/// The most push constant bytes a kernel takes, matching the `setBytes` limit.
const MAX_PUSH_BYTES: u32 = 4096;

/// A pipeline and the layouts its buffers bind through.
pub(super) struct BoundPipeline<'a> {
    pub pipeline: &'a ComputePipeline,
    pub group_layout: &'a BindGroupLayout,
    pub layout: &'a PipelineLayout,
}

/// A range of a buffer bound to one slot.
#[derive(Clone, Copy)]
pub(super) struct Binding<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
    pub bytes: u64,
}

/// Compute pipelines built so far, one per kernel and set of spec values.
pub(super) struct Pipelines {
    kernels: Mutex<HashMap<&'static str, Kernel>>,
    builds: AtomicU64,
}

/// The layouts of one kernel, shared by its pipelines.
struct Kernel {
    group_layout: BindGroupLayout,
    layout: PipelineLayout,
    /// Pipelines keyed by their spec values.
    pipelines: HashMap<Vec<u32>, ComputePipeline>,
}

impl Pipelines {
    pub fn new() -> Pipelines {
        Pipelines {
            kernels: Mutex::new(HashMap::new()),
            builds: AtomicU64::new(0),
        }
    }

    /// Pipelines built since the set was created.
    #[cfg(any(test, feature = "test-support"))]
    pub fn builds(&self) -> u64 {
        self.builds.load(Ordering::Relaxed)
    }

    /// Runs `use_pipeline` with the pipeline for `kernel` with `spec`, built on first use.
    ///
    /// The set stays locked while `use_pipeline` runs, so threads dispatching take turns.
    pub fn with<R>(
        &self,
        device: &Device,
        kernel: &'static KernelEntry,
        spec: &[u32],
        use_pipeline: impl FnOnce(BoundPipeline<'_>) -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        let mut kernels = lock(&self.kernels);

        let compiled = match kernels.entry(kernel.name) {
            Entry::Occupied(occupied) => occupied.into_mut(),
            Entry::Vacant(vacant) => {
                let created = Kernel::new(device, kernel)?;
                vacant.insert(created)
            },
        };

        if !compiled.pipelines.contains_key(spec) {
            let pipeline = compiled.build(device, kernel, spec)?;
            compiled.pipelines.insert(spec.to_vec(), pipeline);
            self.builds.fetch_add(1, Ordering::Relaxed);
        }

        let bound = BoundPipeline {
            pipeline: &compiled.pipelines[spec],
            group_layout: &compiled.group_layout,
            layout: &compiled.layout,
        };
        use_pipeline(bound)
    }

    /// Destroys every pipeline and layout. The device must be idle.
    pub fn destroy(&mut self, device: &Device) {
        let kernels = self.kernels.get_mut();
        let kernels = kernels.unwrap_or_else(PoisonError::into_inner);

        for (_, kernel) in kernels.drain() {
            kernel.destroy(device);
        }
    }
}

impl Kernel {
    /// Creates the layouts of `kernel`.
    ///
    /// wgpu-hal numbers buffer slots in entry order when a layout has no immediates. Binding N is
    /// then `[[buffer(N)]]`, and the push constants, when the kernel takes any, sit in the slot
    /// after the highest binding. A stripped binding below the highest keeps its slot, so the
    /// slots after it keep their numbers.
    fn new(device: &Device, kernel: &'static KernelEntry) -> Result<Kernel, GpuError> {
        check_push_size(kernel.name, kernel.push_bytes, MAX_PUSH_BYTES)?;

        let slots = slot_count(kernel);
        let binding_slots = kernel.binding_slots();
        let entries: Vec<BindGroupLayoutEntry> = (0..slots)
            .map(|slot| storage_entry(slot, slot >= binding_slots))
            .collect();
        let group_info = BindGroupLayoutDescriptor {
            label: Some(kernel.name),
            flags: BindGroupLayoutFlags::empty(),
            entries: &entries,
        };
        // SAFETY: the descriptor is valid for this device.
        let created = unsafe { device.create_bind_group_layout(&group_info) };
        let group_layout = created.map_err(|error| shader_error(kernel, error))?;

        let group_layouts = [Some(&group_layout)];
        let layout_info = PipelineLayoutDescriptor {
            label: Some(kernel.name),
            flags: PipelineLayoutFlags::empty(),
            bind_group_layouts: &group_layouts,
            immediate_size: 0,
        };
        // SAFETY: the descriptor is valid for this device and names a live group layout.
        let created = unsafe { device.create_pipeline_layout(&layout_info) };
        let layout = match created {
            Ok(layout) => layout,
            Err(error) => {
                // SAFETY: nothing uses the group layout yet.
                unsafe { device.destroy_bind_group_layout(group_layout) };
                return Err(shader_error(kernel, error));
            },
        };

        Ok(Kernel {
            group_layout,
            layout,
            pipelines: HashMap::new(),
        })
    }

    /// Compiles the kernel's MSL with `spec` defined and builds its pipeline.
    fn build(
        &self,
        device: &Device,
        kernel: &'static KernelEntry,
        spec: &[u32],
    ) -> Result<ComputePipeline, GpuError> {
        let source = msl_source(kernel, spec)?;
        let [width, height, depth] = kernel.workgroup;
        let workgroup = (kernel.msl_entry.to_string(), (width, height, depth));
        let num_workgroups = [workgroup].into_iter().collect();
        let input = ShaderInput::Msl {
            shader: &source,
            num_workgroups,
        };

        let module_info = ShaderModuleDescriptor {
            label: Some(kernel.name),
            runtime_checks: ShaderRuntimeChecks::unchecked(),
        };
        // SAFETY: the source is MSL for this device, with every spec value defined.
        let created = unsafe { device.create_shader_module(&module_info, input) };
        let module = created.map_err(|error| shader_error(kernel, error))?;

        let constants = Default::default();
        let pipeline_info = ComputePipelineDescriptor {
            label: Some(kernel.name),
            layout: &self.layout,
            stage: ProgrammableStage {
                module: &module,
                entry_point: kernel.msl_entry,
                constants: &constants,
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        };
        // SAFETY: the descriptor names a live module and layout made on this device.
        let built = unsafe { device.create_compute_pipeline(&pipeline_info) };
        // SAFETY: the pipeline keeps its own reference to the compiled function.
        unsafe { device.destroy_shader_module(module) };

        built.map_err(|error| shader_error(kernel, error))
    }

    fn destroy(self, device: &Device) {
        // SAFETY: the device is idle, so no command buffer still uses these objects.
        unsafe {
            for (_, pipeline) in self.pipelines {
                device.destroy_compute_pipeline(pipeline);
            }

            device.destroy_pipeline_layout(self.layout);
            device.destroy_bind_group_layout(self.group_layout);
        }
    }
}

/// Opens a compute pass that writes `stamps` at its start and end when given.
pub(super) fn begin_pass(
    encoder: &mut CommandEncoder,
    label: &str,
    stamps: Option<PassTimestampWrites<'_, QuerySet>>,
) {
    let pass = ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: stamps,
    };
    // SAFETY: the encoder is recording with no pass open.
    unsafe { encoder.begin_compute_pass(&pass) };
}

/// Records one dispatch of `bound` with `bindings` bound in slot order, inside the open pass.
pub(super) fn record_dispatch(
    device: &Device,
    encoder: &mut CommandEncoder,
    kernel: &'static KernelEntry,
    bound: &BoundPipeline<'_>,
    bindings: &[Binding<'_>],
    groups: [u32; 3],
) -> Result<(), GpuError> {
    with_bound_compute_pass(device, encoder, kernel, bound, bindings, |encoder| {
        // SAFETY: the compute pipeline and bind group are bound inside the open compute pass.
        unsafe { encoder.dispatch_workgroups(groups) };
    })
}

/// Records one indirect dispatch of `bound` reading `[x, y, z]` group counts from `indirect`.
pub(super) fn record_dispatch_indirect(
    device: &Device,
    encoder: &mut CommandEncoder,
    kernel: &'static KernelEntry,
    bound: &BoundPipeline<'_>,
    bindings: &[Binding<'_>],
    indirect: &Buffer,
    indirect_offset: u64,
) -> Result<(), GpuError> {
    with_bound_compute_pass(device, encoder, kernel, bound, bindings, |encoder| {
        // SAFETY: the compute pipeline and bind group are bound inside the open compute pass, and
        // `indirect` has at least 12 bytes at 4-byte aligned `indirect_offset`.
        unsafe { encoder.dispatch_workgroups_indirect(indirect, indirect_offset) };
    })
}

/// Binds `bound` and `bindings` inside the open compute pass and runs `dispatch`.
fn with_bound_compute_pass(
    device: &Device,
    encoder: &mut CommandEncoder,
    kernel: &'static KernelEntry,
    bound: &BoundPipeline<'_>,
    bindings: &[Binding<'_>],
    dispatch: impl FnOnce(&mut CommandEncoder),
) -> Result<(), GpuError> {
    let mut buffers = Vec::with_capacity(bindings.len());
    let mut entries = Vec::with_capacity(bindings.len());
    for (slot, binding) in bindings.iter().enumerate() {
        let size = NonZeroU64::new(binding.bytes).unwrap_or(NonZeroU64::MIN);
        let buffer = BufferBinding::new_unchecked(binding.buffer, binding.offset, size);
        buffers.push(buffer);
        entries.push(BindGroupEntry {
            binding: slot as u32,
            resource_index: slot as u32,
            count: 1,
        });
    }

    let group_info = BindGroupDescriptor {
        label: Some(kernel.name),
        layout: bound.group_layout,
        buffers: &buffers,
        samplers: &[],
        textures: &[],
        entries: &entries,
        acceleration_structures: &[],
        external_textures: &[],
    };
    // SAFETY: every binding lies inside its buffer, and the layout has one slot per binding number
    // up to the highest, then the push slot.
    let created = unsafe { device.create_bind_group(&group_info) };
    let group = created.map_err(|error| shader_error(kernel, error))?;

    // SAFETY: a compute pass is open, and the pipeline, layout and group are live and match. The
    // buffers are bound with `setBuffer`, so Metal makes them resident and tracks their hazards.
    // The group only names its buffers, so it may go once they are bound.
    unsafe {
        encoder.set_compute_pipeline(bound.pipeline);
        encoder.set_bind_group(bound.layout, 0, &group, &[]);
    }
    dispatch(encoder);
    // SAFETY: the group is no longer needed once its buffers are bound.
    unsafe { device.destroy_bind_group(group) };

    Ok(())
}

/// The buffer slots a kernel binds, its bindings and then its push constants.
fn slot_count(kernel: &KernelEntry) -> u32 {
    let push_slots = u32::from(kernel.push_bytes > 0);
    kernel.binding_slots() + push_slots
}

fn storage_entry(slot: u32, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding: slot,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn shader_error(kernel: &KernelEntry, error: impl Display) -> GpuError {
    let reason = format!("cannot create the pipeline, {error}");
    GpuError::Shader {
        name: kernel.name,
        reason,
    }
}
