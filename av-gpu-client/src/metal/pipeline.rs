use std::collections::HashMap;
use std::fmt::Display;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer,
    MTLCompileOptions,
    MTLComputeCommandEncoder,
    MTLComputePipelineState,
    MTLDevice,
    MTLLanguageVersion,
    MTLLibrary,
    MTLMathFloatingPointFunctions,
    MTLMathMode,
    MTLSize,
};

use super::lock;
use crate::GpuError;
use crate::launch::check_push_size;
use crate::shaders::{KernelEntry, msl_source};

/// The most push constant bytes a kernel takes, matching the `setBytes` limit.
const MAX_PUSH_BYTES: u32 = 4096;

/// A buffer bound to one compute slot at `offset`.
#[derive(Clone, Copy)]
pub(super) struct Binding<'a> {
    pub buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub offset: u64,
}

type PipelineState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type VariantCache = HashMap<Vec<u32>, PipelineState>;

/// Compute pipelines built so far, one per kernel and set of spec values.
pub(super) struct Pipelines {
    kernels: Mutex<HashMap<&'static str, VariantCache>>,
    builds: AtomicU64,
}

// SAFETY: `MTLComputePipelineState` objects are immutable and thread-safe in Metal.
unsafe impl Send for Pipelines {}
// SAFETY: `Pipelines` synchronizes cache mutations with a `Mutex`.
unsafe impl Sync for Pipelines {}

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

    /// Returns the compute pipeline for `kernel` with `spec`, building it on first use.
    pub fn get_or_build(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        kernel: &'static KernelEntry,
        spec: &[u32],
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, GpuError> {
        let mut kernels = lock(&self.kernels);
        let variants = kernels.entry(kernel.name).or_default();
        if let Some(existing) = variants.get(spec) {
            return Ok(existing.clone());
        }

        let pipeline = build_pipeline(device, kernel, spec)?;
        variants.insert(spec.to_vec(), pipeline.clone());
        self.builds.fetch_add(1, Ordering::Relaxed);
        Ok(pipeline)
    }
}

/// Compiles `kernel`'s MSL with `spec` defined and builds its compute pipeline state.
fn build_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    kernel: &'static KernelEntry,
    spec: &[u32],
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, GpuError> {
    check_push_size(kernel.name, kernel.push_bytes, MAX_PUSH_BYTES)?;

    let source = msl_source(kernel, spec)?;
    autoreleasepool(|_| {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version3_0);
        options.setMathMode(MTLMathMode::Fast);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);

        let source_ns = NSString::from_str(&source);
        let library = device
            .newLibraryWithSource_options_error(&source_ns, Some(&options))
            .map_err(|error| shader_error(kernel, error.localizedDescription()))?;

        let entry_ns = NSString::from_str(kernel.msl_entry);
        let function = library
            .newFunctionWithName(&entry_ns)
            .ok_or_else(|| shader_error(kernel, format!("entry point '{}' not found", kernel.msl_entry)))?;

        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| shader_error(kernel, error.localizedDescription()))
    })
}

/// Records one dispatch of `pipeline` with `bindings` bound in slot order inside the open pass.
pub(super) fn record_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernel: &'static KernelEntry,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    bindings: &[Binding<'_>],
    groups: [u32; 3],
) {
    bind_compute_inputs(encoder, pipeline, bindings);

    let grid = MTLSize {
        width: groups[0] as usize,
        height: groups[1] as usize,
        depth: groups[2] as usize,
    };
    let threads_per_group = workgroup_size(kernel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threads_per_group);
}

/// Records one indirect dispatch of `pipeline` reading `[x, y, z]` group counts from `indirect`.
pub(super) fn record_dispatch_indirect(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    kernel: &'static KernelEntry,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    bindings: &[Binding<'_>],
    indirect: &ProtocolObject<dyn MTLBuffer>,
    indirect_offset: u64,
) {
    bind_compute_inputs(encoder, pipeline, bindings);

    let threads_per_group = workgroup_size(kernel);
    // SAFETY: the compute pipeline and all buffer bindings are set on the open compute encoder,
    // and `indirect` has at least 12 bytes at 4-byte aligned `indirect_offset`.
    unsafe {
        encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
            indirect,
            indirect_offset as usize,
            threads_per_group,
        );
    }
}

fn bind_compute_inputs(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    bindings: &[Binding<'_>],
) {
    encoder.setComputePipelineState(pipeline);
    for (slot, binding) in bindings.iter().enumerate() {
        // SAFETY: the buffer is live for the command buffer's lifetime and `offset` lies inside
        // the buffer at Metal's 4-byte compute alignment.
        unsafe { encoder.setBuffer_offset_atIndex(Some(binding.buffer), binding.offset as usize, slot) };
    }
}

fn workgroup_size(kernel: &'static KernelEntry) -> MTLSize {
    let [width, height, depth] = kernel.workgroup;
    MTLSize {
        width: width as usize,
        height: height as usize,
        depth: depth as usize,
    }
}

fn shader_error(kernel: &KernelEntry, error: impl Display) -> GpuError {
    let reason = format!("cannot create the pipeline, {error}");
    GpuError::Shader {
        name: kernel.name,
        reason,
    }
}
