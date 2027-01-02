use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Display;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTLBinaryArchive,
    MTLBuffer,
    MTLCompileOptions,
    MTLComputeCommandEncoder,
    MTLComputePipelineDescriptor,
    MTLComputePipelineState,
    MTLDevice,
    MTLLanguageVersion,
    MTLLibrary,
    MTLMathFloatingPointFunctions,
    MTLMathMode,
    MTLMutability,
    MTLPipelineOption,
    MTLSize,
};

use super::pipeline_cache::BinaryArchiveCache;
use super::{MetalBuffer, lock};
use crate::launch::check_push_size;
use crate::shaders::{KernelEntry, msl_source};
use crate::{BoundRange, GpuError};

/// The most push constant bytes a kernel takes, matching the `setBytes` limit.
const MAX_PUSH_BYTES: u32 = 4096;

/// Math-mode identifier folded into the `MTLBinaryArchive` cache filename key.
pub(super) const MATH_MODE_KEY: &str = "fast";

type PipelineState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type VariantCache = HashMap<Vec<u32>, PipelineState>;

/// Compute pipelines built so far, one per kernel and set of spec values.
///
/// Hot-path lookups take only a read lock on `cache`. Cold compilations serialize on
/// `compile_lock` without holding `cache` or `Core::state`.
pub(super) struct Pipelines {
    cache: RwLock<HashMap<&'static str, VariantCache>>,
    compile_lock: Mutex<()>,
    builds: AtomicU64,
}

// SAFETY: `MTLComputePipelineState` objects are immutable and thread-safe in Metal.
unsafe impl Send for Pipelines {}
// SAFETY: `Pipelines` synchronizes cache reads/writes with `RwLock` and compiles with `Mutex`.
unsafe impl Sync for Pipelines {}

impl Pipelines {
    pub fn new() -> Pipelines {
        Pipelines {
            cache: RwLock::new(HashMap::new()),
            compile_lock: Mutex::new(()),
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
        archive: Option<&BinaryArchiveCache>,
        subgroup_size: u32,
        kernel: &'static KernelEntry,
        spec: &[u32],
    ) -> Result<PipelineState, GpuError> {
        if let Some(existing) = self.lookup(kernel.name, spec) {
            return Ok(existing);
        }

        let _compile = lock(&self.compile_lock);
        if let Some(existing) = self.lookup(kernel.name, spec) {
            return Ok(existing);
        }

        let pipeline = build_pipeline(device, archive, subgroup_size, kernel, spec)?;
        let mut cache = write_lock(&self.cache);
        cache
            .entry(kernel.name)
            .or_default()
            .insert(spec.to_vec(), pipeline.clone());
        self.builds.fetch_add(1, Ordering::Relaxed);
        Ok(pipeline)
    }

    fn lookup(&self, name: &'static str, spec: &[u32]) -> Option<PipelineState> {
        let cache = read_lock(&self.cache);
        cache.get(name)?.get(spec).cloned()
    }
}

/// Compiles `kernel`'s MSL with `spec` defined and builds its compute pipeline state.
fn build_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    archive: Option<&BinaryArchiveCache>,
    subgroup_size: u32,
    kernel: &'static KernelEntry,
    spec: &[u32],
) -> Result<PipelineState, GpuError> {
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

        let descriptor = MTLComputePipelineDescriptor::new();
        let label = NSString::from_str(kernel.name);
        descriptor.setLabel(Some(&label));
        descriptor.setComputeFunction(Some(&function));

        let wg_threads =
            (kernel.workgroup[0] as usize) * (kernel.workgroup[1] as usize) * (kernel.workgroup[2] as usize);
        descriptor.setMaxTotalThreadsPerThreadgroup(wg_threads);

        let is_multiple = subgroup_size > 0 && wg_threads.is_multiple_of(subgroup_size as usize);
        // SAFETY: every dispatch of this pipeline uses `kernel.workgroup`, whose total thread
        // count was checked to be a multiple of the device's probed `subgroup_size`.
        unsafe { descriptor.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(is_multiple) };

        // Storage buffer slots `0..kernel.binding_slots()` intentionally remain `Mutable` because
        // Metal's `Immutable` contract spans the entire command buffer, whereas buffers may be
        // overwritten by later dispatches or blits in the same batch. Only the inline `setBytes`
        // push-constant slot is guaranteed immutable for the entire command buffer lifetime.
        if kernel.push_bytes > 0 {
            let push_slot = kernel.binding_slots() as usize;
            let buffer_descriptors = descriptor.buffers();
            // SAFETY: `push_slot` is within Metal's compute buffer argument table (`<= MAX_BINDINGS`).
            let push_descriptor = unsafe { buffer_descriptors.objectAtIndexedSubscript(push_slot) };
            push_descriptor.setMutability(MTLMutability::Immutable);
        }

        if let Some(cache) = archive {
            return build_with_archive(device, &descriptor, cache, kernel);
        }

        device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|error| shader_error(kernel, error.localizedDescription()))
    })
}

fn build_with_archive(
    device: &ProtocolObject<dyn MTLDevice>,
    descriptor: &MTLComputePipelineDescriptor,
    cache: &BinaryArchiveCache,
    kernel: &'static KernelEntry,
) -> Result<PipelineState, GpuError> {
    let archives = NSArray::from_slice(&[cache.archive()]);
    descriptor.setBinaryArchives(Some(&archives));

    if let Ok(pipeline) = device.newComputePipelineStateWithDescriptor_options_reflection_error(
        descriptor,
        MTLPipelineOption::FailOnBinaryArchiveMiss,
        None,
    ) {
        return Ok(pipeline);
    }

    if let Err(error) = cache
        .archive()
        .addComputePipelineFunctionsWithDescriptor_error(descriptor)
    {
        tracing::warn!(
            kernel = kernel.name,
            error = %error.localizedDescription(),
            "failed to add compute pipeline to Metal binary archive",
        );
    } else {
        cache.mark_dirty();
    }

    device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            descriptor,
            MTLPipelineOption::None,
            None,
        )
        .map_err(|error| shader_error(kernel, error.localizedDescription()))
}

/// Records one dispatch of `pipeline` with `buffers` and inline `push` constants inside the open pass.
pub(super) fn record_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    last_pipeline_ptr: &mut usize,
    kernel: &'static KernelEntry,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    buffers: &[BoundRange<'_, MetalBuffer>],
    push: &[u8],
    groups: [u32; 3],
) {
    bind_compute_inputs(encoder, last_pipeline_ptr, kernel, pipeline, buffers, push);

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
    last_pipeline_ptr: &mut usize,
    kernel: &'static KernelEntry,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    buffers: &[BoundRange<'_, MetalBuffer>],
    push: &[u8],
    indirect: (&ProtocolObject<dyn MTLBuffer>, u64),
) {
    bind_compute_inputs(encoder, last_pipeline_ptr, kernel, pipeline, buffers, push);

    let (indirect_buffer, indirect_offset) = indirect;
    let threads_per_group = workgroup_size(kernel);
    // SAFETY: the compute pipeline and all buffer bindings are set on the open compute encoder,
    // and `indirect_buffer` has at least 12 bytes at 4-byte aligned `indirect_offset`.
    unsafe {
        encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
            indirect_buffer,
            indirect_offset as usize,
            threads_per_group,
        );
    }
}

fn bind_compute_inputs(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    last_pipeline_ptr: &mut usize,
    kernel: &'static KernelEntry,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    buffers: &[BoundRange<'_, MetalBuffer>],
    push: &[u8],
) {
    let pipeline_ptr = std::ptr::from_ref(pipeline) as usize;
    if *last_pipeline_ptr != pipeline_ptr {
        encoder.setComputePipelineState(pipeline);
        *last_pipeline_ptr = pipeline_ptr;
    }

    for (slot, bound) in buffers.iter().enumerate() {
        // SAFETY: the buffer is live for the command buffer's lifetime and `offset` lies inside
        // the buffer at Metal's 4-byte compute alignment.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&bound.buffer.memory.raw), bound.offset as usize, slot);
        }
    }

    if !push.is_empty() {
        let push_slot = kernel.binding_slots() as usize;
        let ptr = NonNull::new(push.as_ptr().cast_mut().cast::<c_void>()).expect("non-empty push slice");
        // SAFETY: `push` is non-empty, at most `MAX_PUSH_BYTES`, and `push_slot` sits directly
        // after all bound storage buffer slots.
        unsafe { encoder.setBytes_length_atIndex(ptr, push.len(), push_slot) };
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

fn read_lock<T>(rwlock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    rwlock.read().unwrap_or_else(PoisonError::into_inner)
}

fn write_lock<T>(rwlock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    rwlock.write().unwrap_or_else(PoisonError::into_inner)
}

fn shader_error(kernel: &KernelEntry, error: impl Display) -> GpuError {
    let reason = format!("cannot create the pipeline, {error}");
    GpuError::Shader {
        name: kernel.name,
        reason,
    }
}
