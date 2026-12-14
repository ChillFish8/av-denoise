use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::Pod;

#[cfg(feature = "metal")]
use crate::metal::{MetalBackend, MetalBuffer, MetalPendingBatch};
#[cfg(feature = "vulkan")]
use crate::vulkan::{VulkanBackend, VulkanBuffer, VulkanPendingBatch};
use crate::{
    BoundRange,
    BufferRange,
    CooperativeMatrixProperties,
    CooperativeMatrixType,
    CopyRegion,
    Device,
    EnumeratedDevice,
    GpuError,
    GpuFeatures,
    IndirectLaunch,
    KernelEntry,
    Launch,
};

/// The next [GpuBuffer::id] to hand out, across every client.
static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

/// Facts about the device a [GpuClient] runs on.
#[derive(Debug, Clone)]
pub struct DeviceProperties {
    /// The name the driver reports, such as `AMD Radeon AI PRO R9700 (RADV GFX1201)`.
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    /// The subgroup width the driver reports.
    pub subgroup_size: u32,
    /// The subgroup sizes a pipeline can require, or `None` when the device cannot pin one.
    pub pinnable_subgroup_sizes: Option<SubgroupSizes>,
    /// Whether pipelines can use 16-bit float arithmetic and 16-bit storage buffers.
    ///
    /// On Vulkan that takes both `shaderFloat16` and `storageBuffer16BitAccess`.
    pub supports_f16: bool,
    /// The features that were actually enabled when opening this device.
    pub enabled_features: GpuFeatures,
    /// Cooperative matrix shapes and types supported by the device when
    /// `enabled_features.cooperative_matrix` is true.
    pub cooperative_matrices: Vec<CooperativeMatrixProperties>,
    /// The most workgroups one dispatch can launch on each axis.
    pub max_workgroups: [u32; 3],
    /// The most shared memory bytes one workgroup can declare.
    pub max_shared_bytes: u32,
    /// The most threads one workgroup can hold across all three axes.
    pub max_workgroup_invocations: u32,
    /// The most threads one workgroup can hold on each axis.
    pub max_workgroup_size: [u32; 3],
    /// Whether the device has memory that is both device-local and host-visible.
    pub host_mapped_device_memory: bool,
    /// The device's working memory size in bytes, or zero when unknown.
    pub device_memory_bytes: u64,
    /// The byte multiple every ranged binding's offset must be, never below 4.
    pub storage_offset_alignment: u64,
}

impl DeviceProperties {
    /// Returns `true` when the device enabled cooperative matrices and supports the given shape
    /// and element types.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches the seven cooperative matrix shape and type parameters"
    )]
    pub fn supports_cooperative_matrix(
        &self,
        m: u32,
        n: u32,
        k: u32,
        a: CooperativeMatrixType,
        b: CooperativeMatrixType,
        c: CooperativeMatrixType,
        result: CooperativeMatrixType,
    ) -> bool {
        self.cooperative_matrices.iter().any(|entry| {
            entry.m_size == m
                && entry.n_size == n
                && entry.k_size == k
                && entry.a_type == a
                && entry.b_type == b
                && entry.c_type == c
                && entry.result_type == result
        })
    }
}

/// The range of subgroup sizes a compute pipeline can require on a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupSizes {
    /// The device's `minSubgroupSize`.
    pub min: u32,
    /// The device's `maxSubgroupSize`.
    pub max: u32,
    /// Whether a pipeline can require full subgroups, the device's `computeFullSubgroups`.
    pub full_subgroups: bool,
}

impl SubgroupSizes {
    /// Whether a pipeline can require `size`, a power of two between the smallest and the largest.
    pub fn allows(&self, size: u32) -> bool {
        let in_range = (self.min..=self.max).contains(&size);
        in_range && size.is_power_of_two()
    }

    /// The size a pipeline asking for `requested` runs at, or `None` to leave the driver's choice.
    ///
    /// A size the device cannot pin falls back to the driver's choice rather than failing.
    pub fn pinned(sizes: Option<SubgroupSizes>, requested: Option<u32>) -> Option<u32> {
        let size = requested?;
        let sizes = sizes?;

        sizes.allows(size).then_some(size)
    }

    /// Whether a pipeline pinned to `pinned` with `threads` threads along x can require full
    /// subgroups.
    ///
    /// Full subgroups need the device feature and a workgroup width that is a multiple of the size.
    pub fn fills_subgroups(sizes: Option<SubgroupSizes>, pinned: Option<u32>, threads: u32) -> bool {
        let Some(size) = pinned else {
            return false;
        };
        let Some(sizes) = sizes else {
            return false;
        };

        sizes.full_subgroups && threads.is_multiple_of(size)
    }
}

/// The GPU APIs this build can drive, most preferred first.
const COMPILED_APIS: &[GpuApi] = &[
    #[cfg(feature = "metal")]
    GpuApi::Metal,
    #[cfg(feature = "vulkan")]
    GpuApi::Vulkan,
];

/// A GPU API a [GpuClient] can drive.
///
/// The default is Metal when it is compiled in, which only happens on Apple targets, and Vulkan
/// otherwise.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum GpuApi {
    #[cfg(feature = "vulkan")]
    Vulkan,
    #[cfg(feature = "metal")]
    Metal,
}

impl Default for GpuApi {
    fn default() -> GpuApi {
        COMPILED_APIS[0]
    }
}

/// Options for [GpuClient::open_with].
#[derive(Debug, Clone)]
pub struct OpenOptions {
    /// The API to open the device with, or the default [GpuApi] when `None`.
    pub api: Option<GpuApi>,
    /// Caps the reported budget of every host-visible device-local heap, in bytes.
    ///
    /// On Metal it caps the bytes the device holds across all its allocations.
    ///
    /// Tests use it to force read-only uploads off host-mapped device memory.
    pub heap_budget_override: Option<u64>,
    /// The directory the pipeline cache file is kept in.
    ///
    /// Defaults to `<app_name>/pipelines` in the user's cache directory.
    pub pipeline_cache_dir: Option<PathBuf>,
    /// Disables loading and saving the on-disk pipeline cache.
    pub disable_pipeline_cache: bool,
    /// Opens the device as if it had no f16 support.
    ///
    /// Tests use it to run on a device that refuses f16 pipelines.
    pub disable_f16: bool,
    /// How many independent hardware queues to open, one per worker. Zero and one mean one queue.
    ///
    /// Fewer open when the device has no compute family with that many. Use
    /// [GpuClient::for_worker] to give each worker its own queue.
    pub requested_queues: u32,
    /// Features that the device must support; opening fails with [GpuError::MissingFeature] if
    /// any are unavailable.
    pub required_features: GpuFeatures,
    /// Features enabled on a best-effort basis when supported by the device.
    pub optional_features: GpuFeatures,
    /// Application name reported to the GPU driver and used for default cache directories.
    pub app_name: Option<String>,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            api: None,
            heap_budget_override: None,
            pipeline_cache_dir: None,
            disable_pipeline_cache: false,
            disable_f16: false,
            requested_queues: 0,
            required_features: GpuFeatures::none(),
            optional_features: GpuFeatures::default_optional(),
            app_name: None,
        }
    }
}

/// Where a buffer's memory lives and how the host fills it.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Placement {
    /// Device-local memory the host writes through a mapping.
    HostMappedDevice,
    /// Device-local memory the host never writes.
    Device,
    /// Device-local memory filled through a staging copy.
    DeviceWithStaging,
}

/// A handle to one GPU, shared by cloning.
///
/// Uploads, copies and reads queue onto the device in call order. Reads wait for every queued write
/// to their buffer before returning.
#[derive(Clone)]
pub struct GpuClient {
    pub(super) backend: Arc<Backend>,
    /// A 4-byte buffer bound to kernel slots a launch never touches.
    dummy: GpuBuffer,
    /// Every queue lane's backend and dummy buffer, in lane order. This client is one of them.
    lanes: Arc<Vec<Lane>>,
}

/// One queue lane of a client: its backend and the dummy buffer made on it.
struct Lane {
    backend: Arc<Backend>,
    dummy: GpuBuffer,
}

/// How kernels use an uploaded buffer.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum UploadUse {
    /// A kernel may write the buffer.
    KernelWritten,
    /// Kernels only read the buffer.
    ReadOnly,
}

/// The bytes of the client's dummy buffer, one word.
const DUMMY_BYTES: u64 = 4;

/// Maximum storage buffer bindings a single dispatch accepts.
pub(super) const MAX_BINDINGS: usize = 16;

/// Maximum bytes [GpuClient::write_small] accepts in one inline update.
pub const MAX_WRITE_SMALL_BYTES: usize = 65_536;

/// Byte size of one indirect compute dispatch argument (`[u32; 3]`).
const INDIRECT_ARGS_BYTES: u64 = 3 * size_of::<u32>() as u64;

/// An in-flight async readback of one [GpuBuffer].
pub struct PendingRead {
    batch: PendingBatchRead,
    bytes: u64,
}

impl PendingRead {
    /// Blocks until the readback finishes and returns its values as `T`.
    pub fn finish<T: Pod>(self) -> Result<Vec<T>, GpuError> {
        let value_bytes = size_of::<T>() as u64;
        if value_bytes == 0 || !self.bytes.is_multiple_of(value_bytes) {
            let message = format!("{} bytes do not split into {value_bytes} byte values", self.bytes);
            return Err(GpuError::Backend(message));
        }

        self.finish_with(bytemuck::pod_collect_to_vec::<u8, T>)
    }

    /// Blocks until the readback finishes and runs `reader` over the mapped bytes.
    pub fn finish_with<R>(self, reader: impl FnOnce(&[u8]) -> R) -> Result<R, GpuError> {
        self.batch.finish_with(|slices| reader(slices[0]))
    }
}

/// An in-flight async batched readback of one or more [BufferRange] windows.
pub struct PendingBatchRead {
    inner: PendingBatchInner,
}

enum PendingBatchInner {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanPendingBatch),
    #[cfg(feature = "metal")]
    Metal(MetalPendingBatch),
}

impl PendingBatchRead {
    /// Whether the GPU has finished copying every slice without blocking.
    pub fn is_ready(&self) -> Result<bool, GpuError> {
        match &self.inner {
            #[cfg(feature = "vulkan")]
            PendingBatchInner::Vulkan(batch) => batch.is_ready(),
            #[cfg(feature = "metal")]
            PendingBatchInner::Metal(batch) => batch.is_ready(),
        }
    }

    /// Blocks until the readback finishes and runs `reader` over every slice in order.
    pub fn finish_with<R>(self, reader: impl FnOnce(&[&[u8]]) -> R) -> Result<R, GpuError> {
        match self.inner {
            #[cfg(feature = "vulkan")]
            PendingBatchInner::Vulkan(batch) => batch.finish_with(reader),
            #[cfg(feature = "metal")]
            PendingBatchInner::Metal(batch) => batch.finish_with(reader),
        }
    }

    /// Blocks until the readback finishes and copies every slice into its own byte buffer.
    pub fn finish_bytes(self) -> Result<Vec<Vec<u8>>, GpuError> {
        self.finish_with(|slices| slices.iter().map(|slice| slice.to_vec()).collect())
    }
}

/// The GPU API a client drives.
pub(super) enum Backend {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanBackend),
    #[cfg(feature = "metal")]
    Metal(MetalBackend),
}

/// A buffer of device memory, shared by cloning.
///
/// The memory is freed once every clone is dropped and the GPU is done with it.
#[derive(Clone)]
pub struct GpuBuffer {
    id: u64,
    memory: Arc<BufferMemory>,
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuBuffer")
            .field("id", &self.id)
            .field("bytes", &self.bytes())
            .finish()
    }
}

enum BufferMemory {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanBuffer),
    #[cfg(feature = "metal")]
    Metal(MetalBuffer),
}

impl BufferMemory {
    #[cfg(feature = "vulkan")]
    fn vulkan(&self) -> Result<&VulkanBuffer, GpuError> {
        match self {
            BufferMemory::Vulkan(memory) => Ok(memory),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(_) => Err(foreign_buffer()),
        }
    }

    #[cfg(feature = "metal")]
    fn metal(&self) -> Result<&MetalBuffer, GpuError> {
        match self {
            BufferMemory::Metal(memory) => Ok(memory),
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(_) => Err(foreign_buffer()),
        }
    }
}

/// The error for a buffer made on a client of another API.
#[cfg(all(feature = "vulkan", feature = "metal"))]
fn foreign_buffer() -> GpuError {
    let message = "the buffer belongs to another client".to_string();
    GpuError::Backend(message)
}

/// Allocates `bytes` of undefined contents on `backend`.
fn alloc_memory(backend: &Backend, bytes: u64) -> Result<BufferMemory, GpuError> {
    let memory = match backend {
        #[cfg(feature = "vulkan")]
        Backend::Vulkan(vulkan) => {
            let buffer = vulkan.alloc(bytes)?;
            BufferMemory::Vulkan(buffer)
        },
        #[cfg(feature = "metal")]
        Backend::Metal(metal) => {
            let buffer = metal.alloc(bytes)?;
            BufferMemory::Metal(buffer)
        },
    };

    Ok(memory)
}

impl GpuClient {
    /// Lists the discrete and integrated GPUs visible through `api`.
    pub fn enumerate(api: GpuApi) -> Result<Vec<EnumeratedDevice>, GpuError> {
        match api {
            #[cfg(feature = "vulkan")]
            GpuApi::Vulkan => VulkanBackend::enumerate(),
            #[cfg(feature = "metal")]
            GpuApi::Metal => MetalBackend::enumerate(),
        }
    }

    /// Opens the device `device` names.
    pub fn open(device: Device) -> Result<GpuClient, GpuError> {
        let options = OpenOptions::default();
        GpuClient::open_with(device, options)
    }

    /// Opens the device `device` names with `options`.
    pub fn open_with(device: Device, options: OpenOptions) -> Result<GpuClient, GpuError> {
        let api = options.api.unwrap_or_default();
        let backends = match api {
            #[cfg(feature = "vulkan")]
            GpuApi::Vulkan => {
                let opened = VulkanBackend::open(device, &options)?;
                opened.into_iter().map(Backend::Vulkan).collect::<Vec<_>>()
            },
            #[cfg(feature = "metal")]
            GpuApi::Metal => {
                let metal = MetalBackend::open(device, &options)?;
                vec![Backend::Metal(metal)]
            },
        };

        let mut lanes = Vec::with_capacity(backends.len());
        for backend in backends {
            let dummy_memory = alloc_memory(&backend, DUMMY_BYTES)?;
            let dummy = GpuBuffer::new(dummy_memory);
            let backend = Arc::new(backend);
            lanes.push(Lane { backend, dummy });
        }

        let first = &lanes[0];
        Ok(GpuClient {
            backend: Arc::clone(&first.backend),
            dummy: first.dummy.clone(),
            lanes: Arc::new(lanes),
        })
    }

    /// How many independent queue lanes the device was opened with.
    pub fn queue_count(&self) -> usize {
        self.lanes.len()
    }

    /// A client for worker `worker`, bound to queue lane `worker % queue_count()`.
    ///
    /// It costs a few reference counts. Each lane has its own queue, command recorder, timeline
    /// and staging rings, so clients of different lanes never wait on each other. Buffers belong
    /// to the lane that made them and cannot be used on another, so workers must not share them.
    pub fn for_worker(&self, worker: usize) -> GpuClient {
        let lane = &self.lanes[worker % self.lanes.len()];

        GpuClient {
            backend: Arc::clone(&lane.backend),
            dummy: lane.dummy.clone(),
            lanes: Arc::clone(&self.lanes),
        }
    }

    /// The client's shared 4-byte buffer, bound in place of a buffer a launch never touches.
    pub fn dummy_buffer(&self) -> &GpuBuffer {
        &self.dummy
    }

    pub fn properties(&self) -> &DeviceProperties {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.properties(),
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => metal.properties(),
        }
    }

    /// The GPU API the client drives.
    pub fn api(&self) -> GpuApi {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(_) => GpuApi::Vulkan,
            #[cfg(feature = "metal")]
            Backend::Metal(_) => GpuApi::Metal,
        }
    }

    /// Whether the device supports GPU timestamp queries.
    pub fn has_timestamps(&self) -> bool {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.has_timestamps(),
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => metal.has_timestamps(),
        }
    }

    /// Copies `data` into a new buffer that kernels may read and write.
    ///
    /// On Vulkan the buffer lives in device-only memory, filled through a staging copy. Metal keeps
    /// every buffer in shared memory.
    ///
    /// Each call copies through a small staging ring that stalls on bursts of uploads, so data the
    /// host sends every frame belongs in [GpuClient::upload_read_only].
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<GpuBuffer, GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        self.upload_bytes(bytes, UploadUse::KernelWritten)
    }

    /// Copies `data` into a new buffer that kernels only read, such as a frame from the host.
    ///
    /// On Vulkan the host writes it in place in host-mapped device memory when that fits, and
    /// stages it otherwise. A kernel that writes such a buffer makes later dispatches that read it
    /// slower, so use [GpuClient::upload] for those.
    pub fn upload_read_only<T: Pod>(&self, data: &[T]) -> Result<GpuBuffer, GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        self.upload_bytes(bytes, UploadUse::ReadOnly)
    }

    fn upload_bytes(&self, bytes: &[u8], usage: UploadUse) -> Result<GpuBuffer, GpuError> {
        let memory = match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let buffer = match usage {
                    UploadUse::KernelWritten => vulkan.upload(bytes)?,
                    UploadUse::ReadOnly => vulkan.upload_read_only(bytes)?,
                };
                BufferMemory::Vulkan(buffer)
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let buffer = match usage {
                    UploadUse::KernelWritten => metal.upload(bytes)?,
                    UploadUse::ReadOnly => metal.upload_read_only(bytes)?,
                };
                BufferMemory::Metal(buffer)
            },
        };

        Ok(GpuBuffer::new(memory))
    }

    /// Copies `data` into the start of an existing buffer.
    ///
    /// Fails with [GpuError::BindingRange] when `data` is larger than `target`.
    pub fn upload_into<T: Pod>(&self, target: &GpuBuffer, data: &[T]) -> Result<(), GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let byte_len = bytes.len() as u64;
        let target_bytes = target.bytes();
        if byte_len > target_bytes {
            return Err(GpuError::BindingRange {
                offset: 0,
                bytes: byte_len,
                size: target_bytes,
            });
        }

        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let memory = target.memory.vulkan()?;
                vulkan.upload_into(memory, bytes)
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let memory = target.memory.metal()?;
                metal.upload_into(memory, bytes)
            },
        }
    }

    /// Allocates a buffer of `bytes`. Its contents are undefined.
    pub fn alloc(&self, bytes: u64) -> Result<GpuBuffer, GpuError> {
        let memory = alloc_memory(&self.backend, bytes)?;

        Ok(GpuBuffer::new(memory))
    }

    /// Reads `buffer` back as values of `T`.
    pub fn read<T: Pod>(&self, buffer: &GpuBuffer) -> Result<Vec<T>, GpuError> {
        let value_bytes = size_of::<T>() as u64;
        if value_bytes == 0 || !buffer.bytes().is_multiple_of(value_bytes) {
            let message = format!(
                "{} bytes do not split into {value_bytes} byte values",
                buffer.bytes()
            );
            return Err(GpuError::Backend(message));
        }

        self.read_with(buffer, bytemuck::pod_collect_to_vec::<u8, T>)
    }

    /// Runs `reader` over the bytes of `buffer`, once every queued write to it has finished.
    ///
    /// The bytes are read in place from mapped memory. The reader must not wait on other work on
    /// this client, such as a read on another thread.
    pub fn read_with<R>(&self, buffer: &GpuBuffer, reader: impl FnOnce(&[u8]) -> R) -> Result<R, GpuError> {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let memory = buffer.memory.vulkan()?;
                vulkan.read_with(memory, reader)
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let memory = buffer.memory.metal()?;
                metal.read_with(memory, reader)
            },
        }
    }

    /// Queues and flushes an async readback of `buffer`.
    pub fn read_async(&self, buffer: &GpuBuffer) -> Result<PendingRead, GpuError> {
        let range = buffer.whole();
        let batch = self.read_async_batch(&[range])?;
        Ok(PendingRead {
            batch,
            bytes: buffer.bytes(),
        })
    }

    /// Queues and flushes one batched async readback covering every window in `ranges`.
    pub fn read_async_batch(&self, ranges: &[BufferRange<'_>]) -> Result<PendingBatchRead, GpuError> {
        for range in ranges {
            range.check_read()?;
        }

        let inner = match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let mut bound = Vec::with_capacity(ranges.len());
                for range in ranges {
                    let memory = range.buffer.memory.vulkan()?;
                    bound.push(BoundRange {
                        buffer: memory,
                        offset: range.offset,
                        bytes: range.bytes,
                        whole: range.is_whole(),
                    });
                }

                let batch = vulkan.read_async_batch(&bound)?;
                PendingBatchInner::Vulkan(batch)
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let mut bound = Vec::with_capacity(ranges.len());
                for range in ranges {
                    let memory = range.buffer.memory.metal()?;
                    bound.push(BoundRange {
                        buffer: memory,
                        offset: range.offset,
                        bytes: range.bytes,
                        whole: range.is_whole(),
                    });
                }

                let batch = metal.read_async_batch(&bound)?;
                PendingBatchInner::Metal(batch)
            },
        };

        Ok(PendingBatchRead { inner })
    }

    /// Queues a copy of `source` into `target`. Both must be the same size.
    pub fn copy(&self, source: &GpuBuffer, target: &GpuBuffer) -> Result<(), GpuError> {
        let source = source.whole();
        let target = target.whole();
        self.copy_range(source, target)
    }

    /// Queues a copy of the bytes of `source` into `target`.
    ///
    /// Both windows must hold the same number of bytes, in whole 4-byte words, inside their
    /// buffers. Offsets need only be multiples of 4. The windows may share a buffer when they do
    /// not overlap. A copy of zero bytes does nothing. Later dispatches see the copied bytes.
    pub fn copy_range(&self, source: BufferRange<'_>, target: BufferRange<'_>) -> Result<(), GpuError> {
        source.check_copy()?;
        target.check_copy()?;

        if source.bytes != target.bytes {
            return Err(GpuError::BindingRange {
                offset: target.offset,
                bytes: source.bytes,
                size: target.bytes,
            });
        }

        if source.bytes == 0 {
            return Ok(());
        }

        if source.overlaps(&target) {
            let message = "overlapping copy ranges".to_string();
            return Err(GpuError::Backend(message));
        }

        let region = CopyRegion {
            source_offset: source.offset,
            target_offset: target.offset,
            bytes: source.bytes,
        };

        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let source = source.buffer.memory.vulkan()?;
                let target = target.buffer.memory.vulkan()?;
                vulkan.copy_range(source, target, &region)
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let source = source.buffer.memory.metal()?;
                let target = target.buffer.memory.metal()?;
                metal.copy_range(source, target, &region)
            },
        }
    }

    /// Queues an inline write of `data` to the start of `target`.
    ///
    /// The byte length must be a multiple of 4, at most 65,536 bytes, and fit inside `target`. An
    /// empty slice does nothing.
    pub fn write_small<T: Pod>(&self, target: &GpuBuffer, data: &[T]) -> Result<(), GpuError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return Ok(());
        }

        let byte_len = bytes.len();
        if byte_len > MAX_WRITE_SMALL_BYTES {
            let message =
                format!("inline write of {byte_len} bytes exceeds the {MAX_WRITE_SMALL_BYTES} byte limit");
            return Err(GpuError::Backend(message));
        }

        let target_bytes = target.bytes();
        let valid_words = byte_len.is_multiple_of(4);
        let fits = (byte_len as u64) <= target_bytes;
        if !valid_words || !fits {
            return Err(GpuError::BindingRange {
                offset: 0,
                bytes: byte_len as u64,
                size: target_bytes,
            });
        }

        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let memory = target.memory.vulkan()?;
                vulkan.write_small(memory, bytes)
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let memory = target.memory.metal()?;
                metal.write_small(memory, bytes)
            },
        }
    }

    /// Validates the kernel, spec values, push bytes, and bindings shared by direct and indirect
    /// dispatches.
    fn check_dispatch_inputs(
        &self,
        kernel: &'static KernelEntry,
        spec: &[u32],
        push: &[u8],
        bindings: &[BufferRange<'_>],
    ) -> Result<(), GpuError> {
        let supports_f16 = self.properties().supports_f16;
        if kernel.needs_f16 && !supports_f16 {
            return Err(GpuError::MissingFeature {
                name: kernel.name,
                feature: "f16",
            });
        }

        if spec.len() != kernel.spec_ids.len() {
            return Err(GpuError::SpecMismatch {
                name: kernel.name,
                expected: kernel.spec_ids.len(),
                got: spec.len(),
            });
        }

        let counts = [
            ("bindings", kernel.binding_slots(), bindings.len()),
            ("push constant bytes", kernel.push_bytes, push.len()),
        ];
        for (what, expected, got) in counts {
            let expected = expected as usize;
            if expected != got {
                return Err(GpuError::LaunchMismatch {
                    name: kernel.name,
                    what,
                    expected,
                    got,
                });
            }
        }

        let alignment = self.properties().storage_offset_alignment;
        for binding in bindings {
            binding.check(alignment)?;
        }

        let count = bindings.len();
        if count > MAX_BINDINGS {
            return Err(GpuError::LaunchMismatch {
                name: kernel.name,
                what: "bindings or fewer",
                expected: MAX_BINDINGS,
                got: count,
            });
        }

        Ok(())
    }

    /// Queues one dispatch of `launch.kernel`.
    ///
    /// Fails before queueing anything when the spec values, push bytes or buffers do not match what
    /// the kernel takes, when a binding window is misaligned or out of bounds, or when a group
    /// count passes the device limit. A launch passes one buffer per binding number up to the
    /// highest binding the kernel reads, so a list that is shorter or longer is a launch mismatch.
    ///
    /// A kernel that needs f16 on a device without it fails before its pipeline is built.
    pub fn dispatch(&self, launch: &Launch<'_>) -> Result<(), GpuError> {
        let kernel = launch.kernel;
        self.check_dispatch_inputs(kernel, launch.spec, launch.push, launch.bindings)?;

        let max_groups = self.properties().max_workgroups;
        let over_limit = launch
            .groups
            .iter()
            .zip(max_groups)
            .any(|(groups, max)| *groups > max);
        if over_limit {
            let groups = launch.groups;
            let message = format!("{groups:?} workgroups pass the device limit of {max_groups:?}");
            return Err(GpuError::Backend(message));
        }

        let count = launch.bindings.len();

        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let mut buffers: [MaybeUninit<BoundRange<'_, VulkanBuffer>>; MAX_BINDINGS] =
                    [const { MaybeUninit::uninit() }; MAX_BINDINGS];
                for (slot, binding) in buffers[..count].iter_mut().zip(launch.bindings) {
                    let memory = binding.buffer.memory.vulkan()?;
                    slot.write(BoundRange {
                        buffer: memory,
                        offset: binding.offset,
                        bytes: binding.bytes,
                        whole: binding.is_whole(),
                    });
                }

                let ptr = buffers.as_ptr().cast::<BoundRange<'_, VulkanBuffer>>();
                // SAFETY: every element in `..count` was initialised in the loop above.
                let buffers = unsafe { std::slice::from_raw_parts(ptr, count) };
                vulkan.dispatch(kernel, launch.spec, launch.push, buffers, launch.groups)
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let mut buffers: [MaybeUninit<BoundRange<'_, MetalBuffer>>; MAX_BINDINGS] =
                    [const { MaybeUninit::uninit() }; MAX_BINDINGS];
                for (slot, binding) in buffers[..count].iter_mut().zip(launch.bindings) {
                    let memory = binding.buffer.memory.metal()?;
                    slot.write(BoundRange {
                        buffer: memory,
                        offset: binding.offset,
                        bytes: binding.bytes,
                        whole: binding.is_whole(),
                    });
                }

                let ptr = buffers.as_ptr().cast::<BoundRange<'_, MetalBuffer>>();
                // SAFETY: every element in `..count` was initialised in the loop above.
                let buffers = unsafe { std::slice::from_raw_parts(ptr, count) };
                metal.dispatch(kernel, launch.spec, launch.push, buffers, launch.groups)
            },
        }
    }

    /// Queues one indirect dispatch of `launch.kernel` reading `[x, y, z]` group counts from
    /// `launch.indirect` at `launch.indirect_offset`.
    pub fn dispatch_indirect(&self, launch: &IndirectLaunch<'_>) -> Result<(), GpuError> {
        let kernel = launch.kernel;
        self.check_dispatch_inputs(kernel, launch.spec, launch.push, launch.bindings)?;

        let indirect_size = launch.indirect.bytes();
        let end = launch.indirect_offset.checked_add(INDIRECT_ARGS_BYTES);
        let aligned = launch.indirect_offset.is_multiple_of(4);
        let inside = end.is_some_and(|end| end <= indirect_size);
        if !aligned || !inside {
            return Err(GpuError::BindingRange {
                offset: launch.indirect_offset,
                bytes: INDIRECT_ARGS_BYTES,
                size: indirect_size,
            });
        }

        let count = launch.bindings.len();

        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => {
                let mut buffers: [MaybeUninit<BoundRange<'_, VulkanBuffer>>; MAX_BINDINGS] =
                    [const { MaybeUninit::uninit() }; MAX_BINDINGS];
                for (slot, binding) in buffers[..count].iter_mut().zip(launch.bindings) {
                    let memory = binding.buffer.memory.vulkan()?;
                    slot.write(BoundRange {
                        buffer: memory,
                        offset: binding.offset,
                        bytes: binding.bytes,
                        whole: binding.is_whole(),
                    });
                }

                let indirect = launch.indirect.memory.vulkan()?;
                let ptr = buffers.as_ptr().cast::<BoundRange<'_, VulkanBuffer>>();
                // SAFETY: every element in `..count` was initialised in the loop above.
                let buffers = unsafe { std::slice::from_raw_parts(ptr, count) };
                vulkan.dispatch_indirect(
                    kernel,
                    launch.spec,
                    launch.push,
                    buffers,
                    indirect,
                    launch.indirect_offset,
                )
            },
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => {
                let mut buffers: [MaybeUninit<BoundRange<'_, MetalBuffer>>; MAX_BINDINGS] =
                    [const { MaybeUninit::uninit() }; MAX_BINDINGS];
                for (slot, binding) in buffers[..count].iter_mut().zip(launch.bindings) {
                    let memory = binding.buffer.memory.metal()?;
                    slot.write(BoundRange {
                        buffer: memory,
                        offset: binding.offset,
                        bytes: binding.bytes,
                        whole: binding.is_whole(),
                    });
                }

                let indirect = launch.indirect.memory.metal()?;
                let ptr = buffers.as_ptr().cast::<BoundRange<'_, MetalBuffer>>();
                // SAFETY: every element in `..count` was initialised in the loop above.
                let buffers = unsafe { std::slice::from_raw_parts(ptr, count) };
                metal.dispatch_indirect(
                    kernel,
                    launch.spec,
                    launch.push,
                    buffers,
                    indirect,
                    launch.indirect_offset,
                )
            },
        }
    }

    /// Builds the compute pipeline for `kernel` and `spec` without queueing a dispatch.
    pub fn prebuild(&self, kernel: &'static KernelEntry, spec: &[u32]) -> Result<(), GpuError> {
        let supports_f16 = self.properties().supports_f16;
        if kernel.needs_f16 && !supports_f16 {
            return Err(GpuError::MissingFeature {
                name: kernel.name,
                feature: "f16",
            });
        }

        if spec.len() != kernel.spec_ids.len() {
            return Err(GpuError::SpecMismatch {
                name: kernel.name,
                expected: kernel.spec_ids.len(),
                got: spec.len(),
            });
        }

        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.prebuild(kernel, spec),
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => metal.prebuild(kernel, spec),
        }
    }

    /// Pipelines this client has built, one per kernel and set of spec values.
    #[cfg(any(test, feature = "test-support"))]
    pub fn pipeline_builds(&self) -> u64 {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.pipeline_builds(),
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => metal.pipeline_builds(),
        }
    }

    /// Bytes the client holds for moving data to and from the host.
    #[cfg(any(test, feature = "test-support"))]
    pub fn transfer_bytes(&self) -> u64 {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.transfer_bytes(),
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => metal.transfer_bytes(),
        }
    }

    /// Whether a profile's start timestamp is still waiting for a command, which only Vulkan defers.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_pending_start_stamp(&self) -> bool {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.has_pending_start_stamp(),
            #[cfg(feature = "metal")]
            Backend::Metal(_) => false,
        }
    }

    /// Pipeline barriers emitted on this client so far, which only Vulkan tracks explicitly.
    #[cfg(any(test, feature = "test-support"))]
    pub fn barriers_emitted(&self) -> u64 {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.barriers_emitted(),
            #[cfg(feature = "metal")]
            Backend::Metal(_) => 0,
        }
    }

    /// The Metal backend under the client, if it runs on Metal.
    #[cfg(all(any(test, feature = "test-support"), feature = "metal"))]
    pub fn metal_backend(&self) -> Option<&MetalBackend> {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(_) => None,
            Backend::Metal(metal) => Some(metal),
        }
    }

    /// Submits everything queued and waits for the GPU to finish it.
    pub fn sync(&self) -> Result<(), GpuError> {
        match &*self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan(vulkan) => vulkan.sync(),
            #[cfg(feature = "metal")]
            Backend::Metal(metal) => metal.sync(),
        }
    }
}

impl GpuBuffer {
    fn new(memory: BufferMemory) -> GpuBuffer {
        let id = NEXT_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
        GpuBuffer {
            id,
            memory: Arc::new(memory),
        }
    }

    pub fn bytes(&self) -> u64 {
        match &*self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.bytes(),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(memory) => memory.bytes(),
        }
    }

    /// The window of `bytes` starting `offset` bytes in, for binding to one kernel slot.
    pub fn range(&self, offset: u64, bytes: u64) -> BufferRange<'_> {
        BufferRange {
            buffer: self,
            offset,
            bytes,
        }
    }

    /// The window covering every byte of the buffer.
    pub fn whole(&self) -> BufferRange<'_> {
        let bytes = self.bytes();
        self.range(0, bytes)
    }

    /// Whether another clone of this buffer is alive.
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.memory) > 1
    }

    /// A number unique to this allocation, the same for every clone.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn placement(&self) -> Placement {
        match &*self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.placement(),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(memory) => memory.placement(),
        }
    }

    /// Whether the host can map the buffer's memory.
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_host_visible(&self) -> bool {
        match &*self.memory {
            #[cfg(feature = "vulkan")]
            BufferMemory::Vulkan(memory) => memory.is_host_visible(),
            #[cfg(feature = "metal")]
            BufferMemory::Metal(_) => true,
        }
    }
}
