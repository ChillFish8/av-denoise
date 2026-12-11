use cubecl::ir::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuApi, GpuClient};

const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const FNV1A_OFFSET_HI: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_OFFSET_LO: u64 = 0x62b8_2175_6295_c58d;

fn fnv1a_64(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }

    hash
}

/// Deterministic 128-bit FNV-1a hash formatted as 32 lowercase hex characters.
pub(crate) fn fnv1a_128_hex(input: &str) -> String {
    let bytes = input.as_bytes();
    let high = fnv1a_64(FNV1A_OFFSET_HI, bytes);
    let low = fnv1a_64(FNV1A_OFFSET_LO, bytes);

    format!("{high:016x}{low:016x}")
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn gpu_client_driver(client: &GpuClient) -> String {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if client.api() == GpuApi::Metal
        && let Some(version) = super::identity::macos_product_version()
    {
        return version;
    }

    client.properties().driver_version.to_string()
}

/// Which physical device and driver a tuning result was measured on.
///
/// The host fills this in, because the runtime's properties carry no adapter name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeviceIdentity {
    /// The backend, such as `vulkan`, `metal`, `cuda` or `rocm`.
    pub backend: String,
    pub adapter: String,
    pub vendor_id: u32,
    pub device_id: u32,
    /// The driver name and version, as the backend reports them, or the macOS version on Metal.
    pub driver: String,
    pub os: String,
    /// The CUDA compute capability as `major * 10 + minor`, when the backend reports one.
    ///
    /// The device id already names the chip, so the capability is left out of the hash.
    pub compute_capability: Option<u32>,
}

impl DeviceIdentity {
    /// The identity of the device `client` runs on.
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub fn from_gpu_client(client: &GpuClient) -> Self {
        let properties = client.properties();
        let backend = match client.api() {
            #[cfg(feature = "vulkan")]
            GpuApi::Vulkan => "vulkan",
            #[cfg(feature = "metal")]
            GpuApi::Metal => "metal",
        };

        let driver = gpu_client_driver(client);

        Self {
            backend: backend.to_string(),
            adapter: properties.name.clone(),
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            driver,
            os: std::env::consts::OS.to_string(),
            compute_capability: None,
        }
    }

    /// A stable hash of every identity field except the compute capability, as 32 lowercase hex
    /// characters.
    ///
    /// Stable across runs and builds.
    pub fn identity_hash(&self) -> String {
        let rendered = format!(
            "{}|{}|{:08x}|{:08x}|{}|{}",
            self.backend, self.adapter, self.vendor_id, self.device_id, self.driver, self.os,
        );

        fnv1a_128_hex(&rendered)
    }
}

/// The hardware limits a candidate's launch has to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLimits {
    pub plane_size_min: u32,
    pub plane_size_max: u32,
    pub max_shared_bytes: usize,
    pub max_units_per_cube: u32,
    pub max_cube_dim: (u32, u32, u32),
    /// Streaming multiprocessors or compute units, when the runtime reports them.
    pub compute_units: Option<u32>,
    pub f16_buffer: bool,
    pub f16_arithmetic: bool,
}

impl DeviceLimits {
    pub fn from_client(client: &Client) -> Self {
        let properties = client.properties();
        let hardware = &properties.hardware;

        let f16_elem = ElemType::Float(FloatKind::F16);
        let f16_usage = properties.type_usage(f16_elem);

        Self {
            plane_size_min: hardware.plane_size_min,
            plane_size_max: hardware.plane_size_max,
            max_shared_bytes: hardware.max_shared_memory_size,
            max_units_per_cube: hardware.max_units_per_cube,
            max_cube_dim: hardware.max_cube_dim,
            compute_units: hardware.num_streaming_multiprocessors,
            f16_buffer: f16_usage.contains(TypeUsage::Buffer),
            f16_arithmetic: f16_usage.contains(TypeUsage::Arithmetic),
        }
    }

    /// The hardware limits reported by `client`.
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    pub fn from_gpu_client(client: &GpuClient) -> Self {
        let properties = client.properties();
        let (plane_size_min, plane_size_max) = match properties.pinnable_subgroup_sizes {
            Some(sizes) => (sizes.min, sizes.max),
            None => (properties.subgroup_size, properties.subgroup_size),
        };
        let [max_x, max_y, max_z] = properties.max_workgroup_size;

        Self {
            plane_size_min,
            plane_size_max,
            max_shared_bytes: properties.max_shared_bytes as usize,
            max_units_per_cube: properties.max_workgroup_invocations,
            max_cube_dim: (max_x, max_y, max_z),
            compute_units: None,
            f16_buffer: properties.supports_f16,
            f16_arithmetic: properties.supports_f16,
        }
    }

    /// Whether the f16 search ring can run, which needs f16 buffers and f16 arithmetic.
    pub fn supports_f16_search(&self) -> bool {
        self.f16_buffer && self.f16_arithmetic
    }
}

/// A device's identity and its limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProfile {
    pub identity: DeviceIdentity,
    pub limits: DeviceLimits,
}

impl DeviceProfile {
    pub fn identity_hash(&self) -> String {
        self.identity.identity_hash()
    }
}
