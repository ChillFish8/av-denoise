use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use etcetera::base_strategy::{BaseStrategy, choose_base_strategy};

use super::device::VulkanDevice;
use super::queue::backend_error;
use crate::gpu::{DeviceProperties, GpuError};

/// Bytes in a `VkPipelineCacheHeaderVersionOne`.
const HEADER_BYTES: usize = 32;

/// Marks a file as a sealed pipeline cache.
const ENVELOPE_MAGIC: [u8; 8] = *b"AVDPIPE1";

/// Bytes before the driver's data in a sealed file. They hold the magic, the data length and the
/// FNV-1a hash of the data.
pub(crate) const ENVELOPE_BYTES: usize = 24;

/// Numbers each save in this process, so concurrent saves write different temporary files.
static NEXT_SAVE: AtomicU64 = AtomicU64::new(0);

/// The identity a pipeline cache header carries.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct CacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub uuid: [u8; vk::UUID_SIZE],
}

impl CacheIdentity {
    /// Whether `data` starts with a version one header naming this identity.
    pub(crate) fn matches(&self, data: &[u8]) -> bool {
        if data.len() < HEADER_BYTES {
            return false;
        }

        let header_size = read_u32(data, 0) as usize;
        let header_version = read_u32(data, 4);
        let vendor_id = read_u32(data, 8);
        let device_id = read_u32(data, 12);
        let uuid = &data[16..HEADER_BYTES];

        let version_one = vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32;
        let sized = (HEADER_BYTES..=data.len()).contains(&header_size);

        sized
            && header_version == version_one
            && vendor_id == self.vendor_id
            && device_id == self.device_id
            && uuid == self.uuid
    }
}

fn read_u32(data: &[u8], offset: usize) -> u32 {
    let mut bytes = [0; 4];
    bytes.copy_from_slice(&data[offset..offset + 4]);
    u32::from_ne_bytes(bytes)
}

fn read_u64_le(data: &[u8], offset: usize) -> u64 {
    let mut bytes = [0; 8];
    bytes.copy_from_slice(&data[offset..offset + 8]);
    u64::from_le_bytes(bytes)
}

/// Hashes `bytes` with 64-bit FNV-1a.
fn fnv1a(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }

    hash
}

/// Wraps driver cache data in an envelope holding its length and hash.
pub(crate) fn seal(data: &[u8]) -> Vec<u8> {
    let length = data.len() as u64;
    let hash = fnv1a(data);

    let mut sealed = Vec::with_capacity(ENVELOPE_BYTES + data.len());
    sealed.extend_from_slice(&ENVELOPE_MAGIC);
    sealed.extend_from_slice(&length.to_le_bytes());
    sealed.extend_from_slice(&hash.to_le_bytes());
    sealed.extend_from_slice(data);
    sealed
}

/// The driver cache data inside a sealed file, when its magic, length and hash all match.
pub(crate) fn unseal(file: &[u8]) -> Option<&[u8]> {
    if file.len() < ENVELOPE_BYTES || file[..8] != ENVELOPE_MAGIC {
        return None;
    }

    let length = read_u64_le(file, 8);
    let hash = read_u64_le(file, 16);
    let data = &file[ENVELOPE_BYTES..];
    if data.len() as u64 != length || fnv1a(data) != hash {
        return None;
    }

    Some(data)
}

/// The file the pipeline cache for `properties` is kept in, inside `dir`.
pub(crate) fn cache_file(dir: &Path, properties: &DeviceProperties) -> PathBuf {
    let name = format!(
        "{:04x}-{:04x}-{:08x}.bin",
        properties.vendor_id, properties.device_id, properties.driver_version
    );
    dir.join(name)
}

/// Whether `name` is a cache file for the device that `current` belongs to, made by another driver.
///
/// Only names of the exact `<vendor>-<device>-<driver>.bin` form with the same vendor and device
/// count.
pub(crate) fn is_stale_sibling(name: &str, current: &str) -> bool {
    if name == current {
        return false;
    }

    let Some(driver_start) = current.rfind('-') else {
        return false;
    };
    let device_prefix = &current[..=driver_start];
    let Some(rest) = name.strip_prefix(device_prefix) else {
        return false;
    };
    let Some(driver) = rest.strip_suffix(".bin") else {
        return false;
    };

    driver.len() == 8
        && driver
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// `av-denoise/pipelines` inside the user's cache directory, when there is one.
fn default_dir() -> Option<PathBuf> {
    let strategy = choose_base_strategy().ok()?;
    let cache_dir = strategy.cache_dir();
    Some(cache_dir.join("av-denoise").join("pipelines"))
}

/// A `VkPipelineCache` loaded from and saved to a file.
///
/// A file that is missing, unreadable, damaged or made for another device is ignored, and the
/// next save overwrites it.
pub(super) struct DiskCache {
    pub cache: vk::PipelineCache,
    path: Option<PathBuf>,
}

impl DiskCache {
    /// Creates the cache, seeded from the file for this device in `dir` or the default directory.
    pub fn open(device: &VulkanDevice, dir: Option<&Path>) -> Result<DiskCache, GpuError> {
        let dir = dir.map(Path::to_path_buf).or_else(default_dir);
        let path = dir.map(|dir| cache_file(&dir, &device.properties));

        let identity = CacheIdentity {
            vendor_id: device.properties.vendor_id,
            device_id: device.properties.device_id,
            uuid: device.pipeline_cache_uuid,
        };
        let file = path
            .as_deref()
            .and_then(|path| fs::read(path).ok())
            .unwrap_or_default();
        let initial = unseal(&file)
            .filter(|data| identity.matches(data))
            .unwrap_or_default();

        let seeded = create_cache(&device.device, initial);
        let cache = match seeded {
            Ok(cache) => cache,
            Err(error) if !initial.is_empty() => {
                tracing::warn!("ignoring the pipeline cache file, {error}");
                create_cache(&device.device, &[])?
            },
            Err(error) => return Err(error),
        };

        Ok(DiskCache { cache, path })
    }

    /// Writes the cache to its file, replacing the file in one step, then removes the files other
    /// drivers left for this device.
    ///
    /// A failure is logged, since a missing cache only costs compile time.
    pub fn save(&self, device: &ash::Device) {
        let Some(path) = &self.path else {
            return;
        };

        let saved = self.write_to(device, path);
        if let Err(error) = saved {
            tracing::warn!("cannot save the pipeline cache to {}, {error}", path.display());
            return;
        }

        remove_stale_siblings(path);
    }

    fn write_to(&self, device: &ash::Device, path: &Path) -> Result<(), String> {
        // SAFETY: the cache is live on this device and is internally synchronised.
        let fetched = unsafe { device.get_pipeline_cache_data(self.cache) };
        let data = fetched.map_err(|error| error.to_string())?;
        let sealed = seal(&data);

        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|error| error.to_string())?;
        }

        let process = std::process::id();
        let save = NEXT_SAVE.fetch_add(1, Ordering::Relaxed);
        let temporary_name = format!("{}.{process}-{save}.tmp", path.display());
        let temporary = PathBuf::from(temporary_name);
        fs::write(&temporary, sealed).map_err(|error| error.to_string())?;

        let renamed = fs::rename(&temporary, path);
        if let Err(error) = renamed {
            let _ = fs::remove_file(&temporary);
            return Err(error.to_string());
        }

        Ok(())
    }

    /// Destroys the cache. No pipeline creation may be running.
    pub fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller guarantees nothing uses the cache any more.
        unsafe { device.destroy_pipeline_cache(self.cache, None) };
    }
}

/// Removes every other driver's cache file for the device `path` belongs to, logging failures.
fn remove_stale_siblings(path: &Path) {
    let Some(current) = path.file_name().and_then(|name| name.to_str()) else {
        return;
    };
    let Some(dir) = path.parent() else {
        return;
    };

    let listed = fs::read_dir(dir);
    let entries = match listed {
        Ok(entries) => entries,
        Err(error) => {
            tracing::warn!("cannot list {} for stale pipeline caches, {error}", dir.display());
            return;
        },
    };

    for entry in entries.flatten() {
        let name = entry.file_name();
        let is_stale = name.to_str().is_some_and(|name| is_stale_sibling(name, current));
        if !is_stale {
            continue;
        }

        let stale = entry.path();
        let removed = fs::remove_file(&stale);
        if let Err(error) = removed {
            tracing::warn!(
                "cannot remove the stale pipeline cache {}, {error}",
                stale.display()
            );
        }
    }
}

fn create_cache(device: &ash::Device, initial: &[u8]) -> Result<vk::PipelineCache, GpuError> {
    let create_info = vk::PipelineCacheCreateInfo::default().initial_data(initial);

    // SAFETY: the create info and the data it points to live across the call.
    let created = unsafe { device.create_pipeline_cache(&create_info, None) };
    created.map_err(|error| backend_error("create a pipeline cache", error))
}
