use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use etcetera::base_strategy::{BaseStrategy, choose_base_strategy};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLDevice};

use super::device::MetalDevice;
use crate::tune::identity::macos_product_version;

/// Numbers each save in this process so concurrent saves write distinct temporary files.
static NEXT_SAVE: AtomicU64 = AtomicU64::new(0);

/// Hashes `bytes` with 64-bit FNV-1a.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }

    hash
}

/// Hashes `bytes` with 32-bit FNV-1a.
fn fnv1a_32(bytes: &[u8]) -> u32 {
    const OFFSET_BASIS: u32 = 0x811c_9dc5;
    const PRIME: u32 = 0x0100_0193;

    let mut hash = OFFSET_BASIS;
    for byte in bytes {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }

    hash
}

/// Computes the binary archive path for a Metal device and environment inside `dir`.
pub fn cache_file(
    dir: &Path,
    device_name: &str,
    registry_id: u64,
    subgroup_size: u32,
    math_mode: &str,
) -> PathBuf {
    let device_key = format!("{device_name}|{registry_id:016x}|{subgroup_size}");
    let device_hash = fnv1a_64(device_key.as_bytes());
    let os_version = macos_product_version().unwrap_or_default();
    let env_key = format!("{os_version}|msl30|{math_mode}");
    let env_hash = fnv1a_32(env_key.as_bytes());

    let name = format!("metal-{device_hash:016x}-{env_hash:08x}.bin");
    dir.join(name)
}

/// Whether `name` is a stale Metal binary archive for the same device as `current` from another
/// OS version or math mode.
pub fn is_stale_sibling(name: &str, current: &str) -> bool {
    if name == current {
        return false;
    }

    let Some(env_start) = current.rfind('-') else {
        return false;
    };
    let device_prefix = &current[..=env_start];
    if !device_prefix.starts_with("metal-") {
        return false;
    }

    let Some(rest) = name.strip_prefix(device_prefix) else {
        return false;
    };
    let Some(env_hash) = rest.strip_suffix(".bin") else {
        return false;
    };

    env_hash.len() == 8
        && env_hash
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// `<app_name>/pipelines` inside the user's cache directory, when available.
pub(super) fn default_dir(app_name: &str) -> Option<PathBuf> {
    let strategy = choose_base_strategy().ok()?;
    let cache_dir = strategy.cache_dir();
    Some(cache_dir.join(app_name).join("pipelines"))
}

/// A disk-backed `MTLBinaryArchive` that caches compiled Metal compute pipelines across runs.
pub(super) struct BinaryArchiveCache {
    archive: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    path: PathBuf,
    dirty: AtomicBool,
}

// SAFETY: `MTLBinaryArchive` additions are serialized by `Pipelines::compile_lock`, and saving
// runs once in `Core::drop` when no pipeline compilation is active.
unsafe impl Send for BinaryArchiveCache {}
// SAFETY: concurrent reads only inspect `path`, `dirty`, or pass the archive to Metal under lock.
unsafe impl Sync for BinaryArchiveCache {}

impl BinaryArchiveCache {
    /// Opens or creates the binary archive in `dir`, returning `None` when disk caching is
    /// disabled or unsupported.
    pub(super) fn open(
        device: &MetalDevice,
        dir: Option<&Path>,
        math_mode: &str,
    ) -> Option<BinaryArchiveCache> {
        let dir = dir?;
        let path = cache_file(
            dir,
            &device.properties.name,
            device.raw.registryID(),
            device.properties.subgroup_size,
            math_mode,
        );

        let archive = autoreleasepool(|_| open_or_create_archive(&device.raw, &path))?;
        Some(BinaryArchiveCache {
            archive,
            path,
            dirty: AtomicBool::new(false),
        })
    }

    pub(super) fn archive(&self) -> &ProtocolObject<dyn MTLBinaryArchive> {
        &self.archive
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    /// Serializes the archive atomically when at least one pipeline miss added new machine code.
    pub(super) fn save_if_dirty(&self) {
        if !self.dirty.load(Ordering::Acquire) {
            return;
        }

        if let Err(error) = self.write_atomic() {
            tracing::warn!(
                path = %self.path.display(),
                error,
                "cannot save the Metal binary archive",
            );
            return;
        }

        remove_stale_siblings(&self.path);
    }

    fn write_atomic(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }

        let process = std::process::id();
        let save = NEXT_SAVE.fetch_add(1, Ordering::Relaxed);
        let temporary = PathBuf::from(format!("{}.{process}-{save}.tmp", self.path.display()));

        let serialized = autoreleasepool(|_| {
            let tmp_str = temporary.to_string_lossy();
            let tmp_ns = NSString::from_str(&tmp_str);
            let tmp_url = NSURL::fileURLWithPath(&tmp_ns);
            self.archive
                .serializeToURL_error(&tmp_url)
                .map_err(|error| error.localizedDescription().to_string())
        });

        if let Err(error) = serialized {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }

        if let Err(error) = fs::rename(&temporary, &self.path) {
            let _ = fs::remove_file(&temporary);
            return Err(error.to_string());
        }

        Ok(())
    }
}

fn open_or_create_archive(
    device: &ProtocolObject<dyn MTLDevice>,
    path: &Path,
) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
    if path.exists() {
        let descriptor = MTLBinaryArchiveDescriptor::new();
        let path_str = path.to_string_lossy();
        let path_ns = NSString::from_str(&path_str);
        let url = NSURL::fileURLWithPath(&path_ns);
        descriptor.setUrl(Some(&url));

        match device.newBinaryArchiveWithDescriptor_error(&descriptor) {
            Ok(archive) => return Some(archive),
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %error.localizedDescription(),
                    "ignoring corrupt or incompatible Metal binary archive",
                );
            },
        }
    }

    let descriptor = MTLBinaryArchiveDescriptor::new();
    descriptor.setUrl(None);
    match device.newBinaryArchiveWithDescriptor_error(&descriptor) {
        Ok(archive) => Some(archive),
        Err(error) => {
            tracing::warn!(
                error = %error.localizedDescription(),
                "cannot create empty Metal binary archive, continuing without pipeline cache",
            );
            None
        },
    }
}

/// Removes stale sibling archives for the same Metal device in `path`'s directory.
fn remove_stale_siblings(path: &Path) {
    let Some(current) = path.file_name().and_then(|name| name.to_str()) else {
        return;
    };
    let Some(dir) = path.parent() else {
        return;
    };

    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => {
            tracing::warn!(
                dir = %dir.display(),
                error = %error,
                "cannot list directory for stale Metal binary archives",
            );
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
        if let Err(error) = fs::remove_file(&stale) {
            tracing::warn!(
                path = %stale.display(),
                error = %error,
                "cannot remove stale Metal binary archive",
            );
        }
    }
}
