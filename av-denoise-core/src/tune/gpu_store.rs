use std::collections::BTreeMap;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::device::DeviceIdentity;
use super::fidelity::FidelityClass;
use super::gpu_site::GpuVariantSite;
use super::key::SiteKey;
use super::result::{CandidateRecord, CompileProgress, SiteRanking, TuneResult};
use super::store::{StoreError, TuneStore};

/// The version of the rust-gpu tuning store layout.
pub const GPU_FORMAT_VERSION: u32 = 1;

/// Subdirectory under the tuning store root reserved for rust-gpu results.
const RUST_GPU_SUBDIR: &str = "rust-gpu";

/// FNV-1a 64-bit offset basis.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Makes each temporary file name unique within this process.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Hashes every candidate's entry name, spec values and source hash into a stable 64-bit digest.
pub fn entries_hash<S: GpuVariantSite>(site: &S, candidates: &[S::Candidate]) -> u64 {
    let mut hash = FNV_OFFSET;

    for &candidate in candidates {
        let entry = site.entry(candidate);
        let spec = site.spec(candidate);

        let name_bytes = entry.name.as_bytes();
        hash = fnv_bytes(hash, name_bytes);
        hash = fnv_u64(hash, spec.len() as u64);
        for value in spec {
            let value_bytes = value.to_le_bytes();
            hash = fnv_bytes(hash, &value_bytes);
        }
        hash = fnv_u64(hash, entry.source_hash);
    }

    hash
}

fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    hash
}

fn fnv_u64(hash: u64, value: u64) -> u64 {
    let bytes = value.to_le_bytes();
    fnv_bytes(hash, &bytes)
}

#[derive(Debug, Deserialize)]
struct StoredVersion {
    format_version: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredGpuFile {
    format_version: u32,
    identity: StoredGpuIdentity,
    sites: BTreeMap<String, Vec<StoredGpuCandidate>>,
    #[serde(default)]
    entries_hashes: BTreeMap<String, u64>,
    #[serde(default)]
    failed: Vec<String>,
    #[serde(default)]
    identities: BTreeMap<String, String>,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredGpuIdentity {
    backend: String,
    adapter: String,
    vendor_id: u32,
    device_id: u32,
    driver: String,
    os: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredGpuCandidate {
    name: String,
    fidelity: String,
    baseline: bool,
    median_ns: u64,
    samples: u32,
}

/// Rust-gpu tuning results on disk, kept under `<dir>/rust-gpu/` separate from CubeCL results.
#[derive(Debug, Clone)]
pub struct GpuTuneStore {
    inner: TuneStore,
    dir: PathBuf,
}

impl GpuTuneStore {
    /// A store rooted at `<dir>/rust-gpu/`.
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        let root = dir.into();
        let subdir = root.join(RUST_GPU_SUBDIR);
        let inner = TuneStore::at(&subdir);

        Self { inner, dir: subdir }
    }

    /// The file holding the result for `identity`.
    pub fn path_for(&self, identity: &DeviceIdentity) -> PathBuf {
        self.inner.path_for(identity)
    }

    /// Loads the stored result for `identity`, dropping any key whose `entries_hash` does not match
    /// `expected_hashes`.
    pub fn load(&self, identity: &DeviceIdentity, expected_hashes: &BTreeMap<SiteKey, u64>) -> TuneResult {
        let path = self.path_for(identity);
        let read = std::fs::read_to_string(&path);

        let text = match read {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => return TuneResult::default(),
            Err(error) => {
                tracing::warn!(?path, %error, "cannot read the rust-gpu tuning store, ignoring its results");
                return TuneResult::default();
            },
        };

        let version = stored_version(&text);
        if let Some(version) = version
            && version != GPU_FORMAT_VERSION
        {
            tracing::info!(
                ?path,
                version,
                "the rust-gpu tuning store has another format version, ignoring its results"
            );
            return TuneResult::default();
        }

        let decoded = decode(&text, identity, expected_hashes);
        let mut result = match decoded {
            Ok(result) => result,
            Err(error) => {
                tracing::warn!(?path, %error, "ignoring an unusable rust-gpu tuning store");
                return TuneResult::default();
            },
        };

        let _ = result.retain_known();
        result
    }

    /// Writes `result` and its per-key `entries_hashes` for `identity`, replacing any earlier file.
    pub fn save(
        &self,
        identity: &DeviceIdentity,
        result: &TuneResult,
        entries_hashes: &BTreeMap<SiteKey, u64>,
    ) -> Result<PathBuf, StoreError> {
        std::fs::create_dir_all(&self.dir).map_err(|source| StoreError::Io {
            path: self.dir.clone(),
            source,
        })?;

        let path = self.path_for(identity);
        let stored = encode(identity, result, entries_hashes);
        let text = serde_json::to_string_pretty(&stored)?;

        let hash = identity.identity_hash();
        let process = std::process::id();
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path = self.dir.join(format!(".{hash}.{process}.{counter}.tmp"));
        write_synced(&temp_path, &text).map_err(|source| StoreError::Io {
            path: temp_path.clone(),
            source,
        })?;

        let renamed = std::fs::rename(&temp_path, &path);
        if let Err(source) = renamed {
            let _ = std::fs::remove_file(&temp_path);
            return Err(StoreError::Io { path, source });
        }

        Ok(path)
    }

    /// Deletes the file for `identity`. Returns whether there was one.
    pub fn clear(&self, identity: &DeviceIdentity) -> Result<bool, StoreError> {
        self.inner.clear(identity)
    }
}

fn write_synced(path: &Path, text: &str) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

fn stored_version(text: &str) -> Option<u32> {
    let parsed = serde_json::from_str::<StoredVersion>(text);
    parsed.ok().map(|stored| stored.format_version)
}

fn stored_identity(identity: &DeviceIdentity) -> StoredGpuIdentity {
    StoredGpuIdentity {
        backend: identity.backend.clone(),
        adapter: identity.adapter.clone(),
        vendor_id: identity.vendor_id,
        device_id: identity.device_id,
        driver: identity.driver.clone(),
        os: identity.os.clone(),
    }
}

fn encode(
    identity: &DeviceIdentity,
    result: &TuneResult,
    entries_hashes: &BTreeMap<SiteKey, u64>,
) -> StoredGpuFile {
    let sites = result
        .sites
        .iter()
        .map(|(key, ranking)| {
            let candidates = ranking
                .candidates
                .iter()
                .map(|record| StoredGpuCandidate {
                    name: record.name.clone(),
                    fidelity: record.fidelity.name().to_string(),
                    baseline: record.baseline,
                    median_ns: record.median_ns,
                    samples: record.samples,
                })
                .collect();
            (key.as_str().to_string(), candidates)
        })
        .collect();

    let hashes = entries_hashes
        .iter()
        .map(|(key, &hash)| (key.as_str().to_string(), hash))
        .collect();

    let failed = result.failed.iter().map(|key| key.as_str().to_string()).collect();
    let identities = result
        .sites
        .iter()
        .filter(|(_, ranking)| !ranking.identity.is_empty())
        .map(|(key, ranking)| (key.as_str().to_string(), ranking.identity.clone()))
        .collect();

    StoredGpuFile {
        format_version: GPU_FORMAT_VERSION,
        identity: stored_identity(identity),
        sites,
        entries_hashes: hashes,
        failed,
        identities,
    }
}

fn decode(
    text: &str,
    identity: &DeviceIdentity,
    expected_hashes: &BTreeMap<SiteKey, u64>,
) -> Result<TuneResult, anyhow::Error> {
    let stored: StoredGpuFile = serde_json::from_str(text)?;
    let expected_identity = stored_identity(identity);
    if stored.identity != expected_identity {
        anyhow::bail!("the store belongs to another device");
    }

    let mut result = TuneResult::default();

    for (key_text, candidates) in stored.sites {
        let Some(key) = SiteKey::from_stored(&key_text) else {
            continue;
        };

        let saved_hash = stored.entries_hashes.get(&key_text).copied();
        let Some(saved_hash) = saved_hash else {
            continue;
        };

        if let Some(&expected_hash) = expected_hashes.get(&key)
            && saved_hash != expected_hash
        {
            continue;
        }

        let records: Option<Vec<CandidateRecord>> = candidates
            .into_iter()
            .map(|candidate| {
                let fidelity = FidelityClass::from_name(&candidate.fidelity)?;
                Some(CandidateRecord {
                    name: candidate.name,
                    fidelity,
                    baseline: candidate.baseline,
                    median_ns: candidate.median_ns,
                    samples: candidate.samples,
                })
            })
            .collect();
        let Some(records) = records else {
            continue;
        };

        let key_identity = stored.identities.get(&key_text).cloned().unwrap_or_default();
        let ranking = SiteRanking {
            candidates: records,
            partial: false,
            progress: CompileProgress::default(),
            identity: key_identity,
            search: None,
        };
        result.sites.insert(key, ranking);
    }

    for key_text in &stored.failed {
        if let Some(key) = SiteKey::from_stored(key_text) {
            result.failed.insert(key);
        }
    }

    Ok(result)
}
