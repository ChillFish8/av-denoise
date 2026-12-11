use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use super::device::DeviceIdentity;
use super::fidelity::FidelityClass;
use super::key::SiteKey;
use super::plan::PipelineProfile;
use super::result::{
    CandidateRecord,
    CompileProgress,
    ProfileRanking,
    ProfileRecord,
    SiteRanking,
    TuneResult,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::site::VariantSite;

/// FNV-1a 64-bit offset basis.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Hashes every candidate's entry name, spec values and source hash into a stable 64-bit digest.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub fn entries_hash<S: VariantSite>(site: &S, candidates: &[S::Candidate]) -> u64 {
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

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    hash
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn fnv_u64(hash: u64, value: u64) -> u64 {
    let bytes = value.to_le_bytes();
    fnv_bytes(hash, &bytes)
}

/// The version of the file layout below. A file of any other version is ignored.
pub(crate) const FORMAT_VERSION: u32 = 7;

/// Makes each temporary file name unique within this process.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Where a remembered result came from, the store directory and the identity hash.
type RememberedKey = (Option<PathBuf>, String);

/// Results this process tuned or loaded.
static REMEMBERED: LazyLock<Mutex<HashMap<RememberedKey, TuneResult>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Just the version of a stored file, which reads whatever layout the rest of the file has.
#[derive(Debug, Deserialize)]
struct StoredVersion {
    format_version: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredFile {
    format_version: u32,
    identity: StoredIdentity,
    sites: BTreeMap<String, Vec<StoredCandidate>>,
    profiles: BTreeMap<String, StoredProfiles>,
    #[serde(default)]
    failed: Vec<String>,
    /// Site keys whose ranking is partial.
    #[serde(default)]
    partial: Vec<String>,
    /// How far the compile ceiling let each key get.
    #[serde(default)]
    progress: BTreeMap<String, StoredProgress>,
    /// The exact compile identity each key's candidates were compiled for.
    #[serde(default)]
    identities: BTreeMap<String, String>,
    /// Shader entry hashes recorded when each site key was tuned.
    #[serde(default)]
    entries_hashes: BTreeMap<String, u64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredProgress {
    left: usize,
    total: usize,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredIdentity {
    backend: String,
    adapter: String,
    vendor_id: u32,
    device_id: u32,
    driver: String,
    os: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredCandidate {
    name: String,
    fidelity: String,
    baseline: bool,
    median_ns: u64,
    samples: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredProfiles {
    complete: bool,
    ranking: Vec<StoredProfile>,
    /// The site keys whose settling the profile key's completeness rests on.
    #[serde(default)]
    sites: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredProfile {
    profile: String,
    median_frame_ns: u64,
    blocks: u32,
}

/// Something went wrong writing the tuning store.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("cannot write the tuning store at {path}", path = path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot encode the tuning result")]
    Encode(#[from] serde_json::Error),
}

/// Tuning results on disk, one JSON file per device identity.
///
/// Writes go to a temporary file in the same directory, which is then renamed into place.
#[derive(Debug, Clone)]
pub struct TuneStore {
    dir: PathBuf,
}

impl TuneStore {
    /// A store that keeps its files in `dir`.
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        Self { dir }
    }

    /// The file holding the result for `identity`.
    pub fn path_for(&self, identity: &DeviceIdentity) -> PathBuf {
        let hash = identity.identity_hash();
        self.dir.join(format!("{hash}.json"))
    }

    /// Loads the result stored for `identity`.
    ///
    /// A missing file loads empty. An unreadable or corrupt file, or one of another format version
    /// or device, is logged and loads empty. Profile records naming a profile this build does not
    /// have are skipped. Keys naming a candidate or fidelity this build does not have are dropped,
    /// as is a profile key left without its baseline record, and every profile ranking is then
    /// marked incomplete so the next run tunes them again.
    pub fn load(&self, identity: &DeviceIdentity) -> TuneResult {
        let path = self.path_for(identity);
        let read = std::fs::read_to_string(&path);

        let text = match read {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => return TuneResult::default(),
            Err(error) => {
                tracing::warn!(?path, %error, "cannot read the tuning store, ignoring its results");
                return TuneResult::default();
            },
        };

        let version = stored_version(&text);
        if let Some(version) = version
            && version != FORMAT_VERSION
        {
            tracing::info!(
                ?path,
                version,
                "the tuning store has another format version, this build reads {FORMAT_VERSION}, ignoring \
                 its results"
            );
            return TuneResult::default();
        }

        let decoded = decode(&text, identity);
        let (mut result, undecoded) = match decoded {
            Ok(decoded) => decoded,
            Err(error) => {
                tracing::warn!(?path, %error, "ignoring an unusable tuning store and its results");
                return TuneResult::default();
            },
        };

        let unknown = result.retain_known();
        let dropped = undecoded + unknown;
        if dropped > 0 {
            tracing::info!(
                dropped,
                "the tuning store names candidates this build lacks, dropping their keys"
            );
            mark_incomplete(&mut result);
        }

        result
    }

    /// Loads the v7 result stored for `identity` and drops any site whose stored shader entry hash
    /// differs from `current_hashes`.
    ///
    /// Any profile ranking referencing an invalidated site is marked incomplete. Unrelated sites
    /// and profile rankings are preserved.
    pub fn load_for_hashes(
        &self,
        identity: &DeviceIdentity,
        current_hashes: &BTreeMap<SiteKey, u64>,
    ) -> TuneResult {
        let mut result = self.load(identity);
        let invalidated = drop_mismatched_hashes(&mut result, current_hashes);

        if !invalidated.is_empty() {
            tracing::info!(
                invalidated = invalidated.len(),
                "the tuning store has stale shader hashes, dropping affected keys"
            );
            mark_dependent_profiles_incomplete(&mut result, &invalidated);
        }

        result
    }

    /// Writes `result` for `identity`, replacing any earlier file.
    pub fn save(&self, identity: &DeviceIdentity, result: &TuneResult) -> Result<PathBuf, StoreError> {
        std::fs::create_dir_all(&self.dir).map_err(|source| StoreError::Io {
            path: self.dir.clone(),
            source,
        })?;

        let path = self.path_for(identity);
        let stored = encode(identity, result);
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
        let path = self.path_for(identity);
        let removed = std::fs::remove_file(&path);

        match removed {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(source) => Err(StoreError::Io { path, source }),
        }
    }
}

/// Writes `text` to `path` and flushes it to disk before returning.
fn write_synced(path: &Path, text: &str) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

fn stored_identity(identity: &DeviceIdentity) -> StoredIdentity {
    StoredIdentity {
        backend: identity.backend.clone(),
        adapter: identity.adapter.clone(),
        vendor_id: identity.vendor_id,
        device_id: identity.device_id,
        driver: identity.driver.clone(),
        os: identity.os.clone(),
    }
}

fn encode_candidate(record: &CandidateRecord) -> StoredCandidate {
    StoredCandidate {
        name: record.name.clone(),
        fidelity: record.fidelity.name().to_string(),
        baseline: record.baseline,
        median_ns: record.median_ns,
        samples: record.samples,
    }
}

fn encode_profile(record: &ProfileRecord) -> StoredProfile {
    StoredProfile {
        profile: record.profile.name().to_string(),
        median_frame_ns: record.median_frame_ns,
        blocks: record.blocks,
    }
}

fn encode(identity: &DeviceIdentity, result: &TuneResult) -> StoredFile {
    let sites = result
        .sites
        .iter()
        .map(|(key, ranking)| {
            let candidates = ranking.candidates.iter().map(encode_candidate).collect();
            (key.as_str().to_string(), candidates)
        })
        .collect();

    let profiles = result
        .profiles
        .iter()
        .map(|(profile_key, ranking)| {
            let sites: Vec<String> = ranking.sites.iter().map(|key| key.as_str().to_string()).collect();
            let stored = StoredProfiles {
                complete: ranking.complete,
                ranking: ranking.profiles.iter().map(encode_profile).collect(),
                sites,
            };
            (profile_key.clone(), stored)
        })
        .collect();

    let failed = result.failed.iter().map(|key| key.as_str().to_string()).collect();
    let partial = result
        .sites
        .iter()
        .filter(|(_, ranking)| ranking.partial)
        .map(|(key, _)| key.as_str().to_string())
        .collect();
    let progress = result
        .sites
        .iter()
        .map(|(key, ranking)| {
            let stored = StoredProgress {
                left: ranking.progress.left,
                total: ranking.progress.total,
            };
            (key.as_str().to_string(), stored)
        })
        .collect();
    let identities = result
        .sites
        .iter()
        .filter(|(_, ranking)| !ranking.identity.is_empty())
        .map(|(key, ranking)| (key.as_str().to_string(), ranking.identity.clone()))
        .collect();
    let entries_hashes = result
        .entries_hashes
        .iter()
        .map(|(key, &hash)| (key.as_str().to_string(), hash))
        .collect();

    StoredFile {
        format_version: FORMAT_VERSION,
        identity: stored_identity(identity),
        sites,
        profiles,
        failed,
        partial,
        progress,
        identities,
        entries_hashes,
    }
}

fn decode_candidate(stored: StoredCandidate) -> Option<CandidateRecord> {
    let fidelity = FidelityClass::from_name(&stored.fidelity)?;

    Some(CandidateRecord {
        name: stored.name,
        fidelity,
        baseline: stored.baseline,
        median_ns: stored.median_ns,
        samples: stored.samples,
    })
}

fn decode_profile(stored: StoredProfile) -> Option<ProfileRecord> {
    let profile = PipelineProfile::from_name(&stored.profile)?;

    Some(ProfileRecord {
        profile,
        median_frame_ns: stored.median_frame_ns,
        blocks: stored.blocks,
    })
}

/// The progress stored for a key, zero when the file predates it.
fn decode_progress(stored: Option<&StoredProgress>) -> CompileProgress {
    match stored {
        Some(stored) => CompileProgress {
            left: stored.left,
            total: stored.total,
        },
        None => CompileProgress::default(),
    }
}

/// Marks every profile ranking in `result` incomplete, so the next run tunes again.
fn mark_incomplete(result: &mut TuneResult) {
    for ranking in result.profiles.values_mut() {
        ranking.complete = false;
    }
}

fn drop_mismatched_hashes(
    result: &mut TuneResult,
    current_hashes: &BTreeMap<SiteKey, u64>,
) -> BTreeSet<SiteKey> {
    let mut invalidated = BTreeSet::new();

    for key in result.sites.keys() {
        let Some(&expected_hash) = current_hashes.get(key) else {
            continue;
        };

        let stored_hash = result.entries_hashes.get(key).copied();
        if stored_hash != Some(expected_hash) {
            invalidated.insert(key.clone());
        }
    }

    for key in &invalidated {
        result.sites.remove(key);
        result.entries_hashes.remove(key);
    }

    invalidated
}

fn mark_dependent_profiles_incomplete(result: &mut TuneResult, invalidated: &BTreeSet<SiteKey>) {
    for ranking in result.profiles.values_mut() {
        let affected = ranking.sites.iter().any(|site| invalidated.contains(site));
        if affected {
            ranking.complete = false;
        }
    }
}

/// The format version of the file in `text`, or `None` when it has none to read.
fn stored_version(text: &str) -> Option<u32> {
    let parsed = serde_json::from_str::<StoredVersion>(text);
    parsed.ok().map(|stored| stored.format_version)
}

/// The result stored in `text`, with how many keys it dropped because this build cannot read them.
fn decode(text: &str, identity: &DeviceIdentity) -> Result<(TuneResult, usize), anyhow::Error> {
    let stored: StoredFile = serde_json::from_str(text)?;

    let expected_identity = stored_identity(identity);
    if stored.identity != expected_identity {
        anyhow::bail!("the store belongs to another device");
    }

    let mut result = TuneResult::default();
    let mut dropped = 0;
    let partial: BTreeSet<String> = stored.partial.into_iter().collect();

    for (key_text, candidates) in stored.sites {
        let is_partial = partial.contains(&key_text);
        let progress = decode_progress(stored.progress.get(&key_text));
        let identity = stored.identities.get(&key_text).cloned().unwrap_or_default();
        let Some(key) = SiteKey::from_stored(&key_text) else {
            dropped += 1;
            continue;
        };

        let records: Option<Vec<CandidateRecord>> = candidates.into_iter().map(decode_candidate).collect();
        let Some(records) = records else {
            dropped += 1;
            continue;
        };

        let ranking = SiteRanking {
            candidates: records,
            partial: is_partial,
            progress,
            identity,
            search: None,
        };
        result.sites.insert(key, ranking);
    }

    for (profile_key, stored_profiles) in stored.profiles {
        // A record naming a profile this build lacks is skipped, since it can never be chosen.
        let profiles: Vec<ProfileRecord> = stored_profiles
            .ranking
            .into_iter()
            .filter_map(decode_profile)
            .collect();
        let has_baseline = profiles
            .iter()
            .any(|record| record.profile == PipelineProfile::Baseline);
        if !has_baseline {
            dropped += 1;
            continue;
        }

        let sites: Option<Vec<SiteKey>> = stored_profiles
            .sites
            .iter()
            .map(String::as_str)
            .map(SiteKey::from_stored)
            .collect();
        let Some(sites) = sites else {
            dropped += 1;
            continue;
        };

        let ranking = ProfileRanking {
            complete: stored_profiles.complete,
            profiles,
            sites,
        };
        result.profiles.insert(profile_key, ranking);
    }

    for key_text in &stored.failed {
        let Some(key) = SiteKey::from_stored(key_text) else {
            dropped += 1;
            continue;
        };

        result.failed.insert(key);
    }

    for (key_text, hash) in stored.entries_hashes {
        let Some(key) = SiteKey::from_stored(&key_text) else {
            dropped += 1;
            continue;
        };

        if result.sites.contains_key(&key) {
            result.entries_hashes.insert(key, hash);
        }
    }

    Ok((result, dropped))
}

/// Keeps `result` for `identity` in `store` for the rest of this process.
pub(crate) fn remember(store: Option<&Path>, identity: &DeviceIdentity, result: &TuneResult) {
    let key = remembered_key(store, identity);
    let mut remembered = REMEMBERED.lock().unwrap_or_else(PoisonError::into_inner);
    remembered.insert(key, result.clone());
}

/// The result this process holds for `identity` in `store`, if any.
pub(crate) fn remembered(store: Option<&Path>, identity: &DeviceIdentity) -> Option<TuneResult> {
    let key = remembered_key(store, identity);
    let remembered = REMEMBERED.lock().unwrap_or_else(PoisonError::into_inner);
    remembered.get(&key).cloned()
}

/// The result engines build from, what this process already holds or else the store's file.
pub(crate) fn resolve(store: Option<&Path>, identity: &DeviceIdentity) -> TuneResult {
    if let Some(result) = remembered(store, identity) {
        return result;
    }

    reload(store, identity)
}

/// Reads the store's file for `identity` afresh and remembers it.
///
/// With no store there is no file, so it returns what this process already holds, or an empty
/// result.
pub(crate) fn reload(store: Option<&Path>, identity: &DeviceIdentity) -> TuneResult {
    let Some(dir) = store else {
        let held = remembered(None, identity);
        return held.unwrap_or_default();
    };

    let loaded = TuneStore::at(dir).load(identity);
    remember(store, identity, &loaded);
    loaded
}

fn remembered_key(store: Option<&Path>, identity: &DeviceIdentity) -> RememberedKey {
    let dir = store.map(Path::to_path_buf);
    (dir, identity.identity_hash())
}
