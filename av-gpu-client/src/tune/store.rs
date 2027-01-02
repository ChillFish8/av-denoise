use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::device::DeviceIdentity;
use super::fidelity::FidelityClass;
use super::key::SiteKey;
use super::lock::TuneLock;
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

/// How long an unused site key stays in the tuning store before being pruned (7 days).
pub const TUNE_TTL_SECS: u64 = 7 * 24 * 60 * 60;

/// Minimum interval between rewriting `last_used` timestamps on disk for cached reads (24 hours).
pub const TUNE_TOUCH_INTERVAL_SECS: u64 = 24 * 60 * 60;

/// Current wall-clock time as Unix epoch seconds.
pub(crate) fn now_secs() -> u64 {
    let elapsed = SystemTime::now().duration_since(UNIX_EPOCH);
    elapsed.map_or(0, |duration| duration.as_secs())
}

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
///
/// Optional fields such as `last_used` use `#[serde(default)]` so existing v8 files load cleanly
/// without wiping cached tunes; missing timestamps default to the load time and are persisted on
/// the next save or touch.
pub const FORMAT_VERSION: u32 = 8;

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
    /// Unix epoch seconds when each site key was last tuned or used.
    #[serde(default)]
    last_used: BTreeMap<String, u64>,
    /// Per-site catalog hashes recorded when this result was saved.
    #[serde(default)]
    site_catalog: BTreeMap<String, u64>,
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
    subgroup_size: u32,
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

    /// Loads the result stored for `identity`, pruning entries older than [TUNE_TTL_SECS].
    ///
    /// A missing file loads empty. An unreadable or corrupt file, or one of another format version
    /// or device, is logged and loads empty. Profile records naming a profile this build does not
    /// have are skipped. Keys naming a fidelity this build does not have are dropped, as is a
    /// profile key left without its baseline record, and every profile ranking is then marked
    /// incomplete so the next run tunes them again.
    pub fn load(&self, identity: &DeviceIdentity) -> TuneResult {
        self.load_with_filter(identity, |_, _| true)
    }

    /// Loads the result stored for `identity`, dropping any site key whose candidate names
    /// `known` rejects and pruning entries older than [TUNE_TTL_SECS].
    pub fn load_with_filter(
        &self,
        identity: &DeviceIdentity,
        known: impl Fn(&str, &str) -> bool,
    ) -> TuneResult {
        let now = now_secs();
        self.load_at(identity, now, known)
    }

    /// Loads the result stored for `identity` at an explicit wall-clock timestamp `now_secs`.
    pub fn load_at(
        &self,
        identity: &DeviceIdentity,
        now: u64,
        known: impl Fn(&str, &str) -> bool,
    ) -> TuneResult {
        let Some((mut result, undecoded)) = self.read_decoded(identity, now) else {
            return TuneResult::default();
        };

        let expired = prune_expired(&mut result, now, TUNE_TTL_SECS);
        if expired > 0 {
            tracing::info!(expired, "the tuning store had expired keys, pruning them");
        }

        let unknown = result.retain_known_with(known);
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

    /// Loads the result stored for `identity` and reconciles it against `current_catalog`.
    pub fn load_with_catalog(
        &self,
        identity: &DeviceIdentity,
        known: impl Fn(&str, &str) -> bool,
        current_catalog: &BTreeMap<String, u64>,
    ) -> TuneResult {
        let now = now_secs();
        self.load_at_with_catalog(identity, now, known, current_catalog)
    }

    /// Loads the result stored for `identity` at `now` and reconciles it against `current_catalog`.
    pub fn load_at_with_catalog(
        &self,
        identity: &DeviceIdentity,
        now: u64,
        known: impl Fn(&str, &str) -> bool,
        current_catalog: &BTreeMap<String, u64>,
    ) -> TuneResult {
        let mut result = self.load_at(identity, now, known);
        reconcile_catalog(&mut result, current_catalog);
        result
    }

    /// Loads the stored result for `identity` and drops any site whose stored shader entry hash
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

    /// Writes `result` for `identity`, pruning expired keys and replacing any earlier file.
    pub fn save(&self, identity: &DeviceIdentity, result: &TuneResult) -> Result<PathBuf, StoreError> {
        let now = now_secs();
        self.save_at(identity, result, now)
    }

    /// Writes `result` for `identity` at an explicit wall-clock timestamp `now`.
    pub fn save_at(
        &self,
        identity: &DeviceIdentity,
        result: &TuneResult,
        now: u64,
    ) -> Result<PathBuf, StoreError> {
        std::fs::create_dir_all(&self.dir).map_err(|source| StoreError::Io {
            path: self.dir.clone(),
            source,
        })?;

        let mut to_save = result.clone();
        stamp_missing_last_used(&mut to_save, now);
        prune_expired(&mut to_save, now, TUNE_TTL_SECS);

        let path = self.path_for(identity);
        let stored = encode(identity, &to_save);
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

    /// Refreshes `last_used` timestamps on disk for `used_keys`, throttled to
    /// [TUNE_TOUCH_INTERVAL_SECS] (24 hours) and guarded by a non-blocking lock.
    ///
    /// Never blocks behind an active tuner: if another process holds `tune.lock`, this returns
    /// silently.
    pub fn touch_used(&self, identity: &DeviceIdentity, used_keys: &[SiteKey]) {
        let now = now_secs();
        let _ = self.touch_used_at(identity, used_keys, now);
    }

    /// Testable variant of [Self::touch_used] taking an explicit wall-clock timestamp `now`.
    ///
    /// Returns whether the store file on disk was rewritten.
    pub fn touch_used_at(&self, identity: &DeviceIdentity, used_keys: &[SiteKey], now: u64) -> bool {
        if used_keys.is_empty() {
            return false;
        }

        if all_fresh_in_memory(&self.dir, identity, used_keys, now) {
            return false;
        }

        let Some(_lock) = TuneLock::try_acquire_in(&self.dir) else {
            return false;
        };

        let Some((mut disk, _)) = self.read_decoded(identity, now) else {
            return false;
        };

        let mut changed = false;
        for key in used_keys {
            let known_on_disk = disk.sites.contains_key(key) || disk.failed.contains(key);
            if !known_on_disk {
                continue;
            }

            let prev = disk.last_used.get(key).copied();
            let stale = prev.is_none_or(|ts| now.saturating_sub(ts) >= TUNE_TOUCH_INTERVAL_SECS);
            if stale {
                let updated = prev.map_or(now, |ts| ts.max(now));
                disk.last_used.insert(key.clone(), updated);
                changed = true;
            }
        }

        let pruned = prune_expired(&mut disk, now, TUNE_TTL_SECS);
        if pruned > 0 {
            changed = true;
        }

        if changed {
            let written = self.save_at(identity, &disk, now);
            if let Err(error) = written {
                tracing::warn!(%error, "cannot refresh last_used in the tuning store");
                return false;
            }
        }

        sync_remembered_timestamps(&self.dir, identity, &disk);
        changed
    }

    fn read_decoded(&self, identity: &DeviceIdentity, now: u64) -> Option<(TuneResult, usize)> {
        let path = self.path_for(identity);
        let read = std::fs::read_to_string(&path);

        let text = match read {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => return None,
            Err(error) => {
                tracing::warn!(?path, %error, "cannot read the tuning store, ignoring its results");
                return None;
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
            return None;
        }

        let decoded = decode(&text, identity, now);
        match decoded {
            Ok(decoded) => Some(decoded),
            Err(error) => {
                tracing::warn!(?path, %error, "ignoring an unusable tuning store and its results");
                None
            },
        }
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
        subgroup_size: identity.subgroup_size,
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
    let last_used = result
        .last_used
        .iter()
        .map(|(key, &ts)| (key.as_str().to_string(), ts))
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
        last_used,
        site_catalog: result.site_catalog.clone(),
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

/// Reconciles `result` against `current_catalog`, dropping stale sites and invalidating affected
/// profiles.
fn reconcile_catalog(result: &mut TuneResult, current_catalog: &BTreeMap<String, u64>) {
    let has_unseen = current_catalog
        .keys()
        .any(|site| !result.site_catalog.contains_key(site));

    let mut stale_sites = BTreeSet::new();

    for (site, &current_hash) in current_catalog {
        let stored_hash = result.site_catalog.get(site).copied();
        if stored_hash != Some(current_hash) {
            stale_sites.insert(site.clone());
        }
    }

    for key in result.sites.keys() {
        let site = key.site();
        if !current_catalog.contains_key(site) {
            stale_sites.insert(site.to_string());
        }
    }

    for key in &result.failed {
        let site = key.site();
        if !current_catalog.contains_key(site) {
            stale_sites.insert(site.to_string());
        }
    }

    for ranking in result.profiles.values() {
        for key in &ranking.sites {
            let site = key.site();
            if !current_catalog.contains_key(site) {
                stale_sites.insert(site.to_string());
            }
        }
    }

    if !stale_sites.is_empty() {
        result.sites.retain(|key, _| !stale_sites.contains(key.site()));
        result.failed.retain(|key| !stale_sites.contains(key.site()));
        result
            .entries_hashes
            .retain(|key, _| !stale_sites.contains(key.site()));
        result
            .last_used
            .retain(|key, _| !stale_sites.contains(key.site()));
    }

    if has_unseen {
        mark_incomplete(result);
    } else if !stale_sites.is_empty() {
        for ranking in result.profiles.values_mut() {
            let affected = ranking.sites.iter().any(|key| stale_sites.contains(key.site()));
            if affected {
                ranking.complete = false;
            }
        }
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

/// Drops any site key whose `last_used` timestamp is older than `ttl_secs` relative to `now_secs`.
///
/// Expired keys are removed from `sites` (including partial/progress/identity metadata), `failed`,
/// `entries_hashes`, and `last_used`. Any profile ranking referencing an expired site key is also
/// pruned so it is retuned on the next run. Returns the number of expired site keys dropped.
pub fn prune_expired(result: &mut TuneResult, now_secs: u64, ttl_secs: u64) -> usize {
    let expired: BTreeSet<SiteKey> = result
        .last_used
        .iter()
        .filter(|(_, ts)| now_secs.saturating_sub(**ts) > ttl_secs)
        .map(|(key, _)| key.clone())
        .collect();

    if expired.is_empty() {
        return 0;
    }

    for key in &expired {
        result.sites.remove(key);
        result.failed.remove(key);
        result.entries_hashes.remove(key);
        result.last_used.remove(key);
    }

    result
        .profiles
        .retain(|_, ranking| !ranking.sites.iter().any(|site| expired.contains(site)));

    expired.len()
}

/// Fills in `now` for any key in `sites` or `failed` that has no `last_used` entry yet.
fn stamp_missing_last_used(result: &mut TuneResult, now: u64) {
    for key in result.sites.keys() {
        result.last_used.entry(key.clone()).or_insert(now);
    }

    for key in &result.failed {
        result.last_used.entry(key.clone()).or_insert(now);
    }
}

/// The format version of the file in `text`, or `None` when it has none to read.
fn stored_version(text: &str) -> Option<u32> {
    let parsed = serde_json::from_str::<StoredVersion>(text);
    parsed.ok().map(|stored| stored.format_version)
}

/// The result stored in `text`, with how many keys it dropped because this build cannot read them.
fn decode(text: &str, identity: &DeviceIdentity, now: u64) -> Result<(TuneResult, usize), anyhow::Error> {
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

    for (key_text, ts) in stored.last_used {
        let Some(key) = SiteKey::from_stored(&key_text) else {
            continue;
        };

        if result.sites.contains_key(&key) || result.failed.contains(&key) {
            result.last_used.insert(key, ts);
        }
    }

    result.site_catalog = stored.site_catalog;
    stamp_missing_last_used(&mut result, now);

    Ok((result, dropped))
}

/// Keeps `result` for `identity` in `store` for the rest of this process.
pub fn remember(store: Option<&Path>, identity: &DeviceIdentity, result: &TuneResult) {
    let key = remembered_key(store, identity);
    let mut remembered = REMEMBERED.lock().unwrap_or_else(PoisonError::into_inner);
    remembered.insert(key, result.clone());
}

/// The result this process holds for `identity` in `store`, if any.
pub fn remembered(store: Option<&Path>, identity: &DeviceIdentity) -> Option<TuneResult> {
    let key = remembered_key(store, identity);
    let remembered = REMEMBERED.lock().unwrap_or_else(PoisonError::into_inner);
    remembered.get(&key).cloned()
}

/// The result engines build from, what this process already holds or else the store's file.
pub fn resolve(store: Option<&Path>, identity: &DeviceIdentity) -> TuneResult {
    resolve_with_filter(store, identity, |_, _| true)
}

/// Like [resolve], dropping any site key whose candidate names `known` rejects when loading from
/// disk.
pub fn resolve_with_filter(
    store: Option<&Path>,
    identity: &DeviceIdentity,
    known: impl Fn(&str, &str) -> bool,
) -> TuneResult {
    if let Some(result) = remembered(store, identity) {
        return result;
    }

    reload_with_filter(store, identity, known)
}

/// Like [resolve_with_filter], reconciling both remembered and disk results against
/// `current_catalog`.
pub fn resolve_with_catalog(
    store: Option<&Path>,
    identity: &DeviceIdentity,
    known: impl Fn(&str, &str) -> bool,
    current_catalog: &BTreeMap<String, u64>,
) -> TuneResult {
    if let Some(mut result) = remembered(store, identity) {
        reconcile_catalog(&mut result, current_catalog);
        return result;
    }

    reload_with_catalog(store, identity, known, current_catalog)
}

/// Reads the store's file for `identity` afresh and remembers it.
///
/// With no store there is no file, so it returns what this process already holds, or an empty
/// result.
pub fn reload(store: Option<&Path>, identity: &DeviceIdentity) -> TuneResult {
    reload_with_filter(store, identity, |_, _| true)
}

/// Like [reload], dropping any site key whose candidate names `known` rejects.
pub fn reload_with_filter(
    store: Option<&Path>,
    identity: &DeviceIdentity,
    known: impl Fn(&str, &str) -> bool,
) -> TuneResult {
    let Some(dir) = store else {
        let held = remembered(None, identity);
        return held.unwrap_or_default();
    };

    let loaded = TuneStore::at(dir).load_with_filter(identity, known);
    remember(store, identity, &loaded);
    loaded
}

/// Like [reload_with_filter], reconciling the loaded or remembered result against
/// `current_catalog`.
pub fn reload_with_catalog(
    store: Option<&Path>,
    identity: &DeviceIdentity,
    known: impl Fn(&str, &str) -> bool,
    current_catalog: &BTreeMap<String, u64>,
) -> TuneResult {
    let Some(dir) = store else {
        let held = remembered(None, identity);
        let mut result = held.unwrap_or_default();
        reconcile_catalog(&mut result, current_catalog);
        return result;
    };

    let store_handle = TuneStore::at(dir);
    let loaded = store_handle.load_with_catalog(identity, known, current_catalog);
    remember(store, identity, &loaded);
    loaded
}

fn all_fresh_in_memory(dir: &Path, identity: &DeviceIdentity, used_keys: &[SiteKey], now: u64) -> bool {
    let key = remembered_key(Some(dir), identity);
    let remembered = REMEMBERED.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(cached) = remembered.get(&key) else {
        return false;
    };

    used_keys.iter().all(|site_key| {
        cached
            .last_used
            .get(site_key)
            .is_some_and(|&ts| now.saturating_sub(ts) < TUNE_TOUCH_INTERVAL_SECS)
    })
}

fn sync_remembered_timestamps(dir: &Path, identity: &DeviceIdentity, disk: &TuneResult) {
    let key = remembered_key(Some(dir), identity);
    let mut remembered = REMEMBERED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(cached) = remembered.get_mut(&key) {
        for (site_key, &ts) in &disk.last_used {
            let known = cached.sites.contains_key(site_key) || cached.failed.contains(site_key);
            if known {
                let entry = cached.last_used.entry(site_key.clone()).or_insert(ts);
                *entry = (*entry).max(ts);
            }
        }
    } else {
        remembered.insert(key, disk.clone());
    }
}

fn remembered_key(store: Option<&Path>, identity: &DeviceIdentity) -> RememberedKey {
    let dir = store.map(Path::to_path_buf);
    (dir, identity.identity_hash())
}
