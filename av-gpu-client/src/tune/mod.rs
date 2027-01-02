//! Picks the fastest correct kernel variant for each launch site on the device in use
//!
//! Each tunable launch point is a site, and each way of running it is a candidate. Every candidate
//! declares a [Fidelity] class that says how closely its output matches the baseline's. Results are
//! saved per device, and engines are built from them.
//!
//! - [SiteKey] names one site at one compiled geometry
//! - [KernelPlan] maps site keys to the candidate to run
//! - [PipelineProfile] names a set of pipeline switches compared on whole frames
//! - [TuneResult] holds every timed ranking, so a plan can be rebuilt under different rules
//! - [VariantSite] is one tunable launch point
//! - [DeviceProfile] says which device a result belongs to and what launches fit on it
//! - [Legality] says what a device may run beyond the fit check
//! - [Families] groups a site's candidates, each group with a representative member
//! - [PriorityTable] orders each site's families and the pipeline profiles for one device class
//! - [TuningMode] says whether a run tunes, uses stored results or runs every baseline
//! - [TuneStore] saves and loads results per device

mod config;
mod consts;
mod decide;
pub(crate) mod device;
mod family;
mod fidelity;
pub(crate) mod identity;
mod key;
pub(crate) mod ledger;
pub(crate) mod legality;
mod lock;
mod plan;
pub(crate) mod precompile;
mod priority;
pub(crate) mod report;
mod result;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod sampler;
mod search;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod selector;
mod site;
mod store;

#[cfg(test)]
mod tests;

pub use self::config::{TuningConfig, TuningMode};
pub use self::consts::*;
pub use self::decide::{
    CandidateStats,
    DecideLimits,
    SampleTiming,
    Sampler,
    Samples,
    SiteTiming,
    median,
    prescreen,
    sample_until_settled,
};
pub use self::device::{DeviceIdentity, DeviceLimits, DeviceProfile};
pub use self::family::{
    BASELINE_FAMILY,
    Dimension,
    DimensionFamilies,
    DimensionValue,
    Families,
    FamilyId,
    FlatFamily,
    opened_members,
    representatives,
};
pub use self::fidelity::{
    CompareResult,
    ErrorBound,
    Fidelity,
    FidelityClass,
    PlaneDiff,
    diff_integers,
    diff_plane,
};
pub use self::key::{SiteKey, SiteKeyBuilder, bucket_dim};
pub use self::ledger::{CensusEntry, TuneLedger, TunePhase, TuneProgressCallback, TuneProgressEvent};
pub use self::legality::{
    AMD_VENDOR_ID,
    APPLE_VENDOR_ID,
    DeviceClass,
    INTEL_VENDOR_ID,
    Legality,
    MIN_PLANE_SIZE,
    NVIDIA_VENDOR_ID,
    PlaneSizeError,
    check_plane_size,
};
pub use self::lock::{TuneLock, TuneLockOutcome};
pub use self::plan::{KernelPlan, PipelineProfile};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::precompile::Precompile;
pub use self::precompile::Precompiled;
pub use self::priority::{Basis, PriorityTable, SitePriority, family_order, skipped};
pub use self::report::format_report;
pub use self::result::{
    CandidateRecord,
    CompileProgress,
    ProfileRanking,
    ProfileRecord,
    SiteRanking,
    TuneResult,
    beats_baseline_profile,
    choose,
    choose_profile,
    profile_wins,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::sampler::TimestampSampler;
pub use self::search::{
    SearchMode,
    SearchOutcome,
    SearchSpace,
    SearchStep,
    SearchedCandidate,
    SiteSearch,
    builds_up,
    first_timed,
    opens_family,
    search_candidates,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::selector::{EngineKernels, KernelSelector};
pub use self::site::{FitError, LaunchShape, SiteCandidate, supports_exact_subgroup};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::site::{VariantSite, compare_outputs, fit_candidates, legal_candidates, tune_site};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::store::entries_hash;
pub use self::store::{
    FORMAT_VERSION,
    StoreError,
    TUNE_TOUCH_INTERVAL_SECS,
    TUNE_TTL_SECS,
    TuneStore,
    prune_expired,
    reload,
    reload_with_catalog,
    reload_with_filter,
    remember,
    remembered,
    resolve,
    resolve_with_catalog,
    resolve_with_filter,
};
