#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, doc(auto_cfg))]
#![doc = include_str!("../README.md")]

#[cfg(feature = "avds")]
pub mod avds;
#[cfg(any(test, feature = "bench-api"))]
#[doc(hidden)]
pub mod bench_api;
mod collab;
mod engine;
mod error;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod front;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu;
pub mod grain;
mod motion;
pub mod nl4d;
pub mod nlmeans;
mod noise;
mod options;
#[doc(hidden)]
pub mod testing;
pub mod tune;

pub use av_gpu_client::lockfile;

pub use self::engine::{
    ChromaLayout,
    ChromaSiting,
    DevicePlane,
    EdgePadding,
    Engine,
    EngineSpec,
    EngineTiming,
    Geometry,
    PassTimings,
    PlaneSource,
    SampleFormat,
    WindowSpan,
};
pub use self::error::Error;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::gpu::{
    BufferRange,
    CooperativeMatrixProperties,
    CooperativeMatrixScope,
    CooperativeMatrixType,
    Device,
    DeviceProperties,
    EnumeratedDevice,
    GpuApi,
    GpuBuffer,
    GpuClient,
    GpuError,
    GpuFeatures,
    OpenOptions,
    PendingBatchRead,
    PendingRead,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::grain::GpuSeedScorer;
pub use self::grain::{
    ClosedLoopFitter,
    CpuSeedScorer,
    DEFAULT_APPLY_PASSES,
    DEFAULT_FINE_NOISE,
    DEFAULT_STRENGTH,
    DEFAULT_TOLERANCE,
    DEFAULT_WINDOW_FRAMES,
    DiffBitDepth,
    DiffClipMargins,
    DiffFrameFormat,
    DiffFrameStats,
    DiffFrameView,
    DiffPlaneMeasurement,
    DiffScratch,
    DiffUnitMeasurement,
    DiffWindowAccumulator,
    FitOptions,
    FittedEntry,
    FrameGrain,
    GrainChunk,
    GrainChunks,
    GrainMode,
    GrainRun,
    GrainTable,
    IndexedGrainChunk,
    IndexedGrainChunks,
    MAX_APPLY_PASSES,
    MAX_STRENGTH,
    MAX_TOLERANCE,
    MAX_WINDOW_FRAMES,
    MIN_TOLERANCE,
    MIN_WINDOW_FRAMES,
    PassSummary,
    PlaneEntry,
    RefineOptions,
    SceneGrain,
    SeedScore,
    SeedScorer,
    StaticGrain,
    TargetUnitWindow,
    UnitMeasurement,
    build_table,
    build_table_with_scorer,
    format_table,
    frame_rows,
    measure_diff_frame,
    measure_diff_frame_with_scratch,
    measure_temporal_lag1_corr,
};
pub use self::nl4d::{
    Nl4dOptions,
    StabilizeSmoothing,
    StabilizeStrength,
    WienerStrength,
    parse_stabilize_smoothing,
    parse_stabilize_strength,
    parse_wiener_strength,
    validate_stabilize_options,
};
pub use self::nlmeans::{
    DEFAULT_PILOT_STRENGTH_SCALE,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    PrefilterMode,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
    parse_prefilter,
};
pub use self::options::{DenoisingMode, HqParams, Preset};
pub use self::tune::{
    SearchMode,
    TuneOutcome,
    TuneReport,
    TuneRequest,
    TunedGroup,
    TuningConfig,
    TuningFrame,
    TuningMode,
    build_engine,
    is_tuned,
    tune_frames,
};

#[cfg(all(feature = "metal", not(target_vendor = "apple")))]
compile_error!("the `metal` feature needs an Apple target, such as `aarch64-apple-darwin`");
