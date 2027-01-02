#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, doc(auto_cfg))]
#![doc = include_str!("../README.md")]

mod backend;
pub mod cache;
mod host;
mod planar;
#[doc(hidden)]
pub mod testing;
pub mod tune;

#[cfg(feature = "avds")]
pub use av_denoise_core::avds;
pub use av_denoise_core::{
    ChromaLayout,
    ChromaSiting,
    ClosedLoopFitter,
    DEFAULT_APPLY_PASSES,
    DEFAULT_FINE_NOISE,
    DEFAULT_PILOT_STRENGTH_SCALE,
    DEFAULT_STRENGTH,
    DEFAULT_TOLERANCE,
    DEFAULT_WINDOW_FRAMES,
    DenoisingMode,
    Device,
    DevicePlane,
    DiffBitDepth,
    DiffClipMargins,
    DiffFrameFormat,
    DiffFrameStats,
    DiffFrameView,
    DiffPlaneMeasurement,
    DiffScratch,
    DiffUnitMeasurement,
    DiffWindowAccumulator,
    EdgePadding,
    Error as EngineError,
    FitOptions,
    FittedEntry,
    FrameGrain,
    GpuClient,
    GrainChunk,
    GrainChunks,
    GrainMode,
    GrainRun,
    GrainTable,
    HqParams,
    IndexedGrainChunk,
    IndexedGrainChunks,
    MAX_APPLY_PASSES,
    MAX_TOLERANCE,
    MAX_WINDOW_FRAMES,
    MIN_TOLERANCE,
    MIN_WINDOW_FRAMES,
    Nl4dOptions,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    PassSummary,
    PlaneEntry,
    PrefilterMode,
    Preset,
    RefineOptions,
    SampleFormat,
    SceneGrain,
    StabilizeSmoothing,
    StabilizeStrength,
    StaticGrain,
    TargetUnitWindow,
    UnitMeasurement,
    WienerStrength,
    WindowSpan,
    build_table,
    format_table,
    frame_rows,
    grain,
    measure_diff_frame,
    measure_diff_frame_with_scratch,
    measure_temporal_lag1_corr,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
    parse_prefilter,
    parse_stabilize_smoothing,
    parse_stabilize_strength,
    parse_wiener_strength,
    validate_stabilize_options,
};

pub use self::backend::{
    SharedDevice,
    accelerate,
    device,
    enumerate,
    open_client,
    selected_device_memory_bytes,
    sniff,
};
pub use self::cache::{CACHE_ENV, cache_root, default_cache_dir, pipeline_cache_dir, tune_store_dir};
pub use self::host::{
    Algorithm,
    ChannelIntent,
    DenoiserError,
    DenoiserOptions,
    Depth,
    HostDenoiser,
    MAX_PENDING,
    PlanarTiming,
    PlaneTiming,
    UnsupportedDepthError,
};
pub use self::planar::{
    FrameLayout,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    ReseedWindow,
    Subsampling,
    fill_plane,
    push_needs_retry,
};
pub use self::tune::{TUNE_ENV, TuningMode};
