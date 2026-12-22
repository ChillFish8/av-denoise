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
    DEFAULT_FINE_NOISE,
    DEFAULT_PILOT_STRENGTH_SCALE,
    DEFAULT_STRENGTH,
    DenoisingMode,
    Device,
    DevicePlane,
    EdgePadding,
    Error as EngineError,
    FitOptions,
    FrameGrain,
    GpuClient,
    GrainChunk,
    GrainChunks,
    GrainMode,
    GrainRun,
    GrainTable,
    HqParams,
    Nl4dOptions,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    PrefilterMode,
    Preset,
    SampleFormat,
    SceneGrain,
    StabilizeStrength,
    StaticGrain,
    WindowSpan,
    build_table,
    frame_rows,
    grain,
    nlmeans_search_radius_for,
    nlmeans_temporal_radius_for,
    parse_prefilter,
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
