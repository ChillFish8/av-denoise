mod chroma;
mod chunk;
pub(crate) mod consts;
mod curve_guard;
mod diff_measure;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod export;
mod fit;
mod gaussian;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu_repeat;
pub(crate) mod guard;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod kernels;
mod modes;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod persistence;
mod refine;
mod repeat;
mod report;
mod seeds;
mod segment;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod snapshot;
mod table;
pub(crate) mod template;

#[cfg(test)]
mod tests;

pub use self::chunk::{GrainChunk, GrainChunks, IndexedGrainChunk, IndexedGrainChunks};
pub(crate) use self::consts::{GrainGeometry, MeasuredPlanes};
#[cfg(test)]
pub(crate) use self::consts::{pattern_words, persistence_history_len, persistence_partials_len};
pub use self::diff_measure::{
    DiffBitDepth,
    DiffClipMargins,
    DiffFrameFormat,
    DiffFrameStats,
    DiffFrameView,
    DiffPlaneMeasurement,
    DiffScratch,
    DiffUnitMeasurement,
    DiffWindowAccumulator,
    measure_diff_frame,
    measure_diff_frame_with_scratch,
    measure_temporal_lag1_corr,
};
#[cfg(test)]
pub(crate) use self::fit::bucket_edges;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::gpu_repeat::GpuSeedScorer;
pub use self::modes::{GrainMode, GrainRun, StaticGrain};
pub use self::refine::{
    ClosedLoopFitter,
    DEFAULT_APPLY_PASSES,
    DEFAULT_TOLERANCE,
    DEFAULT_WINDOW_FRAMES,
    MAX_APPLY_PASSES,
    MAX_TOLERANCE,
    MAX_WINDOW_FRAMES,
    MIN_TOLERANCE,
    MIN_WINDOW_FRAMES,
    PassSummary,
    RefineOptions,
    TargetUnitWindow,
    UnitMeasurement,
};
pub use self::repeat::{CpuSeedScorer, SeedScore, SeedScorer};
pub use self::report::{FrameGrain, frame_rows};
pub use self::segment::{FittedEntry, PlaneEntry, SceneGrain};
pub use self::table::{
    DEFAULT_FINE_NOISE,
    DEFAULT_STRENGTH,
    FitOptions,
    GrainTable,
    MAX_STRENGTH,
    build_table,
    build_table_with_scorer,
    format_table,
};
