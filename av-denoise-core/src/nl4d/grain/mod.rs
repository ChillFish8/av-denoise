mod chroma;
mod chunk;
pub(crate) mod consts;
mod fit;
mod gaussian;
mod modes;
mod repeat;
mod report;
mod seeds;
mod segment;
mod table;
mod template;

#[cfg(test)]
mod tests;

pub use self::chunk::{GrainChunk, GrainChunks};
pub(crate) use self::consts::{GrainGeometry, GrainParts, MeasuredPlanes};
#[cfg(test)]
pub(crate) use self::consts::{pattern_words, persistence_history_len, persistence_partials_len};
#[cfg(test)]
pub(crate) use self::fit::bucket_edges;
pub use self::modes::{GrainMode, GrainRun, StaticGrain};
pub use self::report::{FrameGrain, frame_rows};
pub use self::segment::SceneGrain;
pub use self::table::{
    DEFAULT_FINE_NOISE,
    DEFAULT_STRENGTH,
    FitOptions,
    GrainTable,
    MAX_STRENGTH,
    build_table,
};
