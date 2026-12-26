//! Pure-Rust AV1 IVF demuxer, OBU parser, film grain synthesis rewriter, and closed-GOP slicer.

mod bitstream;
mod error;
mod frame_header;
mod frame_refs;
mod grain_params;
mod ivf;
mod obu;
mod rewrite;
mod seq_header;

#[cfg(test)]
mod tests;

pub use self::error::Av1FgsError;
pub use self::grain_params::{ChromaGrainParams, FilmGrainParams};
pub use self::ivf::IvfHeader;
pub use self::rewrite::{
    ClosedGop,
    FrameGrainMap,
    IvfIndex,
    SlicedFrameMap,
    rewrite_ivf,
    scan_ivf,
    slice_and_rewrite_ivf,
};
pub use self::seq_header::{SequenceInfo, Subsampling};
