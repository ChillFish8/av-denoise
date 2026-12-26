use thiserror::Error;

/// Errors returned by AV1 IVF demuxing, OBU parsing, FGS rewriting, and GOP slicing.
#[derive(Debug, Error)]
pub enum Av1FgsError {
    /// IVF container header or packet framing is malformed or unsupported.
    #[error("invalid ivf container: {0}")]
    InvalidIvf(String),

    /// Input ended before a required header, packet, or syntax element completed.
    #[error("unexpected end of input")]
    UnexpectedEof,

    /// OBU framing is malformed (e.g. forbidden bit set or truncated payload).
    #[error("invalid obu: {0}")]
    InvalidObu(String),

    /// Multi-spatial-layer scalable AV1 streams (`spatial_id > 0`) are unsupported.
    #[error("unsupported scalable av1 stream with spatial_id {spatial_id}")]
    UnsupportedScalableStream {
        /// Non-zero spatial layer identifier encountered in an OBU extension header.
        spatial_id: u8,
    },

    /// A repeated sequence header changed stream dimensions, bit depth, subsampling, or range.
    #[error("unsupported mid-stream sequence header change: {0}")]
    UnsupportedSequenceChange(String),

    /// Syntax error or invalid value encountered while parsing AV1 bitstream elements.
    #[error("invalid av1 bitstream: {0}")]
    InvalidBitstream(String),

    /// Syntax error or invalid value encountered while parsing a `filmgrn1` grain table.
    #[error("invalid grain table at line {line}: {message}")]
    InvalidGrainTable {
        /// 1-based line number where the error occurred.
        line: usize,
        /// Human-readable description of the syntax or range error.
        message: String,
    },

    /// Container timebase or frame rate is invalid for mapping grain table timestamps.
    #[error("invalid timing: {0}")]
    InvalidTiming(String),

    /// Underlying I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}
