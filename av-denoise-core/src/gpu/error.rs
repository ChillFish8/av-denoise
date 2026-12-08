/// Errors raised by the GPU backends.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("device error, {0}")]
    Device(String),
    #[error("out of device memory allocating {bytes} bytes")]
    OutOfMemory { bytes: u64 },
    #[error("shader `{name}` failed, {reason}")]
    Shader { name: &'static str, reason: String },
    #[error("shader `{name}` takes {expected} specialisation values, got {got}")]
    SpecMismatch {
        name: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("backend error, {0}")]
    Backend(String),
}
