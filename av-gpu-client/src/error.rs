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
    #[error("shader `{name}` takes {expected} {what}, got {got}")]
    LaunchMismatch {
        name: &'static str,
        /// What was counted, such as `bindings` or `push constant bytes`.
        what: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("shader `{name}` takes {bytes} push constant bytes, the device allows {limit}")]
    PushTooLarge {
        name: &'static str,
        bytes: u32,
        limit: u32,
    },
    #[error("shader `{name}` has no entry sized for {variant}")]
    MissingVariant {
        name: &'static str,
        /// The sizes no entry matches, such as `3 tags and 3 queries`.
        variant: String,
    },
    #[error("shader `{name}` needs {feature} support, which the device lacks")]
    MissingFeature {
        name: &'static str,
        /// The device feature the shader needs, such as `f16`.
        feature: &'static str,
    },
    #[error("shader `{name}` takes one or two channels, got {channels}")]
    ChannelCount { name: &'static str, channels: u32 },
    #[error("shader `{name}` cannot read a stack member at lag {lag}, {reason}")]
    StackLag {
        name: &'static str,
        lag: i32,
        /// Why the lag is refused, such as `it is past the ring's span`.
        reason: &'static str,
    },
    #[error("binding offset {offset} is not a multiple of the device alignment {alignment}")]
    BindingAlignment { offset: u64, alignment: u64 },
    #[error("binding of {bytes} bytes at offset {offset} does not fit a {size} byte buffer in whole words")]
    BindingRange { offset: u64, bytes: u64, size: u64 },
    #[error("the device cannot time GPU work")]
    TimestampsUnsupported,
    #[error("cannot profile inside another profile on the same thread")]
    NestedProfile,
    #[error("backend error, {0}")]
    Backend(String),
}
