pub(crate) mod denoiser;
pub(crate) mod engine;
pub(crate) mod grain;
pub(crate) mod grain_export;
pub(crate) mod grain_snapshot;
#[cfg(test)]
pub(crate) mod pass;
pub(crate) mod persistence;

use crate::gpu::{GpuError, KernelEntry};

/// Fails with a `what` mismatch of `kernel` unless `index` is below `count`.
fn check_index(kernel: &KernelEntry, what: &'static str, index: u32, count: u32) -> Result<(), GpuError> {
    if index < count {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: index as usize + 1,
        got: count as usize,
    })
}

/// Fails with a `what` mismatch of `kernel` unless `value` is at least `least`.
fn check_at_least(kernel: &KernelEntry, what: &'static str, value: u32, least: u32) -> Result<(), GpuError> {
    if value >= least {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: kernel.name,
        what,
        expected: least as usize,
        got: value as usize,
    })
}
