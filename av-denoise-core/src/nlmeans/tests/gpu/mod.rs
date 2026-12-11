mod bilateral;
mod buckets;
mod cast;
mod chain;
mod copy;
mod denoiser;
mod distance;
mod pixel;
mod separable;
mod window;
mod window_pair;
#[cfg(feature = "vulkan")]
mod window_spirv;
mod zero;

use crate::gpu::{GpuClient, GpuError};
use crate::nlmeans::gpu::AccumBuffers;
use crate::nlmeans::tests::reference::HostAccum;

/// Uploads `sums` into writable GPU accumulators.
pub(crate) fn gpu_sums(client: &GpuClient, sums: &HostAccum) -> Result<AccumBuffers, GpuError> {
    let accum = client.upload(&sums.accum)?;
    let weight_sum = client.upload(&sums.weight_sum)?;
    let max_weight = client.upload(&sums.max_weight)?;

    Ok(AccumBuffers {
        accum,
        weight_sum,
        max_weight,
    })
}

/// Reads the GPU accumulators back into host sums.
pub(crate) fn read_gpu_sums(client: &GpuClient, sums: &AccumBuffers) -> Result<HostAccum, GpuError> {
    let accum = client.read(&sums.accum)?;
    let weight_sum = client.read(&sums.weight_sum)?;
    let max_weight = client.read(&sums.max_weight)?;

    Ok(HostAccum {
        accum,
        weight_sum,
        max_weight,
    })
}
