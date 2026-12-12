use av_denoise_core::{BufferRange, GpuBuffer, GpuClient, GpuError, PendingBatchRead};

/// A denoised frame whose output readback is in flight on the GPU.
pub struct Pending {
    readback: Result<PendingBatchRead, GpuError>,
    /// Retained so the device buffers stay live until the async readback finishes.
    _buffers: Vec<GpuBuffer>,
    /// The byte length of each plane, which trims the word padding off each buffer.
    plane_lengths: Vec<usize>,
}

impl Pending {
    pub(crate) fn new(client: GpuClient, buffers: Vec<GpuBuffer>, plane_lengths: Vec<usize>) -> Self {
        let ranges: Vec<BufferRange<'_>> = buffers.iter().map(GpuBuffer::whole).collect();
        let readback = client.read_async_batch(&ranges);

        Self {
            readback,
            _buffers: buffers,
            plane_lengths,
        }
    }

    /// Blocks until the readback finishes and returns one buffer per plane.
    pub fn wait(self) -> Result<Vec<Vec<u8>>, anyhow::Error> {
        let batch = self.readback?;
        let plane_lengths = self.plane_lengths;
        let planes = batch.finish_with(|slices| {
            slices
                .iter()
                .zip(&plane_lengths)
                .map(|(slice, &length)| slice[..length].to_vec())
                .collect()
        })?;

        Ok(planes)
    }
}
