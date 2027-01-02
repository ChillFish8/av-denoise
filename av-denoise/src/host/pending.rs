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

    /// Blocks until the readback finishes and passes each trimmed plane slice to `reader`.
    pub fn wait_with<R>(self, reader: impl FnOnce(&[&[u8]]) -> R) -> Result<R, anyhow::Error> {
        let batch = self.readback?;
        let plane_lengths = self.plane_lengths;
        let result = batch.finish_with(|slices| {
            let mut views = Vec::with_capacity(plane_lengths.len());
            for (slice, &length) in slices.iter().zip(&plane_lengths) {
                views.push(&slice[..length]);
            }

            reader(&views)
        })?;

        Ok(result)
    }

    /// Blocks until the readback finishes and copies each plane into `dst`, reusing existing
    /// vector capacities.
    pub fn wait_into(self, dst: &mut [Vec<u8>]) -> Result<(), anyhow::Error> {
        anyhow::ensure!(
            dst.len() == self.plane_lengths.len(),
            "expected {} destination plane buffers, got {}",
            self.plane_lengths.len(),
            dst.len()
        );

        self.wait_with(|planes| {
            for (target, source) in dst.iter_mut().zip(planes) {
                target.clear();
                target.extend_from_slice(source);
            }
        })
    }

    /// Blocks until the readback finishes and returns one buffer per plane.
    pub fn wait(self) -> Result<Vec<Vec<u8>>, anyhow::Error> {
        self.wait_with(|planes| planes.iter().map(|plane| plane.to_vec()).collect())
    }
}
