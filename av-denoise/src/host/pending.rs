use av_denoise_core::{GpuBuffer, GpuClient};

/// A denoised frame whose output buffers have not been read back yet.
pub struct Pending {
    client: GpuClient,
    buffers: Vec<GpuBuffer>,
    /// The byte length of each plane, which trims the word padding off each buffer.
    plane_lengths: Vec<usize>,
}

impl Pending {
    pub(crate) fn new(client: GpuClient, buffers: Vec<GpuBuffer>, plane_lengths: Vec<usize>) -> Self {
        Self {
            client,
            buffers,
            plane_lengths,
        }
    }

    /// Blocks until the readback finishes and returns one buffer per plane.
    pub fn wait(self) -> Result<Vec<Vec<u8>>, anyhow::Error> {
        let mut planes = Vec::with_capacity(self.buffers.len());

        for (buffer, &length) in self.buffers.iter().zip(&self.plane_lengths) {
            let bytes = self.client.read::<u8>(buffer)?;
            planes.push(bytes[..length].to_vec());
        }

        Ok(planes)
    }
}
