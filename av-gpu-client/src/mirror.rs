use super::client::MAX_WRITE_SMALL_BYTES;
use super::{GpuBuffer, GpuClient, GpuError};

/// A small GPU buffer the host rewrites only when its contents change.
///
/// The host keeps the bytes it last wrote. An update with the same bytes keeps the current buffer
/// and uploads nothing. Small word-aligned changes write in place via [GpuClient::write_small].
/// Larger or unaligned changes upload into a fresh buffer of the same size.
pub struct MirroredBuffer {
    buffer: GpuBuffer,
    contents: Vec<u8>,
    #[cfg(any(test, feature = "test-support"))]
    uploads: u64,
}

impl MirroredBuffer {
    pub fn new(client: &GpuClient, bytes: &[u8]) -> Result<Self, GpuError> {
        let buffer = client.upload(bytes)?;
        let contents = bytes.to_vec();

        Ok(Self {
            buffer,
            contents,
            #[cfg(any(test, feature = "test-support"))]
            uploads: 1,
        })
    }

    /// Makes the buffer hold `bytes`, uploading only when they differ from what it holds.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is not the size the buffer was built with.
    pub fn update(&mut self, client: &GpuClient, bytes: &[u8]) -> Result<(), GpuError> {
        assert_eq!(
            bytes.len(),
            self.contents.len(),
            "a mirrored buffer keeps its size"
        );

        if bytes == self.contents.as_slice() {
            return Ok(());
        }

        let byte_len = bytes.len();
        let fits_inline = byte_len <= MAX_WRITE_SMALL_BYTES && byte_len.is_multiple_of(4);
        if fits_inline {
            client.write_small(&self.buffer, bytes)?;
        } else {
            let buffer = client.upload(bytes)?;
            self.buffer = buffer;
        }
        self.contents.copy_from_slice(bytes);

        #[cfg(any(test, feature = "test-support"))]
        {
            self.uploads += 1;
        }

        Ok(())
    }

    pub fn buffer(&self) -> &GpuBuffer {
        &self.buffer
    }

    /// How many times the buffer was uploaded, the first upload included.
    #[cfg(any(test, feature = "test-support"))]
    pub fn uploads(&self) -> u64 {
        self.uploads
    }
}
