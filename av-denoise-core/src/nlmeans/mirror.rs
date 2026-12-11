use cubecl::prelude::*;
use cubecl::server::Handle;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError};

/// A small device buffer the host rewrites only when its contents change.
///
/// The host keeps the bytes it last wrote. An update with the same bytes keeps the current buffer
/// and uploads nothing. Changed bytes upload into a fresh buffer of the same size, and kernels
/// already queued keep reading the old one.
pub(crate) struct MirroredBuffer {
    handle: Handle,
    contents: Vec<u8>,
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    uploads: u64,
}

impl MirroredBuffer {
    pub(crate) fn new(client: &Client, bytes: &[u8]) -> Self {
        let handle = client.create_from_slice(bytes);
        let contents = bytes.to_vec();

        Self {
            handle,
            contents,
            #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
            uploads: 1,
        }
    }

    /// Makes the buffer hold `bytes`, uploading only when they differ from what it holds.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is not the size the buffer was built with.
    pub(crate) fn update(&mut self, client: &Client, bytes: &[u8]) {
        assert_eq!(
            bytes.len(),
            self.contents.len(),
            "a mirrored buffer keeps its size"
        );

        if bytes == self.contents.as_slice() {
            return;
        }

        self.handle = client.create_from_slice(bytes);
        self.contents.copy_from_slice(bytes);

        #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
        {
            self.uploads += 1;
        }
    }

    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// How many times the buffer was uploaded, the first upload included.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn uploads(&self) -> u64 {
        self.uploads
    }
}

/// A small GPU buffer the host rewrites only when its contents change.
///
/// The host keeps the bytes it last wrote. An update with the same bytes keeps the current buffer
/// and uploads nothing. Changed bytes upload into a fresh buffer of the same size, and kernels
/// already queued keep reading the old one.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(not(test), expect(dead_code, reason = "no rust-gpu engine uses this yet"))]
pub(crate) struct GpuMirroredBuffer {
    buffer: GpuBuffer,
    contents: Vec<u8>,
    #[cfg(test)]
    uploads: u64,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg_attr(not(test), expect(dead_code, reason = "no rust-gpu engine uses this yet"))]
impl GpuMirroredBuffer {
    pub(crate) fn new(client: &GpuClient, bytes: &[u8]) -> Result<Self, GpuError> {
        let buffer = client.upload(bytes)?;
        let contents = bytes.to_vec();

        Ok(Self {
            buffer,
            contents,
            #[cfg(test)]
            uploads: 1,
        })
    }

    /// Makes the buffer hold `bytes`, uploading only when they differ from what it holds.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is not the size the buffer was built with.
    pub(crate) fn update(&mut self, client: &GpuClient, bytes: &[u8]) -> Result<(), GpuError> {
        assert_eq!(
            bytes.len(),
            self.contents.len(),
            "a mirrored buffer keeps its size"
        );

        if bytes == self.contents.as_slice() {
            return Ok(());
        }

        let buffer = client.upload(bytes)?;
        self.buffer = buffer;
        self.contents.copy_from_slice(bytes);

        #[cfg(test)]
        {
            self.uploads += 1;
        }

        Ok(())
    }

    pub(crate) fn buffer(&self) -> &GpuBuffer {
        &self.buffer
    }

    /// How many times the buffer was uploaded, the first upload included.
    #[cfg(test)]
    pub(crate) fn uploads(&self) -> u64 {
        self.uploads
    }
}
