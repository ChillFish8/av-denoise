use av_denoise_core::{GpuBuffer, GpuClient, GpuError};

/// Uploads and allocates planes on whichever runtime an engine was built on.
pub(crate) trait PlaneIo: Send {
    fn upload(&self, bytes: &[u8]) -> Result<GpuBuffer, GpuError>;

    fn upload_into(&self, target: &GpuBuffer, bytes: &[u8]) -> Result<(), GpuError>;

    fn allocate(&self, bytes: usize) -> Result<GpuBuffer, GpuError>;

    fn allocate_input(&self, bytes: usize) -> Result<GpuBuffer, GpuError> {
        self.allocate(bytes)
    }
}

pub(crate) struct ClientIo {
    client: GpuClient,
}

impl ClientIo {
    pub(crate) fn new(client: GpuClient) -> Self {
        Self { client }
    }
}

impl PlaneIo for ClientIo {
    fn upload(&self, bytes: &[u8]) -> Result<GpuBuffer, GpuError> {
        self.client.upload(bytes)
    }

    fn upload_into(&self, target: &GpuBuffer, bytes: &[u8]) -> Result<(), GpuError> {
        self.client.upload_into(target, bytes)
    }

    fn allocate(&self, bytes: usize) -> Result<GpuBuffer, GpuError> {
        self.client.alloc(bytes as u64)
    }

    fn allocate_input(&self, bytes: usize) -> Result<GpuBuffer, GpuError> {
        self.client.alloc_host_writable(bytes as u64)
    }
}
