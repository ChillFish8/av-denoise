use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::GpuError;

/// The smallest buffer the backend makes, as Metal has no empty buffers.
const MIN_BUFFER_BYTES: u64 = 4;

/// A Metal buffer using `HazardTrackingModeUntracked` with explicit fence and barrier ordering.
pub(super) struct MetalMemory {
    pub raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// The length of the Metal buffer, at least [MIN_BUFFER_BYTES].
    pub length: u64,
    is_shared: bool,
}

// SAFETY: Metal buffers may be retained, released and bound from any thread.
unsafe impl Send for MetalMemory {}
// SAFETY: shared access only reads the buffer handles, which Metal allows from any thread.
unsafe impl Sync for MetalMemory {}

impl MetalMemory {
    /// Makes a GPU-private buffer of at least `bytes`.
    pub fn new_private(device: &ProtocolObject<dyn MTLDevice>, bytes: u64) -> Result<MetalMemory, GpuError> {
        Self::new_with_options(
            device,
            bytes,
            MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked,
            false,
        )
    }

    /// Makes a host-visible shared buffer of at least `bytes`.
    pub fn new_shared(device: &ProtocolObject<dyn MTLDevice>, bytes: u64) -> Result<MetalMemory, GpuError> {
        Self::new_with_options(
            device,
            bytes,
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
            true,
        )
    }

    fn new_with_options(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: u64,
        options: MTLResourceOptions,
        is_shared: bool,
    ) -> Result<MetalMemory, GpuError> {
        let length = bytes.max(MIN_BUFFER_BYTES);
        let created = device.newBufferWithLength_options(length as usize, options);
        let Some(raw) = created else {
            return Err(GpuError::OutOfMemory { bytes });
        };

        Ok(MetalMemory {
            raw,
            length,
            is_shared,
        })
    }

    /// Whether the host can map this buffer directly (`StorageModeShared`).
    pub fn is_shared(&self) -> bool {
        self.is_shared
    }

    /// The first `bytes` of a shared buffer.
    ///
    /// # Safety
    ///
    /// The buffer must be shared (`is_shared() == true`), no GPU work may write the buffer while
    /// the slice lives, and `bytes` must not pass [MetalMemory::length].
    pub unsafe fn bytes(&self, bytes: usize) -> &[u8] {
        debug_assert!(self.is_shared, "cannot map a StorageModePrivate Metal buffer");
        let contents = self.raw.contents();
        let start = contents.as_ptr().cast::<u8>();
        // SAFETY: shared storage stays mapped for the buffer's life, and the caller keeps the
        // range inside the buffer and the GPU away from it.
        unsafe { std::slice::from_raw_parts(start, bytes) }
    }

    /// Writes `data` at `offset` in a shared buffer.
    ///
    /// # Safety
    ///
    /// The buffer must be shared (`is_shared() == true`), no GPU work may use the written range,
    /// and it must lie inside [MetalMemory::length].
    pub unsafe fn write(&self, offset: u64, data: &[u8]) {
        debug_assert!(
            self.is_shared,
            "cannot write to a StorageModePrivate Metal buffer"
        );
        let contents = self.raw.contents();
        let start = contents.as_ptr().cast::<u8>();
        // SAFETY: the caller keeps the range inside the buffer and away from the GPU.
        unsafe {
            let target = start.add(offset as usize);
            std::ptr::copy_nonoverlapping(data.as_ptr(), target, data.len());
        }
    }
}

/// Fails when `bytes` more would take the device's allocations past `budget`.
pub(super) fn check_fit(
    device: &ProtocolObject<dyn MTLDevice>,
    budget: u64,
    bytes: u64,
) -> Result<(), GpuError> {
    let allocated = device.currentAllocatedSize() as u64;
    let free = budget.saturating_sub(allocated);
    if bytes > free {
        return Err(GpuError::OutOfMemory { bytes });
    }

    Ok(())
}
