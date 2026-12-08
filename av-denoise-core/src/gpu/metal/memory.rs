use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::gpu::GpuError;

/// The smallest buffer the backend makes, as Metal has no empty buffers.
const MIN_BUFFER_BYTES: u64 = 4;

/// Bytes in one page of push constant slots.
const PUSH_PAGE_BYTES: u64 = 64 * 1024;

/// The alignment of each push constant slot, which Metal needs for constant buffer offsets.
const PUSH_SLOT_ALIGN: u64 = 256;

/// A shared, hazard tracked Metal buffer, with the handle wgpu-hal binds.
///
/// The host reads and writes the buffer in place. Metal orders GPU work that touches it, and
/// releases it when the last handle drops.
pub(super) struct MetalMemory {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub hal: wgpu_hal::metal::Buffer,
    /// The length of the Metal buffer, at least [MIN_BUFFER_BYTES].
    pub length: u64,
}

// SAFETY: Metal buffers may be retained, released and bound from any thread.
unsafe impl Send for MetalMemory {}
// SAFETY: shared access only reads the buffer handles, which Metal allows from any thread.
unsafe impl Sync for MetalMemory {}

impl MetalMemory {
    /// Makes a shared buffer of at least `bytes`.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, bytes: u64) -> Result<MetalMemory, GpuError> {
        let length = bytes.max(MIN_BUFFER_BYTES);
        let options = MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked;
        let created = device.newBufferWithLength_options(length as usize, options);
        let Some(raw) = created else {
            return Err(GpuError::OutOfMemory { bytes });
        };

        let hal_raw = raw.clone();
        // SAFETY: the buffer is a live `MTLBuffer` on the device wgpu-hal opened.
        let hal = unsafe { wgpu_hal::metal::Device::buffer_from_raw(hal_raw) };

        Ok(MetalMemory { raw, hal, length })
    }

    /// Copies the first `target.len()` bytes of the buffer into `target`.
    ///
    /// # Safety
    ///
    /// No GPU work may write the buffer during the call, and `target` must not be longer than
    /// [MetalMemory::length].
    pub unsafe fn copy_to(&self, target: &mut [u8]) {
        let contents = self.raw.contents();
        let source = contents.as_ptr().cast::<u8>();
        // SAFETY: shared storage stays mapped for the buffer's life, and the caller keeps the
        // range inside the buffer and the GPU away from it.
        unsafe { std::ptr::copy_nonoverlapping(source, target.as_mut_ptr(), target.len()) };
    }

    /// The first `bytes` of the buffer.
    ///
    /// # Safety
    ///
    /// No GPU work may write the buffer while the slice lives, and `bytes` must not pass
    /// [MetalMemory::length].
    pub unsafe fn bytes(&self, bytes: usize) -> &[u8] {
        let contents = self.raw.contents();
        let start = contents.as_ptr().cast::<u8>();
        // SAFETY: shared storage stays mapped for the buffer's life, and the caller keeps the
        // range inside the buffer and the GPU away from it.
        unsafe { std::slice::from_raw_parts(start, bytes) }
    }

    /// Writes `data` at `offset`.
    ///
    /// # Safety
    ///
    /// No GPU work may use the written range, and it must lie inside [MetalMemory::length].
    pub unsafe fn write(&self, offset: u64, data: &[u8]) {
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

/// A page of push constant slots the host fills and dispatches bind.
pub(super) struct PushPage {
    pub memory: MetalMemory,
    used: u64,
}

impl PushPage {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<PushPage, GpuError> {
        let memory = MetalMemory::new(device, PUSH_PAGE_BYTES)?;
        Ok(PushPage { memory, used: 0 })
    }

    /// Copies `push` into the next free slot and returns its offset, or `None` when it does not fit.
    pub fn write(&mut self, push: &[u8]) -> Option<u64> {
        let offset = self.used.next_multiple_of(PUSH_SLOT_ALIGN);
        let end = offset + push.len() as u64;
        if end > self.memory.length {
            return None;
        }

        // SAFETY: the slot lies inside the page and no recorded work has bound it yet.
        unsafe { self.memory.write(offset, push) };
        self.used = end;
        Some(offset)
    }
}
