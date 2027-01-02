use crate::shaders::KernelEntry;
use crate::{GpuBuffer, GpuError};

/// The bytes of one `f32`, `u32` or `i32` word.
pub const WORD_BYTES: u64 = size_of::<f32>() as u64;

/// One dispatch of a kernel, passed to [GpuClient::dispatch](crate::GpuClient::dispatch).
pub struct Launch<'a> {
    pub kernel: &'static KernelEntry,
    /// One value per spec id of the kernel, in ascending id order.
    pub spec: &'a [u32],
    /// The push constant bytes.
    pub push: &'a [u8],
    /// One buffer window per binding number up to the highest binding the kernel reads, in
    /// binding order.
    ///
    /// A stripped binding number below that one takes
    /// [GpuClient::dummy_buffer](crate::GpuClient::dummy_buffer), which the kernel never
    /// reads.
    pub bindings: &'a [BufferRange<'a>],
    /// Workgroups on each axis.
    pub groups: [u32; 3],
}

/// One indirect dispatch of a kernel, passed to
/// [GpuClient::dispatch_indirect](crate::GpuClient::dispatch_indirect).
pub struct IndirectLaunch<'a> {
    pub kernel: &'static KernelEntry,
    /// One value per spec id of the kernel, in ascending id order.
    pub spec: &'a [u32],
    /// The push constant bytes.
    pub push: &'a [u8],
    /// One buffer window per binding number up to the highest binding the kernel reads, in
    /// binding order.
    pub bindings: &'a [BufferRange<'a>],
    /// Buffer holding three `u32` workgroup counts at `indirect_offset`.
    pub indirect: &'a GpuBuffer,
    /// Byte offset into `indirect`, a multiple of 4 with at least 12 bytes remaining.
    pub indirect_offset: u64,
}

/// A window of a [GpuBuffer].
///
/// As a kernel binding, a window covering the whole buffer is always valid. Any other window needs
/// an offset on the device's
/// [storage offset alignment](crate::DeviceProperties::storage_offset_alignment), a non-zero
/// size in whole 4-byte words, and an end inside the buffer. A copy needs only whole words inside
/// the buffer.
#[derive(Clone, Copy)]
pub struct BufferRange<'a> {
    pub buffer: &'a GpuBuffer,
    /// The first byte of the window.
    pub offset: u64,
    /// The length of the window in bytes.
    pub bytes: u64,
}

impl BufferRange<'_> {
    /// Whether the window covers every byte of its buffer.
    pub(crate) fn is_whole(&self) -> bool {
        self.offset == 0 && self.bytes == self.buffer.bytes()
    }

    /// Fails when the window is misaligned or does not fit inside its buffer.
    pub(crate) fn check(&self, alignment: u64) -> Result<(), GpuError> {
        if self.is_whole() {
            return Ok(());
        }

        if !self.offset.is_multiple_of(alignment) {
            return Err(GpuError::BindingAlignment {
                offset: self.offset,
                alignment,
            });
        }

        let size = self.buffer.bytes();
        let end = self.offset.checked_add(self.bytes);
        let inside = end.is_some_and(|end| end <= size);
        let whole_words = self.bytes > 0 && self.bytes.is_multiple_of(4);
        if inside && whole_words {
            return Ok(());
        }

        Err(GpuError::BindingRange {
            offset: self.offset,
            bytes: self.bytes,
            size,
        })
    }

    /// Fails unless the window is in whole 4-byte words and ends inside its buffer.
    ///
    /// A copy needs no storage offset alignment, and an empty window passes.
    pub(crate) fn check_copy(&self) -> Result<(), GpuError> {
        let size = self.buffer.bytes();
        let end = self.offset.checked_add(self.bytes);
        let inside = end.is_some_and(|end| end <= size);
        let whole_words = self.offset.is_multiple_of(4) && self.bytes.is_multiple_of(4);
        if inside && whole_words {
            return Ok(());
        }

        Err(GpuError::BindingRange {
            offset: self.offset,
            bytes: self.bytes,
            size,
        })
    }

    /// Fails unless the window ends inside its buffer.
    pub(crate) fn check_read(&self) -> Result<(), GpuError> {
        let size = self.buffer.bytes();
        let end = self.offset.checked_add(self.bytes);
        if end.is_some_and(|end| end <= size) {
            return Ok(());
        }

        Err(GpuError::BindingRange {
            offset: self.offset,
            bytes: self.bytes,
            size,
        })
    }

    /// Whether the window shares a byte with `other`.
    pub(crate) fn overlaps(&self, other: &BufferRange<'_>) -> bool {
        if self.buffer.id() != other.buffer.id() {
            return false;
        }

        let self_end = self.offset.saturating_add(self.bytes);
        let other_end = other.offset.saturating_add(other.bytes);
        self.offset < other_end && other.offset < self_end
    }
}

/// The bytes one buffer copy reads and writes.
pub(crate) struct CopyRegion {
    /// The first byte read from the source.
    pub source_offset: u64,
    /// The first byte written to the target.
    pub target_offset: u64,
    /// The bytes copied, never zero.
    pub bytes: u64,
}

/// A window of one backend buffer, bound to one kernel slot.
pub(crate) struct BoundRange<'a, B> {
    pub buffer: &'a B,
    pub offset: u64,
    pub bytes: u64,
    /// Whether the window covers the whole buffer, which binds it as one.
    #[cfg_attr(
        not(feature = "vulkan"),
        expect(
            dead_code,
            reason = "only Vulkan binds whole-buffer ranges via vk::WHOLE_SIZE"
        )
    )]
    pub whole: bool,
}

/// Fails unless `channels` is one or two, the only counts the interleaved kernels handle.
pub fn check_channels(kernel: &KernelEntry, channels: u32) -> Result<(), GpuError> {
    if (1..=2).contains(&channels) {
        return Ok(());
    }

    Err(GpuError::ChannelCount {
        name: kernel.name,
        channels,
    })
}

/// Fails when a kernel's push constants do not fit the device's push constant space.
pub fn check_push_size(name: &'static str, push_bytes: u32, max_push_bytes: u32) -> Result<(), GpuError> {
    if push_bytes <= max_push_bytes {
        return Ok(());
    }

    Err(GpuError::PushTooLarge {
        name,
        bytes: push_bytes,
        limit: max_push_bytes,
    })
}
