#![cfg_attr(not(test), expect(dead_code, reason = "used by GPU arena tests"))]

use std::collections::{HashMap, VecDeque};

use crate::gpu::{GpuBuffer, GpuClient, GpuError};

/// Buffers for one frame of work, handed out again after each [FrameArena::reset].
///
/// After a reset, a request for a size gets the free buffer of exactly that size that was taken
/// earliest in the last frame. A buffer still held outside the arena is never handed out again.
/// The arena lets go of it and allocates a fresh one instead.
pub(crate) struct FrameArena {
    client: GpuClient,
    /// Buffers handed out since the last reset, in the order they were taken.
    taken: Vec<GpuBuffer>,
    /// Buffers free to hand out by size, last frame's first in the order they were taken.
    free: HashMap<u64, VecDeque<GpuBuffer>>,
}

impl FrameArena {
    pub(crate) fn new(client: &GpuClient) -> FrameArena {
        FrameArena {
            client: client.clone(),
            taken: Vec::new(),
            free: HashMap::new(),
        }
    }

    /// A buffer of `bytes`, reusing a free one of that size when there is one.
    ///
    /// Its contents are undefined.
    pub(crate) fn take(&mut self, bytes: u64) -> Result<GpuBuffer, GpuError> {
        let reused = self.take_free(bytes);
        let buffer = match reused {
            Some(buffer) => buffer,
            None => self.client.alloc(bytes)?,
        };

        let handle = buffer.clone();
        self.taken.push(buffer);
        Ok(handle)
    }

    /// Returns every buffer taken since the last reset for reuse in the next frame.
    ///
    /// They are reused ahead of buffers left over from earlier frames, in the order they were
    /// taken, so a frame that repeats its requests gets the same buffers. Callers drop the buffers
    /// they took first.
    pub(crate) fn reset(&mut self) {
        let leftovers = std::mem::take(&mut self.free);

        for buffer in self.taken.drain(..) {
            let bytes = buffer.bytes();
            let sized = self.free.entry(bytes).or_default();
            sized.push_back(buffer);
        }

        for (bytes, buffers) in leftovers {
            let sized = self.free.entry(bytes).or_default();
            sized.extend(buffers);
        }
    }

    /// The earliest taken free buffer of `bytes` that nothing outside the arena holds.
    fn take_free(&mut self, bytes: u64) -> Option<GpuBuffer> {
        let sized = self.free.get_mut(&bytes)?;

        while let Some(buffer) = sized.pop_front() {
            if !buffer.is_shared() {
                return Some(buffer);
            }

            let id = buffer.id();
            tracing::warn!("frame buffer {id} is still held after a reset, allocating a fresh one");
        }

        None
    }
}

/// Two buffers of one size, one read while the other is written.
pub(crate) struct BufferPair {
    front: GpuBuffer,
    back: GpuBuffer,
}

impl BufferPair {
    pub(crate) fn new(client: &GpuClient, bytes: u64) -> Result<BufferPair, GpuError> {
        let front = client.alloc(bytes)?;
        let back = client.alloc(bytes)?;
        Ok(BufferPair { front, back })
    }

    pub(crate) fn front(&self) -> &GpuBuffer {
        &self.front
    }

    pub(crate) fn back(&self) -> &GpuBuffer {
        &self.back
    }

    pub(crate) fn swap(&mut self) {
        std::mem::swap(&mut self.front, &mut self.back);
    }
}
