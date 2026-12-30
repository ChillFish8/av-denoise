use std::collections::VecDeque;

use crate::front::BufferSize;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};

/// Per-slot element count of the `(R + 1)`-slot lockstep denoised delay ring.
pub(crate) fn delay_ring_buffer_sizes(width: u32, height: u32, channels: u32) -> Vec<BufferSize> {
    let frame_elems = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(u64::from(channels)));

    vec![("stabiliser delay slot", frame_elems)]
}

/// Holds `R + 1` normalised denoised frames so an unstabilised pass emits in exact `+R`
/// lockstep with a stabilised sibling pass without running the temporal stabiliser passes.
pub(crate) struct DenoisedDelayRing {
    slots: Vec<GpuBuffer>,
    frame_bytes: u64,
    temporal_radius: u32,
    ready_frames: VecDeque<u32>,
}

impl DenoisedDelayRing {
    /// Allocates `temporal_radius + 1` separate frame slots sized for `width x height x channels`.
    pub(crate) fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
    ) -> Result<Self, GpuError> {
        let slot_count = temporal_radius as usize + 1;
        let frame_bytes = u64::from(width) * u64::from(height) * u64::from(channels) * WORD_BYTES;
        let alloc_bytes = frame_bytes.max(WORD_BYTES);

        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(client.alloc(alloc_bytes)?);
        }

        Ok(Self {
            slots,
            frame_bytes,
            temporal_radius,
            ready_frames: VecDeque::with_capacity(slot_count),
        })
    }

    /// Copies a normalised denoised frame into its ring slot and queues `stream_frame` for emission.
    pub(crate) fn push(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        frame: &GpuBuffer,
    ) -> Result<(), GpuError> {
        debug_assert!(
            self.ready_frames.len() < self.slots.len(),
            "delay ring overflow: {} frames queued in {} slots",
            self.ready_frames.len(),
            self.slots.len(),
        );

        let slot = (stream_frame as usize) % self.slots.len();
        client.copy_range(
            frame.range(0, self.frame_bytes),
            self.slots[slot].range(0, self.frame_bytes),
        )?;
        self.ready_frames.push_back(stream_frame);

        Ok(())
    }

    /// Whether the oldest queued frame has waited `R` additional frames and is ready to emit.
    pub(crate) fn can_emit(&self) -> bool {
        self.ready_frames.len() > self.temporal_radius as usize
    }

    /// Number of denoised frames currently queued in the delay ring.
    pub(crate) fn pending_len(&self) -> usize {
        self.ready_frames.len()
    }

    /// Pops the oldest queued frame and returns its stream frame index and backing buffer.
    pub(crate) fn pop_next(&mut self) -> Option<(u32, GpuBuffer)> {
        let stream_frame = self.ready_frames.pop_front()?;
        let slot = (stream_frame as usize) % self.slots.len();

        Some((stream_frame, self.slots[slot].clone()))
    }

    /// Drops queued frame state while keeping GPU slot allocations.
    pub(crate) fn reset(&mut self) {
        self.ready_frames.clear();
    }
}
