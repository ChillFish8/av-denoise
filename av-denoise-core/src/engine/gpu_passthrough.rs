#![cfg_attr(not(test), expect(dead_code, reason = "used by rust-gpu planar engine"))]

use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};

/// Source planes of recent frames kept on the device for an uncleaned plane group.
///
/// Stream frame `n` lives in slot `n % slots`.
pub(crate) struct GpuPassthroughRing {
    client: GpuClient,
    slots: Vec<Vec<GpuBuffer>>,
    bytes: u64,
}

fn slot_planes(client: &GpuClient, planes: usize, bytes: u64) -> Result<Vec<GpuBuffer>, GpuError> {
    let alloc_bytes = bytes.max(WORD_BYTES);
    let mut buffers = Vec::with_capacity(planes);

    for _ in 0..planes {
        let buffer = client.alloc(alloc_bytes)?;
        buffers.push(buffer);
    }

    Ok(buffers)
}

impl GpuPassthroughRing {
    /// Allocates a ring of `slots` frames, each holding `planes` planes of `bytes` bytes.
    pub(crate) fn new(client: &GpuClient, slots: usize, planes: usize, bytes: u64) -> Result<Self, GpuError> {
        let mut ring_slots = Vec::with_capacity(slots);

        for _ in 0..slots {
            let slot = slot_planes(client, planes, bytes)?;
            ring_slots.push(slot);
        }

        Ok(Self {
            client: client.clone(),
            slots: ring_slots,
            bytes,
        })
    }

    pub(crate) fn slots(&self) -> usize {
        self.slots.len()
    }

    fn slot(&self, frame: u32) -> &[GpuBuffer] {
        let index = frame as usize % self.slots.len();
        &self.slots[index]
    }

    /// Queues a copy of `planes` into the slot of stream frame `frame`.
    pub(crate) fn store(&self, frame: u32, planes: &[GpuBuffer]) -> Result<(), GpuError> {
        let slot = self.slot(frame);

        for (plane, stored) in planes.iter().zip(slot) {
            let source = plane.range(0, self.bytes);
            let target = stored.range(0, self.bytes);
            self.client.copy_range(source, target)?;
        }

        Ok(())
    }

    /// Queues a copy of stream frame `frame` into `planes`.
    pub(crate) fn load(&self, frame: u32, planes: &[GpuBuffer]) -> Result<(), GpuError> {
        let slot = self.slot(frame);

        for (stored, plane) in slot.iter().zip(planes) {
            let source = stored.range(0, self.bytes);
            let target = plane.range(0, self.bytes);
            self.client.copy_range(source, target)?;
        }

        Ok(())
    }
}
