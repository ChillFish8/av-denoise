use std::fmt;

use super::MODEL_WORDS;
use super::luma_ring::{LumaMotionRing, RingRole};
use crate::gpu::GpuBuffer;
#[cfg(test)]
use crate::gpu::{GpuClient, GpuError};

/// A device ring of camera models, one per adjacent frame pair.
#[derive(Clone)]
pub(crate) struct ModelRing {
    pub(crate) buffer: GpuBuffer,
    pub(crate) depth: u32,
}

impl fmt::Debug for ModelRing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelRing")
            .field("depth", &self.depth)
            .field("words", &self.words())
            .finish()
    }
}

impl ModelRing {
    /// A ring of `depth` slots, every model starting invalid.
    #[cfg(test)]
    pub(crate) fn new(client: &GpuClient, depth: u32) -> Result<Self, GpuError> {
        let words = vec![0.0_f32; (depth * MODEL_WORDS) as usize];
        let buffer = client.upload(&words)?;

        Ok(Self { buffer, depth })
    }

    /// Wraps an existing model buffer holding `depth` slots.
    pub(crate) fn from_buffer(buffer: GpuBuffer, depth: u32) -> Self {
        Self { buffer, depth }
    }

    /// The slot holding the pair from stream frame `frame - 1` to `frame`.
    #[cfg(test)]
    pub(crate) fn slot(&self, frame: u32) -> u32 {
        frame % self.depth
    }

    pub(crate) fn buffer(&self) -> &GpuBuffer {
        &self.buffer
    }

    pub(crate) fn depth(&self) -> u32 {
        self.depth
    }

    /// The `f32` words the ring holds.
    pub(crate) fn words(&self) -> usize {
        (self.depth * MODEL_WORDS) as usize
    }
}

/// The camera models a pass searches from, in luma pixels, and its part in the luma motion ring.
#[derive(Debug, Clone)]
pub(crate) struct SharedMotion {
    pub(crate) ring: ModelRing,
    /// How the pass shares its motion with the other pass, when both compensate motion.
    pub(crate) luma_motion: Option<RingRole>,
}

impl SharedMotion {
    /// Builds luma and chroma shared-motion handles over `ring` and optional `luma_ring`.
    pub(crate) fn pair(ring: ModelRing, luma_ring: Option<LumaMotionRing>) -> (Self, Self) {
        let writer = luma_ring.clone().map(RingRole::Writer);
        let reader = luma_ring.map(RingRole::Reader);

        let luma = Self {
            ring: ring.clone(),
            luma_motion: writer,
        };
        let chroma = Self {
            ring,
            luma_motion: reader,
        };

        (luma, chroma)
    }

    /// Whether the pass refines the luma pass's motion instead of searching its own.
    pub(crate) fn reads_luma_motion(&self) -> bool {
        matches!(self.luma_motion, Some(RingRole::Reader(_)))
    }

    /// Empties every shared luma motion slot.
    #[cfg(test)]
    pub(crate) fn clear_luma_motion(&self) {
        if let Some(RingRole::Writer(ring) | RingRole::Reader(ring)) = self.luma_motion.as_ref() {
            ring.clear();
        }
    }
}
