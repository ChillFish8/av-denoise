use super::luma_ring::{LumaMotionRing, RingRole};

/// How a pass shares luma motion with the chroma pass, when both compensate motion.
#[derive(Debug, Clone)]
pub(crate) struct SharedMotion {
    /// How the pass shares its motion with the other pass, when both compensate motion.
    pub(crate) luma_motion: Option<RingRole>,
}

impl SharedMotion {
    /// Builds luma and chroma shared-motion handles over optional `luma_ring`.
    pub(crate) fn pair(luma_ring: Option<LumaMotionRing>) -> (Self, Self) {
        let writer = luma_ring.clone().map(RingRole::Writer);
        let reader = luma_ring.map(RingRole::Reader);

        let luma = Self { luma_motion: writer };
        let chroma = Self { luma_motion: reader };

        (luma, chroma)
    }

    /// Whether the pass refines the luma pass's motion instead of searching its own.
    pub(crate) fn reads_luma_motion(&self) -> bool {
        matches!(self.luma_motion, Some(RingRole::Reader(_)))
    }

    /// Whether the pass writes subpixel luma motion for a chroma pass that reads it.
    pub(crate) fn writes_subpixel_motion(&self) -> bool {
        matches!(&self.luma_motion, Some(RingRole::Writer(ring)) if ring.has_subpixel())
    }

    /// Empties every shared luma motion slot.
    #[cfg(test)]
    pub(crate) fn clear_luma_motion(&self) {
        if let Some(RingRole::Writer(ring) | RingRole::Reader(ring)) = self.luma_motion.as_ref() {
            ring.clear();
        }
    }
}
