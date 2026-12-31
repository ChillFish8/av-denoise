use crate::engine::BufferSize;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;

/// Computes the element counts of the saved motion and confidence rings in [SavedFieldRing].
pub(crate) fn saved_field_ring_buffer_sizes(
    temporal_radius: u32,
    field_ring_frames: u32,
    grid: &MotionCtx,
    vectors_label: &'static str,
    confidence_label: &'static str,
) -> [BufferSize; 2] {
    let neighbours = 2 * u64::from(temporal_radius);
    let slots = u64::from(field_ring_frames);
    let mv_words = neighbours.checked_mul(u64::from(grid.mv_stride()));
    let saved_vectors = mv_words.and_then(|words| words.checked_mul(slots));
    let conf_words = neighbours.checked_mul(u64::from(grid.conf_stride()));
    let saved_confidence = conf_words.and_then(|words| words.checked_mul(slots));

    [
        (vectors_label, saved_vectors),
        (confidence_label, saved_confidence),
    ]
}

/// Clamps finite sigma values into `0.0..=1.0`, mapping non-finite inputs to `0.0`.
pub(crate) fn sanitize_sigma(raw: f32) -> f32 {
    if raw.is_finite() { raw.clamp(0.0, 1.0) } else { 0.0 }
}

/// Shared ring of immutable sub-pixel flow fields, confidence planes, and neighbour frame IDs.
///
/// Indexed modulo `field_ring_frames` (`2R + 1` for one active post-stage, `3R + 1` for two).
pub(crate) struct SavedFieldRing {
    temporal_radius: u32,
    neighbours: u32,
    field_ring_frames: u32,
    mv_set_bytes: u64,
    conf_set_bytes: u64,
    vectors: GpuBuffer,
    confidence: GpuBuffer,
    saved_neighbour_frames: Vec<Vec<Option<u32>>>,
    saved_sigmas: Vec<f32>,
}

impl SavedFieldRing {
    /// Allocates saved motion and confidence ring buffers for `field_ring_frames` slots.
    pub(crate) fn new(
        client: &GpuClient,
        temporal_radius: u32,
        field_ring_frames: u32,
        grid: &MotionCtx,
    ) -> Result<Self, GpuError> {
        let min_slots = 2 * temporal_radius + 1;
        debug_assert!(
            field_ring_frames >= min_slots,
            "field_ring_frames ({field_ring_frames}) must be >= 2R + 1 ({min_slots})"
        );

        let neighbours = 2 * temporal_radius;
        let mv_set_bytes = u64::from(neighbours) * u64::from(grid.mv_stride()) * WORD_BYTES;
        let conf_set_bytes = u64::from(neighbours) * u64::from(grid.conf_stride()) * WORD_BYTES;

        let vectors = client.alloc((u64::from(field_ring_frames) * mv_set_bytes).max(WORD_BYTES))?;
        let confidence = client.alloc((u64::from(field_ring_frames) * conf_set_bytes).max(WORD_BYTES))?;

        Ok(Self {
            temporal_radius,
            neighbours,
            field_ring_frames,
            mv_set_bytes,
            conf_set_bytes,
            vectors,
            confidence,
            saved_neighbour_frames: vec![vec![None; neighbours as usize]; field_ring_frames as usize],
            saved_sigmas: vec![0.0_f32; field_ring_frames as usize],
        })
    }

    /// Saves one frame's sub-pixel flow fields, confidence planes, deduplicated in-radius
    /// neighbour stream frame IDs, and normalised scene sigma into `stream_frame % field_ring_frames`.
    pub(crate) fn save_fields(
        &mut self,
        client: &GpuClient,
        stream_frame: u32,
        subpixel_mv: &GpuBuffer,
        confidence: &GpuBuffer,
        neighbour_frames: &[u32],
        scene_sigma: f32,
    ) -> Result<(), GpuError> {
        let slot = (stream_frame % self.field_ring_frames) as usize;
        self.saved_sigmas[slot] = sanitize_sigma(scene_sigma);

        let entry = &mut self.saved_neighbour_frames[slot];
        entry.fill(None);
        for (nb_idx, &nb_frame) in neighbour_frames.iter().take(entry.len()).enumerate() {
            let in_radius =
                nb_frame != stream_frame && nb_frame.abs_diff(stream_frame) <= self.temporal_radius;
            let unique = !entry[..nb_idx].contains(&Some(nb_frame));
            if in_radius && unique {
                entry[nb_idx] = Some(nb_frame);
            }
        }

        if self.neighbours > 0 {
            let slot_u64 = slot as u64;
            let mv_src = subpixel_mv.range(0, self.mv_set_bytes);
            let mv_dst = self
                .vectors
                .range(slot_u64 * self.mv_set_bytes, self.mv_set_bytes);
            client.copy_range(mv_src, mv_dst)?;

            let conf_src = confidence.range(0, self.conf_set_bytes);
            let conf_dst = self
                .confidence
                .range(slot_u64 * self.conf_set_bytes, self.conf_set_bytes);
            client.copy_range(conf_src, conf_dst)?;
        }

        Ok(())
    }

    /// Returns the deduplicated in-radius neighbour stream frame IDs saved for `stream_frame`.
    pub(crate) fn neighbour_frames(&self, stream_frame: u32) -> &[Option<u32>] {
        let slot = (stream_frame % self.field_ring_frames) as usize;
        &self.saved_neighbour_frames[slot]
    }

    /// Returns the normalised per-frame scene sigma (`0.0..=1.0`) saved for `stream_frame`.
    pub(crate) fn scene_sigma(&self, stream_frame: u32) -> f32 {
        let slot = (stream_frame % self.field_ring_frames) as usize;
        self.saved_sigmas[slot]
    }

    /// Returns the saved sub-pixel motion vector buffer range for `stream_frame`.
    pub(crate) fn mv_range(&self, stream_frame: u32) -> BufferRange<'_> {
        if self.neighbours == 0 {
            return self.vectors.range(0, WORD_BYTES);
        }

        let slot = u64::from(stream_frame % self.field_ring_frames);
        self.vectors.range(slot * self.mv_set_bytes, self.mv_set_bytes)
    }

    /// Returns the saved confidence buffer range for `stream_frame`.
    pub(crate) fn conf_range(&self, stream_frame: u32) -> BufferRange<'_> {
        if self.neighbours == 0 {
            return self.confidence.range(0, WORD_BYTES);
        }

        let slot = u64::from(stream_frame % self.field_ring_frames);
        self.confidence
            .range(slot * self.conf_set_bytes, self.conf_set_bytes)
    }

    /// Clears saved neighbour metadata while keeping GPU buffer allocations.
    pub(crate) fn reset(&mut self) {
        for entry in &mut self.saved_neighbour_frames {
            entry.fill(None);
        }

        self.saved_sigmas.fill(0.0);
    }
}

#[cfg(test)]
impl SavedFieldRing {
    pub(crate) fn field_ring_frames(&self) -> u32 {
        self.field_ring_frames
    }
}
