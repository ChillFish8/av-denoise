use super::consts::CHUNK_FRAMES;

/// CPU-side ring buffer of each frame's sigma reading, 5-knot curves, and persistence hints.
pub(super) struct CpuSigmaRing {
    frame_len: usize,
    slots: Vec<f32>,
    persist_hints: Vec<[f32; 2]>,
}

impl CpuSigmaRing {
    pub(super) fn new(ring_frames: u32, frame_len: usize) -> Self {
        let slots = vec![0.0_f32; ring_frames as usize * frame_len];
        let persist_hints = vec![[0.0_f32; 2]; ring_frames as usize];

        Self {
            frame_len,
            slots,
            persist_hints,
        }
    }

    /// Stores `values` into `ring_slot`.
    pub(super) fn keep(&mut self, values: &[f32], ring_slot: u32) {
        debug_assert_eq!(
            values.len(),
            self.frame_len,
            "sigma snapshot length matches plane layout"
        );

        let start = ring_slot as usize * self.frame_len;
        let target = &mut self.slots[start..start + self.frame_len];
        target.copy_from_slice(values);
    }

    /// Stores CPU-only persistence/spatial `sigma_hint` values for `ring_slot`.
    pub(super) fn keep_persist_hints(&mut self, hints: [f32; 2], ring_slot: u32) {
        self.persist_hints[ring_slot as usize] = hints;
    }

    /// Allocates an empty CPU chunk with capacity for [CHUNK_FRAMES] frames.
    pub(super) fn open_chunk(&self) -> Vec<f32> {
        Vec::with_capacity(CHUNK_FRAMES as usize * self.frame_len)
    }

    /// Appends `ring_slot`'s sigma values to `chunk`.
    pub(super) fn measure(&self, ring_slot: u32, chunk: &mut Vec<f32>) {
        let start = ring_slot as usize * self.frame_len;
        let values = &self.slots[start..start + self.frame_len];
        chunk.extend_from_slice(values);
    }

    /// Returns the sanitized positive frame sigma for `plane` in `ring_slot`, or `0.0`.
    pub(super) fn plane_sigma(&self, ring_slot: u32, plane: usize) -> f32 {
        let value = self.slots[ring_slot as usize * self.frame_len + plane];
        if value.is_finite() && value > 0.0 {
            value
        } else {
            0.0
        }
    }

    /// Returns the sanitized positive persistence/spatial `sigma_hint` for `plane` in
    /// `ring_slot`, falling back to [Self::plane_sigma] when unset.
    pub(super) fn persist_hint(&self, ring_slot: u32, plane: usize) -> f32 {
        let hint = self.persist_hints[ring_slot as usize][plane];
        let base = self.plane_sigma(ring_slot, plane);
        if hint.is_finite() && hint > 0.0 {
            hint.max(base)
        } else {
            base
        }
    }
}

/// CPU-side ring buffer of each frame's motion calm weight in `0.0..=1.0`.
pub(super) struct CpuCalmRing {
    slots: Vec<f32>,
}

impl CpuCalmRing {
    pub(super) fn new(ring_frames: u32) -> Self {
        Self {
            slots: vec![1.0_f32; ring_frames as usize],
        }
    }

    /// Stores `weight` into `ring_slot`.
    pub(super) fn keep(&mut self, weight: f32, ring_slot: u32) {
        self.slots[ring_slot as usize] = weight;
    }

    /// Allocates an empty CPU chunk with capacity for [CHUNK_FRAMES] frames.
    pub(super) fn open_chunk(&self) -> Vec<f32> {
        Vec::with_capacity(CHUNK_FRAMES as usize)
    }

    /// Appends `ring_slot`'s calm weight to `chunk`.
    pub(super) fn measure(&self, ring_slot: u32, chunk: &mut Vec<f32>) {
        chunk.push(self.slots[ring_slot as usize]);
    }
}
